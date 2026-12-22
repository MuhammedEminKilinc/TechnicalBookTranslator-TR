"""Çevirmen arayüzü: LiteLLM tabanlı `LLMTranslator` ve deterministik `FakeTranslator`."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from ..glossary.matcher import format_terms_for_prompt
from ..languages import is_cjk_lang, source_lang_name
from ..protection.masker import is_all_caps, is_figure_group
from ..schemas.glossary import GlossaryEntry
from ..schemas.translation import ModelTier, TranslationBatch, TranslationUnit
from . import prompts
from .cache import TranslationCache
from .router import ChatReply, Message, ModelRouter

_HTML_OR_TOKEN_RE = re.compile(r"(<[A-Z]+_\d{3,}>|</?[a-z]{1,4}>)")
_WORD_ALPHA_RE = re.compile(r"[A-Za-z]+")
#: Büyük harf başlık yumuşatılırken büyük harf kalacak yaygın mühendislik kısaltmaları
_KEEP_ACRONYMS = frozenset({
    "AC", "DC", "EMF", "CEMF", "RPM", "PLC", "LED", "LCD", "PWM", "PID", "CPU", "GPU", "RAM",
    "ROM", "URL", "USB", "NEC", "IEEE", "ANSI", "ISO", "IEC", "RMS", "SCR", "IGBT", "VFD",
    "NEMA", "AWG", "HVAC", "MOSFET", "CMOS", "BJT", "FET", "JFET", "TTL", "UART", "SPI", "I2C",
    "CAN", "CNC", "CAD", "CAM", "HP", "KV", "KW", "VA", "KVA", "KVAR", "PF", "OC", "SC", "OL",
    "IC", "RF", "AM", "FM", "EMI", "ESD", "PCB", "ADC", "DAC", "ALU", "API", "SQL", "HTTP",
    "TCP", "UDP", "IP", "SSH", "JSON", "XML", "HTML", "CSS", "ASCII", "UTF", "PSI",
})


def soften_all_caps(text: str, terms: Sequence[GlossaryEntry] = ()) -> str:
    """Tamamı BÜYÜK HARF başlık/üst bilgileri LLM için cümle düzenine yumuşatır.

    8B modeller ALL CAPS girdilerde kelimesi kelimesine bozuk çeviri üretir. Yer tutucular
    (<REF_001>), HTML etiketleri, mühendislik kısaltmaları (AC, DC, EMF, CEMF…) ve büyük/küçük
    harf duyarlı sözlük terimleri aynen kalır; çeviri çıktısı `engine.py` içinde yeniden Türkçe
    BÜYÜK HARFE çevrilir.
    """
    if not is_all_caps(text):
        return text
    long_words = [w for w in _WORD_ALPHA_RE.findall(_HTML_OR_TOKEN_RE.sub(" ", text))
                  if len(w) >= 3]
    if not long_words or (len(long_words) == 1 and len(long_words[0]) < 5):
        return text
    keep = set(_KEEP_ACRONYMS)
    for e in terms:
        if e.case_sensitive:
            keep.update(_WORD_ALPHA_RE.findall(e.source))
    first_seen = False

    def lower_part(segment: str) -> str:
        nonlocal first_seen

        def repl(m: re.Match[str]) -> str:
            nonlocal first_seen
            w = m.group(0)
            if w in keep or (len(w) <= 3 and not any(c in "AEIOUY" for c in w)):
                first_seen = True
                return w
            low = w.lower()
            if not first_seen:
                first_seen = True
                return low.capitalize()
            return low

        return _WORD_ALPHA_RE.sub(repl, segment)

    parts = _HTML_OR_TOKEN_RE.split(text)
    out = [p if _HTML_OR_TOKEN_RE.fullmatch(p) else lower_part(p) for p in parts]
    return "".join(out)


@dataclass
class BatchRequest:
    batch: TranslationBatch
    terms: list[GlossaryEntry] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    #: Kaynak dil kodu (en | zh | ja); prompt şablonlarında dil adına çevrilir
    source_lang: str = "en"
    #: False: önbellek okunmaz (yeniden deneme); yanıt yine de yazılır
    use_cache: bool = True


@dataclass
class RepairRequest:
    unit: TranslationUnit
    previous: str
    fixes: list[str]
    terms: list[GlossaryEntry] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    #: True: ilk onarım denemesinde hızlı (think=False) çağrı; başarısız olursa derin onarıma geçer
    fast: bool = False
    source_lang: str = "en"


class Translator(Protocol):
    async def translate_batch(self, req: BatchRequest) -> ChatReply: ...

    async def repair_unit(self, req: RepairRequest) -> ChatReply: ...


def _system(domains: list[str], source_lang: str = "en") -> Message:
    return {"role": "system",
            "content": prompts.render("system.j2", domains=", ".join(domains) or "engineering",
                                      source_lang=source_lang_name(source_lang),
                                      cjk=is_cjk_lang(source_lang))}


def batch_messages(req: BatchRequest) -> list[Message]:
    tagged = "\n".join(
        f"[{req.batch.tag(i)}]{soften_all_caps(u.masked_text, req.terms)}[/{req.batch.tag(i)}]"
        for i, u in enumerate(req.batch.units)
    )
    has_fig = any(is_figure_group(u.group_id) for u in req.batch.units)
    has_tbl = any(u.group_id and not is_figure_group(u.group_id) for u in req.batch.units)
    user = prompts.render("translate.j2", terms=format_terms_for_prompt(req.terms),
                          source_lang=source_lang_name(req.source_lang),
                          context=req.batch.context_before, tagged=tagged,
                          table=has_tbl, figure=has_fig)
    return [_system(req.domains, req.source_lang), {"role": "user", "content": user}]


def repair_messages(req: RepairRequest) -> list[Message]:
    source = soften_all_caps(req.unit.masked_text, req.terms)
    user = prompts.render("repair.j2", source=source, previous=req.previous,
                          fixes=req.fixes, terms=format_terms_for_prompt(req.terms),
                          source_lang=source_lang_name(req.source_lang))
    return [_system(req.domains, req.source_lang), {"role": "user", "content": user}]


class LLMTranslator:
    """Prompt üretir, `ModelRouter` ile çağırır, yanıtları içerik-hash önbelleğinde tutar."""

    def __init__(self, router: ModelRouter, cache: TranslationCache | None = None) -> None:
        self.router = router
        self.cache = cache

    async def _call(self, messages: list[Message], tier: ModelTier, repair: bool,
                    *, use_cache: bool = True) -> ChatReply:
        model = self.router.model_for(tier, repair)
        key = TranslationCache.key({"model": model, "messages": messages,
                                    "params": self.router.request_params(repair)})
        if use_cache and self.cache is not None:
            hit = await asyncio.to_thread(self.cache.get, key)
            if hit is not None:
                return ChatReply(text=hit, model=model, cached=True, cache_key=key)
        reply = await self.router.complete(messages, tier=tier, repair=repair)
        reply.cache_key = key
        if self.cache is not None and reply.text.strip() and (use_cache or not repair):
            await asyncio.to_thread(self.cache.put, key, reply.model, reply.text)
        return reply

    def evict_cache(self, key: str | None) -> None:
        """Doğrulamadan geçemeyen / bozuk yanıtı önbellekten siler (zehirlenmeyi önler)."""
        if key and self.cache is not None:
            self.cache.delete(key)

    def close(self) -> None:
        if self.cache is not None:
            self.cache.close()

    async def translate_batch(self, req: BatchRequest) -> ChatReply:
        return await self._call(batch_messages(req), req.batch.tier, repair=False,
                                use_cache=req.use_cache)

    async def repair_unit(self, req: RepairRequest) -> ChatReply:
        tier = ModelTier.FAST if req.fast else ModelTier.STRONG
        return await self._call(repair_messages(req), tier, repair=not req.fast, use_cache=False)


def _default_fake(u: TranslationUnit) -> str:
    return f"TR: {u.masked_text}"


@dataclass
class FakeTranslator:
    """LLM'siz deterministik çevirmen (testler).

    - `fn(unit)`: birim çevirisi (varsayılan "TR: " + maskeli metin: yer tutucu/sayı/etiket korunur).
    - `repair_fn(unit, previous, fixes)`: onarım çıktısı (varsayılan `_default_fake`).
    - `raw_batch_fn(batch)`: ham paket yanıtı (bozuk etiket senaryosu için).
    """

    fn: Callable[[TranslationUnit], str] = _default_fake
    repair_fn: Callable[[TranslationUnit, str, list[str]], str] | None = None
    raw_batch_fn: Callable[[TranslationBatch], str | None] | None = None
    model: str = "fake/translator"
    batch_calls: list[BatchRequest] = field(default_factory=list)
    repair_calls: list[RepairRequest] = field(default_factory=list)

    async def translate_batch(self, req: BatchRequest) -> ChatReply:
        self.batch_calls.append(req)
        raw = self.raw_batch_fn(req.batch) if self.raw_batch_fn else None
        if raw is None:
            raw = "\n".join(f"[{req.batch.tag(i)}]{self.fn(u)}[/{req.batch.tag(i)}]"
                            for i, u in enumerate(req.batch.units))
        return ChatReply(text=raw, model=self.model)

    async def repair_unit(self, req: RepairRequest) -> ChatReply:
        self.repair_calls.append(req)
        out = self.repair_fn(req.unit, req.previous, req.fixes) if self.repair_fn \
            else _default_fake(req.unit)
        return ChatReply(text=f"[b001]{out}[/b001]", model=self.model)


__all__ = ["BatchRequest", "FakeTranslator", "LLMTranslator", "RepairRequest", "Translator",
           "batch_messages", "repair_messages", "soften_all_caps"]
