"""Sözlük kurucu: tohum + (isteğe bağlı) insan onaylı + yalnızca kalan yeni terimlerin çevirisi.

Çevirmen bir protokoldür: testlerde `FakeTermTranslator` (LLM'siz), gerçek kullanımda
`LLMTermTranslator` (local profil: ollama_chat/qwen3:8b; api profili de olur). Terimler
küçük partiler halinde kitabın `DomainProfile` bilgisiyle çevrilir.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from typing import Any, Protocol

from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from ..config import LLMProfile
from ..languages import CJK_LETTER_RE, is_cjk_lang, source_lang_name
from ..progress import EventKind, Stage, activity, emit, short_model
from ..schemas.glossary import DomainProfile, Glossary, GlossaryEntry, TermOrigin, TermPolicy
from ..translation.router import is_retryable
from ..translation.validator import target_pattern, tr_lower
from .extractor import TermCandidate, TermSource
from .morph import is_common_word, plural_variants, term_key


class TermTranslator(Protocol):
    #: Kaynak dil (`en` | `zh` | `ja`); `BookGlossaryBuilder` kitabın dilini buraya yazar
    source_lang: str

    def translate(self, terms: list[TermCandidate], profile: DomainProfile,
                  examples: list[GlossaryEntry]) -> list[dict[str, Any]]:
        """Her terim için {"source", "target", "policy", "note"} döndürür (eksik olabilir)."""
        ...


class FakeTermTranslator:
    """Sözlükle çalışan sahte çevirmen; `None` hedef → keep. Çağrıları kaydeder.

    `fallback(kaynak)` verilirse sözlükte olmayan terimler için de hedef üretir (demo/--fake).
    """

    def __init__(self, mapping: dict[str, str | None] | None = None,
                 fallback: Callable[[str], str | None] | None = None,
                 model: str = "fake/terms") -> None:
        self.mapping = {k.casefold(): v for k, v in (mapping or {}).items()}
        self.fallback = fallback
        self.model = model
        self.source_lang = "en"
        self.calls: list[list[str]] = []

    def translate(self, terms: list[TermCandidate], profile: DomainProfile,
                  examples: list[GlossaryEntry]) -> list[dict[str, Any]]:
        self.calls.append([t.source for t in terms])
        out = []
        for t in terms:
            if t.source.casefold() in self.mapping or self.fallback is not None:
                key = t.source.casefold()
                tgt = self.mapping[key] if key in self.mapping else self.fallback(t.source)  # type: ignore[misc]
                out.append({"source": t.source, "target": tgt,
                            "policy": "keep" if tgt is None else "fixed"})
        return out


TERM_PROMPT = """You are a terminology expert preparing a {source_lang}→Turkish glossary for a technical book.
Book domain: {domain}. Subdomains: {subdomains}.{notes}

Rules:
1. Give the established Turkish engineering term used in Turkish university textbooks.
2. Write the target in singular, lowercase, base form.
3. Unit abbreviations, acronyms and product names stay as they are: use "policy": "keep" and "target": null.
4. Use "policy": "fixed" for terms with a single standard Turkish equivalent.
5. When a term contains an approved root term listed below, reuse that exact Turkish root term.
6. Return every input term exactly once, with the same "source" spelling.{cjk_rules}

Approved examples from this domain:
{examples}

Terms:
{terms}

Answer with one JSON object only: {{"terms": [{{"source": "...", "target": "...", "policy": "fixed"}}]}}"""


#: CJK kaynakta eklenen kurallar: bileşik terimler boşluksuz yazılır, hedef Latin harfli Türkçe olur
_CJK_RULES = """
7. Each source term is one unbroken character sequence (a compound); translate the whole compound as one Turkish engineering term.
8. Write every target in Turkish using Latin letters.
9. Give "policy": "fixed" with a Turkish target for every technical term; reserve "policy": "keep" for unit symbols and part codes."""


def render_term_prompt(terms: list[TermCandidate], profile: DomainProfile,
                       examples: list[GlossaryEntry], source_lang: str = "en") -> str:
    ex = "\n".join(f"- {e.source} → {e.target if e.target else '(keep)'}" for e in examples) or "-"
    notes = "".join(f"\nNote: {n}" for n in profile.style_notes)
    return TERM_PROMPT.format(
        domain=profile.domain, subdomains=", ".join(profile.rule_profiles or [profile.domain]),
        notes=notes, examples=ex, terms="\n".join(f"- {t.source}" for t in terms),
        source_lang=source_lang_name(source_lang),
        cjk_rules=_CJK_RULES if is_cjk_lang(source_lang) else "",
    )


def parse_term_response(text: str) -> list[dict[str, Any]]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*\Z", "", text, flags=re.DOTALL)
    dec = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch not in "{[":
            continue
        try:
            data, _ = dec.raw_decode(text, idx)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "terms" in data:
            rows = data.get("terms")
            return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
        if isinstance(data, list) and any(isinstance(r, dict) for r in data):
            return [r for r in data if isinstance(r, dict)]
    return []


class LLMTermTranslator:
    """litellm üzerinden terim çevirisi (local: Ollama qwen3:8b, think=False)."""

    def __init__(self, llm: LLMProfile, completion: Callable[..., Any] | None = None, *,
                 max_attempts: int = 3, wait_min: float = 2.0, wait_max: float = 15.0,
                 source_lang: str = "en") -> None:
        self.llm = llm
        self.source_lang = source_lang
        self.model = llm.glossary_model or llm.strong_model
        self._completion = completion
        self.max_attempts = max_attempts
        self.wait_min, self.wait_max = wait_min, wait_max

    def translate(self, terms: list[TermCandidate], profile: DomainProfile,
                  examples: list[GlossaryEntry]) -> list[dict[str, Any]]:
        completion = self._completion
        if completion is None:
            import litellm

            completion = litellm.completion
        retrying = Retrying(
            stop=stop_after_attempt(self.max_attempts),
            wait=wait_exponential(min=self.wait_min, max=self.wait_max),
            retry=retry_if_exception(is_retryable),
            reraise=True,
        )
        resp: Any = None
        for attempt in retrying:
            with attempt:
                resp = completion(
                    model=self.model,
                    messages=[{"role": "user", "content": render_term_prompt(terms, profile, examples, self.source_lang)}],
                    api_base=self.llm.api_base, timeout=self.llm.timeout_s, temperature=0,
                    extra_body=self.llm.request_extra_body() or None,
                )
        rows = parse_term_response(resp.choices[0].message.content or "")
        locked_examples = [e for e in examples if e.locked]
        if not locked_examples:
            return rows
        return [
            r for r in rows
            if not (r.get("target") and _contradicts_locked_root(
                str(r.get("source", "")), str(r.get("target", "")), locked_examples
            ))
        ]


_MASTAR_RE = re.compile(r"(?:mek|mak)$")
_INFLECTED_RE = re.compile(r"(?:nın|nin|nun|nün|ların|lerin|larda|lerde|ları|leri)$")


def is_unusable_target(c: TermCandidate, policy: str, target: str | None) -> bool:
    """LLM terim çevirisi sözlüğe girmeye uygun değil mi?

    - kaynakla aynı yazılan sıradan İngilizce sözcük (`magnet → magnet`, `datum → datum`);
    - mastar (`elde etmek`) veya çekimli (`dalganın`) hedef: sözlük hedefi yalın isim olmalı;
    - genel fiil/zarf/sıfat olan tek kelime aday.
    """
    src = c.source
    if CJK_LETTER_RE.search(src):
        # CJK terim Türkçe metinde aynen kalamaz: hedef Latin harfli, yalın ve CJK harfsiz olmalı
        if policy == "keep" or not target or CJK_LETTER_RE.search(target):
            return True
        low = target.casefold().strip()
        words = low.split()
        return not words or bool(_MASTAR_RE.search(words[-1])) or len(words) > 5
    proper = (any(ch.isupper() for ch in src) or any(ch.isdigit() for ch in src)
              or TermSource.UNIT in c.sources)
    if policy == "keep" or not target:
        return src.islower() and c.n_words == 1 and is_common_word(src)
    low = target.casefold().strip()
    if low == src.casefold() and not proper:
        return True
    words = low.split()
    if not words:
        return True
    last = words[-1]
    if _MASTAR_RE.search(last):
        return True
    return bool(c.n_words <= len(words) and len(last) > 5 and _INFLECTED_RE.search(last)
                and not _INFLECTED_RE.search(src.casefold()))


def _batched(items: list[TermCandidate], n: int) -> Iterable[list[TermCandidate]]:
    for i in range(0, len(items), n):
        yield items[i:i + n]


def pending_candidates(cands: list[TermCandidate], g: Glossary) -> list[TermCandidate]:
    """Sözlükte (tekil/çoğul fark etmeksizin) henüz karşılığı olmayan adaylar."""
    have = {term_key(e.source, e.case_sensitive) for e in g.entries}
    have |= {term_key(e.source) for e in g.entries}
    return [c for c in cands if term_key(c.source, c.case_sensitive) not in have
            and term_key(c.source) not in have]


def _matching_locked_roots(source: str, locked: list[GlossaryEntry]) -> list[GlossaryEntry]:
    """Aday tamlamanın içinde tam sözcük olarak geçen kilitli/tohum kök terimleri bulur."""
    low = source.casefold()
    hits: list[GlossaryEntry] = []
    for e in locked:
        if e.policy is TermPolicy.KEEP or not e.target:
            continue
        if e.source.casefold() == low:
            continue
        if CJK_LETTER_RE.search(e.source):
            # CJK kök: boşluksuz bileşik terimin içinde alt dize olarak geçer ("冷挤压工艺" ⊃ "冷挤压")
            if len(e.source) >= 2 and e.source in source:
                hits.append(e)
            continue
        if len(e.source) < 3:
            continue
        variants = plural_variants(e.source) if not e.case_sensitive else {e.source}
        flags = 0 if e.case_sensitive else re.IGNORECASE
        hay = source if e.case_sensitive else low
        for v in variants:
            needle = v if e.case_sensitive else v.casefold()
            if re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", hay, flags):
                hits.append(e)
                break
    return hits


def _batch_examples(batch: list[TermCandidate], locked: list[GlossaryEntry],
                    n_examples: int) -> list[GlossaryEntry]:
    """Partideki terimlerle örtüşen tohum köklerini öne koyar, kalanını genel örneklerle doldurur."""
    seen: set[str] = set()
    relevant: list[GlossaryEntry] = []
    for c in batch:
        for e in _matching_locked_roots(c.source, locked):
            k = e.key()
            if k not in seen:
                seen.add(k)
                relevant.append(e)
    out = list(relevant)
    for e in locked:
        if len(out) >= max(n_examples, len(relevant)):
            break
        if e.key() not in seen:
            seen.add(e.key())
            out.append(e)
    return out


def _contradicts_locked_root(source: str, target: str, locked: list[GlossaryEntry]) -> bool:
    """Bileşik terim çevirisi, içindeki kilitli tohum kökünün Türkçe karşılığıyla çelişiyor mu?

    Örn. tohumda `shunt → şönt` varken `"DC shunt motor" → "DC paralel motor"` reddedilir.
    """
    roots = _matching_locked_roots(source, locked)
    low_target = tr_lower(target)
    for r in roots:
        if r.target and not target_pattern(r.target).search(low_target):
            return True
    return False


def build_glossary(
    cands: list[TermCandidate], profile: DomainProfile, *, seed: Glossary | None = None,
    base: Glossary | None = None, translator: TermTranslator | None = None,
    batch_size: int = 25, max_terms: int | None = 200, n_examples: int = 12,
    on_batch: Callable[[Glossary], None] | None = None, progress_offset: int = 0,
) -> Glossary:
    """Kitap sözlüğü: base (önceki/insan) ⊕ seed ⊕ yeni terimlerin çevirisi.

    Kilitli terimlere asla dokunulmaz; çevirmen yalnızca kalan yeni terimleri görür.
    Her parti sonrası `ProgressEvent` (Sözlük: 60 / 150 yeni terim) yayınlanır ve
    `on_batch(ara_sözlük)` çağrılır: kesintide `--resume` çevrilmiş terimleri yeniden
    istemez (ara sözlük `base` olarak verildiğinde yalnızca kalanlar LLM'e gider).
    """
    g = base or Glossary(domain=profile)
    g = g.model_copy(update={"domain": profile})
    if seed is not None:
        g = g.merge_seed(seed)
        g = g.model_copy(update={"seeded_from": sorted(set(g.seeded_from) | set(seed.seeded_from))})
    # Kitapta geçen terimlere sıklık ve ilk blok bilgisini işle
    by_ckey = {term_key(c.source): c for c in cands}
    entries = []
    for e in g.entries:
        c = by_ckey.get(term_key(e.source))
        entries.append(e if c is None else e.model_copy(
            update={"frequency": c.frequency, "first_seen_block": c.first_seen_block}))
    g = g.model_copy(update={"entries": entries})
    if translator is None:
        return g
    todo = pending_candidates(cands, g)
    if max_terms is not None:
        todo = sorted(todo, key=lambda c: (-c.score, c.source))[:max_terms]
    locked_entries = [e for e in g.entries if e.locked]
    by_key = {e.key(): e for e in g.entries}
    total, done = progress_offset + len(todo), progress_offset
    model = short_model(getattr(translator, "model", None) or type(translator).__name__)
    emit(Stage.GLOSSARY, EventKind.PROGRESS,
         f"Sözlük: {total - done} yeni terim otomatik çevrilecek ({model})" if total > done
         else "Sözlük: çevrilecek yeni terim yok", done=done, total=total, phase="terms")

    def snapshot() -> Glossary:
        return Glossary.model_validate(g.model_copy(update={
            "entries": sorted(by_key.values(), key=lambda e: e.key())}).model_dump())

    for batch in _batched(todo, batch_size):
        activity(Stage.GLOSSARY, f"Sözlük: {done} / {total} yeni terim çevriliyor… ({model})",
                 done=done, total=total)
        wanted = {c.source.casefold(): c for c in batch}
        examples = _batch_examples(batch, locked_entries, n_examples)
        for row in translator.translate(batch, profile, examples):
            c = wanted.get(str(row.get("source", "")).casefold())
            if c is None:
                continue  # modelin uydurduğu veya değiştirdiği terim
            policy = row.get("policy") or ("keep" if not row.get("target") else "fixed")
            tgt = None if policy == "keep" else (str(row["target"]).strip() if row.get("target") else None)
            if is_unusable_target(c, str(policy), tgt):
                continue
            try:
                e = GlossaryEntry(
                    source=c.source, target=tgt,
                    policy=TermPolicy(policy), case_sensitive=c.case_sensitive,
                    note=row.get("note"), frequency=c.frequency,
                    first_seen_block=c.first_seen_block, origin=TermOrigin.EXTRACTED,
                    domains=list(profile.rule_profiles),
                )
            except ValueError:
                continue
            if e.key() not in by_key:
                by_key[e.key()] = e
        done += len(batch)
        if on_batch is not None:
            on_batch(snapshot())
        emit(Stage.GLOSSARY, EventKind.PROGRESS, f"Sözlük: {done} / {total} yeni terim çevrildi",
             done=done, total=total, phase="terms")
    return snapshot()
