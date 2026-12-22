"""Çeviri motoru: paketle → bağlam/sözlük ekle → çevir → doğrula → hedefli onarım → fail-closed.

Doğrulamadan geçemeyen birim orijinal metniyle kalır (status=failed) ve `needs_review.json`'a
yazılır. `--resume`: inceleme dosyasında karar verilmiş birimler LLM'e gitmeden uygulanır.
"""

from __future__ import annotations

import asyncio
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..abbreviations import ABBREVIATIONS, abbreviation_terms, standalone_translation
from ..config import LLMProfile, Settings, TranslationSettings
from ..glossary.matcher import TermMatcher
from ..languages import is_cjk_lang, normalize_cjk_punct
from ..progress import Stage, activity, short_model
from ..protection.masker import (
    _KEEP_CASE_RE,
    is_all_caps,
    tr_upper,
    translate_ref,
    upper_outside_tokens,
)
from ..schemas.glossary import Glossary, GlossaryEntry, TermOrigin
from ..schemas.review import ReviewDecision, ReviewFile, ReviewItem, ReviewReason
from ..schemas.translation import (
    BATCH_TAG_RE,
    PLACEHOLDER_RE,
    BatchIntegrityError,
    PlaceholderKind,
    TranslationBatch,
    TranslationResult,
    TranslationStatus,
    TranslationUnit,
    unit_fingerprint,
)
from .context import ContextTracker, prepare_batch
from .llm_translator import BatchRequest, RepairRequest, Translator
from .segmenter import make_batches, split_batch
from .validator import (
    TranslationValidator,
    ValidationReport,
    fold_i,
    page_of,
    tr_lower,
    write_needs_review,
)

log = logging.getLogger(__name__)
_LOOSE_TAG_RE = re.compile(r"\[/?b\d{3}\]")


def safe_unmask(masked: str, unit: TranslationUnit) -> str:
    """Bilinen yer tutucuları açar, bilinmeyenleri olduğu gibi bırakır (inceleme metni için)."""
    table = {p.token: p for p in unit.placeholders}

    def repl(m: re.Match[str]) -> str:
        p = table.get(m.group(0))
        if p is None:
            return m.group(0)
        return translate_ref(p.original) if p.kind is PlaceholderKind.REF else p.original

    return PLACEHOLDER_RE.sub(repl, masked)


_REF_NUM = r"[A-Za-z]?\d+(?:[.\-–]\d+)*[a-z]?"


def drop_duplicate_ref_labels(masked: str, unit: TranslationUnit) -> str:
    """REF açılımı etiket + numarayı zaten içerir; yer tutucunun önündeki yinelemeyi siler.

    "Şekil <REF_001>" → "<REF_001>"; "Şekil 5 <REF_001>", "Tablo 2.1 <REF_001>" ve
    "Şekil 5. <REF_001>" (etiket + numara tekrarı) → "<REF_001>". Tüm kaynak dillerde geçerlidir.
    """
    for p in unit.placeholders:
        if p.kind is not PlaceholderKind.REF:
            continue
        labels = {translate_ref(p.original).split()[0], p.original.split()[0]}
        alts = "|".join(re.escape(x) for x in sorted(labels, key=len, reverse=True))
        tok = re.escape(p.token)
        masked = re.sub(rf"(?<!\w)(?:{alts})\s*{_REF_NUM}\s*[.:]?\s*(?={tok})", "", masked,
                        flags=re.IGNORECASE)
        masked = re.sub(rf"(?<!\w)(?:{alts})\s+(?={tok})", "", masked, flags=re.IGNORECASE)
    return masked


def normalize_placeholders(masked: str, unit: TranslationUnit) -> str:
    """Bilinen yer tutucunun bozuk parantezlerini düzeltir: "[MATH_001]", "{MATH_001}",
    "<<MATH_001>>", "< MATH_001 >", yalın "MATH_001" → "<MATH_001>" (küçük yerel modellerde görülür).

    Yalnızca birimin kendi yer tutucuları düzeltilir; bilinmeyen adlara dokunulmaz.
    """
    for p in unit.placeholders:
        n = re.escape(p.token[1:-1])
        masked = re.sub(rf"<<\s*{n}\s*>>|<\s*{n}\s*>|\[\s*{n}\s*\]|\{{\s*{n}\s*\}}"
                        rf"|(?<![\w<\[{{]){n}(?![\w>\]}}])", p.token, masked)
    return masked


def salvage_placeholders(masked: str, unit: TranslationUnit) -> str | None:
    """Yalnızca yer tutucu hatası olan çeviriyi onarır: fazla/bilinmeyen jetonlar atılır, eksik
    jetonlar sonuna eklenir. Hiç jeton hatası yoksa ya da çeviri boşsa None."""
    if not masked.strip():
        return None
    want = Counter(p.token for p in unit.placeholders)
    known = set(want)
    out = PLACEHOLDER_RE.sub(lambda m: m.group(0) if m.group(0) in known else "", masked)
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    have = Counter(m.group(0) for m in PLACEHOLDER_RE.finditer(out))
    if have == want:
        return out if out != masked else None
    # fazla kopyaları sondan at
    for tok, n in have.items():
        extra = n - want.get(tok, 0)
        for _ in range(max(0, extra)):
            i = out.rfind(tok)
            out = out[:i] + out[i + len(tok):]
    for tok, n in want.items():
        for _ in range(max(0, n - out.count(tok))):
            out = f"{out.rstrip()} {tok}"
    return " ".join(out.split()) if out.strip() else None


def extract_single(text: str) -> str:
    """Tek birimlik yanıt: [b001] etiketi varsa içi, yoksa etiketsiz metin (8B toleransı)."""
    m = BATCH_TAG_RE.search(text)
    inner = m.group(2) if m else text
    return _LOOSE_TAG_RE.sub("", inner).strip()


_TR_BACK_V = set("aıou")
_TR_FRONT_V = set("eiöü")


def _protected_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _KEEP_CASE_RE.finditer(text)]


def _in_protected(a: int, b: int, spans: list[tuple[int, int]]) -> bool:
    return any(a < y and x < b for x, y in spans)


def _suffix_harmonizes(stem: str, suffix: str) -> bool:
    """Ek boşsa ya da son kök ünlüsüyle kalınlık/incelik uyumluysa True."""
    if not suffix:
        return True
    sv = next((c for c in reversed(stem) if c in (_TR_BACK_V | _TR_FRONT_V)), None)
    fv = next((c for c in suffix if c in (_TR_BACK_V | _TR_FRONT_V)), None)
    if sv is None or fv is None:
        return True
    return (sv in _TR_BACK_V) == (fv in _TR_BACK_V)


def recase_terms(upper: str, terms: Sequence[GlossaryEntry]) -> str:
    """Büyük harf çıktıda sözlük karşılıklarının I/İ'sini düzeltir: 'FIT-LIBRE' → 'FİT-LİBRE'."""
    folded = fold_i(tr_lower(upper))
    if len(folded) != len(upper):
        return upper
    prot = _protected_spans(upper)
    chars = list(upper)
    for e in terms:
        for option in (o.strip() for o in (e.target or "").split("/") if o.strip()):
            want = fold_i(tr_lower(option))
            up_opt = tr_upper(option)
            if not want or len(up_opt) != len(want):
                continue
            for m in re.finditer(rf"(?<!\w)({re.escape(want)})(\w*)", folded):
                a, b = m.start(1), m.end(1)
                if _in_protected(a, b, prot):
                    continue
                if not _suffix_harmonizes(tr_lower(option), tr_lower(upper[b:m.end(2)])):
                    continue
                chars[a:b] = list(up_opt)
    return "".join(chars)


def normalize_term_i(text: str, terms: Sequence[GlossaryEntry]) -> str:
    """Terim yalnızca ı/i farkıyla eşleşiyorsa harfi sözlükteki yazıma çeker: 'İlık' → 'Ilık'.

    Küçük model başlık harfi büyütürken I/İ'yi karıştırır; terim doğru sözcük olduğundan blok
    reddedilmez, eşleşen sözcüğün ı/i harfleri sözlük karşılığına göre onarılır (büyük/küçük korunur).
    """
    folded = fold_i(tr_lower(text))
    if len(folded) != len(text):
        return text
    prot = _protected_spans(text)
    low_plain = tr_lower(text)
    chars = list(text)
    for e in terms:
        for option in (o.strip() for o in (e.target or "").split("/") if o.strip()):
            want = tr_lower(option)
            fwant = fold_i(want)
            if not want or len(fwant) != len(want):
                continue
            # Terim metinde zaten doğru ı/i ile geçiyorsa ilgisiz kelimelere (Dış ↔ diş) dokunma
            if re.search(rf"(?<!\w){re.escape(want)}(?!\w)", low_plain) or any(
                _suffix_harmonizes(want, low_plain[m0.end(1):m0.end(2)])
                for m0 in re.finditer(rf"(?<!\w)({re.escape(want)})(\w*)", low_plain)
                if not _in_protected(m0.start(1), m0.end(1), prot)
            ):
                continue
            for m in re.finditer(rf"(?<!\w)({re.escape(fwant)})(\w*)", folded):
                a, b = m.start(1), m.end(1)
                if _in_protected(a, b, prot):
                    continue
                if not _suffix_harmonizes(want, tr_lower(text[b:m.end(2)])):
                    continue
                for k, ch in enumerate(want):
                    if ch in "ıi":
                        pos = a + k
                        chars[pos] = tr_upper(ch) if chars[pos].isupper() or chars[pos] in "Iİ" else ch
    return "".join(chars)


@dataclass
class BatchProgress:
    """Bir üst düzey paket bitti (bölünmüş alt paketler dahil): ilerleme + checkpoint için."""

    index: int  # 1 tabanlı
    total: int
    batch: TranslationBatch
    results: list[TranslationResult]
    review_items: list[ReviewItem]


@dataclass
class EngineOutput:
    results: list[TranslationResult] = field(default_factory=list)
    review_items: list[ReviewItem] = field(default_factory=list)
    batches: int = 0

    def by_unit(self) -> dict[str, TranslationResult]:
        return {r.unit_id: r for r in self.results}

    def write_review(self, path: Path, document_sha256: str,
                     previous: ReviewFile | None = None) -> ReviewFile:
        return write_needs_review(path, self.review_items, document_sha256, previous)


def review_reasons(rep: ValidationReport) -> list[ReviewReason]:
    """Hangi doğrulama kapısı kırdı: gerekçe kodları (tek 'translation_failed' etiketi yerine)."""
    ig = rep.integrity
    reasons: list[ReviewReason] = []
    if ig.empty:
        reasons.append(ReviewReason.TRANSLATION_FAILED)
    if ig.missing_placeholders or ig.extra_placeholders or not ig.style_tags_ok:
        reasons.append(ReviewReason.PLACEHOLDER)
    if ig.missing_numbers:
        reasons.append(ReviewReason.MISSING_NUMBER)
    if rep.foreign_script:
        reasons.append(ReviewReason.FOREIGN_SCRIPT)
    if rep.length is not None:
        reasons.append(ReviewReason.LENGTH)
    if rep.term_violations:
        reasons.append(ReviewReason.TERM_VIOLATION)
    return reasons


#: Latin yazılı, İngilizce olmayan kaynak diller (tohum terimler dile özgüdür)
LATIN_NON_EN_LANGS = frozenset({"de"})


class TranslationEngine:
    def __init__(self, translator: Translator, *, glossary: Glossary | None = None,
                 profile: LLMProfile | None = None, settings: TranslationSettings | None = None,
                 domains: Sequence[str] | None = None,
                 validator: TranslationValidator | None = None,
                 strict_only_locked: bool = False, source_lang: str = "en",
                 use_cache: bool = True) -> None:
        base = Settings()
        self.translator = translator
        self.profile = profile or base.active_profile
        self.settings = settings or base.translation
        self.source_lang = source_lang
        self.matcher = TermMatcher(self._with_abbreviations(glossary)) if glossary is not None else None
        if domains is None and glossary is not None:
            domains = glossary.domain.rule_profiles or [glossary.domain.domain]
        self.domains = list(domains or [])
        #: True: yalnızca kilitli (tohum/insan) terimler zorunlu; otomatik terimler rehber kalır
        self.source_lang = source_lang
        #: False: LLM yanıt önbelleği atlanır (başarısız birimleri yeniden çevirirken aynı yanıt gelmesin)
        self.use_cache = use_cache
        self.validator = validator or TranslationValidator(strict_only_locked=strict_only_locked,
                                                           source_lang=source_lang)
        self.tracker = ContextTracker(n=self.settings.context_units)

    def _with_abbreviations(self, glossary: Glossary) -> Glossary:
        """Kaynak dile uymayan tohum terimleri eler, kısaltma tablosunu yumuşak terim olarak ekler."""
        lang = (self.source_lang or "").lower()
        entries = list(glossary.entries)
        if lang in LATIN_NON_EN_LANGS:
            # İngilizce tohum terimler ("die → kalıp") Almanca metindeki "die" ile eşleşmesin
            entries = [e for e in entries if e.origin is not TermOrigin.SEED or e.lang == lang]
        have = {e.key() for e in entries}
        extra = [e.model_copy(update={"lang": lang or None})
                 for e in abbreviation_terms(lang, " ".join(ABBREVIATIONS.get(lang, {})))
                 if e.key() not in have]
        if not extra and len(entries) == len(glossary.entries):
            return glossary
        return glossary.model_copy(update={"entries": [*entries, *extra]})

    # ------------------------------------------------------------------ genel akış

    @staticmethod
    def _token_order(u: TranslationUnit) -> list[str]:
        """Yer tutucu token'ları metindeki ilk geçiş sırasıyla."""
        seen: list[str] = []
        for m in PLACEHOLDER_RE.finditer(u.masked_text):
            if m.group(0) not in seen:
                seen.append(m.group(0))
        return seen

    @classmethod
    def _dedup_key(cls, u: TranslationUnit) -> tuple[str, tuple[str, ...]] | None:
        """Kısa, grupsuz ve aynı birimlerin tekrar LLM'e gitmemesi için anahtar.

        Token numaraları belge boyunca benzersiz olduğundan metin, token'ları sırayla yeniden
        numaralayarak karşılaştırılır (`<REF_017>` ≡ `<REF_031>`).
        """
        text = u.masked_text.strip()
        if u.group_id is not None or not text or len(text) > 250 or u.word_count > 25:
            return None
        order = cls._token_order(u)
        local = {t: f"<{t[1:t.index('_')]}_{i + 1:03d}>" for i, t in enumerate(order)}
        norm = PLACEHOLDER_RE.sub(lambda m: local[m.group(0)], text)
        return (norm, tuple(str(p.kind) for p in u.placeholders))

    def _apply_clone(self, clone: TranslationUnit, master: TranslationResult,
                     master_unit: TranslationUnit) -> TranslationResult | None:
        if master.status not in (TranslationStatus.OK, TranslationStatus.REPAIRED):
            return None
        terms = self.matcher.find(clone.masked_text) if self.matcher is not None else []
        remap = dict(zip(self._token_order(master_unit), self._token_order(clone), strict=False))
        masked = PLACEHOLDER_RE.sub(lambda m: remap.get(m.group(0), m.group(0)),
                                    master.masked_translation)
        rep = self.validator.check(clone, masked, terms)
        if not rep.ok:
            return None
        text = safe_unmask(masked, clone)
        self.tracker.record(clone.id, text)
        return self._result(clone, masked, text, master.model, 1,
                            TranslationStatus.OK, True, [])

    async def translate_units(self, units: Sequence[TranslationUnit], *,
                              review: ReviewFile | None = None,
                              on_batch: Callable[[BatchProgress], None] | None = None
                              ) -> EngineOutput:
        out = EngineOutput()
        decided = {i.unit_id: i for i in (review.items if review else [])
                   if i.decision is not ReviewDecision.PENDING}
        todo = []
        for u in units:
            item = decided.get(u.id)
            if item is None:
                todo.append(u)
                continue
            text = item.final_text() or u.source_text
            out.results.append(self._result(u, text, text, "human", 1,
                                            TranslationStatus.HUMAN_EDITED, True, []))
            self.tracker.record(u.id, text)
        # Tek başına duran kısaltma kutusu ("bzw.", "z. B."): LLM'e gitmeden tek kısa karşılık
        rest, short_units, short_results = [], [], []
        for u in todo:
            short = standalone_translation(u.masked_text, self.source_lang) \
                if not u.placeholders else None
            if short is None:
                rest.append(u)
                continue
            short_units.append(u)
            short_results.append(self._result(u, short, short, "abbrev", 1,
                                              TranslationStatus.OK, True, []))
            self.tracker.record(u.id, short)
        todo = rest
        if short_results:
            out.results.extend(short_results)
            if on_batch is not None:  # checkpoint'e yazılsın (resume'da yeniden bulunur)
                for sb in make_batches(short_units, prefix="a"):
                    ids = {u.id for u in sb.units}
                    on_batch(BatchProgress(0, 0, sb, [r for r in short_results
                                                      if r.unit_id in ids], []))
        self.tracker.set_order(u.id for u in units)

        # Kısa tekrarlanan başlık/üst bilgi/etiketleri tekilleştir (ilk kopya çevrilir, diğerleri devralır)
        unique_todo: list[TranslationUnit] = []
        seen_key: dict[tuple[str, tuple[str, ...]], str] = {}
        todo_by_id = {u.id: u for u in todo}
        clones_of: dict[str, list[TranslationUnit]] = {}
        for u in todo:
            dk = self._dedup_key(u)
            if dk is not None and dk in seen_key:
                clones_of.setdefault(seen_key[dk], []).append(u)
            else:
                if dk is not None:
                    seen_key[dk] = u.id
                unique_todo.append(u)

        batches = make_batches(unique_todo, min_words=self.profile.batch_min_words,
                               max_words=self.profile.batch_max_words,
                               max_units=self.profile.batch_max_units)
        out.batches = len(batches)
        window = max(1, self.profile.max_concurrency)
        total = len(batches)
        fallback_clones: list[TranslationUnit] = []

        async def run(k: int, b: TranslationBatch) -> tuple[list[TranslationResult], list[ReviewItem]]:
            results, items = await self._run_batch(b, label=f"Paket {k}/{total}", index=k, total=total)
            extra: list[TranslationResult] = []
            for r in results:
                for clone in clones_of.pop(r.unit_id, ()):
                    cr = self._apply_clone(clone, r, todo_by_id[r.unit_id])
                    if cr is not None:
                        extra.append(cr)
                    else:
                        fallback_clones.append(clone)
            all_res = results + extra
            if on_batch is not None:
                on_batch(BatchProgress(k, total, b, all_res, items))
            return all_res, items

        for i in range(0, len(batches), window):
            chunk = await asyncio.gather(*(run(i + j + 1, b)
                                           for j, b in enumerate(batches[i:i + window])))
            for results, items in chunk:
                out.results.extend(results)
                out.review_items.extend(items)

        # Tekilleştirme doğrulamasından geçemeyen nadir kopyalar normal çeviriye gider
        if fallback_clones:
            fb_batches = make_batches(fallback_clones, min_words=self.profile.batch_min_words,
                                      max_words=self.profile.batch_max_words,
                                      max_units=self.profile.batch_max_units, prefix="d")
            out.batches += len(fb_batches)
            for j, fb in enumerate(fb_batches, start=1):
                res_fb, items_fb = await self._run_batch(
                    fb, label=f"Ek paket {j}/{len(fb_batches)}",
                    index=total + j, total=total + len(fb_batches),
                )
                if on_batch is not None:
                    on_batch(BatchProgress(total + j, total + len(fb_batches), fb, res_fb, items_fb))
                out.results.extend(res_fb)
                out.review_items.extend(items_fb)

        order = {u.id: n for n, u in enumerate(units)}
        out.results.sort(key=lambda r: order[r.unit_id])
        out.review_items.sort(key=lambda r: order[r.unit_id])
        return out

    def translate_units_sync(self, units: Sequence[TranslationUnit], *,
                             review: ReviewFile | None = None) -> EngineOutput:
        return asyncio.run(self.translate_units(units, review=review))

    # ------------------------------------------------------------------ paket

    async def _run_batch(self, batch: TranslationBatch, *, error_split: bool = True,
                         label: str = "Paket", index: int = 0, total: int = 0
                         ) -> tuple[list[TranslationResult], list[ReviewItem]]:
        batch, terms = prepare_batch(batch, self.tracker, self.matcher)
        page = page_of(batch.units[0].block_ids[0]) + 1 if batch.units else 0
        activity(Stage.TRANSLATE, f"{label} · Sayfa {page} — {self._model_name()} yanıtı bekleniyor "
                 f"({len(batch.units)} birim)", batch=index, batches=total, page=page,
                 units=len(batch.units))
        kw = {"label": label, "index": index, "total": total}
        try:
            reply = await self.translator.translate_batch(BatchRequest(batch, terms, self.domains, self.source_lang,
                                                                  self.use_cache))
        except Exception as exc:  # noqa: BLE001 — ağ/model hatası: retry sonrası bile
            if error_split:
                # Router retry'ı tükendi (ör. Ollama "prediction aborted" ardışık): bir kez daha,
                # daha küçük parçalar halinde dene; tek bir hata tüm paketi düşürmesin.
                log.warning("paket %s çevrilemedi (%s) → parçalara bölünüp yeniden deneniyor",
                            batch.id, exc)
                if len(batch.units) > 1:
                    a, b = split_batch(batch)
                    ra, ia = await self._run_batch(a, error_split=False, **kw)  # type: ignore[arg-type]
                    rb, ib = await self._run_batch(b, error_split=False, **kw)  # type: ignore[arg-type]
                    return ra + rb, ia + ib
                return await self._run_batch(batch, error_split=False, **kw)  # type: ignore[arg-type]
            log.warning("paket %s çevrilemedi: %s", batch.id, exc)
            return self._fail_all(batch, terms, f"çağrı hatası: {exc}")
        try:
            parsed = batch.parse_tagged_response(reply.text)
        except BatchIntegrityError as exc:
            evict = getattr(self.translator, "evict_cache", None)
            if callable(evict) and getattr(reply, "cache_key", None):
                evict(reply.cache_key)
            if len(batch.units) > 1 and self.settings.split_on_tag_error:
                log.info("paket %s etiket hatası (%s) → ikiye bölünüyor", batch.id, exc)
                a, b = split_batch(batch)
                ra, ia = await self._run_batch(a, **kw)  # type: ignore[arg-type]
                rb, ib = await self._run_batch(b, **kw)  # type: ignore[arg-type]
                return ra + rb, ia + ib
            parsed = {batch.units[0].id: extract_single(reply.text)} if len(batch.units) == 1 \
                else {u.id: "" for u in batch.units}
        results, items = [], []
        for u in batch.units:
            r, item = await self._finish_unit(u, parsed[u.id], reply.model, self._unit_terms(u, terms))
            results.append(r)
            if item is not None:
                items.append(item)
        if results and all(r.status is TranslationStatus.FAILED for r in results):
            evict = getattr(self.translator, "evict_cache", None)
            if callable(evict) and getattr(reply, "cache_key", None):
                evict(reply.cache_key)
        return results, items

    def _model_name(self, repair: bool = False) -> str:
        name = getattr(self.translator, "model", None)
        if not isinstance(name, str):
            name = self.profile.strong_model if repair else self.profile.fast_model
        return short_model(name)

    @staticmethod
    def _unit_terms(u: TranslationUnit, terms: list[GlossaryEntry]) -> list[GlossaryEntry]:
        active = set(u.active_terms)
        return [e for e in terms if e.source in active]

    # ------------------------------------------------------------------ birim

    def _clean_reply(self, masked: str, u: TranslationUnit) -> str:
        """Yer tutucu/etiket düzeltmeleri; CJK tam genişlik noktalama yer tutucudan önce ASCII'ye çevrilir."""
        if is_cjk_lang(self.source_lang):
            masked = normalize_cjk_punct(masked)
        return drop_duplicate_ref_labels(normalize_placeholders(masked, u), u)

    async def _finish_unit(self, u: TranslationUnit, masked: str, model: str,
                           terms: list[GlossaryEntry]) -> tuple[TranslationResult, ReviewItem | None]:
        masked = normalize_term_i(self._clean_reply(masked, u), terms)
        rep = self.validator.check(u, masked, terms)
        attempts = 1
        while not rep.ok and attempts <= self.settings.max_repair_attempts:
            fast = attempts == 1 and self.settings.max_repair_attempts >= 2
            mode_lbl = "hızlı onarım" if fast else "derin onarım"
            page = page_of(u.block_ids[0]) + 1
            activity(Stage.TRANSLATE, f"Onarım: birim {u.id} ({mode_lbl} {attempts}) · Sayfa {page} — "
                     f"{self._model_name(repair=not fast)} yanıtı bekleniyor", unit=u.id, page=page,
                     repair=attempts)
            try:
                reply = await self.translator.repair_unit(
                    RepairRequest(u, masked, rep.repair_instructions(), terms, self.domains,
                                  fast=fast, source_lang=self.source_lang))
            except Exception as exc:  # noqa: BLE001 — onarım hatası → fail-closed
                log.warning("birim %s onarılamadı: %s", u.id, exc)
                break
            attempts += 1
            masked = normalize_term_i(self._clean_reply(extract_single(reply.text), u), terms)
            model = reply.model
            rep = self.validator.check(u, masked, terms)
        if rep.ok:
            status = TranslationStatus.OK if attempts == 1 else TranslationStatus.REPAIRED
            if is_all_caps(u.masked_text) and masked.strip() != u.masked_text.strip():
                # 'TORQUE OF 25 FOOT-POUNDS' → Türkçe büyük harf (aynen kalan metin yeniden büyütülmez)
                masked = recase_terms(upper_outside_tokens(masked), terms)
            text = safe_unmask(masked, u)
            self.tracker.record(u.id, text)
            return self._result(u, masked, text, model, attempts, status, True, []), None
        salvaged = salvage_placeholders(masked, u)
        if salvaged is not None:
            rep2 = self.validator.check(u, salvaged, terms)
            if rep2.ok:  # yer tutucu korumalı kurtarma: kaynak metin kalmasındansa çeviri kalır
                text = safe_unmask(salvaged, u)
                self.tracker.record(u.id, text)
                return self._result(u, salvaged, text, model, attempts + 1,
                                    TranslationStatus.REPAIRED, True, []), None
        if rep.integrity.ok and not rep.term_violations and rep.length is None and rep.foreign_script \
                and masked.strip() and masked.strip() != u.masked_text.strip() \
                and len(rep.foreign_script) <= max(1, len(masked.split()) // 4):
            # Yalnızca kaçak sözcük/harf kaldı: kaynak metne dönmek yerine çeviri basılır (stray
            # harfler ASCII tabanına indirilir), madde incelemede bekler ve skorda kaçak cezası alır
            cleaned = "".join(
                unicodedata.normalize("NFKD", c)[0] if c in "".join(rep.foreign_script) else c
                for c in masked)
            text = safe_unmask(cleaned, u)
            self.tracker.record(u.id, text)
            return (self._result(u, cleaned, text, model, attempts, TranslationStatus.REPAIRED, True, []),
                    self._review_item(u, rep, safe_unmask(masked, u)))
        # fail-closed: orijinal metin kalır, insan incelemesine gider
        result = self._result(u, u.masked_text, u.source_text, model, attempts,
                              TranslationStatus.FAILED, rep.integrity.ok,
                              [e.source for e in rep.term_violations])
        return result, self._review_item(u, rep, safe_unmask(masked, u) if masked.strip() else None)

    def _fail_all(self, batch: TranslationBatch, terms: list[GlossaryEntry], why: str
                  ) -> tuple[list[TranslationResult], list[ReviewItem]]:
        results, items = [], []
        for u in batch.units:
            results.append(self._result(u, u.masked_text, u.source_text, "-", 1,
                                        TranslationStatus.FAILED, False, []))
            items.append(ReviewItem(unit_id=u.id, block_ids=u.block_ids,
                                    page_index=page_of(u.block_ids[0]),
                                    reasons=[ReviewReason.CALL_ERROR],
                                    source_text=u.source_text, reviewer_note=f"otomatik: {why}"))
        return results, items

    @staticmethod
    def _review_item(u: TranslationUnit, rep: ValidationReport, current: str | None) -> ReviewItem:
        reasons = review_reasons(rep)
        return ReviewItem(unit_id=u.id, block_ids=u.block_ids, page_index=page_of(u.block_ids[0]),
                          reasons=reasons or [ReviewReason.TRANSLATION_FAILED],
                          source_text=u.source_text, current_translation=current,
                          reviewer_note="otomatik: " + "; ".join(rep.errors))

    @staticmethod
    def _result(u: TranslationUnit, masked: str, text: str, model: str, attempts: int,
                status: TranslationStatus, placeholder_ok: bool, violations: list[str]
                ) -> TranslationResult:
        return TranslationResult(
            unit_id=u.id, masked_translation=masked, translation=text, model=model,
            attempts=attempts, status=status, placeholder_ok=placeholder_ok,
            term_violations=violations, length_ratio=len(text) / max(1, len(u.source_text)),
            src_hash=unit_fingerprint(u),
        )


__all__ = ["BatchProgress", "EngineOutput", "TranslationEngine", "review_reasons", "drop_duplicate_ref_labels", "extract_single",
           "normalize_placeholders", "normalize_term_i", "recase_terms", "safe_unmask"]
