"""Uçtan uca, checkpoint'li akış.

ingested.json → glossary.json → translated.json → needs_review.json → output.pdf → qa_report.*

`resume=True`: geçerli checkpoint'ler yeniden kullanılır, yalnızca eksik/bayat adımlar çalışır.
- translated.json'da olmayan birimler (kesinti) çevrilir; olanlar LLM'e gitmez.
- glossary.json düzenlendiyse değişen terimler çevirilerde LLM'siz yeniden hedeflenir
  (`retarget`); güvenli değiştirilemeyen birimler yalnızca onlar yeniden çevrilir.
- needs_review.json kararları LLM'siz uygulanır, PDF ve QA yeniden üretilir.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pymupdf
from pydantic import BaseModel

from .. import __version__
from ..config import Settings
from ..domains.rules import get_ruleset
from ..fsutil import atomic_write_text, quarantine
from ..glossary.auto import BookGlossaryBuilder
from ..glossary.io import load_glossary, save_glossary
from ..glossary.matcher import TermMatcher
from ..ingestion.text_utils import match_initial_case
from .shorten import offending_units, shorten_pass
from ..ingestion import LayoutBackend, build_backend
from ..ingestion.ocr_backend import OcrEngine, RapidOcrEngine
from ..languages import SOURCE_LANGS, detect_pdf_source_lang
from ..progress import (
    AwaitingGlossary,
    EventKind,
    ProgressCallback,
    Stage,
    activity,
    emit,
    progress_scope,
)
from ..protection import mask_document
from ..quality import (DeepLClient, Judge, LLMJudge, QualityInputs, QualityState,
                       build_quality_report, run_second_pass, showcase_targets, showcase_unit_ids)
from ..schemas.document import BlockKind, DocumentIR, PageKind, RenderPlan
from ..schemas.glossary import Glossary, GlossaryEntry
from ..schemas.qa import PageQA, QAReport
from ..schemas.quality import DeepLUsage, QualityReport
from ..schemas.review import ReviewDecision, ReviewFile, ReviewItem
from ..schemas.translation import (
    TranslationResult,
    TranslationStatus,
    TranslationUnit,
    unit_fingerprint,
)
from ..translation import TranslationEngine, Translator, load_needs_review
from ..translation.engine import BatchProgress, EngineOutput, safe_unmask
from ..translation.retarget import retarget
from ..translation.router import ModelRouter
from ..translation.validator import TranslationValidator
from .bilingual import side_by_side
from .checkpoint import TranslatedFile, WorkDir, file_sha, glossary_targets, key_of
from .fonts import FontRegistry
from .monolingual import reconstruct, render_previews, save_pdf

APPLIED = {TranslationStatus.OK, TranslationStatus.REPAIRED, TranslationStatus.HUMAN_EDITED}
AUTO_OK = {TranslationStatus.OK, TranslationStatus.REPAIRED}
_TAG = re.compile(r"</?[a-z]{1,4}>")  # önizlemede <b>/<i> stil etiketleri gösterilmez


def parse_pages(spec: str | None, page_count: int) -> list[int] | None:
    """'1-3,5' (1 tabanlı) → [0, 1, 2, 4]."""
    if not spec:
        return None
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        lo, hi = int(a), int(b) if b else int(a)
        if lo < 1 or hi > page_count or lo > hi:
            raise ValueError(f"geçersiz sayfa aralığı: {part} (belge {page_count} sayfa)")
        out.update(range(lo - 1, hi))
    return sorted(out)


def apply_translations(ir: DocumentIR, output: EngineOutput | Sequence[TranslationResult]) -> int:
    """Başarılı birim çevirilerini bloklara yazar; başarısızlar orijinal kalır (fail-closed)."""
    results = output.results if isinstance(output, EngineOutput) else output
    n = 0
    for r in results:
        if r.status not in APPLIED:
            continue
        # Birimler blok başınadır (mask_block); çok bloklu birim gelirse ilk bloğa yazılır
        ir.block(r.unit_id).translated_text = r.translation
        n += 1
    return n


class RenderCheckpoint(BaseModel):
    """render_qa.json: yerleşim sorunları + blok RenderPlan'ları (QA yeniden koşarken gerekir)."""

    pages: list[PageQA] = []
    plans: dict[str, RenderPlan] = {}


@dataclass
class TranslateSummary:
    out: Path
    pages: list[int]
    units: int
    translated: int
    failed: int
    qa: QAReport
    review_path: Path | None = None
    previews: list[Path] = field(default_factory=list)
    work_dir: Path | None = None
    #: Checkpoint'ten yeniden kullanılan adımlar (ingest, glossary, translate, render, qa)
    reused: list[str] = field(default_factory=list)
    #: Bu çalıştırmada çevirmene (LLM) giden birim sayısı
    llm_units: int = 0
    #: Sözlük düzenlemesi LLM'siz uygulanan birim sayısı
    retargeted: int = 0
    pending_review: int = 0
    qa_html: Path | None = None
    #: Kalite kapısı özeti (skor, vitrin hedefleri, uyarılar); kapalıysa None
    quality: QualityReport | None = None


# ---------------------------------------------------------------------- yardımcılar


def checkpoint_matches(r: TranslationResult, unit: TranslationUnit | None) -> bool:
    """Kayıtlı çeviri hâlâ bu birime ait mi (kaynak metin parmak izi / yer tutucu uyumu)."""
    if unit is None:
        return True  # artık belgede olmayan birim zararsız (`rest` olarak taşınır)
    if r.src_hash is not None:
        return r.src_hash == unit_fingerprint(unit)
    if r.status in AUTO_OK:  # eski checkpoint: parmak izi yok → yer tutucu çoklu kümesi uymalı
        from ..schemas.translation import placeholder_multiset

        return placeholder_multiset(r.masked_translation) == placeholder_multiset(unit.masked_text)
    return True


def is_call_failure(r: TranslationResult) -> bool:
    """Ağ/model çağrısı hiç sonuç vermedi (`engine._fail_all`): geçici hata, kalıcı sayılmaz."""
    return r.status is TranslationStatus.FAILED and r.model == "-"


def _retarget_results(stored: dict[str, TranslationResult], units: dict[str, TranslationUnit],
                      glossary: Glossary, before: dict[str, str | None]) -> tuple[int, set[str]]:
    """Sözlükte karşılığı değişen/eklenen terimleri mevcut çevirilere uygular.

    Dönüş: (yeniden hedeflenen birim sayısı, yeniden çevrilmesi gereken birimler).
    """
    changed = [e for e in glossary.entries
               if e.source not in before or before[e.source] != e.target]
    if not changed:
        return 0, set()
    changed_names = {e.source for e in changed}
    matcher = TermMatcher(glossary.model_copy(update={"entries": changed}))
    done, redo = 0, set[str]()
    from ..translation.engine import safe_unmask

    for uid, r in list(stored.items()):
        u = units.get(uid)
        if u is None:
            continue
        if r.status is TranslationStatus.FAILED:
            if any(tv in changed_names for tv in r.term_violations) or matcher.find(u.masked_text):
                del stored[uid]
                redo.add(uid)
            continue
        if r.status not in AUTO_OK:
            continue
        hits = matcher.find(u.masked_text)
        if not hits:
            continue
        masked: str | None = r.masked_translation
        for e in hits:
            if masked is None or e.source not in before:  # yeni terim: eski karşılık bilinmiyor
                masked = None
                break
            masked = retarget(masked, before[e.source] or e.source, e.target or e.source)
        if masked is None:
            del stored[uid]
            redo.add(uid)
        elif masked != r.masked_translation:
            new_text = safe_unmask(masked, u)
            stored[uid] = r.model_copy(update={
                "masked_translation": masked,
                "translation": new_text,
                "length_ratio": len(new_text) / max(1, len(u.source_text)),
            })
            done += 1
    return done, redo


def _merge_review(prev: ReviewFile | None, new_items: Sequence[ReviewItem],
                  stored: dict[str, TranslationResult], redone: set[str],
                  order: dict[str, int], document_sha256: str) -> ReviewFile:
    items: dict[str, ReviewItem] = {}
    for i in prev.items if prev else []:
        r = stored.get(i.unit_id)
        if i.decision is ReviewDecision.PENDING and (
                i.unit_id in redone or (r is not None and r.status in AUTO_OK)):
            continue  # yeniden çevrildi veya artık sorunsuz
        items[i.unit_id] = i
    for i in new_items:
        old = items.get(i.unit_id)
        if old is not None and old.decision is not ReviewDecision.PENDING:
            continue  # insan kararı korunur
        items[i.unit_id] = i
    ordered = sorted(items.values(), key=lambda i: order.get(i.unit_id, 1 << 30))
    return ReviewFile(document_sha256=document_sha256,
                      created_at=prev.created_at if prev else datetime.now(UTC), items=ordered)


def _apply_decisions(stored: dict[str, TranslationResult], review: ReviewFile,
                     units: dict[str, TranslationUnit]) -> dict[str, TranslationResult]:
    """Kararlar (LLM'siz): ACCEPT/EDITED → HUMAN_EDITED, KEEP_SOURCE → orijinal kalır,
    AUTO_ACCEPT (hakem/DeepL) → gerçek sonuç REPAIRED olarak korunur."""
    final = dict(stored)
    for i in review.items:
        u = units.get(i.unit_id)
        if u is None or i.decision is ReviewDecision.PENDING:
            continue
        if i.decision is ReviewDecision.KEEP_SOURCE:
            final[u.id] = TranslationResult(
                unit_id=u.id, masked_translation=u.masked_text, translation=u.source_text,
                model="human", attempts=1, status=TranslationStatus.SKIPPED, placeholder_ok=True,
                length_ratio=1.0)
            continue
        if i.decision is ReviewDecision.AUTO_ACCEPT and u.id in stored:
            # Hakem/DeepL kabul etti: gerçek çeviri sonucu korunur (skorlanır), yalnızca durum düzelir
            r0 = stored[u.id]
            cur = (i.current_translation or "").strip()
            if r0.status is TranslationStatus.FAILED and cur and cur != u.source_text.strip():
                # FAILED sonuç kaynak metni taşır; hakemin kabul ettiği gerçek çeviri review'dadır
                final[u.id] = r0.model_copy(update={
                    "status": TranslationStatus.REPAIRED, "translation": cur,
                    "masked_translation": _remask(cur, u), "term_violations": [],
                    "placeholder_ok": True})
            elif r0.status is TranslationStatus.FAILED:
                final[u.id] = r0  # kabul edilecek çeviri yok: kaynak kalır, FAILED ve cezalı
            else:
                final[u.id] = r0
            continue
        text = i.final_text() or u.source_text
        final[u.id] = TranslationResult(
            unit_id=u.id, masked_translation=text, translation=text, model="human", attempts=1,
            status=TranslationStatus.HUMAN_EDITED, placeholder_ok=True,
            length_ratio=len(text) / max(1, len(u.source_text)))
    return {uid: _match_case(r, units.get(uid)) for uid, r in final.items()}


def _remask(text: str, u: TranslationUnit) -> str:
    """Açılmış (yer tutucusuz) çeviriyi yer tutucu belirteçlerine geri çevirir: her yer tutucunun
    açılmış karşılığı metinde aranır ve belirteçle değiştirilir."""
    out = text
    for p in sorted(u.placeholders, key=lambda p: -len(p.original)):
        rendered = safe_unmask(p.token, u)
        for needle in dict.fromkeys((rendered, p.original)):
            if needle and needle in out:
                out = out.replace(needle, p.token, 1)
                break
    return out


def _match_case(r: TranslationResult, u: TranslationUnit | None) -> TranslationResult:
    """Kaynak büyük harfle başlıyorsa çeviri de büyük harfle başlar (başlıklar, altyazılar)."""
    if u is None or r.status in (TranslationStatus.FAILED, TranslationStatus.SKIPPED):
        return r
    t = match_initial_case(u.source_text, r.translation)
    m = match_initial_case(u.masked_text, r.masked_translation)
    if t == r.translation and m == r.masked_translation:
        return r
    return r.model_copy(update={"translation": t, "masked_translation": m})


def _review_dump(rf: ReviewFile | None) -> list[dict[str, object]]:
    return [i.model_dump(mode="json") for i in rf.items] if rf else []


def _wants_media(ir: DocumentIR, settings: Settings) -> tuple[bool, bool]:
    """(görsel içi metin, taranmış tablo metni) çalışacak mı?

    Taranmış tablo metni `--translate-tables` açıkken ve IR'da taranmış sayfa tablosu varsa çalışır.
    """
    scanned_tables = settings.layout.translate_tables and any(
        t.label == "table" and (p.kind is PageKind.SCANNED or t.garbled)
        for p in ir.pages for t in p.region_tags)
    return settings.media.translate_images, scanned_tables


def _resolve_source_lang(settings: Settings, pdf: Path, pages: list[int] | None,
                         backend: LayoutBackend | None, media_ocr: OcrEngine | None,
                         wd: WorkDir, resume: bool, say: Callable[[str], None]) -> str:
    """`auto` ise kaynak dili bir kez çözer (checkpoint'te saklanır); aksi hâlde seçimi döndürür."""
    if settings.source_lang != "auto":
        return settings.source_lang
    sha = file_sha(pdf)
    saved = wd.state.get("source_lang") or {}
    if resume and saved.get("pdf") == sha and saved.get("pages") == pages \
            and saved.get("lang") in SOURCE_LANGS:
        return str(saved["lang"])
    engine = getattr(backend, "engine", None) or media_ocr
    allow_ocr = settings.ocr.mode != "off" and (
        backend is None or engine is not None or hasattr(backend, "engine"))
    lang = detect_pdf_source_lang(pdf, pages, engine, allow_ocr=allow_ocr)
    wd.state["source_lang"] = {"pdf": sha, "pages": pages, "lang": lang}
    wd.save_state()
    say(f"kaynak dil algılandı: {lang}")
    emit(Stage.ANALYZE, EventKind.INFO, f"Kaynak dil algılandı: {lang}", source_lang=lang)
    return lang


def _attach_media(ir: DocumentIR, pdf: Path, domains: Sequence[str], settings: Settings,
                  engine: OcrEngine | None, say: Callable[[str], None], *,
                  images: bool = True, scanned_tables: bool = False,
                  source_lang: str = "en") -> int:
    """Raster görsel/şekil/tablo kırpıklarındaki açıklamaları `IMAGE_LABEL` bloğu olarak IR'a ekler."""
    from ..media import attach_image_labels

    own = engine is None
    if engine is None:
        engine = RapidOcrEngine(use_gpu=settings.ocr.ocr_on_gpu, use_cls=settings.ocr.use_cls,
                                source_lang=source_lang)
    try:
        n = attach_image_labels(ir, pdf, get_ruleset(tuple(domains)), engine, settings.media,
                                images=images, scanned_tables=scanned_tables,
                                source_lang=source_lang)
    finally:
        if own:
            engine.release()
    if n:
        say(f"  görsel içi etiket: {n}")
    return n


# ---------------------------------------------------------------------- akış


def translate_pdf(pdf: Path, out: Path | None = None, *, translator: Translator | None,
                  progress: ProgressCallback | None = None,
                  **kwargs: Any) -> TranslateSummary:
    """Uçtan uca çeviri. `progress`: her sayfa/paket/onarım adımında `ProgressEvent` alır.

    Diğer parametreler için `_translate_pdf`. `glossary_builder(ir)` verilirse (ve `--resume`
    ile kullanıcı düzenlemesi yoksa) kitap sözlüğü ingestion'dan sonra IR'dan kurulur;
    `BookGlossaryBuilder(auto=True)` karşılıksız terimleri otomatik çevirir (iptal → `--resume`
    kaldığı yerden). `pause_after_glossary=True`: sözlük bitince `AwaitingGlossary` fırlatılır;
    kullanıcı glossary.json'u inceleyip `resume=True` (duraklatmasız) ile çeviriyi başlatır.
    """
    if progress is None:
        return _translate_pdf(pdf, out, translator=translator, **kwargs)
    with progress_scope(progress):
        return _translate_pdf(pdf, out, translator=translator, **kwargs)


def _translate_pdf(pdf: Path, out: Path | None = None, *, translator: Translator | None,
                  domains: Sequence[str], glossary: Glossary | None = None,
                  pages: Sequence[int] | None = None, bilingual: bool = False,
                  keep_all_pages: bool = False, settings: Settings | None = None,
                  review_path: Path | None = None, resume: bool = False,
                  preview_dir: Path | None = None, registry: FontRegistry | None = None,
                  work_dir: Path | None = None, qa_pages: Sequence[int] = (),
                  force_qa: bool = False, echo: Callable[[str], None] | None = None,
                  backend: LayoutBackend | None = None,
                  glossary_builder: Callable[[DocumentIR], Glossary] | None = None,
                  pause_after_glossary: bool = False,
                  media_ocr: OcrEngine | None = None,
                  retry_failed: bool = False,
                  judge: Judge | None = None, deepl: DeepLClient | None = None
                  ) -> TranslateSummary:
    """`translator=None`: çevrimdışı (yalnızca checkpoint + insan kararları); eksik birim hata."""
    from ..qa import page_mappings, render_visuals, run_gates, write_reports  # döngüsel içe aktarma

    t0 = time.monotonic()
    say = echo or (lambda _msg: None)
    settings = settings or Settings(layout={"domains": list(domains)})
    if work_dir is None:
        if out is None:
            raise ValueError("out veya work_dir verilmeli")
        work_dir = out.parent / f"{out.stem}.work"
    wd = WorkDir(work_dir)
    out = out or wd.output
    review_path = review_path or wd.review
    reused: list[str] = []
    pages_list = list(pages) if pages is not None else None

    # 1) ingestion ---------------------------------------------------------------------------
    src_lang = _resolve_source_lang(settings, pdf, pages_list, backend, media_ocr, wd, resume, say)
    ing_key = key_of({"pdf": file_sha(pdf), "pages": pages_list, "v": __version__,
                      "domains": list(domains),
                      "ocr": settings.ocr.model_dump(),
                      "tables": settings.layout.translate_tables,
                      "media": settings.media.model_dump()
                      if (settings.media.translate_images or settings.layout.translate_tables)
                      else None,
                      **({"source_lang": src_lang} if src_lang != "en" else {})})
    ir: DocumentIR | None = None
    if resume and wd.fresh("ingest", ing_key, wd.ingested):
        try:
            ir = DocumentIR.model_validate_json(wd.ingested.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError, OSError):
            ir = None
    if ir is not None:
        reused.append("ingest")
        emit(Stage.ANALYZE, EventKind.REUSED, f"Analiz checkpoint'ten: {len(ir.pages)} sayfa",
             pages=len(ir.pages))
    else:
        say("ingestion …")
        emit(Stage.ANALYZE, EventKind.START, "Analiz başladı (metin katmanı, bölgeler, OCR)",
             pages=len(pages_list) if pages_list is not None else None)
        ir = (backend or build_backend(settings, source_lang=src_lang)).analyze(pdf, pages)
        ir = ir.model_copy(update={"source_lang": src_lang})
        if n_ocr := sum(1 for p in ir.pages if any(b.detector == "ocr" for b in p.blocks)):
            say(f"  OCR ile okunan sayfa: {n_ocr}")
        if n_raw := sum(1 for p in ir.pages if p.kind is PageKind.SCANNED and not p.blocks):
            say(f"  uyarı: {n_raw} taranmış sayfada metin yok (--ocr off?) → çevrilmeden kalır")
        n_img = 0
        want_images, want_tables = _wants_media(ir, settings)
        if want_images or want_tables:
            n_img = _attach_media(ir, pdf, domains, settings, media_ocr, say,
                                  images=want_images, scanned_tables=want_tables,
                                  source_lang=src_lang)
        wd.write_json(wd.ingested, ir)
        wd.mark("ingest", ing_key)
        n_blocks = sum(len(p.blocks) for p in ir.pages)
        n_cells = sum(1 for p in ir.pages for b in p.blocks if b.kind is BlockKind.TABLE_CELL)
        emit(Stage.ANALYZE, EventKind.DONE,
             f"Analiz bitti: {len(ir.pages)} sayfa, {n_blocks} blok"
             + (f", OCR {n_ocr} sayfa" if n_ocr else "")
             + (f", {n_cells} tablo hücresi" if n_cells else "")
             + (f", {n_img} görsel içi etiket" if n_img else ""),
             pages=len(ir.pages), blocks=n_blocks, ocr_pages=n_ocr, table_cells=n_cells,
             image_labels=n_img)

    # 2) sözlük ------------------------------------------------------------------------------
    book_builder = glossary_builder if isinstance(glossary_builder, BookGlossaryBuilder) else None
    if book_builder is not None and not book_builder.source_lang:
        book_builder.source_lang = src_lang  # CJK terim çıkarımı ve TERM_PROMPT dil bilgisi
    g_key = key_of(book_builder.key) if book_builder else ""
    wants_auto = bool(book_builder and book_builder.auto)

    def build(base: Glossary | None = None) -> Glossary | None:
        if book_builder is not None:
            return book_builder(ir, wd.glossary_partial, base)
        if glossary_builder is not None:
            return glossary_builder(ir)
        return glossary

    def finish_glossary(g: Glossary | None) -> None:
        n_terms = len(g.entries) if g else 0
        n_hit = sum(1 for e in g.entries if e.frequency > 0) if g else 0
        emit(Stage.GLOSSARY, EventKind.DONE,
             f"Sözlük hazır: {n_terms} terim, kitapta geçen {n_hit}", entries=n_terms, matched=n_hit)

    if resume and wd.glossary.exists():
        glossary = load_glossary(wd.glossary)  # kullanıcı düzenlemesi önceliklidir
        if wants_auto and not (wd.state.get("glossary") or {}).get("auto"):
            # glossary.json korunur; yalnızca karşılıksız terimler otomatik çevrilip eklenir
            emit(Stage.GLOSSARY, EventKind.START,
                 f"Sözlük: glossary.json korunuyor ({len(glossary.entries)} terim), "
                 "eksik terimler otomatik çevriliyor")
            glossary = build(glossary)
            assert glossary is not None
            save_glossary(glossary, wd.glossary)
            wd.mark("glossary", g_key, auto=True)
            finish_glossary(glossary)
        else:
            reused.append("glossary")
            emit(Stage.GLOSSARY, EventKind.REUSED,
                 f"Sözlük: glossary.json kullanılıyor ({len(glossary.entries)} terim)",
                 entries=len(glossary.entries))
    else:
        emit(Stage.GLOSSARY, EventKind.START,
             "Sözlük kuruluyor" + (" (yeni terimler otomatik çevrilecek)" if wants_auto else ""))
        glossary = build()
        if glossary is not None:
            save_glossary(glossary, wd.glossary)
        elif wd.glossary.exists():
            wd.glossary.unlink()
        wd.mark("glossary", g_key, auto=wants_auto)
        finish_glossary(glossary)

    if pause_after_glossary:
        n = len(glossary.entries) if glossary else 0
        say(f"sözlük onay bekliyor: {wd.glossary} ({n} terim)")
        emit(Stage.GLOSSARY, EventKind.INFO,
             f"Sözlük onay bekliyor: {n} terim — inceleyip 'Onayla ve Çeviriye Başla'",
             awaiting=True, entries=n)
        raise AwaitingGlossary(wd.glossary, n)

    units = mask_document(ir, get_ruleset(tuple(domains)))
    by_id = {u.id: u for u in units}
    order = {u.id: n for n, u in enumerate(units)}

    # 3) çeviri ------------------------------------------------------------------------------
    prev = wd.load_translated(ir.source_sha256) if resume else None
    # Çağrı hataları (Ollama kapalı/zaman aşımı) geçici: resume'da yeniden denenir.
    # `retry_failed`: doğrulamadan geçemeyen birimler de önbelleksiz yeniden çevrilir.
    stale = 0
    stored: dict[str, TranslationResult] = {}
    for r in prev.results if prev else []:
        if is_call_failure(r) or (retry_failed and r.status is TranslationStatus.FAILED):
            continue
        if not checkpoint_matches(r, by_id.get(r.unit_id)):
            stale += 1  # kaynak blok değişmiş (yeniden analiz): eski çeviri başka metne ait
            continue
        stored[r.unit_id] = r
    if stale:
        say(f"checkpoint: {stale} birimin kaynağı değişmiş, yeniden çevrilecek")
    targets_now = glossary_targets(glossary)
    retargeted, redo = 0, set[str]()
    if prev is not None and glossary is not None and prev.glossary_targets != targets_now:
        retargeted, redo = _retarget_results(stored, by_id, glossary, prev.glossary_targets)
        if retargeted or redo:
            say(f"sözlük değişikliği: {retargeted} birim LLM'siz güncellendi, {len(redo)} yeniden çevrilecek")
    prev_review: ReviewFile | None = None
    if resume and review_path.exists():
        try:
            loaded_rev = load_needs_review(review_path)
            if loaded_rev.document_sha256 == ir.source_sha256:
                prev_review = loaded_rev
        except (ValueError, UnicodeDecodeError, OSError):
            prev_review = None
            bak = quarantine(review_path)  # insan kararları silinip üzerine yazılmasın
            if bak is not None:
                say(f"uyarı: needs_review.json okunamadı, kenara alındı: {bak.name}")
                emit(Stage.QA, EventKind.WARNING,
                     f"needs_review.json bozuktu; kopyası {bak.name} olarak saklandı", backup=bak.name)
    # Kesinti sonrası translated.json'da FAILED olup needs_review.json'a girememiş birimleri kurtar
    rev_ids = {i.unit_id for i in (prev_review.items if prev_review else [])}
    orphaned_items: list[ReviewItem] = []
    for uid, r in stored.items():
        if r.status is TranslationStatus.FAILED and uid not in rev_ids and uid in by_id:
            u0 = by_id[uid]
            from ..schemas.review import ReviewReason
            from ..translation.validator import page_of

            orphaned_items.append(ReviewItem(
                unit_id=uid, block_ids=u0.block_ids, page_index=page_of(u0.block_ids[0]),
                reasons=[ReviewReason.CALL_ERROR if r.model == "-" else
                         ReviewReason.TERM_VIOLATION if r.term_violations
                         else ReviewReason.TRANSLATION_FAILED],
                source_text=u0.source_text, reviewer_note="otomatik: önceki çalıştırmada başarısız (kurtarıldı)",
            ))
    decided = {i.unit_id for i in (prev_review.items if prev_review else [])
               if i.decision is not ReviewDecision.PENDING}
    todo = [u for u in units if u.id not in stored and u.id not in decided]
    tname = getattr(translator, "model", type(translator).__name__) if translator else ""

    def save_translated() -> None:
        rest = sorted((r for k, r in stored.items() if k not in order), key=lambda r: r.unit_id)
        wd.write_json(wd.translated, TranslatedFile(
            document_sha256=ir.source_sha256, translator=tname, glossary_targets=targets_now,
            results=[r for r in (*(stored[u.id] for u in units if u.id in stored), *rest)
                     if not is_call_failure(r)]))

    def save_review(items_so_far: list[ReviewItem], redone_ids: set[str]) -> ReviewFile:
        rev = _merge_review(prev_review, [*orphaned_items, *items_so_far], stored, redone_ids,
                            order, ir.source_sha256)
        if not review_path.exists() or _review_dump(rev) != _review_dump(prev_review):
            atomic_write_text(review_path, rev.model_dump_json(indent=2))
        return rev

    new_items: list[ReviewItem] = []
    if todo:
        if translator is None:
            raise RuntimeError(f"{len(todo)} birim çevrilmemiş; önce `translate --resume` çalıştırın")
        engine = TranslationEngine(translator, glossary=glossary, profile=settings.active_profile,
                                   settings=settings.translation, domains=domains,
                                   strict_only_locked=True, source_lang=src_lang,
                                   use_cache=not retry_failed)
        step = settings.translation.checkpoint_units
        say(f"çeviri: {len(todo)} birim ({len(units) - len(todo)} checkpoint'ten)")
        n_pages = len(ir.pages)
        page_pos = {p.index: k for k, p in enumerate(ir.pages)}
        emit(Stage.TRANSLATE, EventKind.START,
             f"Çeviri başladı: {len(todo)} birim ({len(units) - len(todo)} checkpoint'ten)",
             done=len(units) - len(todo), total=len(units), units_todo=len(todo))
        counts = {"done": len(units) - len(todo), "since_echo": 0, "repaired": 0, "review": 0,
                  "llm": 0, "call_errors": 0}
        total_words = sum(u.word_count for u in units)
        todo_ids = {u.id for u in todo}
        counts["done_words"] = sum(u.word_count for u in units if u.id not in todo_ids)
        for r in stored.values():
            counts["repaired"] += r.status is TranslationStatus.REPAIRED
            counts["review"] += r.status is TranslationStatus.FAILED

        def on_batch(bp: BatchProgress) -> None:
            stored.update({r.unit_id: r for r in bp.results})
            new_items.extend(bp.review_items)
            save_translated()  # her paket sonrası: kesintide kaldığı yerden sürer
            if bp.review_items:
                save_review(new_items, redo | {r.unit_id for r in bp.results})
            counts["done"] += len(bp.results)
            counts["since_echo"] += len(bp.results)
            counts["repaired"] += sum(r.status is TranslationStatus.REPAIRED for r in bp.results)
            counts["review"] += sum(r.status is TranslationStatus.FAILED for r in bp.results)
            counts["call_errors"] += sum(is_call_failure(r) for r in bp.results)
            # Çağrı hatası alan birim iş yapılmış sayılmaz: hız tahmini şişmesin
            counts["done_words"] += sum(by_id[r.unit_id].word_count for r in bp.results
                                        if not is_call_failure(r) and r.unit_id in by_id)
            if counts["since_echo"] >= step or bp.index == bp.total:
                counts["since_echo"] = 0
                say(f"  {counts['done']}/{len(units)} birim")
            ok = [r for r in bp.results if r.status in AUTO_OK and r.translation.strip()]
            picked = ok[-1] if ok else next(
                (r for r in reversed(bp.results) if r.translation.strip()), None
            )
            pidx = by_id[bp.results[-1].unit_id].block_ids[0] if bp.results else ""
            page = int(pidx[1:5]) if pidx[:1] == "p" and pidx[1:5].isdigit() else 0
            preview = " ".join(_TAG.sub("", picked.translation).split())[:160] if picked else ""
            emit(Stage.TRANSLATE, EventKind.PROGRESS,
                 f"Paket {bp.index}/{bp.total} · Sayfa {page_pos.get(page, 0) + 1}/{n_pages} · "
                 f"{counts['done']}/{len(units)} birim · {counts['repaired']} onarıldı · "
                 f"{counts['review']} incelemede"
                 + (f" · {counts['call_errors']} çağrı hatası" if counts["call_errors"] else ""),
                 done=counts["done"], total=len(units), batch=bp.index, batches=bp.total,
                 page=page + 1, page_pos=page_pos.get(page, 0) + 1, pages=n_pages,
                 repaired=counts["repaired"], review=counts["review"],
                 call_errors=counts["call_errors"], done_words=counts["done_words"],
                 total_words=total_words, preview=preview,
                 preview_unit=picked.unit_id if picked else None)

        async def run() -> None:
            await engine.translate_units(todo, on_batch=on_batch)

        asyncio.run(run())
        emit(Stage.TRANSLATE, EventKind.DONE,
             f"Çeviri bitti: {counts['done']}/{len(units)} birim, {counts['repaired']} onarıldı, "
             f"{counts['review']} incelemede", done=len(units), total=len(units),
             repaired=counts["repaired"], review=counts["review"])
    elif prev is None or retargeted or prev.glossary_targets != targets_now:
        save_translated()
        emit(Stage.TRANSLATE, EventKind.REUSED,
             f"Çeviri checkpoint'ten ({len(units)} birim; sözlükten {retargeted} birim LLM'siz "
             "güncellendi)", done=len(units), total=len(units), retargeted=retargeted)
    else:
        reused.append("translate")
        emit(Stage.TRANSLATE, EventKind.REUSED, f"Çeviri checkpoint'ten ({len(units)} birim)",
             done=len(units), total=len(units))

    # 4) inceleme ----------------------------------------------------------------------------
    review = save_review(new_items, redo | {u.id for u in todo})

    # 4b) ikinci otomatik kontrol: hakem + (anahtar varsa) DeepL; kişiye yalnızca kalanlar gider
    qcfg = settings.quality
    gloss_by_src = {e.source: e for e in (glossary.entries if glossary else [])}

    def terms_for(u: TranslationUnit) -> list[GlossaryEntry]:
        return [gloss_by_src[s] for s in u.active_terms if s in gloss_by_src]

    qvalidator = TranslationValidator(strict_only_locked=True, source_lang=src_lang)
    qstate = QualityState(wd.quality_state)
    judge_scores: dict[str, tuple[float, str | None]] = {}
    auto_accepted, deepl_usage = 0, DeepLUsage()
    own_deepl: DeepLClient | None = None
    targets: dict[int, float] = {}
    if qcfg.enabled:
        targets = showcase_targets(units, sorted({p.index for p in ir.pages}), qcfg)
        if judge is None and qcfg.judge and isinstance(getattr(translator, "router", None), ModelRouter):
            judge = LLMJudge(translator.router, qcfg.judge_batch)  # type: ignore[union-attr]
        if deepl is None and settings.deepl.active:
            deepl = own_deepl = DeepLClient(settings.deepl)
        activity(Stage.TRANSLATE, "İkinci kontrol (hakem) çalışıyor …")
        try:
            sp = run_second_pass(units=by_id, stored=stored, review=review, validator=qvalidator,
                                 terms_for=terms_for, settings=qcfg, judge=judge, deepl=deepl,
                                 state=qstate, source_lang=src_lang,
                                 showcase_units=showcase_unit_ids(units, targets), say=say)
        finally:
            if own_deepl is not None:
                own_deepl.close()
        judge_scores, auto_accepted, deepl_usage = sp.judge, sp.auto_accepted, sp.deepl
        if sp.stored_changed:
            save_translated()
        if sp.review_changed:
            review = sp.review
            atomic_write_text(review_path, review.model_dump_json(indent=2))
        if sp.auto_accepted or sp.deepl.units_translated:
            say(f"ikinci kontrol: {sp.auto_accepted} birim otomatik kabul edildi"
                + (f", DeepL {sp.deepl.units_translated} birim" if sp.deepl.units_translated else ""))
            emit(Stage.TRANSLATE, EventKind.INFO,
                 f"İkinci kontrol: {sp.auto_accepted} birim otomatik kabul"
                 + (f" · DeepL {sp.deepl.units_translated} birim" if sp.deepl.units_translated else ""),
                 auto_accepted=sp.auto_accepted)
    final = _apply_decisions(stored, review, by_id)
    translated = apply_translations(ir, [final[u.id] for u in units if u.id in final])
    # 4c) yerleşim geri beslemeli kısa-çeviri turu: taşan/çakışan birimler daha özlü yazılır
    if translator is not None and settings.translation.shorten_rounds > 0:
        by_block = {bid: u for u in units if len(u.block_ids) == 1 for bid in u.block_ids}
        for rnd in range(settings.translation.shorten_rounds):
            probe, probe_qa = reconstruct(
                pdf, ir.model_copy(deep=True), registry=registry, fit=settings.fit,
                only_pages=None if keep_all_pages or pages is None else sorted({p.index for p in ir.pages}),
                media=settings.media, quiet=True)
            probe.close()
            offenders = {uid: u for uid, u in offending_units(probe_qa, by_block).items()
                         if uid in stored and final.get(uid) is not None
                         and final[uid].translation == stored[uid].translation}
            if not offenders:
                break
            activity(Stage.RENDER, f"Kısa-çeviri turu {rnd + 1}: {len(offenders)} taşan birim …")
            n = shorten_pass(offenders, stored, translator=translator, validator=qvalidator,
                             terms_for=terms_for, domains=domains, source_lang=src_lang)
            say(f"kısa-çeviri turu {rnd + 1}: {len(offenders)} taşan birimden {n} tanesi kısaldı")
            if not n:
                break
            save_translated()
            final = _apply_decisions(stored, review, by_id)
            translated = apply_translations(ir, [final[u.id] for u in units if u.id in final])
    failed = sum(1 for u in units if u.id in final and final[u.id].status is TranslationStatus.FAILED)

    # 5) PDF ---------------------------------------------------------------------------------
    selected = sorted({p.index for p in ir.pages})
    with pymupdf.open(pdf) as d:
        page_count = d.page_count
    out_pages = list(range(page_count)) if keep_all_pages or pages is None else selected
    try:  # çalışma dizini içindeyse göreli: dizin taşınsa da checkpoint geçerli kalır
        out_ref = out.resolve().relative_to(wd.root.resolve()).as_posix()
    except ValueError:
        out_ref = str(out.resolve())
    options = {"out": out_ref, "bilingual": bilingual, "keep_all": keep_all_pages,
               "pages": pages_list, "translate_images": settings.media.translate_images,
               "translate_tables": settings.layout.translate_tables,
               "ocr": settings.ocr.mode, "source_lang": src_lang}
    render_key = key_of({"ingest": ing_key, "ingested_sha": file_sha(wd.ingested),
                         "translated": file_sha(wd.translated),
                         "review": file_sha(review_path), **options,
                         "fit": settings.fit.model_dump(), "media": settings.media.model_dump(),
                         "v": __version__})
    st = wd.state.get("render") or {}
    rc: RenderCheckpoint | None = None
    if resume and wd.fresh("render", render_key, out, wd.render_qa) \
            and st.get("out_sha") == file_sha(out):
        try:
            rc = RenderCheckpoint.model_validate_json(wd.render_qa.read_text(encoding="utf-8"))
            for bid, plan in rc.plans.items():
                ir.block(bid).render_plan = plan
        except (ValueError, KeyError, UnicodeDecodeError, OSError):
            rc = None
    if rc is not None:
        page_qa = rc.pages
        reused.append("render")
        emit(Stage.RENDER, EventKind.REUSED, "PDF checkpoint'ten (değişiklik yok)")
    else:
        say("PDF yeniden oluşturuluyor …")
        emit(Stage.RENDER, EventKind.START, f"PDF inşası başladı: {len(ir.pages)} sayfa",
             total=len(ir.pages))
        doc, page_qa = reconstruct(pdf, ir, registry=registry, fit=settings.fit,
                                   only_pages=None if keep_all_pages or pages is None else selected,
                                   media=settings.media)
        try:
            if bilingual:
                activity(Stage.RENDER, "Yan yana çift dilli sayfalar birleştiriliyor …")
                with pymupdf.open(pdf) as original:
                    final_doc = side_by_side(original, doc, out_pages)
                doc.close()
                doc = final_doc
            activity(Stage.RENDER, "PDF kaydediliyor (font alt kümeleme) …")
            save_pdf(doc, out)
        finally:
            doc.close()
        emit(Stage.RENDER, EventKind.DONE, f"PDF hazır: {out.name}", total=len(ir.pages),
             done=len(ir.pages))
        plans = {b.id: b.render_plan for p in ir.pages for b in p.blocks if b.render_plan}
        wd.write_json(wd.render_qa, RenderCheckpoint(pages=page_qa, plans=plans))
        wd.mark("render", render_key, out_sha=file_sha(out), options=options,
                domains=list(domains))

    # 6) QA ----------------------------------------------------------------------------------
    if resume:  # önceki çalıştırmada istenen görsel sayfalar raporda kalır
        qa_pages = sorted({*qa_pages, *(wd.state.get("qa") or {}).get("extra", [])})
    qa_pages = sorted({*qa_pages, *targets})  # vitrin sayfaları her zaman görsel raporda
    qa_key = key_of({"render": render_key, "out": file_sha(out), "review": file_sha(review_path),
                     "qa": settings.qa.model_dump(), "extra": sorted(qa_pages)})
    qa: QAReport | None = None
    if resume and not force_qa and wd.fresh("qa", qa_key, wd.qa_json, wd.qa_html):
        try:
            qa = QAReport.model_validate_json(wd.qa_json.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError, OSError):
            qa = None
    if qa is not None:
        reused.append("qa")
        emit(Stage.QA, EventKind.REUSED, "QA raporu checkpoint'ten", passed=qa.passed)
    else:
        say("QA kapıları …")
        emit(Stage.QA, EventKind.START, f"QA denetimi başladı: {len(selected)} sayfa",
             total=len(selected))
        with pymupdf.open(pdf) as source, pymupdf.open(out) as output:
            mappings = page_mappings(selected, out_pages, bilingual=bilingual,
                                     widths={i: source[i].rect.width for i in selected})
            pages_qa = run_gates(source, output, ir, units, final, page_qa, mappings,
                                 review=review, settings=settings.qa)
            qa = QAReport(document_sha256=ir.source_sha256,
                          pages=pages_qa or [PageQA(page_index=i) for i in selected],
                          source_pdf=str(pdf), output_pdf=str(out), units=len(units),
                          translated=translated, failed=failed,
                          pending_review=len(review.pending),
                          duration_s=round(time.monotonic() - t0, 2))
            activity(Stage.QA, "QA görselleri (fark PNG'leri) üretiliyor …")
            render_visuals(qa, source, output, mappings, wd.root, extra_pages=qa_pages,
                           settings=settings.qa)
        write_reports(qa, wd.qa_json, wd.qa_html)
        wd.mark("qa", qa_key, extra=sorted(qa_pages))
        totals = ", ".join(f"{k}={v}" for k, v in qa.totals.items()) or "sorun yok"
        emit(Stage.QA, EventKind.DONE, f"QA {'GEÇTİ' if qa.passed else 'HATA VAR'} ({totals})",
             done=len(selected), total=len(selected), passed=qa.passed)

    # 7) kalite kapısı: birim → sayfa → belge skoru, vitrin hedefleri, uyarı noktaları
    quality: QualityReport | None = None
    if qcfg.enabled:
        quality = build_quality_report(QualityInputs(
            units=units, final=final, review=review, validator=qvalidator, terms_for=terms_for,
            page_indices=sorted({p.index for p in ir.pages}), settings=qcfg, qa=qa,
            judge=judge_scores, auto_accepted=auto_accepted, deepl=deepl_usage))
        qa = qa.model_copy(update={"quality": quality})
        write_reports(qa, wd.qa_json, wd.qa_html)
        atomic_write_text(wd.quality_json, quality.model_dump_json(indent=2))
        emit(Stage.QA, EventKind.INFO,
             f"Kalite skoru {quality.score:.1f}/100 ({quality.band}) — "
             + ("hedefler sağlandı" if quality.passed else f"{len(quality.warnings)} uyarı"),
             quality_score=quality.score, quality_passed=quality.passed)

    previews: list[Path] = []
    if preview_dir is not None:
        activity(Stage.QA, "Sayfa önizleme PNG'leri üretiliyor …")
        previews = render_previews(out, preview_dir)
    return TranslateSummary(out, selected, len(units), translated, failed, qa, review_path,
                            previews, wd.root, reused, len(todo), retargeted, len(review.pending),
                            wd.qa_html, quality)


__all__ = ["APPLIED", "RenderCheckpoint", "TranslateSummary", "apply_translations", "parse_pages",
           "translate_pdf"]
