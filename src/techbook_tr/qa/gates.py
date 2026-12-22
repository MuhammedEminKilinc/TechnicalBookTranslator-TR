"""Kalite kapıları: tüm otomatik denetimler tek çatı altında.

Kaynaklar:
- yerleşim (reconstruction): OVERFLOW, OVERLAP, FIGURE_COLLISION, MIN_FONT_REACHED, TOFU_GLYPH
  ve redaction sırasında GRAPHICS_CHANGED; bunlar `render_issues` olarak gelir.
- çeviri: yer tutucu/sayı bütünlüğü (PLACEHOLDER_*), terim ihlali, çevrilemeyen birim (UNTRANSLATED).
- çıktı PDF'i: orijinal ↔ çıktı vektör imzası ve metin alanları dışındaki piksel farkı
  (GRAPHICS_CHANGED), blok bölgesinde kaynak sayıların varlığı, U+FFFD (TOFU_GLYPH).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import pymupdf

from ..config import QASettings
from ..progress import EventKind, Stage, emit
from ..protection.integrity import (
    IntegrityValidator,
    canonical_number,
    counted_by_word,
    normalize_script_digits,
    words_cover_numbers,
)
from ..reconstruction.collision import _ink_hits
from ..reconstruction.monolingual import is_ocr_page
from ..reconstruction.redact import drawings_signature
from ..schemas.document import BlockKind, DocumentIR, LayoutBlock, PageLayout
from ..schemas.geometry import BBox
from ..schemas.qa import IssueCode, PageQA, QAIssue, Severity
from ..schemas.review import ReviewDecision, ReviewFile
from ..schemas.translation import TranslationResult, TranslationStatus, TranslationUnit
from ..translation.validator import page_of
from .visual import changed_outside, page_clip, render_gray

_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
AUTO_OK = {TranslationStatus.OK, TranslationStatus.REPAIRED}


@dataclass(frozen=True)
class PageMapping:
    """Kaynak sayfa ↔ çıktı sayfası; çift dilli çıktıda Türkçe sayfa `x_offset`'ten başlar."""

    source_index: int
    output_index: int
    x_offset: float = 0.0


def page_mappings(translated: Sequence[int], output_pages: Sequence[int], *,
                  bilingual: bool, widths: Mapping[int, float]) -> list[PageMapping]:
    """`output_pages`: çıktıdaki sırayla kaynak indeksleri; `translated`: çevrilen kaynak sayfalar."""
    pos = {src: k for k, src in enumerate(output_pages)}
    return [PageMapping(i, pos[i], widths[i] if bilingual else 0.0)
            for i in translated if i in pos]


# ---------------------------------------------------------------------- çeviri kapıları


def translation_gates(units: Sequence[TranslationUnit], results: Mapping[str, TranslationResult],
                      review: ReviewFile | None = None) -> list[QAIssue]:
    validator = IntegrityValidator()
    decided = {i.unit_id: i.decision for i in (review.items if review else [])}
    issues: list[QAIssue] = []
    for u in units:
        page = page_of(u.block_ids[0])
        r = results.get(u.id)
        if r is None or r.status is TranslationStatus.FAILED:
            d = decided.get(u.id, ReviewDecision.PENDING)
            if d is ReviewDecision.PENDING:
                issues.append(QAIssue(code=IssueCode.UNTRANSLATED, severity=Severity.WARN,
                                      page_index=page, block_id=u.id,
                                      message="çevrilemedi, orijinal metin kaldı (needs_review: bekliyor)"))
            continue
        if r.status not in AUTO_OK:
            continue
        rep = validator.check(u, r.masked_translation)
        if rep.missing_placeholders or rep.missing_numbers:
            miss = [*rep.missing_placeholders, *rep.missing_numbers]
            issues.append(QAIssue(code=IssueCode.PLACEHOLDER_MISSING, severity=Severity.ERROR,
                                  page_index=page, block_id=u.id, message=f"eksik: {miss}"))
        # Kaynak metinde (maske içinde de olsa) geçen sayının tekrarı fazla sayılmaz:
        # "1mW is a milliwatt" → "1mW, 1 miliwatt"; kalan fazla sayı uyarı, fazla yer tutucu hata
        extra_nums = [n for n in rep.extra_numbers
                      if not re.search(rf"(?<![\d.,]){re.escape(n)}(?![\d])", u.source_text)]
        if rep.extra_placeholders or extra_nums:
            extra = [*rep.extra_placeholders, *extra_nums]
            sev = Severity.ERROR if rep.extra_placeholders else Severity.WARN
            issues.append(QAIssue(code=IssueCode.PLACEHOLDER_EXTRA, severity=sev,
                                  page_index=page, block_id=u.id, message=f"fazla: {extra}"))
        if r.term_violations:
            issues.append(QAIssue(code=IssueCode.TERM_VIOLATION, severity=Severity.WARN,
                                  page_index=page, block_id=u.id,
                                  message=f"sözlük dışı karşılık: {', '.join(r.term_violations)}"))
    return issues


# ---------------------------------------------------------------------- çıktı kapıları


def text_regions(page_blocks: Iterable[LayoutBlock], issues: Iterable[QAIssue], pad: float = 2.0
                 ) -> dict[str, BBox]:
    """Basılan her bloğun kapladığı bölge: kutu ∪ genişleme ∪ taşma kutusu (+ pay)."""
    extra: dict[str, BBox] = {}
    for i in issues:
        if i.block_id and i.bbox is not None:
            extra[i.block_id] = extra[i.block_id].union(i.bbox) if i.block_id in extra else i.bbox
    out: dict[str, BBox] = {}
    for b in page_blocks:
        if b.render_plan is None:
            continue
        box = b.bbox
        for extra_box in (b.render_plan.expanded_bbox, b.render_plan.used_bbox):
            if extra_box is not None:
                box = box.union(extra_box)
        if b.id in extra:
            box = box.union(extra[b.id])
        # büyük başlık glifleri ASC/DESC yaklaşımını aşabilir: pay yazı boyutuyla büyür
        p = max(pad, 0.3 * b.render_plan.font_size)
        out[b.id] = BBox(x0=box.x0 - p, y0=box.y0 - p, x1=box.x1 + p, y1=box.y1 + p)
    return out


def numbers_in(text: str) -> Counter[str]:
    return Counter(canonical_number(m.group(0))
                   for m in _NUM_RE.finditer(normalize_script_digits(text)))


def _shift(b: BBox, dx: float) -> pymupdf.Rect:
    return pymupdf.Rect(b.x0 + dx, b.y0, b.x1 + dx, b.y1)


MAX_OUTPUT_FINDINGS = 4
_WORD_LEN = 5


def _words(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str]]:
    return [(pymupdf.Rect(w[:4]), w[4]) for w in page.get_text("words") if w[4].strip()]


def _word_collisions(words: Sequence[tuple[pymupdf.Rect, str]]) -> list[tuple[pymupdf.Rect, str, str]]:
    """Birbirinin üstüne basılan sözcük çiftleri (okunmaz leke): kesişim küçük kutunun %40'ından fazla."""
    order = sorted(range(len(words)), key=lambda i: words[i][0].x0)
    out = []
    for a, i in enumerate(order):
        ri, ti = words[i]
        for j in order[a + 1:]:
            rj, tj = words[j]
            if rj.x0 >= ri.x1:
                break
            inter = ri & rj
            if inter.is_empty:
                continue
            small = min(ri.get_area(), rj.get_area())
            if small > 0 and inter.get_area() > 0.4 * small:
                out.append((inter, ti, tj))
    return out


def output_pdf_findings(layout: PageLayout, src_page: pymupdf.Page, out_page: pymupdf.Page,
                        page_index: int) -> list[QAIssue]:
    """Üretilen PDF'in gerçek metin katmanı ve kutuları üzerinden denetim (özet skor değil):

    - sözcük çiftleri üst üste (korunan sembol/denklem no ile yeni metin çakışması),
    - sözcük kaynakta olmayan bir çerçeve/ok çizgisini kesiyor,
    - özgün (kaynak dilde) sözcük silinmeden kalmış (çevrilmemiş paragraf, silinmemiş kalıntı).
    """
    issues: list[QAIssue] = []
    ow, sw = _words(out_page), _words(src_page)
    src_hits = [r for r, _, _ in _word_collisions(sw)]
    n = 0
    for inter, a, b in _word_collisions(ow):
        if any(not (inter & h).is_empty for h in src_hits):
            continue
        issues.append(QAIssue(code=IssueCode.OVERLAP, severity=Severity.WARN, page_index=page_index,
                              bbox=BBox(x0=inter.x0, y0=inter.y0, x1=inter.x1, y1=inter.y1),
                              message=f"çıktıda metin üst üste: {a!r} / {b!r}"))
        n += 1
        if n >= MAX_OUTPUT_FINDINGS:
            break
    n = 0
    rendered = [(b, b.bbox.union(b.render_plan.used_bbox) if b.render_plan.used_bbox else b.bbox)
                for b in layout.blocks if b.render_plan is not None and b.translatable]
    bars = {(round(x.x0, 1), round(x.y0, 1)) for x in layout.inline_bars}
    for k in layout.ink_lines:
        if (round(k.x0, 1), round(k.y0, 1)) in bars:
            continue  # metne alınıp silinen satır içi çubuk
        line = pymupdf.Rect(k.x0 - 0.2, k.y0 - 0.2, k.x1 + 0.2, k.y1 + 0.2)
        crossing = []
        for r, t in ow:
            if r.width <= 1 or r.height <= 1 or (pymupdf.Rect(r.x0 + 0.5, r.y0 + 0.2 * r.height, r.x1 - 0.5,
                                                              r.y1 - 0.2 * r.height) & line).is_empty:
                continue
            c = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            owners = [b for b, area in rendered if area.x0 <= c[0] <= area.x1 and area.y0 <= c[1] <= area.y1
                      and len((b.translated_text or "").strip()) > 4]  # 'mm²' gibi kısa birimler yerinde kalır
            # Yalnızca çevrilip basılan blokların sözcükleri; çizgi özgün kutuya zaten bitişikse yeni sorun değil
            if owners and not any(_ink_hits(k, b.bbox.expand(1.5)) for b in owners):
                crossing.append((r, t))
        if crossing and not any(not (r & line).is_empty for r, _ in sw):
            r, t = crossing[0]
            issues.append(QAIssue(code=IssueCode.FIGURE_COLLISION, severity=Severity.WARN,
                                  page_index=page_index,
                                  bbox=BBox(x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1),
                                  message=f"çıktıda {t!r} çerçeve/ok çizgisine biniyor"))
            n += 1
            if n >= MAX_OUTPUT_FINDINGS:
                break
    for b in layout.blocks:
        if b.render_plan is None or not b.translatable or not b.translated_text \
                or b.kind is BlockKind.IMAGE_LABEL:
            continue
        box = pymupdf.Rect(b.bbox.x0 - 1, b.bbox.y0 - 1, b.bbox.x1 + 1, b.bbox.y1 + 1)
        left = {t.casefold().strip(".,;:()[]") for r, t in ow if not (r & box).is_empty}
        mine = {w.casefold() for w in re.findall(r"[^\W\d_]+", b.translated_text)}
        src = {w.casefold() for w in re.findall(r"[^\W\d_]{%d,}" % _WORD_LEN, b.source_text)}
        residual = sorted((src & left) - mine)
        if residual and len(residual) * 2 >= max(1, len(src)):
            issues.append(QAIssue(code=IssueCode.RESIDUAL_SOURCE, severity=Severity.WARN,
                                  page_index=page_index, block_id=b.id, bbox=b.bbox,
                                  message=f"çıktıda kaynak dil sözcükleri kalmış: {residual[:4]}"))
    return issues


def output_gates(source: pymupdf.Document, output: pymupdf.Document, ir: DocumentIR,
                 mappings: Sequence[PageMapping], render_issues: Mapping[int, Sequence[QAIssue]],
                 settings: QASettings | None = None) -> list[QAIssue]:
    s = settings or QASettings()
    issues: list[QAIssue] = []
    layouts = {p.index: p for p in ir.pages}
    for k, m in enumerate(mappings):
        emit(Stage.QA, EventKind.PROGRESS, f"Sayfa {m.source_index + 1} denetleniyor "
             f"({k + 1}/{len(mappings)})", done=k, total=len(mappings), page=m.source_index + 1)
        layout = layouts.get(m.source_index)
        if layout is None:
            continue
        src_page, out_page = source[m.source_index], output[m.output_index]
        regions = text_regions(layout.blocks, render_issues.get(m.source_index, ()))
        # 1) Vektör çizimler (tek dilli çıktıda sayfa birebir karşılaştırılabilir). Taranmış
        #    (OCR) sayfada kâğıt rengi kapatma kutuları bilinçli çizimdir; denetim 2. adımdadır.
        if m.x_offset == 0.0 and not is_ocr_page(layout) and drawings_signature(src_page, layout.inline_bars) != drawings_signature(out_page, layout.inline_bars):
            issues.append(QAIssue(code=IssueCode.GRAPHICS_CHANGED, severity=Severity.ERROR,
                                  page_index=m.source_index,
                                  message="çıktıdaki vektör çizimler orijinalden farklı"))
        # 2) Metin alanları dışındaki piksel farkı (görsel/çizim/kenar değişimi)
        src_clip = page_clip(src_page, 0.0)
        out_clip = page_clip(out_page, m.x_offset, src_clip.width)
        n, box = changed_outside(render_gray(src_page, src_clip, s.diff_dpi),
                                 render_gray(out_page, out_clip, s.diff_dpi),
                                 list(regions.values()), dpi=s.diff_dpi, tol=s.pixel_tol)
        if n >= s.min_changed_pixels:
            issues.append(QAIssue(code=IssueCode.GRAPHICS_CHANGED, severity=Severity.WARN,
                                  page_index=m.source_index, bbox=box,
                                  message=f"metin alanları dışında {n} piksel değişti"))
        # 2b) Üretilen PDF'in gerçek metin katmanı (çakışma, çizgiye biniş, silinmemiş kaynak)
        if m.x_offset == 0.0 and not is_ocr_page(layout):
            issues += output_pdf_findings(layout, src_page, out_page, m.source_index)
            src_chars = set(src_page.get_text("text"))  # kaynakta zaten bozuk olan korunan glifler sayılmaz
            bad = sorted({c for c in out_page.get_text("text") if c not in src_chars and (
                c == "\ufffd" or (ord(c) < 32 and c not in "\t\n\r") or 0xE000 <= ord(c) <= 0xF8FF)})
            if bad:
                issues.append(QAIssue(code=IssueCode.TOFU_GLYPH, severity=Severity.ERROR,
                                      page_index=m.source_index,
                                      message=f"çıktı metin katmanında bozuk karakter: {[hex(ord(c)) for c in bad]}"))
        # 3) Blok bölgesinde kaynak sayılar ve bozuk glif
        for b in layout.blocks:
            region = regions.get(b.id)
            if region is None or b.kind is BlockKind.IMAGE_LABEL:
                continue  # görsel içi metin sayfa metin katmanında değildir
            clip = _shift(region, m.x_offset)
            # Döndürülmüş monolingual OCR sayfasında region görüntülenen uzaydadır; get_text ise
            # döndürülmemiş uzayda clip ister
            if out_page.rotation and m.x_offset == 0.0 and is_ocr_page(layout):
                clip = (clip * out_page.derotation_matrix).normalize()
            text = out_page.get_text("text", clip=clip)
            if "�" in text:
                issues.append(QAIssue(code=IssueCode.TOFU_GLYPH, severity=Severity.ERROR,
                                      page_index=m.source_index, block_id=b.id, bbox=region,
                                      message="çıktıda U+FFFD (bozuk glif) var"))
            if s.check_numbers:
                missing = counted_by_word(b.source_text, text,
                                          numbers_in(b.source_text) - numbers_in(text))
                missing = words_cover_numbers(b.source_text, text, missing)
                if missing:
                    # Çeviri doğrulayıcısıyla aynı kural: ≥2 haneli/ondalık kayıp sert hata;
                    # tek haneli (alt simge, sıra, sözcükle yazılmış) yalnızca uyarı
                    hard = [n for n in missing.elements() if len(n) > 1 or not n.isdigit()]
                    issues.append(QAIssue(code=IssueCode.PLACEHOLDER_MISSING,
                                          severity=Severity.ERROR if hard else Severity.WARN,
                                          page_index=m.source_index,
                                          block_id=b.id, bbox=region,
                                          message=f"çıktı PDF'inde eksik sayı: {sorted(missing.elements())}"))
    return issues


# ---------------------------------------------------------------------- birleştirme


def collect(pages: Sequence[int], *groups: Iterable[QAIssue]) -> list[PageQA]:
    """Sorunları sayfalara dağıtır; aynı (kod, blok, mesaj) tekrarı tek sayılır."""
    by_page: dict[int, list[QAIssue]] = {p: [] for p in pages}
    seen: set[tuple[object, ...]] = set()
    for group in groups:
        for i in group:
            key = (i.code, i.page_index, i.block_id, i.message)
            if key in seen:
                continue
            seen.add(key)
            by_page.setdefault(i.page_index, []).append(i)
    order = {Severity.ERROR: 0, Severity.WARN: 1, Severity.INFO: 2}
    return [PageQA(page_index=p, issues=sorted(v, key=lambda i: (order[i.severity], i.code)))
            for p, v in sorted(by_page.items())]


def run_gates(source: pymupdf.Document, output: pymupdf.Document, ir: DocumentIR,
              units: Sequence[TranslationUnit], results: Mapping[str, TranslationResult],
              render_qa: Sequence[PageQA], mappings: Sequence[PageMapping], *,
              review: ReviewFile | None = None, settings: QASettings | None = None
              ) -> list[PageQA]:
    render_issues = {p.page_index: p.issues for p in render_qa}
    return collect([p.index for p in ir.pages],
                   (i for p in render_qa for i in p.issues),
                   translation_gates(units, results, review),
                   output_gates(source, output, ir, mappings, render_issues, settings))


__all__ = ["PageMapping", "collect", "numbers_in", "output_gates", "page_mappings", "run_gates",
           "text_regions", "translation_gates"]
