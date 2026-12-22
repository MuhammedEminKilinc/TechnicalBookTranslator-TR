"""Tek dilli çıktı: orijinal PDF üzerinde çevrilen span'leri sil, Türkçe metni yerleştir."""

from __future__ import annotations

import logging
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf

from ..config import FitSettings, MediaSettings
from ..progress import EventKind, Stage, emit
from ..schemas.document import BlockKind, DocumentIR, LayoutBlock, PageKind, PageLayout
from ..schemas.geometry import BBox
from ..schemas.qa import IssueCode, PageQA, QAIssue, Severity
from .collision import side_limits, block_obstacles, check_collisions, expansion_area
from .fit import FitResult, Fitter
from .fonts import FontFace, FontRegistry, color_rgb
from .redact import drawings_signature, redact_blocks, remove_inline_bars
from .scanned import cover_rects, paper_color

#: Taranmış sayfada kâğıt rengi örneklemesi için render çözünürlüğü
SCAN_SAMPLE_DPI = 100

log = logging.getLogger(__name__)


@dataclass
class PageResult:
    page_index: int
    fits: list[FitResult] = field(default_factory=list)
    issues: list[QAIssue] = field(default_factory=list)
    redacted_spans: int = 0
    #: Sayfadaki ortak gövde puntosu (yoksa None); belge geneli tavan hesabında kullanılır
    common_body: float | None = None


def blocks_to_render(page: PageLayout) -> list[LayoutBlock]:
    return [b for b in sorted(page.blocks, key=lambda b: b.reading_order)
            if b.kind is not BlockKind.IMAGE_LABEL  # görsel içi etiketler media/ ile basılır
            and b.translatable and b.translated_text and b.translated_text.strip()
            and b.translated_text != b.source_text]


def align_cell_layout(fr: FitResult, block: LayoutBlock) -> None:
    """Hücre metnini özgün hizasına (orta/sağ) getirir; satır hücreden geniş değilse kaydırır."""
    assert block.table_cell is not None
    align = block.table_cell.align
    if align == "left":
        return
    box = block.bbox
    for ln in fr.layout.lines:
        if ln.width > box.width + 0.01:
            continue
        target = box.x0 + (box.width - ln.width) / (2 if align == "center" else 1)
        dx = target - ln.x0
        ln.x0 += dx
        ln.x1 += dx
        for p in ln.pieces:
            p.x += dx


#: Gövde paragrafı bu orandan küçük puntoya inmişse "aşırı sıkışık istisna" sayılır, ortak puntoya
#: alınmaz (kendi sığdığı punto kalır)
COMMON_BODY_FLOOR = 0.85
#: Ortak punto yalnızca bu kadar gövde paragrafı olan sayfalarda aranır
COMMON_BODY_MIN_BLOCKS = 2
COMMON_BODY_KINDS = frozenset({BlockKind.PARAGRAPH, BlockKind.LIST_ITEM})


CENTER_GROW_KINDS = frozenset({BlockKind.DRAWING_CALLOUT, BlockKind.DIAGRAM_LABEL})


def _anchor_shift(fr: FitResult, mode: str, ref: float, lo: float, hi: float) -> None:
    """Satırları hizaya göre yerleştirir: 'center' → merkez `ref`, 'right' → sağ kenar `ref`,
    'left' → sol kenar `ref`; sonra [lo, hi] aralığına kaydırır (çerçeveye değmesin)."""
    for ln in fr.layout.lines:
        if mode == "center":
            dx = ref - (ln.x0 + ln.x1) / 2
        elif mode == "right":
            dx = ref - ln.x1
        else:
            dx = ref - ln.x0
        if ln.x0 + dx < lo:
            dx = lo - ln.x0
        if ln.x1 + dx > hi:
            dx = min(dx, hi - ln.x1) if ln.x1 - ln.x0 <= hi - lo else lo - ln.x0
        ln.x0 += dx
        ln.x1 += dx
        for p in ln.pieces:
            p.x += dx


def _fit_block(page: PageLayout, b: LayoutBlock, fitter: Fitter, occupied: dict[str, BBox],
               **limits: float | None) -> FitResult:
    assert b.translated_text is not None
    cell = b.table_cell is not None
    if b.kind in CENTER_GROW_KINDS and len(b.lines) <= 2 and not cell:
        # Şekil etiketi: Türkçe karşılığı uzunsa etiket hizasına göre (sola/sağa yaslı ya da ortalı)
        # boş tarafa büyür; çerçeve çizgisine ve komşuya değmez
        left, right = side_limits(page, b, occupied)
        bb = b.bbox
        free_l, free_r = bb.x0 - left, right - bb.x1
        if free_l + free_r > 1.0:
            if free_r < 0.35 * free_l:
                mode, ref, wide_x = "right", bb.x1, (left, bb.x1)
            elif free_l < 0.35 * free_r:
                mode, ref, wide_x = "left", bb.x0, (bb.x0, right)
            else:
                half = min(bb.x0 + bb.width / 2 - left, right - bb.x0 - bb.width / 2)
                cx = bb.x0 + bb.width / 2
                mode, ref, wide_x = "center", cx, (cx - half, cx + half)
            wide = BBox(x0=wide_x[0], y0=bb.y0, x1=wide_x[1], y1=bb.y1)
            if wide.width > bb.width + 1.0:
                wb = b.model_copy(update={"bbox": wide, "bands": [wide] if b.bands else b.bands})
                fr = fitter.fit(wb, b.translated_text, obstacles=block_obstacles(page, b),
                                expansion=expansion_area(page, wb, occupied), **limits)
                _anchor_shift(fr, mode, ref, wide.x0, wide.x1)
                return fr
    fr = fitter.fit_fraction(b, b.translated_text) or fitter.fit(
        b, b.translated_text, obstacles=block_obstacles(page, b),
        # Tablo hücresi kendi kutusunda kalır: komşu hücreye/çizgiye büyümez
        expansion=None if cell else expansion_area(page, b, occupied), **limits)
    if b.table_cell is not None:
        align_cell_layout(fr, b)
    return fr


def _is_common_body(b: LayoutBlock) -> bool:
    return b.kind in COMMON_BODY_KINDS and b.table_cell is None


def common_body_size(fits: dict[str, FitResult], blocks: Sequence[LayoutBlock]) -> float | None:
    """Sayfadaki normal gövde paragraflarının ortak punto değeri.

    Medyan punto hesaplanır; medyanın %85'inden küçük basılan aşırı sıkışık paragraflar
    istisna sayılır. Geri kalan paragrafların hepsi sığabildiği en küçük puntoya (ortak punto)
    eşitlenir: bir paragraf 8,2 pt iken altındaki 10,3 pt çıkmaz.
    """
    sizes = [fits[b.id].plan.font_size for b in blocks if _is_common_body(b) and b.id in fits]
    if len(sizes) < COMMON_BODY_MIN_BLOCKS:
        return None
    med = statistics.median(sizes)
    normal = [x for x in sizes if x >= COMMON_BODY_FLOOR * med]
    return min(normal) if normal else None


def plan_page(page: PageLayout, fitter: Fitter, body_cap: float | None = None) -> PageResult:
    """Sayfadaki çevrilmiş blokları sığdırır, `RenderPlan`'ı bloğa yazar, çakışmaları denetler.

    İkinci geçiş (tüm sayfalarda, `FitSettings.unify_body`): gövde paragrafları tek ortak puntoya
    eşitlenir ve başlıklar gövdeden küçük basılmaz. `body_cap` (belge geneli tavan) verilirse ortak
    punto en çok bu değer olur: sayfalar arası gövde puntosu tutarlı kalır.
    """
    res = PageResult(page.index)
    blocks = blocks_to_render(page)
    occupied: dict[str, BBox] = {}
    first: dict[str, FitResult] = {}
    for b in blocks:
        first[b.id] = _fit_block(page, b, fitter, occupied)
        used = first[b.id].layout.used_bbox()
        if used is not None:
            occupied[b.id] = used.union(b.bbox)
    final = first
    if is_ocr_page(page) or fitter.s.unify_body:
        common = common_body_size(first, blocks)
        res.common_body = common
        if common is not None:
            if body_cap is not None:
                common = min(common, body_cap)
            final = _unify_sizes(page, blocks, fitter, first, common)
    occupied = {}
    for b in blocks:
        fr = final[b.id]
        used = fr.layout.used_bbox()
        b.render_plan = fr.plan.model_copy(update={"used_bbox": used})
        if used is not None:
            occupied[b.id] = used.union(b.bbox)
        res.fits.append(fr)
        if not fr.fitted:
            # 0,5 pt altı taşma gözle görülmez (satır kutusu payı): bilgi notu, skoru düşürmez
            res.issues.append(QAIssue(code=IssueCode.OVERFLOW,
                                      severity=Severity.WARN if fr.plan.overflow_pt >= 0.5 else Severity.INFO,
                                      page_index=page.index, block_id=b.id, bbox=used,
                                      message=f"metin {fr.plan.overflow_pt:.1f} pt taşıyor"))
        if fr.min_font_reached:
            res.issues.append(QAIssue(code=IssueCode.MIN_FONT_REACHED, severity=Severity.INFO,
                                      page_index=page.index, block_id=b.id,
                                      message=f"en küçük ölçek: {fr.plan.font_size:.1f} pt"))
        for ln in fr.layout.lines:
            for p in ln.pieces:
                if miss := p.face.missing(p.text):
                    res.issues.append(QAIssue(code=IssueCode.TOFU_GLYPH, severity=Severity.ERROR,
                                              page_index=page.index, block_id=b.id,
                                              message=f"{p.face.path.name} glif yok: {miss!r}"))
    rendered = {f.block_id: f.layout.line_boxes() for f in res.fits}
    res.issues += check_collisions(page, rendered)
    return res


def _unify_sizes(page: PageLayout, blocks: Sequence[LayoutBlock], fitter: Fitter,
                 first: dict[str, FitResult], common: float) -> dict[str, FitResult]:
    """Gövde paragraflarını `common` puntosunda yeniden sığdırır; başlığı en az bu puntoda tutar.

    Yeniden sığdırma başarısız olursa (sığmıyorsa) bloğun ilk sonucu korunur.
    """
    sizes = [first[b.id].plan.font_size for b in blocks if _is_common_body(b)]
    med = statistics.median(sizes)
    out: dict[str, FitResult] = {}
    occupied: dict[str, BBox] = {}
    for b in blocks:
        fr = first[b.id]
        if _is_common_body(b) and fr.plan.font_size >= COMMON_BODY_FLOOR * med \
                and fr.plan.font_size > common + 0.05:
            again = _fit_block(page, b, fitter, occupied, max_size=common)
            if again.fitted and again.layout.size <= common + 0.05:
                fr = again
        elif b.kind is BlockKind.HEADING and b.table_cell is None \
                and fr.plan.font_size < common - 0.05:
            again = _fit_block(page, b, fitter, occupied, min_size=common)
            if again.fitted:
                fr = again
        out[b.id] = fr
        used = fr.layout.used_bbox()
        if used is not None:
            occupied[b.id] = used.union(b.bbox)
    return out


def insert_offset(page: pymupdf.Page, *, display_coords: bool = True) -> tuple[float, float]:
    """Metin ekleme ile metin okuma koordinatları arasındaki kayma.

    CropBox MediaBox'ın dışına taşan sayfalarda (ör. CropBox üstte 33 pt dışarıda)
    PyMuPDF `insert_text` noktası okunan koordinatlardan kayar. Sayfanın tek sayfalık kopyasına
    bir deneme glifi basılıp geri okunarak kayma ölçülür; normal sayfalarda (0, 0).
    """
    mb, cb = page.mediabox, page.cropbox
    if cb.x0 >= mb.x0 - 0.01 and cb.y0 >= -0.01 and cb.x1 <= mb.x1 + 0.01 and cb.y1 <= mb.height + 0.01:
        return 0.0, 0.0
    rot = page.rotation if display_coords else 0
    with pymupdf.open() as probe:
        probe.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
        pp = probe[0]
        target = (page.rect.width / 2, page.rect.height / 2)
        ins_pt = pymupdf.Point(target) * pp.derotation_matrix if rot else target
        pp.insert_text(ins_pt, "QZXPROBEQZX", fontsize=10, rotate=rot)
        found = [s["origin"] for b in pp.get_text("dict")["blocks"] for ln in b.get("lines", [])
                 for s in ln["spans"] if "QZXPROBEQZX" in s["text"]]
        if not found:
            return 0.0, 0.0
        got = pymupdf.Point(found[0]) * pp.rotation_matrix if rot else pymupdf.Point(found[0])
    return target[0] - got.x, target[1] - got.y


def draw_fit(page: pymupdf.Page, fr: FitResult, embedded: set[str],
             offset: tuple[float, float] = (0.0, 0.0), *, display_coords: bool = True) -> None:
    color = color_rgb(fr.color)
    dx, dy = offset
    # Vektör (PyMuPDF rawdict) koordinatları döndürülmemiş uzaydadır; OCR koordinatları ise
    # görüntülenen (döndürülmüş) uzaydadır — derotation/rotate yalnızca OCR'da uygulanır.
    rot = page.rotation if display_coords else 0
    for ln in fr.layout.lines:
        for p in ln.pieces:
            _ensure_font(page, p.face, embedded)
            pt = pymupdf.Point(p.x + dx, ln.baseline + dy) * page.derotation_matrix if rot else (
                p.x + dx, ln.baseline + dy)
            morph = None
            if fr.layout.hscale < 0.999:  # dar basım: başlangıç noktası etrafında yatay ölçek
                m = pymupdf.Matrix(fr.layout.hscale, 0, 0, 1, 0, 0)
                if rot:  # döndürülmüş sayfada ölçek metin ekseninde olmalı
                    m = pymupdf.Matrix(-rot) * m * pymupdf.Matrix(rot)
                morph = (pymupdf.Point(pt), m)
            page.insert_text(pt, p.text, fontname=p.face.alias, fontsize=fr.layout.size,
                             color=color, rotate=rot, morph=morph)


def _ensure_font(page: pymupdf.Page, face: FontFace, embedded: set[str]) -> None:
    if face.alias not in embedded:
        page.insert_font(fontname=face.alias, fontfile=str(face.path))
        embedded.add(face.alias)


def is_ocr_page(layout: PageLayout) -> bool:
    return layout.kind in (PageKind.SCANNED, PageKind.MIXED) and any(
        b.detector == "ocr" for b in layout.blocks)


def render_scanned_page(page: pymupdf.Page, layout: PageLayout, res: PageResult) -> None:
    """Taranmış sayfa: çevrilen satırları kâğıt rengiyle kapat (şekil/formül pikselleri korunur).

    Sayfadaki görünmez OCR metin katmanı (MIXED) aynı kutularda silinir; görüntü ve çizimler
    redaction'dan muaftır.
    """
    pix = page.get_pixmap(dpi=SCAN_SAMPLE_DPI, colorspace=pymupdf.csRGB, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)
    img = img[:, : pix.width * 3].reshape(pix.height, pix.width, 3)
    k = SCAN_SAMPLE_DPI / 72.0
    protected = list(layout.figure_regions)
    todo = {f.block_id for f in res.fits}
    covers: list[tuple[pymupdf.Rect, tuple[float, float, float]]] = []
    for b in layout.blocks:
        if b.id not in todo:
            continue
        color = paper_color(img, b.bbox, k, protected)
        for r in cover_rects(b, protected, layout.width, layout.height):
            rect = pymupdf.Rect(*r.as_tuple())
            if page.rotation:  # okunan (döndürülmüş) uzaydan döndürülmemiş sayfa uzayına
                rect = (rect * page.derotation_matrix).normalize()
            covers.append((rect, color))
    if page.get_text("text").strip():
        for rect, _ in covers:
            page.add_redact_annot(rect, fill=False, cross_out=False)
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                              graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                              text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    shape = page.new_shape()
    for rect, color in covers:
        shape.draw_rect(rect)
        shape.finish(color=None, fill=color, width=0)
    shape.commit(overlay=True)
    res.redacted_spans = len(covers)


def render_page(page: pymupdf.Page, layout: PageLayout, fitter: Fitter,
                body_cap: float | None = None) -> PageResult:
    res = plan_page(layout, fitter, body_cap)
    if not res.fits:
        return res
    if is_ocr_page(layout):
        render_scanned_page(page, layout, res)
        embedded_s: set[str] = set()
        offset_s = insert_offset(page, display_coords=True)
        for fr in res.fits:
            draw_fit(page, fr, embedded_s, offset_s, display_coords=True)
        return res
    todo = {f.block_id for f in res.fits}
    if layout.inline_bars:
        remove_inline_bars(page, layout.inline_bars, [b for b in layout.blocks if b.id in todo])
    before = drawings_signature(page)
    res.redacted_spans = redact_blocks(page, [b for b in layout.blocks if b.id in todo])
    if drawings_signature(page) != before:
        res.issues.append(QAIssue(code=IssueCode.GRAPHICS_CHANGED, severity=Severity.ERROR,
                                  page_index=layout.index,
                                  message="redaction vektör çizimleri değiştirdi"))
    embedded: set[str] = set()
    offset = insert_offset(page, display_coords=False)
    for fr in res.fits:
        draw_fit(page, fr, embedded, offset, display_coords=False)
    return res


def document_body_cap(commons: Sequence[float], s: FitSettings) -> float | None:
    """Sayfa ortak puntolarından belge geneli gövde puntosu tavanı.

    Alt çeyrek değeri alınır ama medyanın `cap_floor_ratio` katının altına inmez; böylece
    kitabın büyük çoğunluğu aynı puntoda basılır, tek yoğun sayfa herkesi küçültmez.
    En az 3 sayfa ölçülmediyse tavan yoktur.
    """
    if not s.doc_body_cap or len(commons) < 3:
        return None
    xs = sorted(commons)
    q = xs[min(len(xs) - 1, int(s.cap_quantile * (len(xs) - 1)))]
    return max(q, s.cap_floor_ratio * statistics.median(xs))


def reconstruct(source_pdf: Path, ir: DocumentIR, *, registry: FontRegistry | None = None,
                fit: FitSettings | None = None, only_pages: Sequence[int] | None = None,
                media: MediaSettings | None = None, quiet: bool = False
                ) -> tuple[pymupdf.Document, list[PageQA]]:
    """Çevrilmiş IR'dan tek dilli belge üretir (kaydetmez).

    `only_pages`: verilirse çıktı yalnızca bu (0 tabanlı) sayfaları içerir.
    """
    registry = registry or FontRegistry.load()
    fitter = Fitter(registry, fit)
    doc = pymupdf.open(source_pdf)
    try:
        qa: list[PageQA] = []
        ordered = sorted(ir.pages, key=lambda p: p.index)
        cap: float | None = None
        if fitter.s.unify_body and fitter.s.doc_body_cap:
            # Ön geçiş (yalnızca yerleşim hesabı, PDF'e dokunmaz): sayfa ortak puntoları
            commons = [c for layout in ordered
                       if (c := plan_page(layout, fitter).common_body) is not None]
            cap = document_body_cap(commons, fitter.s)
        for k, layout in enumerate(ordered):
            res = render_page(doc[layout.index], layout, fitter, cap)
            if any(b.kind is BlockKind.IMAGE_LABEL for b in layout.blocks):
                from ..media.apply import apply_image_labels  # döngüsel içe aktarmayı önler

                mres = apply_image_labels(doc, doc[layout.index], layout, registry, media)
                res.issues += mres.issues
            qa.append(PageQA(page_index=layout.index, issues=res.issues))
            if not quiet:
              emit(Stage.RENDER, EventKind.PROGRESS,
                 f"Sayfa {layout.index + 1} basıldı ({k + 1}/{len(ordered)})"
                 + (f" · {len(res.issues)} yerleşim notu" if res.issues else ""),
                 done=k + 1, total=len(ordered), page=layout.index + 1, issues=len(res.issues))
        if only_pages is not None:
            doc.select(sorted(only_pages))
    except BaseException:
        doc.close()
        raise
    return doc, qa


def save_pdf(doc: pymupdf.Document, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc.subset_fonts()
    except Exception as exc:  # noqa: BLE001 — alt küme başarısızsa tam font gömülü kalır
        log.info("font alt kümesi oluşturulamadı: %s", exc)
    tmp = out.with_suffix(".tmp.pdf")
    try:
        doc.save(tmp, garbage=3, deflate=True)
        tmp.replace(out)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def render_previews(pdf: Path, out_dir: Path, pages: Sequence[int] | None = None,
                    dpi: int = 110) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with pymupdf.open(pdf) as doc:
        for i in pages if pages is not None else range(doc.page_count):
            p = out_dir / f"page_{i + 1:04d}.png"
            doc[i].get_pixmap(dpi=dpi).save(p)
            paths.append(p)
    return paths


__all__ = ["PageResult", "blocks_to_render", "document_body_cap", "draw_fit", "is_ocr_page", "plan_page",
           "reconstruct", "render_page", "render_previews", "render_scanned_page", "save_pdf"]
