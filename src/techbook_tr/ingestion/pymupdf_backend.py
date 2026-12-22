"""PyMuPDF tabanlı varsayılan layout backend'i: PDF → DocumentIR."""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pymupdf

from techbook_tr.domains import ALL_DOMAINS, get_ruleset
from techbook_tr.progress import EventKind, Stage, emit
from techbook_tr.schemas import (
    NON_TRANSLATABLE_KINDS,
    BBox,
    BlockKind,
    DocumentIR,
    FontInfo,
    LayoutBlock,
    PageKind,
    PageLayout,
    RegionTag,
    SkipReason,
    TextLine,
    TextSpan,
)

from .block_typing import (
    BlockDraft,
    LineInfo,
    PageContext,
    body_font_size,
    caption_lines,
    classify_line,
    group_lines,
    is_index_page,
    rebuild_toc_rows,
    merge_drop_caps,
    merge_fraction_rows,
    split_line_on_gaps,
)
from .figures import (
    GraphicItem,
    absorb_labels,
    detect_figure_regions,
    horizontal_rules,
    region_containing,
)
from .marker_lines import merge_list_continuations, reattach_marker_lines
from .page_stitch import stitch_column_hyphens, stitch_page_hyphens
from .reading_order import assign_column, compute_line_bands, detect_columns, order_blocks
from .tables import find_table_geoms, group_cells_in_order, split_table_cells
from .text_utils import (
    decode_symbol_text,
    font_name_flags,
    has_lowercase_word,
    is_letterspaced,
    normalize_chars,
    normalize_text,
)

log = logging.getLogger(__name__)


#: Bozuk ToUnicode: PyMuPDF bilinmeyen glifi U+FFFD, bazı yazım programları kontrol baytı verir
MIN_GARBLED_CHARS = 5
GRID_MIN_H, GRID_MIN_V = 3, 2
GRID_H_SPAN, GRID_V_SPAN = 0.6, 0.3


def garbled_count(text: str) -> int:
    return sum(1 for c in text if c == "\ufffd" or (ord(c) < 32 and c not in "\t\n\r"))


def line_garbled(ln: TextLine) -> int:
    return sum(garbled_count(sp.raw_text or sp.text) for sp in ln.spans)


def _is_grid(graphics: Sequence[GraphicItem], box: BBox) -> bool:
    """Kutu içinde ızgara çizgileri (≥3 yatay, ≥2 dikey uzun çizgi) var mı: tablo, aksi şekil."""
    hs = vs = 0
    for g in graphics:
        b = g.bbox
        if not box.expand(1).contains(b, tol=1):
            continue
        if b.height <= 1.5 and b.width >= GRID_H_SPAN * box.width:
            hs += 1  # tablo çizgisi bölgenin büyük kısmını boydan boya geçer
        elif b.width <= 1.5 and b.height >= GRID_V_SPAN * box.height:
            vs += 1
    return hs >= GRID_MIN_H and vs >= GRID_MIN_V


def garbled_region_tags(lines: Sequence[TextLine], regions: Sequence[BBox], tables: Sequence[BBox],
                        graphics: Sequence[GraphicItem]) -> list[RegionTag]:
    """Bozuk kodlamalı satır içeren şekil/tablo kutuları → `RegionTag` (temiz sayfada boş döner)."""
    out: list[RegionTag] = []
    cands = [(b, True) for b in tables] + [(b, False) for b in regions]
    for box, is_tab in cands:
        bad: list[BBox] = []
        n = 0
        for ln in lines:
            g = line_garbled(ln)
            inter = ln.bbox.intersection(box) if g else None
            if inter is not None and inter.area >= 0.5 * ln.bbox.area:
                bad.append(ln.bbox)
                n += g
        if n < MIN_GARBLED_CHARS:
            continue
        out.append(RegionTag(bbox=box, label="table" if is_tab or _is_grid(graphics, box) else "figure",
                             garbled=bad))
    return out


def _squash(text: str) -> str:
    return "".join(text.split())


def dedupe_overlapping_lines(lines: list[TextLine], min_overlap: float = 0.7) -> list[TextLine]:
    """Aynı yerde iki kez bulunan (tam satır + kırpılmış alt dize kopyası) vektör satırlarını eler.

    Çift katmanlı/kırpılmış PDF'lerde aynı satır üst üste çizilir; çevrilince iki ayrı blok aynı
    yere basılırdı. Kesişim / küçük alan ≥ 0,7 ve kısa metin uzun metnin alt dizesi (veya aynısı)
    ise kısa olan elenir; aynı metinde ilk satır kalır.
    """
    texts = [_squash(ln.text) for ln in lines]
    drop: set[int] = set()
    for i, a in enumerate(lines):
        if i in drop or not texts[i]:
            continue
        for j in range(i + 1, len(lines)):
            if j in drop or not texts[j]:
                continue
            b = lines[j]
            inter = a.bbox.intersection(b.bbox)
            if inter is None:
                continue
            small = min(a.bbox.area, b.bbox.area)
            if small <= 0 or inter.area / small < min_overlap:
                continue
            ta, tb = texts[i], texts[j]
            if len(ta) >= len(tb) and tb in ta:
                drop.add(j)
            elif len(tb) > len(ta) and ta in tb:
                drop.add(i)
                break
    return [ln for k, ln in enumerate(lines) if k not in drop]


class PyMuPDFBackend:
    name = "pymupdf"

    def __init__(
        self,
        domains: Sequence[str] = ALL_DOMAINS,
        min_font_pt: float = 5.0,
        short_label_max_len: int = 4,
        figure_label_max_len: int = 12,
        detect_tables: bool = True,
        translate_tables: bool = True,
    ) -> None:
        self.rules = get_ruleset(tuple(domains))
        self.min_font_pt = min_font_pt
        self.short_label_max_len = short_label_max_len
        self.figure_label_max_len = figure_label_max_len
        self.detect_tables = detect_tables
        self.translate_tables = translate_tables and detect_tables

    # --- Genel giriş ---------------------------------------------------------------------

    def analyze(self, pdf_path: Path, pages: Sequence[int] | None = None) -> DocumentIR:
        pdf_path = Path(pdf_path)
        sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        with pymupdf.open(pdf_path) as doc:
            indices = list(pages) if pages is not None else list(range(doc.page_count))
            layouts = []
            for k, i in enumerate(indices):
                layout = self.analyze_page(doc[i])
                layouts.append(layout)
                emit(Stage.ANALYZE, EventKind.PROGRESS,
                     f"Sayfa {i + 1} — metin katmanı ve bölge analizi ({len(layout.blocks)} blok)",
                     done=k + 1, total=len(indices), phase="text", page=i + 1,
                     blocks=len(layout.blocks), page_kind=layout.kind.value,
                     table_cells=sum(1 for b in layout.blocks if b.kind is BlockKind.TABLE_CELL))
            n_stitched = stitch_column_hyphens(layouts) + stitch_page_hyphens(layouts)
            if n_stitched:
                log.info("sayfa sınırında bölünen %d kelime birleştirildi", n_stitched)
            return DocumentIR(
                source_path=str(pdf_path), source_sha256=sha, page_count=doc.page_count,
                pages=layouts,
            )

    def analyze_page(self, page: pymupdf.Page) -> PageLayout:
        rect = page.rect
        page_bbox = BBox(x0=0, y0=0, x1=rect.width, y1=rect.height)
        raw_lines = self._extract_lines(page)
        raw_lines, inline_bars = self._attach_inline_bars(page, raw_lines)
        ink_lines = self._ink_lines(page, page_bbox)
        lines = [part for ln in raw_lines for part in split_line_on_gaps(ln)]
        lines, is_toc = rebuild_toc_rows(lines)
        lines = merge_drop_caps(lines, body_font_size(lines))

        geoms = find_table_geoms(page) if (self.detect_tables and raw_lines) else []
        tables = [g.bbox for g in geoms]
        graphics = self._graphics(page, page_bbox)
        body_size = body_font_size(lines)
        graphics, lines = graphic_initials(graphics, lines, body_size)
        figures = detect_figure_regions(graphics, page_bbox, exclude=tables,
                                        text_boxes=[ln.bbox for ln in lines])
        figures = self._drop_text_boxes(figures, lines)
        caps = caption_lines(lines)
        figures = absorb_labels(figures, [ln.bbox for i, ln in enumerate(lines)
                                          if i not in caps and _label_like(ln, body_size)])
        figures = self._drop_text_boxes(figures, lines)
        # Şekil içindeki satırları daha sıkı böl: "L3 STOP" → "L3", "STOP"
        lines = [
            part for ln in lines
            for part in (split_line_on_gaps(ln, factor=0.9)
                         if region_containing(ln.bbox, figures) is not None else [ln])
        ]

        tags = garbled_region_tags(lines, figures, tables, graphics)

        ctx = PageContext(
            width=rect.width, height=rect.height, body_size=body_size,
            figures=figures, tables=tables, rules=self.rules, min_font_pt=self.min_font_pt,
            short_label_max_len=self.short_label_max_len,
            figure_label_max_len=self.figure_label_max_len,
            hrules=horizontal_rules(graphics),
            is_index=is_toc or is_index_page(lines, body_size),
        )
        infos = [classify_line(ln, ctx) for ln in lines]
        columns = detect_columns(infos)
        for li in infos:
            li.column = assign_column(li.bbox, columns) if columns else 0
        infos = merge_fraction_rows(infos, ctx)

        drafts = group_lines(infos, ctx)
        reattach_marker_lines(drafts)
        merge_list_continuations(drafts)
        if self.translate_tables and geoms:
            split_table_cells(drafts, geoms, page.number)
        body_right = max((c[1] for c in columns), default=rect.width)
        obstacles = [*figures, *tables]
        for d in drafts:
            if d.column is None and d.kind in (BlockKind.PARAGRAPH, BlockKind.HEADING):
                d.column = assign_column(d.bbox, columns) if columns else 0
            # Bant komşu bloklara (altyazı, rozet numarası, şekil etiketi) taşmamalı
            own = d.bbox
            others = [o.bbox for o in drafts if o is not d and not o.bbox.intersects(own)]
            if d.table_cell is not None:
                pass  # hücre: bant = hücrenin iç kutusu (split_table_cells)
            elif any(li.figure is not None for li in d.lines):
                # Şekil içindeki metin (açılış başlığı vb.) yalnızca kendi satır kutusunu kullanır
                d.line_bands = [li.bbox for li in d.lines] if d.translatable else []
            else:
                d.line_bands = compute_line_bands(d, columns, [*obstacles, *others], body_right)
        ordered = group_cells_in_order(order_blocks(drafts, rect.height))

        blocks = [self._to_block(d, page.number, i) for i, d in enumerate(ordered)]
        return PageLayout(
            index=page.number, width=rect.width, height=rect.height, rotation=page.rotation,
            kind=self._page_kind(page, lines), columns=max(len(columns), 1), blocks=blocks,
            figure_regions=figures, region_tags=tags, inline_bars=inline_bars, ink_lines=ink_lines,
        )

    # --- Çıkarım -------------------------------------------------------------------------

    def _extract_lines(self, page: pymupdf.Page) -> list[TextLine]:
        """Satırları çıkarır; PyMuPDF'in sentezlediği hatalı boşlukları düzeltir.

        Sayfa iki kez okunur: normal ve TEXT_INHIBIT_SPACES (yalnızca PDF'teki gerçek boşluk
        glifleri). Satır bazında: gerçek boşluklar normaldekilerin ≥%80'i ise (InDesign tipi PDF)
        inhibit metni kullanılır → 'c ontroller' gibi kerning artefaktları kaybolur. Boşluk glifi
        olmayan PDF'lerde (LaTeX) normal metin kalır. Harf aralıklı başlıklarda ('U N I T 1')
        gerçek boşluklar kelime sınırını verir; o da yoksa karakter geometrisi kullanılır.
        """
        base = pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP
        normal = page.get_text("rawdict", flags=base, sort=False)
        inhibit = page.get_text("rawdict", flags=base | pymupdf.TEXT_INHIBIT_SPACES, sort=False)
        alt_lines = {
            _line_key(ln): ln
            for b in inhibit["blocks"] if b.get("type", 0) == 0 for ln in b["lines"]
        }
        out: list[TextLine] = []
        for block in normal["blocks"]:
            if block.get("type", 0) != 0:
                continue
            for ln in block["lines"]:
                raw_spans = _spans_with_text(ln)
                if not raw_spans or not any(s["text"].strip() for s in raw_spans):
                    continue
                alt = alt_lines.get(_line_key(ln))
                alt_spans = _spans_with_text(alt) if alt is not None else []
                _choose_spacing(raw_spans, alt_spans)
                raw_spans = fuse_accent_spans(raw_spans)
                raw_spans = join_small_fractions(raw_spans)
                spans = _collapse_spaces([self._span(s) for s in raw_spans])
                if not spans or not any(s.text.strip() for s in spans):
                    continue
                direction = (round(ln["dir"][0], 4), round(ln["dir"][1], 4))
                out.append(TextLine(bbox=_bbox(ln["bbox"]), spans=spans, direction=direction))
        return dedupe_overlapping_lines(out)

    @staticmethod
    def _span(s: dict[str, Any]) -> TextSpan:
        f = s["flags"]
        hints = font_name_flags(s["font"])
        font = FontInfo(
            name=s["font"],
            size=max(round(s["size"], 2), 0.01),
            is_bold=bool(f & pymupdf.TEXT_FONT_BOLD) or hints["is_bold"],
            is_italic=bool(f & pymupdf.TEXT_FONT_ITALIC) or hints["is_italic"],
            is_serif=bool(f & pymupdf.TEXT_FONT_SERIFED) or hints["is_serif"],
            is_monospace=bool(f & pymupdf.TEXT_FONT_MONOSPACED) or hints["is_monospace"],
            is_math=hints["is_math"],
            color=int(s.get("color", 0)),
            ascender=s.get("ascender"),
            descender=s.get("descender"),
        )
        raw = decode_symbol_text(s["font"], s.get("raw_text", s["text"]))
        text = (decode_symbol_text(s["font"], s["text"]) if "raw_text" in s
                else normalize_text(raw, monospace=font.is_monospace))
        return TextSpan(
            text=text, raw_text=raw if text != raw else None, bbox=_bbox(s["bbox"]), font=font,
            origin=(float(s["origin"][0]), float(s["origin"][1])),
        )

    INK_MAX = 3000

    @staticmethod
    def _ink_lines(page: pymupdf.Page, page_bbox: BBox) -> list[BBox]:
        """Düz ince çizgiler (yatay/dikey çizgi, çerçeve kenarı) ve ok uçları. Eğriler hariçtir.

        Yeni metin bu kutulara basılmamalıdır: çerçeve çizgisinin üstüne binen başlık ya da okun
        üstüne uzayan etiket bunlarla engellenir.
        """
        out: list[BBox] = []
        for d in page.get_drawings():
            r = d.get("rect")
            if r is None:
                continue
            items = d.get("items", [])
            if r.width <= 9 and r.height <= 9 and d.get("fill") is not None and len(items) >= 3:
                out.append(_bbox((r.x0, r.y0, r.x1, r.y1)))  # ok ucu / küçük dolu işaret
                continue
            for it in items:
                if it[0] == "l":
                    x0, y0, x1, y1 = it[1].x, it[1].y, it[2].x, it[2].y
                elif it[0] == "re":
                    x0, y0, x1, y1 = it[1].x0, it[1].y0, it[1].x1, it[1].y1
                    if min(abs(x1 - x0), abs(y1 - y0)) > 1.5:
                        # dolu/boş dikdörtgen: dört kenarı ince çizgi olarak ekle
                        for e in ((x0, y0, x1, y0), (x0, y1, x1, y1), (x0, y0, x0, y1), (x1, y0, x1, y1)):
                            out.append(_bbox(e))
                        continue
                else:
                    continue
                if min(abs(x1 - x0), abs(y1 - y0)) <= 1.5 and max(abs(x1 - x0), abs(y1 - y0)) >= 2.5:
                    out.append(_bbox((x0, y0, x1, y1)))
        clipped = [b for b in out if page_bbox.expand(1).contains(b, tol=1)]
        return clipped[: PyMuPDFBackend.INK_MAX]

    @staticmethod
    def _attach_inline_bars(page: pymupdf.Page, lines: list[TextLine]
                            ) -> tuple[list[TextLine], list[BBox]]:
        """Metin satırının içindeki ince dikey çizgileri ("|ε|" mutlak değer çubukları) "|" karakteri
        olarak satıra ekler. Çubuğun solunda ve sağında aynı satırın span'leri bulunmalıdır."""
        bars: list[BBox] = []
        out = list(lines)
        for d in page.get_drawings():
            r = d.get("rect")
            if r is None or (d.get("type") or "") != "s" or r.width > 0.8 or r.height <= 0:
                continue
            for i, ln in enumerate(out):
                size = max((s.font.size for s in ln.spans), default=0.0)
                if not (0.6 * size <= r.height <= 1.6 * size) or not ln.is_horizontal:
                    continue
                if not (ln.bbox.y0 - 2 <= r.y0 and r.y1 <= ln.bbox.y1 + 2 and ln.bbox.x0 <= r.x0 <= ln.bbox.x1):
                    continue
                left = [s for s in ln.spans if s.text.strip() and s.bbox.x1 <= r.x0 + 0.5]
                right = [s for s in ln.spans if s.text.strip() and s.bbox.x0 >= r.x0 - 0.5]
                if not left or not right or r.x0 - max(s.bbox.x1 for s in left) > 6 \
                        or min(s.bbox.x0 for s in right) - r.x0 > 6:
                    continue
                ref = max(left, key=lambda s: s.bbox.x1)
                font = ref.font.model_copy(update={"is_italic": False, "is_math": False})
                bar = TextSpan(text="|", bbox=_bbox((r.x0 - 0.4, ln.bbox.y0, r.x0 + 0.4, ln.bbox.y1)),
                               font=font, origin=(r.x0, ref.origin[1]))
                spans = sorted([*ln.spans, bar], key=lambda s: (s.bbox.x0 + s.bbox.x1) / 2)
                out[i] = ln.model_copy(update={"spans": spans})
                bars.append(_bbox((r.x0, r.y0, r.x1, r.y1)))
                break
        return out, bars

    @staticmethod
    def _graphics(page: pymupdf.Page, page_bbox: BBox) -> list[GraphicItem]:
        items: list[GraphicItem] = []
        for d in page.get_drawings():
            r = d.get("rect")
            if r is None or r.is_empty and r.width == 0 and r.height == 0:
                continue
            try:
                box = _bbox((r.x0, r.y0, r.x1, r.y1))
            except ValueError:
                continue
            if box.width > 0.5 and box.height > 0.5:
                clipped = box.intersection(page_bbox.expand(1))
                if clipped is None:
                    continue
            else:
                # Sıfır yükseklikli/genişlikli çizgi (kesir çizgisi, şema hattı): sayfa içindeyse tut
                if not page_bbox.expand(1).contains(box, tol=1):
                    continue
                clipped = box
            kind = {"f": "fill", "s": "stroke", "fs": "fillstroke"}.get(d.get("type") or "", "stroke")
            curves = sum(1 for it in d.get("items", []) if it and it[0] == "c")
            items.append(GraphicItem(bbox=clipped or box, kind=kind, curves=curves))
        for info in page.get_image_info():
            try:
                box = _bbox(info["bbox"])
            except ValueError:
                continue
            clipped = box.intersection(page_bbox)
            if clipped is not None:
                items.append(GraphicItem(bbox=clipped, kind="image",
                                         full_page_fill=clipped.area >= 0.9 * page_bbox.area))
        return items

    @staticmethod
    def _tables(page: pymupdf.Page) -> list[BBox]:
        return [g.bbox for g in find_table_geoms(page)]

    @staticmethod
    def _drop_text_boxes(figures: list[BBox], lines: Sequence[TextLine]) -> list[BBox]:
        """İçinde çok sayıda uzun cümle olan "şekil" aslında çerçeveli metin kutusudur."""
        kept = []
        for f in figures:
            prose = sum(
                1 for ln in lines
                if f.contains(ln.bbox, tol=2) and len(ln.text.strip()) > 40
                and has_lowercase_word(ln.text, 4)
            )
            if prose < 3:
                kept.append(f)
        return kept

    @staticmethod
    def _page_kind(page: pymupdf.Page, lines: Sequence[TextLine]) -> PageKind:
        area = page.rect.width * page.rect.height
        img_area = sum(
            pymupdf.Rect(i["bbox"]).intersect(page.rect).get_area() for i in page.get_image_info()
        )
        chars = sum(len(ln.text.strip()) for ln in lines)
        if chars < 20 and img_area >= 0.5 * area:
            return PageKind.SCANNED
        if img_area >= 0.7 * area:
            return PageKind.MIXED  # tam sayfa görsel + (muhtemelen OCR) metin katmanı
        return PageKind.VECTOR

    # --- Şema dönüşümü -------------------------------------------------------------------

    @staticmethod
    def _to_block(d: BlockDraft, page_index: int, order: int) -> LayoutBlock:
        translatable = d.translatable and d.kind not in NON_TRANSLATABLE_KINDS
        skip = (d.skip_reason or SkipReason.KIND) if not translatable else None
        if translatable and not re.search(r"[^\W\d_]", " ".join(li.text for li in d.lines)):
            translatable, skip = False, SkipReason.NO_LETTERS  # yalnızca sayı/sembol: ör. "1"
        return LayoutBlock(
            id=f"p{page_index:04d}-b{order + 1:04d}",
            page_index=page_index,
            kind=d.kind,
            bbox=d.bbox,
            lines=[li.line for li in d.lines],
            line_bands=d.line_bands,
            reading_order=order,
            column=d.column,
            translatable=translatable,
            skip_reason=skip,
            linear_text=d.linear_text,
            table_cell=d.table_cell,
            detector="pymupdf",
        )


_VULGAR = {
    ("1", "2"): "½", ("1", "3"): "⅓", ("2", "3"): "⅔", ("1", "4"): "¼", ("3", "4"): "¾",
    ("1", "5"): "⅕", ("1", "6"): "⅙", ("1", "8"): "⅛", ("3", "8"): "⅜", ("5", "8"): "⅝",
    ("7", "8"): "⅞",
}


def join_small_fractions(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Küçük puntolu pay + '/' + küçük puntolu payda → '½' (yoksa ' 1/2').

    Tablolarda '2' + '1'(küçük) + '/' + '2'(küçük) düz okununca '21/2' olur; anlamı 2½'dir.
    """
    if len(spans) < 3:
        return spans
    ref = max(s["size"] for s in spans)
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(spans):
        a = spans[i]
        if i + 2 < len(spans):
            sl, b = spans[i + 1], spans[i + 2]
            small = a["size"] <= 0.75 * ref and b["size"] <= 0.75 * ref
            if small and a["text"].isdigit() and sl["text"].strip() == "/" and b["text"].isdigit():
                frac = _VULGAR.get((a["text"], b["text"]))
                prev_digit = bool(out) and out[-1]["text"][-1:].isdigit()
                text = frac or (f" {a['text']}/{b['text']}" if prev_digit else f"{a['text']}/{b['text']}")
                merged = dict(a)
                merged["text"] = text
                merged["raw_text"] = a["text"] + sl["text"] + b["text"]
                merged["bbox"] = (min(a["bbox"][0], b["bbox"][0]), min(a["bbox"][1], sl["bbox"][1]),
                                  max(a["bbox"][2], b["bbox"][2]), max(a["bbox"][3], sl["bbox"][3]))
                merged["chars"] = [*a.get("chars", []), *sl.get("chars", []), *b.get("chars", [])]
                out.append(merged)
                i += 3
                continue
        out.append(a)
        i += 1
    return out


_ONSETS = {
    "BL", "BR", "CH", "CL", "CR", "DR", "DW", "FL", "FR", "GL", "GN", "GR", "KN", "PH", "PL",
    "PR", "PS", "QU", "SC", "SH", "SK", "SL", "SM", "SN", "SP", "SQ", "ST", "SW", "TH", "TR",
    "TW", "WH", "WR", "CZ", "SV",
}
_VOWELS = set("AEIOUY")


def graphic_initials(
    graphics: list[GraphicItem], lines: list[TextLine], body_size: float
) -> tuple[list[GraphicItem], list[TextLine]]:
    """Grafik olarak çizilmiş baş harfi (ör. 'OBJECTIVES' başlığındaki daire 'O') çözer.

    Satırın hemen solundaki kare oranlı küçük grafik, şekil bölgesi sayılmasın diye grafik
    listesinden çıkarılır. Grafik daire ise ve satır İngilizcede kelime başı olamayacak iki
    ünsüzle başlıyorsa ('BJECTIVES') başına 'O' eklenir.
    """
    drop: set[int] = set()
    new_lines = list(lines)
    for li_idx, ln in enumerate(lines):
        t = ln.text.strip()
        if not ln.is_horizontal or not t[:1].isupper():
            continue
        size = max(s.font.size for s in ln.spans)
        if size < 0.8 * body_size:
            continue
        cy = ln.bbox.center[1]
        cands = [
            gi for gi, g in enumerate(graphics)
            if gi not in drop and not g.full_page_fill
            and 1.5 * size <= g.bbox.height <= 4.5 * size
            and 0.75 <= g.bbox.width / max(g.bbox.height, 1e-6) <= 1.33
            and ln.bbox.x0 - 2.5 * size <= g.bbox.x1 <= ln.bbox.x0 + 0.5 * size
            and g.bbox.y0 <= cy <= g.bbox.y1
        ]
        if not cands:
            continue
        zone = graphics[cands[0]].bbox
        for gi in cands[1:]:
            zone = zone.union(graphics[gi].bbox)
        zone = zone.expand(4)
        for gi, g in enumerate(graphics):
            if zone.contains(g.bbox, tol=0.5) and not g.full_page_fill:
                drop.add(gi)
        circle = any(graphics[gi].kind == "stroke" and graphics[gi].curves >= 4 for gi in cands)
        head = t[:2].upper()
        missing = len(head) == 2 and head.isalpha() and not (set(head) & _VOWELS) and head not in _ONSETS
        if circle and missing:
            spans = list(ln.spans)
            k = next(i for i, sp in enumerate(spans) if sp.text.strip())
            sp = spans[k]
            spans[k] = sp.model_copy(update={"text": "O" + sp.text.lstrip(), "raw_text": sp.raw_text or sp.text})
            new_lines[li_idx] = ln.model_copy(update={"spans": spans})
            log.debug("grafik baş harf: %r → 'O' eklendi", t)
    return [g for gi, g in enumerate(graphics) if gi not in drop], new_lines


def fuse_accent_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """MathType `MT-Extra` üst nokta/aksan glifi (ayrı span, bazen kontrol baytı) kendisinden sonraki
    harfe birleştirici U+0307 olarak eklenir: `\\x05` + `φ` → `φ̇` (U+FFFD'ye düşmez)."""
    out: list[dict[str, Any]] = []
    pending = False
    for s in spans:
        if "extra" in s.get("font", "").lower() and s["text"].strip("\x01\x02\x03\x04\x05\x06\x07\x08\x09\ufffd \u02d9\u0307") == "" \
                and s["text"].strip():
            pending = True
            continue
        if pending and s["text"].strip():
            for key in ("text", "raw_text"):
                if key in s and s[key]:
                    t = s[key]
                    i = next((k for k, c in enumerate(t) if not c.isspace()), 0)
                    s = {**s, key: t[:i + 1] + "\u0307" + t[i + 1:]}
            pending = False
        out.append(s)
    return out


def _collapse_spaces(spans: list[TextSpan]) -> list[TextSpan]:
    """Kod dışı span'lerde art arda boşlukları (span sınırları dahil) teke indirir."""
    out: list[TextSpan] = []
    prev_space = False
    for sp in spans:
        text = sp.text
        if not sp.font.is_monospace:
            text = re.sub(r"[ \u00a0]{2,}", " ", text)
            if prev_space and text.startswith(" "):
                text = text[1:]
        if not text:
            continue
        if text != sp.text:
            sp = sp.model_copy(update={"text": text, "raw_text": sp.raw_text or sp.text})
        out.append(sp)
        prev_space = text.endswith(" ")
    return out


def _label_like(ln: TextLine, body_size: float) -> bool:
    """Şekil kenarındaki etiket adayı: kısa, uzun kelimesiz ya da gövdeden küçük puntolu."""
    t = ln.text.strip()
    if not t or not ln.is_horizontal:
        return False
    small = max(s.font.size for s in ln.spans) < 0.92 * body_size
    compact = t.replace(" ", "")
    # Gövde puntosundaki büyük harfli başlık ('OBJECTIVES') şekil etiketi sayılmaz
    short_caps = len(t) <= 12 and not has_lowercase_word(t, 4) and (small or len(compact) <= 4)
    return short_caps or (small and len(t) <= 30)


def _line_key(ln: dict[str, Any]) -> tuple[int, int, int, int]:
    return tuple(round(v) for v in ln["bbox"])  # type: ignore[return-value]


def _spans_with_text(ln: dict[str, Any]) -> list[dict[str, Any]]:
    """Span metnini glif listesinden kurar; yer kaplamayan boşluk gliflerini atar.

    Bazı dizgi yazılımları kerning için '' + ' ' + geri kaydırma basar: boşluk glifi var ama
    sonraki harf aynı x'ten başlar ('c ontroller', 'M p rotective'). Böyle boşluklar
    (sonraki glif boşluğun başlangıcından ≤0.08 em sonra başlıyorsa) metinden çıkarılır.
    """
    spans = [dict(s) for s in ln["spans"]]
    flat = [(si, ci) for si, s in enumerate(spans) for ci, _ in enumerate(s.get("chars", []))]
    drop: set[tuple[int, int]] = set()
    horizontal = abs(ln.get("dir", (1.0, 0.0))[0] - 1.0) < 1e-3
    for k, (si, ci) in enumerate(flat if horizontal else []):
        c = spans[si]["chars"][ci]
        if c["c"] not in (" ", "\xa0"):
            continue
        nxt = next((spans[sj]["chars"][cj] for sj, cj in flat[k + 1:]
                    if spans[sj]["chars"][cj]["c"].strip()), None)
        if nxt is None:
            continue
        size = spans[si].get("size") or 1.0
        prev = next((spans[sj]["chars"][cj] for sj, cj in reversed(flat[:k])
                     if spans[sj]["chars"][cj]["c"].strip()), None)
        if nxt["bbox"][0] <= c["bbox"][0] + 0.08 * size:
            drop.add((si, ci))
        elif prev is not None and c["bbox"][0] < prev["bbox"][2] - 0.5 * (c["bbox"][2] - c["bbox"][0]):
            # Geriye kaydırılmış boşluk ('fl' + ' ' + 'ießt'): önceki harfin üstüne basılan kerning
            # artığıdır, kelime arası boşluk değildir
            drop.add((si, ci))
    out = []
    for si, s in enumerate(spans):
        chars = [c for ci, c in enumerate(s.get("chars", [])) if (si, ci) not in drop]
        s["chars"] = chars
        s["text"] = "".join(c["c"] for c in chars)
        if s["text"]:
            out.append(s)
    return out


def _choose_spacing(spans: list[dict[str, Any]], alt: list[dict[str, Any]]) -> None:
    """Normal ve inhibit-spaces metinlerinden satıra uygun olanı seçer (yerinde)."""
    norm_text = " ".join(s["text"] for s in spans)
    same_glyphs = (
        len(alt) == len(spans)
        and all(a["text"].replace(" ", "") == s["text"].replace(" ", "") for a, s in zip(alt, spans, strict=True))
    )
    if is_letterspaced(norm_text):
        if same_glyphs and " " in "".join(a["text"].strip() for a in alt):
            for s, a in zip(spans, alt, strict=True):
                s["raw_text"], s["text"] = s["text"], normalize_chars(a["text"]).replace(" - ", "-")
        else:
            respace_letterspaced(spans)
        return
    # Harf aralıklı olmayan satırlarda inhibit metni kullanılmaz: bazı PDF'lerde MuPDF gerçek
    # boşluk gliflerini de düşürebiliyor ('methodofmotoracceleration'). Kerning artefaktları
    # _spans_with_text içinde geometriyle temizlenir.


def respace_letterspaced(spans: list[dict[str, Any]]) -> None:
    """Harf aralıklı satırı karakter geometrisinden yeniden boşluklandırır (yerinde).

    'U N I T 1  T H E D C' gibi metinlerde PDF'teki boşluk karakterleri güvenilmez;
    harfler arası boşluk (medyan) ile kelime arası boşluk (belirgin şekilde büyük) ayrılır.
    """
    glyphs = [(si, c) for si, s in enumerate(spans) for c in s.get("chars", []) if c["c"].strip()]
    if len(glyphs) < 3:
        return
    gaps = [b[1]["bbox"][0] - a[1]["bbox"][2] for a, b in zip(glyphs, glyphs[1:], strict=False)]
    pos = sorted(g for g in gaps if g > -1)
    if not pos:
        return
    letter_gap = pos[len(pos) // 2]
    size = max(s["size"] for s in spans)
    texts = ["" for _ in spans]
    for k, (si, c) in enumerate(glyphs):
        if k > 0:
            g = gaps[k - 1]
            if g > max(1.7 * letter_gap, letter_gap + 0.18 * size):
                texts[si] += " "
        texts[si] += c["c"]
    for si, s in enumerate(spans):
        raw = s["text"]
        s["raw_text"] = raw
        s["text"] = normalize_chars(texts[si]).replace(" - ", "-")


def _bbox(t: Sequence[float]) -> BBox:
    x0, y0, x1, y1 = (float(v) for v in t)
    return BBox(x0=min(x0, x1), y0=min(y0, y1), x1=max(x0, x1), y1=max(y0, y1))


__all__ = ["LineInfo", "PyMuPDFBackend"]
