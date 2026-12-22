"""v1.3.0 genel yerleşim/segmentasyon kuralları: arka plan grafiği, CJK paragraf ayrımı,
L-şekilli OCR paragrafı ve dikey taşma koruması."""

from __future__ import annotations

from techbook_tr.domains import get_ruleset
from techbook_tr.ingestion.block_typing import (
    LineInfo,
    PageContext,
    classify_line,
    group_lines,
    is_prose_text,
)
from techbook_tr.ingestion.figures import GraphicItem, detect_figure_regions
from techbook_tr.ingestion.ocr_backend import _Draft, merge_wrapped_paragraphs
from techbook_tr.reconstruction.collision import expansion_area
from techbook_tr.schemas import BBox, BlockKind, FontInfo, LayoutBlock, PageLayout, TextLine, TextSpan
from techbook_tr.schemas.document import PageKind

W, H = 600.0, 800.0
SIZE = 10.0


def _line(text: str, x0: float, y0: float, width: float | None = None, size: float = SIZE,
          raw: str | None = None) -> TextLine:
    width = width if width is not None else len(text) * size
    box = BBox(x0=x0, y0=y0, x1=x0 + width, y1=y0 + size)
    font = FontInfo(name="Mincho", size=size)
    span = TextSpan(text=text, raw_text=raw, bbox=box, font=font, origin=(x0, y0 + 0.8 * size))
    return TextLine(bbox=box, spans=[span])


def _ctx(figures: list[BBox] | None = None) -> PageContext:
    return PageContext(width=W, height=H, body_size=SIZE, figures=figures or [], tables=[],
                       rules=get_ruleset(("mechanical",)))


def _blocks(lines: list[TextLine], ctx: PageContext | None = None):  # type: ignore[no-untyped-def]
    ctx = ctx or _ctx()
    return group_lines([classify_line(ln, ctx) for ln in lines], ctx)


# --- Kural 1: tam sayfa arka plan grafiği + geniş satır aralıklı CJK ---------------------------


def test_prose_text_detects_latin_and_cjk() -> None:
    assert is_prose_text("this is a plain prose sentence here")
    assert is_prose_text("鍛造技術は広範囲な生産技術の総称である")
    assert not is_prose_text("鍛造")
    assert not is_prose_text("Armature")


def test_full_page_background_graphic_is_not_a_figure() -> None:
    page = BBox(x0=0, y0=0, x1=W, y1=H)
    big = GraphicItem(bbox=BBox(x0=20, y0=40, x1=580, y1=700), kind="image")  # %77
    small = GraphicItem(bbox=BBox(x0=100, y0=100, x1=300, y1=250), kind="image")
    assert detect_figure_regions([big], page) == []
    assert detect_figure_regions([small], page) != []


def test_cjk_prose_on_background_figure_stays_paragraph() -> None:
    fig = BBox(x0=10, y0=10, x1=590, y1=790)  # sayfanın ≥ %70'i
    ln = _line("鍛造技術は広範囲な生産技術の総称であり多くの工程を含む", 60, 200)
    assert classify_line(ln, _ctx([fig])).kind is BlockKind.PARAGRAPH


def test_latin_prose_touching_figure_edge_stays_paragraph() -> None:
    fig = BBox(x0=100, y0=300, x1=300, y1=400)
    ln = _line("the quick brown fox jumps over lazy dogs again", 80, 390, 300)
    assert classify_line(ln, _ctx([fig])).kind is BlockKind.PARAGRAPH


def test_short_cjk_label_inside_real_figure_stays_figure_text() -> None:
    fig = BBox(x0=100, y0=300, x1=300, y1=400)
    ln = _line("上型", 150, 340)
    assert classify_line(ln, _ctx([fig])).figure == fig


def test_wide_leading_cjk_lines_join_into_one_paragraph() -> None:
    # satır aralığı 1.0× punto (gap = 10 pt)
    lines = [_line("鍛造技術は広範囲な生産技術の総称であり、", 60, 100 + i * 20, 400)
             for i in range(3)]
    paragraphs = [b for b in _blocks(lines) if b.kind is BlockKind.PARAGRAPH]
    assert len(paragraphs) == 1 and len(paragraphs[0].lines) == 3


# --- Kural 2: U+3000 paragraf ayrımı ----------------------------------------------------------


def test_fullwidth_indent_starts_new_paragraph_after_sentence_end() -> None:
    lines = [
        _line("本書は鍛造プレスの構造を説明する。", 60, 100, 400),
        _line(" 第二の段落はここから始まる。", 60, 112, 400, raw="　第二の段落はここから始まる。"),
        _line("続きの文章がここにある。", 60, 124, 400),
    ]
    paragraphs = [b for b in _blocks(lines) if b.kind is BlockKind.PARAGRAPH]
    assert [len(b.lines) for b in paragraphs] == [1, 2]


def test_fullwidth_indent_after_short_line_starts_new_paragraph() -> None:
    lines = [
        _line("本書は鍛造プレスの構造を説明するための長い一行の文章で", 60, 100, 400),
        _line("途中で終わる短い行", 60, 112, 200),
        _line(" 新しい段落", 60, 124, 300, raw="\u3000新しい段落"),
    ]
    paragraphs = [b for b in _blocks(lines) if b.kind is BlockKind.PARAGRAPH]
    assert [len(b.lines) for b in paragraphs] == [2, 1]


def test_cjk_lines_without_indent_stay_joined() -> None:
    lines = [_line("本書は鍛造プレスの構造を説明するための", 60, 100, 400),
             _line("文章であり途中で改行されている。", 60, 112, 400)]
    paragraphs = [b for b in _blocks(lines) if b.kind is BlockKind.PARAGRAPH]
    assert len(paragraphs) == 1


def test_english_indent_behavior_unchanged() -> None:
    lines = [_line("This sentence ends here and the line is long enough.", 60, 100, 400),
             _line("continues without any indent on the next line today.", 60, 112, 400)]
    assert len([b for b in _blocks(lines) if b.kind is BlockKind.PARAGRAPH]) == 1


# --- Kural 3: L-şekilli OCR paragrafı + dikey taşma koruması ----------------------------------


def _draft(box: BBox, texts: list[str], h: float = 12.0) -> _Draft:
    lines = []
    for i, t in enumerate(texts):
        b = BBox(x0=box.x0, y0=box.y0 + i * h, x1=box.x1, y1=box.y0 + (i + 1) * h)
        font = FontInfo(name="Ocr", size=10.0)
        lines.append(TextLine(bbox=b, spans=[TextSpan(
            text=t, bbox=b, font=font, origin=(b.x0, b.y1 - 2))]))
    return _Draft(BlockKind.PARAGRAPH, box, lines, 0.9)


def test_l_shaped_ocr_paragraph_is_merged() -> None:
    top = _draft(BBox(x0=50, y0=100, x1=550, y1=124), ["tam genişlik birinci satır", "ikinci satır devam"])
    side = _draft(BBox(x0=50, y0=127, x1=250, y1=163), ["dar sütun satırı", "bir", "iki"])
    drafts = [top, side]
    assert merge_wrapped_paragraphs(drafts) == 1
    assert len(drafts) == 1 and len(drafts[0].lines) == 5
    assert len(drafts[0].line_bands) == 2
    assert drafts[0].line_bands[1].x1 == 250  # alt kısım şeklin yanında dar kalır


def test_sentence_end_keeps_paragraphs_apart() -> None:
    top = _draft(BBox(x0=50, y0=100, x1=550, y1=124), ["birinci satır", "cümle burada biter."])
    side = _draft(BBox(x0=50, y0=127, x1=250, y1=163), ["yeni paragraf", "iki", "üç"])
    assert merge_wrapped_paragraphs([top, side]) == 0


def test_distant_or_misaligned_blocks_are_not_merged() -> None:
    top = _draft(BBox(x0=50, y0=100, x1=300, y1=124), ["birinci", "ikinci"])
    far = _draft(BBox(x0=50, y0=200, x1=300, y1=236), ["uzak", "bir", "iki"])
    other_col = _draft(BBox(x0=320, y0=126, x1=550, y1=162), ["başka sütun", "bir", "iki"])
    assert merge_wrapped_paragraphs([top, far, other_col]) == 0


def test_expansion_never_crosses_next_block_top() -> None:
    a = LayoutBlock(id="p0000-b0001", page_index=0, kind=BlockKind.PARAGRAPH, bbox=BBox(x0=50, y0=100, x1=550, y1=140),
                    lines=[], reading_order=0, column=0, translatable=True, detector="t", confidence=1.0)
    # alttaki blok üstte hafifçe örtüşüyor (OCR): y0 = 130 < a.y1
    b = a.model_copy(update={"id": "p0000-b0002", "bbox": BBox(x0=50, y0=130, x1=250, y1=200), "reading_order": 1})
    page = PageLayout(index=0, width=W, height=H, rotation=0, kind=PageKind.SCANNED, columns=1,
                      blocks=[a, b], figure_regions=[])
    area = expansion_area(page, a)
    assert area is None or area.y1 <= a.bbox.y1 + 0.5


def _math_line(text: str):  # type: ignore[no-untyped-def]
    box = BBox(x0=50, y0=100, x1=350, y1=110)
    font = FontInfo(name="CMMI10", size=SIZE, is_math=True)
    return TextLine(bbox=box, spans=[TextSpan(text=text, bbox=box, font=font, origin=(50, 108))])


def test_prose_line_with_math_is_not_split_off_as_verbal_equation() -> None:
    from techbook_tr.ingestion.block_typing import _is_verbal_equation

    assert _is_verbal_equation("Power = Voltage x Current", _math_line("Power = Voltage x Current"))
    hyphen = "Punkt wird die Spannung σ = F/S0 erreicht, im Höchstlast-"
    assert not _is_verbal_equation(hyphen, _math_line(hyphen))
    long = "Beim Zugversuch wird die Spannung σ = F/S0 aufgrund der Einschnürung stets"
    assert not _is_verbal_equation(long, _math_line(long))


def test_hyphenated_bullet_continuation_stays_in_one_block() -> None:
    lines = [
        _line("– Das Formänderungsverhältnis ist das Verhält-", 50, 100, 300),
        _line("nis der Länge nach der Umformung zur Länge davor.", 50, 111, 300),
    ]
    blocks = _blocks(lines)
    assert len(blocks) == 1 and len(blocks[0].lines) == 2
    lines2 = [
        _line("(z. B. Stangenabschnitt oder Blech) führt zu der Un-", 50, 100, 300),
        _line("terscheidung Massiv- und Blechumformung.", 50, 111, 200),
    ]
    blocks2 = _blocks(lines2)
    assert len(blocks2) == 1


def test_lowercase_prose_line_with_math_is_not_a_verbal_equation() -> None:
    from techbook_tr.ingestion.block_typing import _is_verbal_equation

    t = "eine Rauheit bei Stahlteilen bis zu Rz = 0,2 mm"
    assert not _is_verbal_equation(t, _math_line(t))
