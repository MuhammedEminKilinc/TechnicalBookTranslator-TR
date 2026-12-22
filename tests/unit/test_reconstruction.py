"""Adım 6 birim testleri: fontlar, stil ayrıştırma, bantlar, sığdırma, kesir, sayfa aralığı."""

from __future__ import annotations

import pytest

from techbook_tr.config import FitSettings
from techbook_tr.reconstruction import (
    TURKISH_CHARS,
    Fitter,
    FontRegistry,
    color_hex,
    color_rgb,
    is_redactable,
    parse_pages,
    parse_styled,
    split_words,
)
from techbook_tr.reconstruction.fit import Piece, looks_justified, slot_extent, split_fraction
from techbook_tr.schemas import BBox, BlockKind, LayoutBlock, TextLine, TextSpan
from techbook_tr.schemas.document import FontInfo, SpanRole


@pytest.fixture(scope="module")
def reg() -> FontRegistry:
    return FontRegistry.load()


def bb(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1)


def make_block(lines: int = 3, *, width: float = 300, size: float = 10, bands: list[BBox] | None = None,
               serif: bool = True, role: SpanRole = SpanRole.BODY) -> LayoutBlock:
    font = FontInfo(name="Times-Roman", size=size, is_serif=serif)
    tls = []
    for k in range(lines):
        y = 100 + k * size * 1.2
        box = bb(50, y, 50 + width, y + size * 1.1)
        tls.append(TextLine(bbox=box, spans=[TextSpan(text="word " * 10, bbox=box, font=font,
                                                      origin=(50, y + size * 0.85), role=role)]))
    outer = bb(50, 100, 50 + width, 100 + lines * size * 1.2)
    return LayoutBlock(id="p0000-b0001", page_index=0, kind=BlockKind.PARAGRAPH, bbox=outer,
                       lines=tls, line_bands=bands or [], reading_order=0)


# ------------------------------------------------------------------ fontlar


def test_bundled_fonts_cover_turkish(reg: FontRegistry) -> None:
    assert len(reg.faces) == 12, reg.warnings
    for face in reg.faces.values():
        assert face.covers(TURKISH_CHARS), face.path.name
        assert "assets" in str(face.path)


@pytest.mark.parametrize(("font", "expected"), [
    (FontInfo(name="Times-BoldItalic", size=10, is_serif=True, is_bold=True, is_italic=True),
     "NotoSerif-BoldItalic.ttf"),
    (FontInfo(name="Helvetica-Bold", size=10, is_bold=True), "NotoSans-Bold.ttf"),
    (FontInfo(name="Courier", size=10, is_monospace=True), "JetBrainsMono-Regular.ttf"),
    (FontInfo(name="MathematicalPi", size=10, is_math=True), "NotoSans-Regular.ttf"),
])
def test_font_style_mapping(reg: FontRegistry, font: FontInfo, expected: str) -> None:
    assert reg.for_font(font).path.name == expected


def test_tag_overrides_style(reg: FontRegistry) -> None:
    f = FontInfo(name="Times-Roman", size=10, is_serif=True)
    assert reg.for_font(f, bold=True).path.name == "NotoSerif-Bold.ttf"


def test_color_hex_is_six_digits() -> None:
    assert color_hex(0x0000FF) == "#0000ff"
    assert color_hex(0x00AEEF) == "#00aeef"
    assert color_hex(0) == "#000000"
    assert color_rgb(0xFF0000) == (1.0, 0.0, 0.0)


# ------------------------------------------------------------------ stil / kelime


def test_parse_styled_keeps_bold_italic() -> None:
    ps = parse_styled("Bir <b>tork</b> ve <i>akı</i> <b><i>x</i></b>")
    assert Piece("tork", True, False) in ps
    assert Piece("akı", False, True) in ps
    assert Piece("x", True, True) in ps


def test_parse_styled_tolerates_unbalanced() -> None:
    assert "".join(p.text for p in parse_styled("a </b>b <i>c")) == "a b c"


def test_split_words_multi_style_word() -> None:
    words = split_words(parse_styled("<b>Tork</b>, kuvvet"))
    assert len(words) == 2
    assert [p.text for p in words[0]] == ["Tork", ","]


# ------------------------------------------------------------------ bantlar


def test_slot_extent_uses_band_and_avoids_obstacle() -> None:
    bands = [bb(50, 100, 350, 112), bb(50, 112, 200, 124)]
    assert slot_extent(bands, 101, 111, bands[0], []) == (50, 350)
    assert slot_extent(bands, 113, 123, bands[0], []) == (50, 200)
    _, x1 = slot_extent(bands, 101, 111, bands[0], [bb(250, 90, 400, 200)])
    assert x1 < 250


def test_text_flows_through_line_bands(reg: FontRegistry) -> None:
    bands = [bb(50, 100, 350, 112), bb(50, 112, 200, 124), bb(50, 124, 200, 136)]
    block = make_block(3, bands=bands)
    fr = Fitter(reg).fit(block, "kelime " * 14)
    assert fr.fitted
    for ln in fr.layout.lines:
        band = next(b for b in bands if b.y0 - 1 <= ln.baseline <= b.y1 + 1)
        assert ln.x0 >= band.x0 - 0.1 and ln.x0 + ln.width <= band.x1 + 0.1


# ------------------------------------------------------------------ sığdırma


def test_short_text_fits_without_changes(reg: FontRegistry) -> None:
    fr = Fitter(reg).fit(make_block(3), "kısa metin")
    assert fr.fitted and fr.steps == ["wrap"]
    assert fr.plan.scale_applied == 1.0 and fr.plan.font_size == 10


def test_longer_text_reduces_line_height_then_scales(reg: FontRegistry) -> None:
    s = FitSettings()
    fr = Fitter(reg, s).fit(make_block(3), "uzun kelimelerle dolu Türkçe çeviri " * 6)
    assert fr.fitted
    assert "line_height" in fr.steps
    assert fr.plan.line_height >= s.min_line_height
    assert fr.plan.scale_applied >= s.min_scale


def test_never_below_min_font(reg: FontRegistry) -> None:
    fr = Fitter(reg).fit(make_block(1, size=8), "çok uzun bir başlık " * 20)
    assert fr.plan.font_size >= 6.5 - 1e-6
    assert not fr.fitted and fr.plan.overflow_pt > 0


def test_expansion_into_free_space(reg: FontRegistry) -> None:
    block = make_block(2)
    area = bb(50, 100, 350, 200)
    fr = Fitter(reg).fit(block, "uzun kelimelerle dolu Türkçe çeviri " * 8, expansion=area)
    assert fr.fitted and fr.steps[-1] == "expand"
    assert fr.plan.expanded_bbox is not None and area.contains(fr.plan.expanded_bbox, tol=1)


def test_wrap_avoids_figure_obstacle(reg: FontRegistry) -> None:
    fig = bb(220, 95, 400, 140)
    fr = Fitter(reg).fit(make_block(3), "kelime " * 25, obstacles=[fig])
    for box in fr.layout.line_boxes():
        assert box.intersection(fig) is None


# ------------------------------------------------------------------ kesir, sayfa, redaction


def test_split_fraction() -> None:
    assert split_fraction("Yüzde kayma = (Senkron hız − Rotor hızı) / (Senkron hız) × 100") == (
        "Yüzde kayma =", "Senkron hız − Rotor hızı", "Senkron hız", " × 100")
    assert split_fraction("Tork = Kuvvet × Yarıçap") is None


def test_parse_pages() -> None:
    assert parse_pages("1-3,5", 6) == [0, 1, 2, 4]
    assert parse_pages(None, 6) is None
    with pytest.raises(ValueError):
        parse_pages("7", 6)


@pytest.mark.parametrize(("role", "translatable", "size", "ok"), [
    (SpanRole.BODY, True, 10, True),
    (SpanRole.MATH_SYMBOL, False, 10, True),  # çeviride yer tutucuyla yeniden basılır
    (SpanRole.PAGE_NUMBER, False, 10, False),
    (SpanRole.COPYRIGHT, False, 10, False),
    (SpanRole.DIAGRAM_LABEL, False, 10, False),
    (SpanRole.BODY, True, 4.5, False),  # 5 pt altı telif satırı
])
def test_redactable_roles(role: SpanRole, translatable: bool, size: float, ok: bool) -> None:
    span = TextSpan(text="x", bbox=bb(0, 0, 5, 5), font=FontInfo(name="H", size=size),
                    origin=(0, 4), role=role, translatable=translatable,
                    skip_reason=None)
    assert is_redactable(span) is ok
    assert is_redactable(span, horizontal=False) is False


def test_bullet_glyph_falls_back(reg: FontRegistry) -> None:
    serif = reg.face("serif")
    assert not serif.covers("●")
    segs = reg.segments("● Motor", serif)
    assert segs[0][0] == "●" and segs[0][1].covers("●")
    assert all(f.covers(t) for t, f in segs)


def test_first_line_indent_and_no_wide_justify(reg: FontRegistry) -> None:
    block = make_block(3)
    first = block.lines[0]
    moved = first.model_copy(update={"bbox": bb(62, first.bbox.y0, first.bbox.x1, first.bbox.y1)})
    block = block.model_copy(update={"lines": [moved, *block.lines[1:]]})
    fr = Fitter(reg).fit(block, "kelime " * 30)
    assert fr.layout.lines[0].x0 == pytest.approx(62)
    assert fr.layout.lines[1].x0 == pytest.approx(50)


def test_split_words_breaks_at_hyphen() -> None:
    words = split_words(parse_styled("25 AYAK-POUNDLUK TORK 1-7"))
    texts = ["".join(p.text for p in w) for w in words]
    assert texts == ["25", "AYAK-", "POUNDLUK", "TORK", "1-7"]
    assert words[1].glue and not words[2].glue


def test_narrow_label_prefers_hyphen_and_scale_over_char_break(reg: FontRegistry) -> None:
    block = make_block(2, width=70, size=9, serif=False)
    fr = Fitter(reg).fit(block, "25 AYAK-POUNDLUK TORK")
    texts = ["".join(p.text for p in ln.pieces) for ln in fr.layout.lines]
    assert "hard_break" not in fr.steps
    assert any(t.endswith("AYAK-") for t in texts), texts
    assert all("POUNDL" not in t or "POUNDLUK" in t for t in texts), texts


def test_narrow_column_not_justified(reg: FontRegistry) -> None:
    narrow = make_block(4, width=200)
    wide = make_block(4, width=300)
    assert not looks_justified(narrow)
    assert looks_justified(wide)


# ------------------------------------------------------------------ yatay ölçek (v1.5.0)


def _hscale_case(reg: FontRegistry):  # type: ignore[no-untyped-def]
    text = "kelime " * 26
    a = Fitter(reg, FitSettings(hscale_min=1.0)).fit(make_block(3), text)
    b = Fitter(reg).fit(make_block(3), text)
    assert b.steps[-1] == "hscale" and b.fitted
    return a, b


def test_hscale_keeps_font_size_instead_of_shrinking(reg: FontRegistry) -> None:
    a, b = _hscale_case(reg)
    assert b.plan.scale_applied == 1.0 and b.plan.font_size == 10
    assert 0.90 <= b.plan.h_scale < 1.0
    assert a.plan.font_size < b.plan.font_size


def test_hscale_disabled_by_setting(reg: FontRegistry) -> None:
    fr = Fitter(reg, FitSettings(hscale_min=1.0)).fit(make_block(3), "kelime " * 26)
    assert "hscale" not in fr.steps and fr.plan.h_scale == 1.0


@pytest.mark.parametrize("rotation", [0, 90])
def test_draw_fit_applies_hscale(reg: FontRegistry, rotation: int) -> None:
    import pymupdf

    from techbook_tr.reconstruction.monolingual import draw_fit
    _, b = _hscale_case(reg)
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.set_rotation(rotation)
    draw_fit(page, b, set())
    ln0 = b.layout.lines[0]
    right = max(ln0.x0 + ln0.width, 0)
    xs = [s["bbox"] for blk in page.get_text("dict")["blocks"] for ln in blk.get("lines", [])
          for s in ln["spans"]]
    assert xs
    if rotation == 0:
        assert max(r[2] for r in xs) <= 50 + 300 + 1.0, (max(r[2] for r in xs), right)


def test_single_line_label_uses_hscale_before_shrinking(reg: FontRegistry) -> None:
    block = make_block(1, width=60, size=10)
    block = block.model_copy(update={"kind": BlockKind.CAPTION})
    base = Fitter(reg, FitSettings(hscale_min=1.0)).fit(block, "Basınçla şekil")
    fr = Fitter(reg).fit(block, "Basınçla şekil")
    assert fr.layout.size >= base.layout.size
    assert fr.plan.h_scale <= 1.0
