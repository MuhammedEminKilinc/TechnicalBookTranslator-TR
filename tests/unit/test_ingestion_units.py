from __future__ import annotations

import pytest

from techbook_tr.domains import ALL_DOMAINS, PROFILES, get_ruleset
from techbook_tr.ingestion.figures import GraphicItem, cluster_boxes, detect_figure_regions
from techbook_tr.ingestion.text_utils import (
    font_name_flags,
    normalize_chars,
    normalize_spaced_letters,
    normalize_text,
)
from techbook_tr.schemas import BBox

# --- Metin normalizasyonu -------------------------------------------------------------------


@pytest.mark.parametrize(("raw", "expected"), [
    ("U N I T 1", "UNIT 1"),
    ("C H A P T E R  3", "CHAPTER 3"),
    ("U N I T  1  Motors", "UNIT 1  Motors"),
    ("a b c", "a b c"),  # küçük harf: dokunulmaz
    ("I am a cat", "I am a cat"),
    ("DC Motors", "DC Motors"),
])
def test_spaced_letters(raw: str, expected: str) -> None:
    assert normalize_spaced_letters(raw) == expected


def test_char_normalization() -> None:
    assert normalize_chars("∆V = 5Ω ﬁeld") == "ΔV = 5Ω field"


def test_monospace_whitespace_preserved() -> None:
    code = "    return x  # A B C D"
    assert normalize_text(code, monospace=True) == code


@pytest.mark.parametrize(("name", "flag"), [
    ("ABCDEF+MathematicalPiLTStd", "is_math"),
    ("CMSY10", "is_math"),
    ("Symbol", "is_math"),
    ("JetBrainsMono-Regular", "is_monospace"),
    ("Courier-Bold", "is_monospace"),
    ("TimesNewRomanPS-ItalicMT", "is_italic"),
    ("Helvetica-Bold", "is_bold"),
    ("Times-Roman", "is_serif"),
])
def test_font_name_flags(name: str, flag: str) -> None:
    assert font_name_flags(name)[flag]


def test_font_name_flags_no_false_italic() -> None:
    assert not font_name_flags("DigitalSans")["is_italic"]
    assert not font_name_flags("Helvetica")["is_monospace"]


# --- Alan profilleri ------------------------------------------------------------------------


def test_profiles_registered() -> None:
    assert set(ALL_DOMAINS) == {"electrical", "electronics", "mechanical", "mechatronics", "programming",
                                "manufacturing"}
    for p in PROFILES.values():
        assert p.description


@pytest.mark.parametrize(("domain", "label"), [
    ("electrical", "A1"), ("electrical", "OL"), ("electrical", "F2"), ("electrical", "L3"),
    ("electronics", "R1"), ("electronics", "C4"), ("electronics", "U2"), ("electronics", "Q1"),
    ("electronics", "VCC"), ("electronics", "GND"), ("electronics", "SDA"), ("electronics", "GPIO12"),
    ("electronics", "PWM"), ("electronics", "3V3"), ("electronics", "PA5"),
    ("mechanical", "A-A"), ("mechanical", "Ra 1.6"),
    ("mechatronics", "K1.3"), ("mechatronics", "I0.1"), ("mechatronics", "%IX0.1"),
    ("programming", "0x1F"), ("programming", "read_sensor"),
])
def test_domain_labels(domain: str, label: str) -> None:
    assert get_ruleset((domain,)).is_label(label)


@pytest.mark.parametrize(("domain", "value"), [
    ("electronics", "4.7 kΩ"), ("electronics", "10 µF"), ("electronics", "4K7"),
    ("electronics", "3 dB"), ("electronics", "5 Vpp"),
    ("electrical", "480 V"), ("electrical", "1750 rpm"),
    ("mechanical", "Ø12"), ("mechanical", "±0.05"), ("mechanical", "45 HRC"),
    ("mechanical", "250 MPa"), ("mechanical", "25 H7"), ("mechanical", "H7/g6"), ("mechanical", "M8x1.25"),
    ("mechatronics", "6 bar"),
])
def test_domain_values(domain: str, value: str) -> None:
    assert get_ruleset((domain,)).is_value(value)


@pytest.mark.parametrize("text", ["SECTION A-A", "DETAIL B", "VIEW C", "SECTION B-B (2:1)", "SCALE 1:2"])
def test_mechanical_callouts(text: str) -> None:
    assert get_ruleset(("mechanical",)).is_callout(text)


@pytest.mark.parametrize("text", ["Motor", "The armature", "Figure 1-7", "speed control"])
def test_words_are_not_labels(text: str) -> None:
    rs = get_ruleset()
    assert not rs.is_label(text) and not rs.is_value(text)


def test_domain_isolation() -> None:
    assert not get_ruleset(("programming",)).is_label("GPIO12")
    assert not get_ruleset(("electrical",)).is_callout("SECTION A-A")


def test_unknown_domain() -> None:
    with pytest.raises(ValueError, match="bilinmeyen"):
        get_ruleset(("chemistry",))


# --- Şekil bölgeleri ------------------------------------------------------------------------

PAGE = BBox(x0=0, y0=0, x1=612, y1=792)


def b(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1)


def test_cluster_boxes() -> None:
    groups = cluster_boxes([b(0, 0, 10, 10), b(12, 0, 20, 10), b(100, 100, 110, 110)], gap=4)
    assert sorted(len(g) for g in groups) == [1, 2]


def test_figure_regions_ignore_fills_and_single_rules() -> None:
    items = [
        GraphicItem(b(0, 0, 520, 40), "fill"),  # üst şerit
        GraphicItem(b(300, 200, 560, 230), "fill"),  # kod arka planı
        GraphicItem(b(54, 300, 300, 300.5), "stroke"),  # alt çizgi
        # şema: çerçeve + 3 çizgi
        GraphicItem(b(340, 100, 560, 270), "stroke"),
        GraphicItem(b(360, 120, 540, 121), "stroke"),
        GraphicItem(b(360, 240, 540, 241), "stroke"),
        GraphicItem(b(440, 150, 480, 190), "stroke"),
    ]
    code_lines = [b(305, 203, 500, 213), b(305, 216, 520, 226)]
    regions = detect_figure_regions(items, PAGE, text_boxes=code_lines)
    assert regions == [b(340, 100, 560, 270)]


def test_filled_shapes_form_figure() -> None:
    """Yalnızca dolgulu şekillerden (oklar, daireler) oluşan çizim de şekildir."""
    items = [GraphicItem(b(350 + i * 20, 400, 365 + i * 20, 430), "fill") for i in range(4)]
    assert detect_figure_regions(items, PAGE) == [b(350, 400, 425, 430)]


def test_absorb_labels_and_fraction_rules() -> None:
    from techbook_tr.ingestion.figures import absorb_labels, horizontal_rules

    regions = [b(100, 100, 300, 200)]
    labels = [b(120, 88, 140, 97), b(150, 75, 170, 85), b(400, 400, 420, 410)]
    assert absorb_labels(regions, labels) == [b(100, 75, 300, 200)]
    rules = horizontal_rules([GraphicItem(b(200, 120, 300, 120.6), "stroke"),
                              GraphicItem(b(10, 10, 20, 40), "stroke")])
    assert rules == [b(200, 120, 300, 120.6)]


def test_raster_image_is_figure_and_tables_excluded() -> None:
    items = [
        GraphicItem(b(100, 400, 300, 550), "image"),
        GraphicItem(b(54, 600, 558, 601), "stroke"),
        GraphicItem(b(54, 620, 558, 621), "stroke"),
        GraphicItem(b(54, 640, 558, 641), "stroke"),
    ]
    regions = detect_figure_regions(items, PAGE, exclude=[b(50, 595, 560, 645)])
    assert regions == [b(100, 400, 300, 550)]


def _toc_line(text: str, y: float, x0: float = 50.0, x1: float = 430.0):
    from techbook_tr.schemas import BBox, FontInfo, TextLine, TextSpan
    box = BBox(x0=x0, y0=y, x1=x1, y1=y + 9)
    sp = TextSpan(text=text, bbox=box, font=FontInfo(name="Helv", size=9.0), origin=(x0, y + 8))
    return TextLine(bbox=box, spans=[sp])


def test_rebuild_toc_rows_strips_leaders_and_splits_page_numbers():
    from techbook_tr.ingestion.block_typing import rebuild_toc_rows
    lines = [_toc_line(f"Topic {k} " + "." * 40 + f" {90 + k}", 60 + 12 * k) for k in range(5)]
    lines.append(_toc_line("10.1", 130, x1=70))
    out, is_toc = rebuild_toc_rows(lines)
    assert is_toc
    texts = [ln.text.strip() for ln in out]
    assert "Topic 0" in texts and "90" in texts
    assert not any("...." in t for t in texts)


def test_rebuild_toc_rows_ignores_pages_without_leaders():
    from techbook_tr.ingestion.block_typing import rebuild_toc_rows
    lines = [_toc_line("Plain paragraph text here.", 60 + 12 * k) for k in range(6)]
    assert rebuild_toc_rows(lines)[1] is False
