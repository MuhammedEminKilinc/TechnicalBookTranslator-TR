"""media/scanned.py: dönük kırpık eşlemesi, tablo hücresi seçimi, bölge seçimi, şema ve çizgi koruma."""

from __future__ import annotations

import numpy as np
import pytest

from techbook_tr.config import MediaSettings
from techbook_tr.domains.rules import get_ruleset
from techbook_tr.media.inpaint import analyse_background, erase
from techbook_tr.media.scanned import (
    RegionFrame,
    aligned_rect,
    is_translatable_cell,
    media_regions,
    rotate_frame,
    unrotate_frame,
)
from techbook_tr.schemas import BBox, ImageLabelInfo, PageLayout, RegionTag
from techbook_tr.schemas.document import PageKind

RULES = get_ruleset(("electrical",))
S = MediaSettings()


def cell(text: str, score: float = 0.95, box=(0.0, 0.0, 300.0, 40.0)) -> bool:
    return is_translatable_cell(text, box, score, RULES, S)


@pytest.mark.parametrize("text", ["Torque constant", "Back-e.m.f. constant", "Inertia",
                                  "Electrical time constant", "Allowable maximum temperature",
                                  "Classes of insulation", "Table 2.1 Constants of motors",
                                  "Table 2.1", "Higher than 180", "Item"])
def test_natural_language_table_text_is_selected(text: str) -> None:
    assert cell(text)


@pytest.mark.parametrize("text", ["UGJMED-10M", "10^-6 kg m^2", "0.098 07", "4500", "±0.05",
                                  "Inertia 4.5 x 10^-6", "Rated 10^-6 kg m^2", "Higher than UGJMED-10M", "UGJMED", "UGTMEM", "A", "kg", "(a)", "R1", "5 kΩ", ""])
def test_numbers_units_and_model_codes_stay_untouched(text: str) -> None:
    assert not cell(text)


def test_low_score_and_vertical_cells_are_skipped() -> None:
    assert not cell("Torque constant", score=0.6)
    assert not cell("Torque constant", box=(0, 0, 30, 300))


@pytest.mark.parametrize("rot", [0, 1, 3])
def test_to_page_maps_rotated_frame_back_to_page(rot: int) -> None:
    rng = np.random.default_rng(3)
    crop = rng.integers(0, 255, (80, 200, 3), dtype=np.uint8)
    crop[30:40, 150:170] = 0  # işaret: kırpıkta (150, 30)-(170, 40)
    frame = RegionFrame(BBox(x0=100, y0=200, x1=100 + 200 * 0.24, y1=200 + 80 * 0.24), 300, rot,
                        200, 80)
    rotated = rotate_frame(crop, rot)
    ys, xs = np.nonzero(rotated.sum(axis=2) == 0)
    box = frame.to_page((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    assert box.x0 == pytest.approx(100 + 150 * 0.24, abs=0.3)
    assert box.x1 == pytest.approx(100 + 170 * 0.24, abs=0.3)
    assert box.y0 == pytest.approx(200 + 30 * 0.24, abs=0.3)
    assert box.y1 == pytest.approx(200 + 40 * 0.24, abs=0.3)
    assert (unrotate_frame(rotated, rot) == crop).all()


def test_aligned_rect_snaps_to_pixel_grid() -> None:
    import pymupdf

    r = aligned_rect(BBox(x0=10.1, y0=20.3, x1=50.9, y1=60.7), 300, pymupdf.Rect(0, 0, 500, 700))
    assert r is not None
    for v in r.as_tuple():
        assert v * 300 / 72 == pytest.approx(round(v * 300 / 72), abs=1e-6)
    assert r.x0 <= 10.1 and r.x1 >= 50.9
    assert aligned_rect(BBox(x0=1, y0=1, x1=2, y1=2), 300, pymupdf.Rect(0, 0, 500, 700)) is None


def _page(*tags: tuple[str, tuple[float, float, float, float]]) -> PageLayout:
    return PageLayout(index=0, width=500, height=700, kind=PageKind.SCANNED,
                      region_tags=[RegionTag(bbox=BBox.from_tuple(b), label=lab)  # type: ignore[arg-type]
                                   for lab, b in tags])


def test_media_regions_filters_by_flag_and_drops_figures_that_are_tables_or_formulas() -> None:
    page = _page(("figure", (10, 10, 100, 100)), ("table", (10, 200, 300, 300)),
                 ("formula", (10, 400, 100, 440)), ("figure", (12, 205, 290, 295)),
                 ("figure", (10, 400, 100, 440)))
    both = media_regions(page, figures=True, tables=True)
    assert [t.label for t in both] == ["figure", "table"]
    assert [t.label for t in media_regions(page, figures=False, tables=True)] == ["table"]
    assert [t.label for t in media_regions(page, figures=True, tables=False)] == ["figure"]
    assert media_regions(page, figures=False, tables=False) == []


def test_image_label_needs_xref_or_region() -> None:
    with pytest.raises(ValueError):
        ImageLabelInfo(image_size=(10, 10), line_boxes=[(0, 0, 5, 5)])
    ok = ImageLabelInfo(image_size=(10, 10), line_boxes=[(0, 0, 5, 5)],
                        region=BBox(x0=0, y0=0, x1=10, y1=10), region_dpi=300)
    assert ok.region_key.startswith("reg")
    assert ImageLabelInfo(xref=7, image_size=(10, 10), line_boxes=[(0, 0, 5, 5)]).region_key == "img7"


def test_page_layout_without_region_tags_still_loads() -> None:
    p = PageLayout.model_validate({"index": 0, "width": 10, "height": 10})
    assert p.region_tags == []


def test_erase_keeps_lines_that_cross_the_text_box() -> None:
    from PIL import Image, ImageDraw, ImageFont

    from tests.fixtures.media_book import FONT

    arr = np.full((200, 500, 3), 250, dtype=np.uint8)
    pil = Image.fromarray(arr)
    d = ImageDraw.Draw(pil)
    d.text((20, 70), "Graphite", font=ImageFont.truetype(str(FONT), 40), fill=(10, 10, 10))
    d.line((200, 10, 200, 190), fill=(10, 10, 10), width=5)  # yazı kutusunun içinden geçen çizgi
    arr = np.asarray(pil).copy()
    box = (18.0, 68.0, 215.0, 118.0)  # kutu çizgiyi içine alır
    erase(arr, box, analyse_background(arr, box, S), (10, 10, 10))
    assert (arr[10:190, 198:203] < 100).all()  # çizgi tam
    assert (arr[70:115, 20:150] < 100).sum() == 0  # yazı silindi


def test_company_names_are_never_translated() -> None:
    assert not cell("Yasukawa Electric Mfg. Co., Ltd.")
    assert not cell("Tamagawa Seiki Co., Ltd.")


def test_erase_removes_small_subscript_next_to_the_text_box_but_not_the_next_column() -> None:
    from PIL import Image, ImageDraw, ImageFont

    from tests.fixtures.media_book import FONT

    arr = np.full((200, 600, 3), 250, dtype=np.uint8)
    pil = Image.fromarray(arr)
    d = ImageDraw.Draw(pil)
    big, small = ImageFont.truetype(str(FONT), 40), ImageFont.truetype(str(FONT), 20)
    d.text((20, 70), "Constant K", font=big, fill=(10, 10, 10))
    d.text((20 + int(big.getlength("Constant K")) + 2, 92), "E", font=small, fill=(10, 10, 10))  # alt simge
    d.text((430, 70), "ms", font=big, fill=(10, 10, 10))  # komşu sütun
    arr = np.asarray(pil).copy()
    x_end = 20 + int(big.getlength("Constant K"))
    box = (18.0, 68.0, float(x_end + 2), 118.0)  # OCR kutusu alt simgeyi dışarıda bırakır
    sub = (x_end + 4, 92, x_end + 26, 118)
    assert (arr[sub[1]:sub[3], sub[0]:sub[2]].sum(axis=2) < 300).any()
    erase(arr, box, analyse_background(arr, box, S), (10, 10, 10), satellites=True)
    assert not (arr[sub[1]:sub[3], sub[0]:sub[2]].sum(axis=2) < 300).any()
    assert (arr[70:118, 430:520].sum(axis=2) < 300).any()  # komşu sütun korunur


def test_scanned_erase_clears_mid_gray_edge_pixels() -> None:
    arr = np.full((120, 300, 3), 255, dtype=np.uint8)
    arr[40:70, 20:200] = 0  # koyu metin gövdesi
    arr[70, 20:200] = 130  # yumuşak alt kenar satırı (zemine biraz daha yakın)
    box = (18.0, 36.0, 204.0, 76.0)
    erase(arr, box, analyse_background(arr, box, S), (0, 0, 0), satellites=True)
    assert int(arr[30:80, 10:210].min()) == 255
