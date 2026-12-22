"""media/: etiket süzme, düz/dokulu silme, sığdırma, ayarlar ve CLI/web bayrakları."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from techbook_tr.config import MediaSettings, Settings
from techbook_tr.domains.rules import get_ruleset
from techbook_tr.ingestion.ocr_backend import RawOcrLine
from techbook_tr.media.detector import group_lines, is_translatable_label
from techbook_tr.media.inpaint import (
    analyse_background,
    draw_text,
    erase,
    plan_text,
    region_free,
    sample_ink,
    side_busy,
)
from tests.fixtures.media_book import FONT

RULES = get_ruleset(("electrical",))
S = MediaSettings()


def ok(text: str, box=(0.0, 0.0, 200.0, 30.0), score: float = 0.95) -> bool:
    return is_translatable_label(text, box, score, RULES, S)


@pytest.mark.parametrize("text", ["COOLING FAN", "POWER SUPPLY", "INPUT SIGNAL", "Carbon brush",
                                  "Cooling fan 12V"])
def test_natural_language_labels_are_translated(text: str) -> None:
    assert ok(text)


@pytest.mark.parametrize("text", ["R1", "C4", "A1", "F1", "VCC", "GND", "10k", "12V", "±0.05",
                                  "Ø12", "OK", "A", "4.7 kΩ", "© ACME 2014", "(c) 2014 ACME",
                                  "PWM", "123"])
def test_codes_values_and_copyright_stay_untouched(text: str) -> None:
    assert not ok(text)


def test_vertical_low_score_and_noise_are_skipped() -> None:
    assert not ok("SIDE VIEW", box=(0, 0, 40, 280))  # dikey yazı: h > 2·w
    assert not ok("COOLING FAN", score=0.69)
    assert ok("COOLING FAN", score=0.70)
    assert not ok("-- / --")


def test_group_lines_merges_stacked_aligned_lines_only() -> None:
    a = RawOcrLine((10, 10, 110, 30), "POWER", 0.9)
    b = RawOcrLine((10, 34, 130, 54), "SUPPLY", 0.9)
    far = RawOcrLine((10, 200, 100, 220), "MOTOR", 0.9)
    groups = group_lines([far, b, a])
    assert sorted(len(g) for g in groups) == [1, 2]
    assert [ln.text for ln in next(g for g in groups if len(g) == 2)] == ["POWER", "SUPPLY"]


def _canvas(bg=(255, 255, 255), textured: bool = False) -> np.ndarray:
    rng = np.random.default_rng(1)
    arr = np.full((200, 400, 3), bg, dtype=np.uint8)
    if textured:
        arr = np.clip(arr.astype(int) + rng.normal(0, 9, arr.shape), 0, 255).astype(np.uint8)
    return arr


def _write(arr: np.ndarray, text: str, xy=(20, 80), size=30, fill=(10, 10, 10)) -> np.ndarray:
    pil = Image.fromarray(arr)
    ImageDraw.Draw(pil).text(xy, text, font=ImageFont.truetype(str(FONT), size), fill=fill)
    return np.asarray(pil).copy()


BOX = (18.0, 78.0, 230.0, 118.0)


def test_flat_background_is_filled_with_edge_color() -> None:
    arr = _write(_canvas(bg=(240, 230, 200)), "COOLING FAN")
    bg = analyse_background(arr, BOX, S)
    assert bg.flat and bg.color == (240, 230, 200)
    erase(arr, BOX, bg, sample_ink(arr, BOX, bg.color))
    assert (arr[82:114, 22:226] == np.array((240, 230, 200))).all()


def test_flat_fill_does_not_touch_pixels_outside_box() -> None:
    arr = _write(_canvas(), "COOLING FAN")
    arr[60:62, :] = (0, 0, 200)  # devre çizgisi kutunun üstünde
    before = arr.copy()
    bg0 = analyse_background(arr, BOX, S)
    erase(arr, BOX, bg0, sample_ink(arr, BOX, bg0.color))
    assert (arr[:70] == before[:70]).all() and (arr[130:] == before[130:]).all()


def test_textured_background_is_inpainted_not_flat_filled() -> None:
    arr = _write(_canvas(bg=(200, 200, 200), textured=True), "COOLING FAN")
    bg = analyse_background(arr, BOX, S)
    assert not bg.flat
    erase(arr, BOX, bg, sample_ink(arr, BOX, bg.color))
    region = arr[80:116, 20:228].astype(int)
    assert abs(region.mean() - 200) < 6 and region.std() < 20  # metin pikselleri kalmadı
    assert region.min() > 120  # koyu (≈10) mürekkep yok


def test_ink_color_sampled_from_text_pixels() -> None:
    arr = _write(_canvas(), "COOLING FAN", fill=(180, 20, 20))
    ink = sample_ink(arr, BOX, (255, 255, 255))
    assert ink[0] > 150 and ink[1] < 80 and ink[2] < 80


def test_plan_text_fits_and_shrinks_long_turkish() -> None:
    box = [(20.0, 80.0, 160.0, 112.0)]
    plan = plan_text("GÜÇ KAYNAĞI", box, "left", FONT, (400, 200), S)
    assert plan is not None and plan.lines == ["GÜÇ KAYNAĞI"]
    longer = plan_text("YÜKSEK GERİLİM GÜÇ KAYNAĞI ÜNİTESİ", box, "left", FONT, (400, 200), S)
    assert longer is not None and longer.size_px < plan.size_px and len(longer.lines) <= 2
    assert plan_text("ÇOK UZUN BİR AÇIKLAMA " * 8, box, "left", FONT, (400, 200), S) is None


def test_plan_text_stays_inside_image() -> None:
    plan = plan_text("SOĞUTMA FANI", [(330.0, 10.0, 395.0, 40.0)], "left", FONT, (400, 200), S)
    assert plan is None or plan.box[2] <= 400


def test_drawn_turkish_glyphs_are_visible() -> None:
    arr = _canvas()
    plan = plan_text("ÇİĞ ŞÖÜ", [(20.0, 80.0, 220.0, 112.0)], "left", FONT, (400, 200), S)
    assert plan is not None
    pil = Image.fromarray(arr)
    draw_text(pil, plan, (0, 0, 0), (255, 255, 255))
    assert (np.asarray(pil) < 100).any()


def test_low_contrast_ink_falls_back_to_readable_color() -> None:
    arr = _canvas(bg=(250, 250, 250))
    plan = plan_text("FAN", [(20.0, 80.0, 120.0, 112.0)], "left", FONT, (400, 200), S)
    assert plan is not None
    pil = Image.fromarray(arr)
    draw_text(pil, plan, (252, 252, 252), (250, 250, 250))
    assert (np.asarray(pil) < 80).any()


def test_settings_default_off_and_env() -> None:
    assert Settings().media.translate_images is False
    assert Settings(media={"translate_images": True}).media.min_score == 0.70


def test_erase_leaves_non_ink_content_inside_box_untouched() -> None:
    arr = _write(_canvas(), "COOLING FAN")
    arr[100:118, 120:226] = (150, 150, 150)  # kutuya taşan gri plaka (fotoğraf parçası)
    bg = analyse_background(arr, BOX, S)
    erase(arr, BOX, bg, (10, 10, 10))
    assert (arr[104:116, 150:220] == 150).all()
    assert (arr[80:98, 20:120] > 240).all()  # metin silindi


def test_ink_color_is_dark_core_not_antialiased_gray() -> None:
    arr = _write(_canvas(), "COOLING FAN", fill=(0, 0, 0))
    assert sum(sample_ink(arr, BOX, (255, 255, 255))) < 120


def test_plan_text_refuses_to_overlap_arrows() -> None:
    arr = _canvas()
    arr[90:93, 175:300] = (0, 0, 0)  # ok çizgisi yazının hemen sağında
    box = (20.0, 80.0, 170.0, 112.0)
    bgc = (255, 255, 255)
    free = lambda b: region_free(arr, b, [(box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3)], bgc)
    shrunk = plan_text("SOĞUTMA FANI", [box], "left", FONT, (400, 200), S, free=free)
    assert shrunk is not None and shrunk.box[2] <= 175  # ok çizgisine binmeden küçülür
    unconstrained = plan_text("SOĞUTMA FANI", [box], "left", FONT, (400, 200), S)
    assert unconstrained is not None and shrunk.size_px < unconstrained.size_px
    assert plan_text("FAN", [box], "left", FONT, (400, 200), S, free=free) is not None


def test_side_busy_detects_arrow_side_and_right_alignment() -> None:
    arr = _canvas()
    arr[90:93, 176:300] = (0, 0, 0)
    left, right = side_busy(arr, (20.0, 80.0, 170.0, 112.0), (255, 255, 255))
    assert right and not left
    plan = plan_text("FAN", [(20.0, 80.0, 170.0, 112.0)], "right", FONT, (400, 200), S)
    assert plan is not None and plan.box[2] == pytest.approx(170, abs=1)


def test_glued_long_caps_token_is_not_trusted() -> None:
    assert not ok("BAKELITECAM") and not ok("COILSPRING")
    assert ok("BAKELITE CAM")


def test_circumflex_turkish_letters_pass_the_character_filter() -> None:
    from techbook_tr.media.apply import TR_TEXT

    assert TR_TEXT.fullmatch("DRENAJ TAPASI RÜZGÂR") and not TR_TEXT.fullmatch("KIVIŁCIM")
