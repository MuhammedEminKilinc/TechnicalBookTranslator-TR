"""OCR hattının saf birimleri: XY-cut, satır birleştirme, mürekkep ölçümü, kapatma kutuları."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from techbook_tr.ingestion.ocr_backend import (
    RawOcrLine,
    ink_color,
    is_mathy,
    measure_ink,
    merge_rows,
    norm_label,
    normalize_rapidocr,
)
from techbook_tr.ingestion.xycut import xy_cut
from techbook_tr.reconstruction.scanned import clip_away, paper_color
from techbook_tr.schemas import BBox


def bb(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1)


def test_xy_cut_title_then_two_columns_with_aligned_gaps() -> None:
    boxes = [
        bb(260, 100, 460, 200),  # 0 sağ üst
        bb(40, 40, 460, 60),  # 1 tam genişlik başlık
        bb(40, 210, 240, 300),  # 2 sol alt (boşluk sağdakiyle aynı hizada)
        bb(40, 100, 240, 200),  # 3 sol üst
        bb(260, 210, 460, 300),  # 4 sağ alt
    ]
    order, column = xy_cut(boxes)
    assert order == [1, 3, 2, 0, 4]
    assert column[3] == column[2] == 0 and column[0] == column[4] == 1


def test_xy_cut_full_width_figure_breaks_flow() -> None:
    boxes = [bb(40, 100, 240, 200), bb(260, 100, 460, 200), bb(40, 220, 460, 300),
             bb(40, 320, 240, 400), bb(260, 320, 460, 400)]
    order, _ = xy_cut(boxes)
    assert order == [0, 1, 2, 3, 4]


def test_merge_rows_joins_same_line_but_not_across_gutter() -> None:
    raw = [RawOcrLine((120, 10, 200, 30), "world", 0.9), RawOcrLine((10, 11, 110, 31), "hello", 0.8),
           RawOcrLine((400, 10, 500, 30), "other column", 0.9),
           RawOcrLine((10, 40, 100, 60), "next", 0.95)]
    rows = merge_rows(raw)
    texts = [r.text for r in rows]
    assert "hello world" in texts and "other column" in texts and "next" in texts
    hw = next(r for r in rows if r.text == "hello world")
    assert hw.box == (10, 10, 200, 31) and hw.score == 0.8


def test_normalize_both_rapidocr_shapes() -> None:
    poly = [[1, 2], [11, 2], [11, 8], [1, 8]]
    legacy = ([[poly, "Text", 0.9]], [0.1, 0.2])
    v3 = SimpleNamespace(boxes=np.array([poly]), txts=("Text",), scores=(0.9,))
    for res in (legacy, v3):
        out = normalize_rapidocr(res)
        assert out == [RawOcrLine((1.0, 2.0, 11.0, 8.0), "Text", 0.9)]
    assert normalize_rapidocr((None, None)) == []
    assert normalize_rapidocr(SimpleNamespace(boxes=None)) == []


def test_labels_and_mathy() -> None:
    assert norm_label("plain text") == "plain_text" and norm_label("Figure-Caption") == "figure_caption"
    assert is_mathy("dV/dt = -V/RC", 0.9, 0.5)
    assert is_mathy("Some text", 0.3, 0.5)
    assert not is_mathy("I = C dV/dt has some unusual features", 0.9, 0.5)
    assert not is_mathy("1.33.", 0.95, 0.5)  # cümle sonu parçası


def _line_img(color: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    img = np.full((60, 200, 3), 245, dtype=np.uint8)
    img[5:9, :] = color  # üst komşu satırın alt uzantısı
    img[20:50, 10:20] = color  # uzun harf (ascender → taban)
    img[30:50, 30:190] = color  # x-yüksekliği gövdesi
    img[50:56, 40:45] = color  # alt uzantı
    return img


def test_measure_ink_ignores_neighbour_line() -> None:
    m = measure_ink(_line_img())
    assert m is not None
    assert m.top == 20 and m.baseline == 50 and m.bottom == 56
    assert (m.x0, m.x1) == (10, 190)


def test_ink_color_keeps_colored_heading() -> None:
    assert ink_color(_line_img((30, 30, 30))) == 0
    assert ink_color(_line_img((200, 30, 30))) == (200 << 16) | (30 << 8) | 30


def test_clip_away_keeps_margin_from_protected() -> None:
    r = bb(10, 10, 200, 30)
    fig = bb(150, 0, 300, 100)
    c = clip_away(r, [fig])
    assert c is not None and c.x1 <= fig.x0 - 1.0 and c.x0 == 10
    assert clip_away(bb(160, 10, 200, 30), [fig]) is None
    assert clip_away(r, [bb(0, 100, 10, 200)]) == r


def test_paper_color_from_ring() -> None:
    img = np.full((100, 100, 3), (247, 240, 219), dtype=np.uint8)
    img[40:60, 30:70] = 0  # metin
    img[0:20, 0:100] = 0  # korunan şekil (örneğe girmemeli)
    r, g, b = paper_color(img, bb(30, 40, 70, 60), 1.0, protected=[bb(0, 0, 100, 20)], ring_pt=25)
    assert abs(r * 255 - 247) < 1 and abs(g * 255 - 240) < 1 and abs(b * 255 - 219) < 1


def test_dedupe_regions_keeps_best_of_overlapping() -> None:
    from techbook_tr.ingestion.base import DetectedRegion
    from techbook_tr.ingestion.ocr_backend import dedupe_regions

    cap = DetectedRegion("figure_caption", bb(40, 300, 240, 312), 0.9)
    dup = DetectedRegion("plain_text", bb(39, 299, 241, 313), 0.4)
    other = DetectedRegion("plain_text", bb(40, 320, 240, 400), 0.8)
    out = dedupe_regions([dup, other, cap])
    assert cap in out and other in out and dup not in out


def test_paper_color_matches_noisy_paper_median() -> None:
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(232, 6, (100, 100, 3)), 0, 255).astype(np.uint8)
    img[40:60, 30:70] = 10
    img[25:30, 10:90] = 20  # halkaya giren komşu satır mürekkebi
    r, _, _ = paper_color(img, bb(30, 40, 70, 60), 1.0, ring_pt=20)
    assert abs(r * 255 - 232) < 2  # en parlak yarı (~237) değil, kâğıdın kendisi
