"""Tablo hücresi çevirisi: seçici kural, hizalama, paketleme, şema."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from techbook_tr.config import Settings
from techbook_tr.ingestion.block_typing import LineInfo
from techbook_tr.ingestion.tables import cell_box, detect_align, is_natural_language
from techbook_tr.protection import mask_text
from techbook_tr.schemas import (
    BBox,
    BlockKind,
    FontInfo,
    LayoutBlock,
    TableCellInfo,
    TextLine,
    TextSpan,
)
from techbook_tr.translation.segmenter import make_batches


@pytest.mark.parametrize("text", [
    "", "  ", "1N4002", "1pA@20V", "A1", "±0.05", "2½", "0.35–0.39", "5 kΩ", "10 µF", "R1",
    "1A @ 100V", "Min A", "mm", "RPM", "N/A", "100", "Ø12",
])
def test_non_language_cells_are_kept(text: str) -> None:
    assert not is_natural_language(text)
    assert not is_natural_language(text, is_header=True)


@pytest.mark.parametrize("text", [
    "Resistor", "Rectifier diode", "Limits the current through the LED", "Part No.",
    "Rated voltage (V)",
])
def test_language_cells_are_translated(text: str) -> None:
    assert is_natural_language(text)


def test_caps_word_only_counts_in_headers() -> None:
    assert is_natural_language("VOLTAGE", is_header=True)
    assert not is_natural_language("VOLTAGE")
    assert not is_natural_language("NEMA 17")


def _line(x0: float, x1: float, y0: float = 10.0) -> LineInfo:
    font = FontInfo(name="Helvetica", size=8)
    box = BBox(x0=x0, y0=y0, x1=x1, y1=y0 + 9)
    span = TextSpan(text="x", bbox=box, font=font, origin=(x0, y0 + 7))
    return LineInfo(TextLine(bbox=box, spans=[span]), BlockKind.TABLE)


def test_align_detection() -> None:
    cell = BBox(x0=100, y0=0, x1=200, y1=30)
    assert detect_align([_line(104, 150)], cell) == "left"
    assert detect_align([_line(130, 170)], cell) == "center"
    assert detect_align([_line(150, 196)], cell) == "right"


def test_cell_box_is_inside_cell() -> None:
    cell = BBox(x0=10, y0=10, x1=50, y1=30)
    box = cell_box(cell)
    assert cell.contains(box, tol=0) and box.width < cell.width and box.height < cell.height
    tiny = cell_box(BBox(x0=0, y0=0, x1=2, y1=2))
    assert tiny.width > 0 and tiny.height > 0


def test_cell_box_keeps_original_left_margin() -> None:
    cell = BBox(x0=100, y0=0, x1=200, y1=30)
    box = cell_box(cell, [_line(104, 150)], "left")
    assert box.x0 == pytest.approx(104) and box.x1 == pytest.approx(196)


def test_table_cell_block_requires_info() -> None:
    box = BBox(x0=0, y0=0, x1=50, y1=10)
    info = TableCellInfo(table_id="p0000-t01", row=0, col=0, cell_bbox=box)
    LayoutBlock(id="p0000-b0001", page_index=0, kind=BlockKind.TABLE_CELL, bbox=box,
                reading_order=0, table_cell=info)
    with pytest.raises(ValidationError):
        LayoutBlock(id="p0000-b0001", page_index=0, kind=BlockKind.TABLE_CELL, bbox=box,
                    reading_order=0)
    with pytest.raises(ValidationError):
        LayoutBlock(id="p0000-b0001", page_index=0, kind=BlockKind.PARAGRAPH, bbox=box,
                    reading_order=0, table_cell=info)


def _unit(n: int, words: int, group: str | None):
    u = mask_text(" ".join(["word"] * words), unit_id=f"u{n}")
    return u.model_copy(update={"group_id": group})


def test_table_cells_stay_in_one_batch() -> None:
    units = [_unit(0, 300, None), *[_unit(i, 40, "t1") for i in range(1, 11)], _unit(11, 30, None)]
    batches = make_batches(units, min_words=400, max_words=600)
    owner = {u.id: b.id for b in batches for u in b.units}
    assert len({owner[f"u{i}"] for i in range(1, 11)}) == 1  # 300+400 > 600: tablo yeni pakette
    assert owner["u0"] != owner["u1"]


def test_group_larger_than_double_cap_is_split() -> None:
    units = [_unit(i, 100, "big") for i in range(20)]
    assert len(make_batches(units, min_words=400, max_words=600)) >= 2


def test_translate_tables_setting_default_on() -> None:
    assert Settings().layout.translate_tables is True
