"""Hücre bazlı tablo çevirisi: hücre ayrıştırma, bütünlük, çizgi korunumu, sığdırma."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from techbook_tr.ingestion import PyMuPDFBackend
from techbook_tr.reconstruction import translate_pdf
from techbook_tr.reconstruction.redact import drawings_signature
from techbook_tr.schemas import BlockKind, DocumentIR, TranslationUnit
from techbook_tr.translation import FakeTranslator
from tests.fixtures.table_book import ROWS, TableManifest, build_table_pdf


@pytest.fixture(scope="module")
def table_book(tmp_path_factory: pytest.TempPathFactory) -> TableManifest:
    return build_table_pdf(tmp_path_factory.mktemp("tables") / "table_book.pdf")


@pytest.fixture(scope="module")
def ir(table_book: TableManifest) -> DocumentIR:
    return PyMuPDFBackend().analyze(table_book.path)


def cells(ir: DocumentIR, page: int = 0):
    return [b for b in ir.pages[page].blocks if b.kind is BlockKind.TABLE_CELL]


def test_language_cells_become_cell_blocks(ir: DocumentIR, table_book: TableManifest) -> None:
    texts = {c.source_text for c in cells(ir)}
    for h in ("Component", "Part No.", "Rating", "Description"):
        assert h in texts
    for row in ROWS:
        assert row[0] in texts and row[3] in texts
    assert all(c.translatable and c.table_cell is not None for c in cells(ir))
    assert {c.table_cell.table_id for c in cells(ir)} == {"p0000-t01"}


def test_code_and_number_cells_stay_protected(ir: DocumentIR) -> None:
    protected = [b for b in ir.pages[0].blocks if b.kind is BlockKind.TABLE]
    assert protected and not any(b.translatable for b in protected)
    text = " ".join(b.source_text for b in protected)
    for code in ("1N4002", "1A @ 100V", "±0.05", "2½", "C4", "H1", "0.35–0.39"):
        assert code in text
    assert not any(c.source_text in ("1N4002", "R1", "C4", "H1") for c in cells(ir))


def test_cell_blocks_ordered_row_major_and_inside_cells(ir: DocumentIR) -> None:
    cs = cells(ir)
    keys = [(c.table_cell.row, c.table_cell.col) for c in cs]
    assert keys == sorted(keys)
    for c in cs:
        assert c.table_cell.cell_bbox.contains(c.bbox, tol=0.01)
        assert c.bands == [c.bbox]
    orders = [c.reading_order for c in cs]
    assert orders == list(range(orders[0], orders[0] + len(cs)))


def test_rotated_table_is_not_translated(ir: DocumentIR) -> None:
    assert not cells(ir, 1)
    assert not any(b.translatable for b in ir.pages[1].blocks)


def test_no_translate_tables_keeps_whole_table(table_book: TableManifest) -> None:
    off = PyMuPDFBackend(translate_tables=False).analyze(table_book.path)
    assert not cells(off)
    assert any(b.kind is BlockKind.TABLE and "Rectifier diode" in b.source_text
               for b in off.pages[0].blocks)


def _fake(u: TranslationUnit) -> str:
    return f"TR {u.masked_text}"


def test_translation_keeps_lines_fills_and_codes(table_book: TableManifest, tmp_path: Path) -> None:
    out = tmp_path / "out.pdf"
    tr = FakeTranslator(fn=_fake)
    s = translate_pdf(table_book.path, out, translator=tr, domains=["electronics"], pages=[0],
                      work_dir=tmp_path / "w")
    with pymupdf.open(table_book.path) as src, pymupdf.open(out) as dst:
        # çizgiler, kenarlıklar ve hücre dolguları değişmez
        assert drawings_signature(src[0]) == drawings_signature(dst[0])
        text = dst[0].get_text()
        for row in ROWS:
            assert f"TR {row[0]}" in text
            assert row[1] in text and row[2] in text  # kod/sayı hücreleri yerinde
        assert "TR Component" in text
        # çevrilen metin kendi hücresinin içinde basılır
        words = dst[0].get_text("words")
    ir = PyMuPDFBackend().analyze(table_book.path)
    for c in cells(ir):
        cb = c.table_cell.cell_bbox
        inside = [w for w in words if cb.x0 - 0.5 <= (w[0] + w[2]) / 2 <= cb.x1 + 0.5
                  and cb.y0 - 0.5 <= (w[1] + w[3]) / 2 <= cb.y1 + 0.5]
        assert any(w[4] == "TR" for w in inside), c.source_text
    assert s.failed == 0
    assert s.translated == sum(1 for b in ir.pages[0].blocks if b.translatable)
    assert not [i for p in s.qa.pages for i in p.issues if i.code.value in ("overflow", "overlap")]


def test_table_cells_go_to_one_batch(table_book: TableManifest, tmp_path: Path) -> None:
    tr = FakeTranslator(fn=_fake)
    translate_pdf(table_book.path, tmp_path / "o.pdf", translator=tr, domains=["electronics"],
                  pages=[0], work_dir=tmp_path / "w")
    tbl_batches = [req.batch for req in tr.batch_calls
                   if any(u.group_id == "p0000-t01" for u in req.batch.units)]
    assert len(tbl_batches) == 1
    first = tbl_batches[0]
    assert sum(1 for u in first.units if u.group_id == "p0000-t01") == len(cells(
        PyMuPDFBackend().analyze(table_book.path)))


def test_table_cell_overflow_is_reported(table_book: TableManifest, tmp_path: Path) -> None:
    long = "Çokuzunbiraçıklama" * 3  # tek kelime, < 60 karakter: etiket-taşması kapısına takılmaz
    tr = FakeTranslator(fn=lambda u: long if u.source_text == "Resistor" else _fake(u),
                        repair_fn=lambda u, prev, fixes: long if u.source_text == "Resistor" else prev)
    s = translate_pdf(table_book.path, tmp_path / "o.pdf", translator=tr, domains=["electronics"],
                      pages=[0], work_dir=tmp_path / "w")
    codes = {i.code.value for p in s.qa.pages for i in p.issues}
    assert codes & {"overflow", "overlap", "min_font_reached"}
    with pymupdf.open(table_book.path) as src, pymupdf.open(s.out) as dst:
        assert drawings_signature(src[0]) == drawings_signature(dst[0])
