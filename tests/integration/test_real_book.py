"""Gerçek kitap kesiti üzerinde değişmezler (invariant) testi.

Telif nedeniyle kitap repoda değildir. Çalıştırmak için:
    TECHBOOK_REAL_BOOK=books/ornek_kitap.pdf pytest tests/integration/test_real_book.py -v
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from techbook_tr.ingestion import PyMuPDFBackend
from techbook_tr.schemas import BlockKind, DocumentIR

REAL = os.environ.get("TECHBOOK_REAL_BOOK")
pytestmark = pytest.mark.skipif(not REAL or not Path(REAL).exists(), reason="TECHBOOK_REAL_BOOK yok")


@pytest.fixture(scope="module")
def ir() -> DocumentIR:
    return PyMuPDFBackend().analyze(Path(REAL or ""))


def test_every_page_has_blocks_in_order(ir: DocumentIR) -> None:
    for p in ir.pages:
        assert p.blocks, f"sayfa {p.index} boş"
        assert [b.reading_order for b in p.blocks] == list(range(len(p.blocks)))


def test_bands_never_enter_figures(ir: DocumentIR) -> None:
    for p in ir.pages:
        for b in p.blocks:
            for band in b.line_bands:
                for f in p.figure_regions:
                    if f.contains(b.bbox):
                        continue
                    # Satırın kendisi şekle değiyorsa (ör. rozet içindeki başlık) bant da değebilir
                    if any(ln.bbox.intersects(f.expand(-2)) for ln in b.lines):
                        continue
                    assert not band.intersects(f.expand(-2)), (b.id, band, f)


def test_page_numbers_not_translatable(ir: DocumentIR) -> None:
    for p in ir.pages:
        for b in p.blocks:
            if b.kind is BlockKind.PAGE_NUMBER:
                assert not b.translatable


def test_most_text_is_translatable_prose(ir: DocumentIR) -> None:
    chars = {True: 0, False: 0}
    for b in ir.iter_blocks_in_reading_order():
        chars[b.translatable] += sum(len(ln.text) for ln in b.lines)
    assert chars[True] > chars[False], chars


def test_print_summary(ir: DocumentIR, capsys: pytest.CaptureFixture[str]) -> None:
    """İnceleme için: -s ile çalıştırıldığında sayfa başına blok türü özetini basar."""
    for p in ir.pages:
        kinds: dict[str, int] = {}
        for b in p.blocks:
            kinds[b.kind.value] = kinds.get(b.kind.value, 0) + 1
        print(f"sayfa {p.index}: sütun={p.columns} şekil={len(p.figure_regions)} {kinds}")
