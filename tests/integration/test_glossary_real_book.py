"""Adım 4: gerçek kitap kesitinde terim çıkarımı değişmezleri (LLM'siz).

    TECHBOOK_REAL_BOOK=books/ornek_kitap.pdf pytest tests/integration/test_glossary_real_book.py -v -s
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from techbook_tr.glossary import (
    TermMatcher,
    TermSource,
    build_glossary,
    extract_candidates,
    load_seeds,
    pending_candidates,
)
from techbook_tr.glossary.morph import is_generic
from techbook_tr.ingestion import PyMuPDFBackend
from techbook_tr.schemas import DocumentIR, DomainProfile

REAL = os.environ.get("TECHBOOK_REAL_BOOK")
pytestmark = pytest.mark.skipif(not REAL or not Path(REAL).exists(), reason="TECHBOOK_REAL_BOOK yok")
DOMAINS = ["electrical", "mechanical"]


@pytest.fixture(scope="module")
def ir() -> DocumentIR:
    return PyMuPDFBackend().analyze(Path(REAL or ""))


@pytest.fixture(scope="module")
def text(ir: DocumentIR) -> str:
    return "\n".join(b.source_text for b in ir.iter_blocks_in_reading_order())


def test_candidates_are_clean(ir: DocumentIR) -> None:
    cands = extract_candidates(ir, DOMAINS)
    assert len(cands) >= 20
    print("\nİlk 40 aday:", ", ".join(f"{c.source}({c.frequency})" for c in cands[:40]))
    for c in cands:
        w = c.source.split()
        if TermSource.UNIT not in c.sources:  # birim: "in" (inç) genel kelime listesinde de var
            assert not (len(w) == 1 and is_generic(w[0])), c.source
        assert not re.search(r"\d", c.source), c.source


def test_known_trouble_terms_are_covered(ir: DocumentIR, text: str) -> None:
    """Bozulmaya açık kısa terimler (ft, pulley, slip) kitapta geçiyorsa sözlükte olmalı."""
    cands = extract_candidates(ir, DOMAINS)
    g = build_glossary(cands, DomainProfile(domain="electrical", rule_profiles=DOMAINS),
                       seed=load_seeds(DOMAINS))
    keys = {c.source for c in cands} | {e.source for e in g.entries}
    for term, rx in {"ft": r"\bft\b", "pulley": r"\bpulleys?\b", "slip": r"\bslip\b"}.items():
        if re.search(rx, text, re.IGNORECASE):
            assert term in keys, term
    print(f"\nsözlük: {len(g.entries)} terim, karşılıksız aday: {len(pending_candidates(cands, g))}")


def test_matcher_finds_seed_terms_in_book(ir: DocumentIR, text: str) -> None:
    g = load_seeds(DOMAINS)
    found = TermMatcher(g).find(text)
    print("\nkitapta geçen tohum terimler:", ", ".join(e.source for e in found))
    assert found
