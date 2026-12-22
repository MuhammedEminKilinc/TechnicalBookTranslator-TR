"""Sentetik kitap: ingestion → maskeleme → tohum sözlük → çeviri motoru (FakeTranslator)."""

from __future__ import annotations

from pathlib import Path

import pytest

from techbook_tr.config import default_profiles
from techbook_tr.glossary import load_seeds
from techbook_tr.ingestion import PyMuPDFBackend
from techbook_tr.protection import mask_document
from techbook_tr.schemas import DocumentIR, TranslationUnit
from techbook_tr.schemas.glossary import Glossary
from techbook_tr.schemas.translation import TranslationStatus
from techbook_tr.translation import FakeTranslator, TranslationEngine, load_needs_review
from tests.fixtures.sample_book import SampleManifest


@pytest.fixture(scope="module")
def ir(sample_book: SampleManifest) -> DocumentIR:
    return PyMuPDFBackend().analyze(sample_book.path)


@pytest.fixture(scope="module")
def units(ir: DocumentIR) -> list[TranslationUnit]:
    return mask_document(ir)


@pytest.fixture(scope="module")
def seed() -> Glossary:
    return load_seeds(["electrical", "mechanical"])


def glossary_aware(g: Glossary) -> FakeTranslator:
    """Birimin aktif terimlerinin hedeflerini çeviriye ekleyen sahte çevirmen."""

    def fn(u: TranslationUnit) -> str:
        targets = [e.target or e.source for s in u.active_terms if (e := g.lookup(s))]
        return f"TR: {u.masked_text}" + (f" ({', '.join(targets)})" if targets else "")

    return FakeTranslator(fn=fn)


def make_engine(fake: FakeTranslator, g: Glossary) -> TranslationEngine:
    return TranslationEngine(fake, glossary=g, profile=default_profiles()["local"])


def test_sample_book_translates_all_units(units: list[TranslationUnit], seed: Glossary) -> None:
    fake = glossary_aware(seed)
    out = make_engine(fake, seed).translate_units_sync(units)
    assert len(out.results) == len(units) and not out.review_items
    assert all(r.status is TranslationStatus.OK for r in out.results)
    assert all(b.batch.word_count <= 600 or len(b.batch.units) == 1 for b in fake.batch_calls)
    # pakete yalnızca o pakette geçen terimler girer
    for call in fake.batch_calls:
        text = " ".join(u.masked_text.casefold() for u in call.batch.units)
        assert all(e.source.casefold().split()[0][:4] in text for e in call.terms)


def test_sample_book_fail_closed_review(units: list[TranslationUnit], seed: Glossary,
                                        ir: DocumentIR, tmp_path: Path) -> None:
    target = next(u for u in units if "<" in u.masked_text and "_0" in u.masked_text)

    def drop_placeholders(u: TranslationUnit) -> str:
        return "TR: eksik" if u.id == target.id else glossary_aware(seed).fn(u)

    fake = FakeTranslator(fn=drop_placeholders, repair_fn=lambda u, p, f: "TR: yine eksik")
    out = make_engine(fake, seed).translate_units_sync(units)
    failed = [r for r in out.results if r.status is TranslationStatus.FAILED]
    assert [r.unit_id for r in failed] == [target.id] and failed[0].translation == target.source_text
    path = tmp_path / "needs_review.json"
    out.write_review(path, ir.source_sha256)
    rf = load_needs_review(path)
    assert rf.document_sha256 == ir.source_sha256 and [i.unit_id for i in rf.items] == [target.id]
