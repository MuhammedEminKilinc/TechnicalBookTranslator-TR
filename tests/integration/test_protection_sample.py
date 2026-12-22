"""Sentetik kitap IR'si üzerinde maskeleme: span rolleri, stil etiketleri, geri dönüş."""

from __future__ import annotations

import re

import pytest

from techbook_tr.ingestion import PyMuPDFBackend
from techbook_tr.protection import IntegrityValidator, mask_block, mask_document, unmask
from techbook_tr.schemas import BlockKind, DocumentIR, PlaceholderKind, TranslationUnit
from tests.fixtures.sample_book import SampleManifest


@pytest.fixture(scope="module")
def ir(sample_book: SampleManifest) -> DocumentIR:
    return PyMuPDFBackend().analyze(sample_book.path)


@pytest.fixture(scope="module")
def units(ir: DocumentIR) -> list[TranslationUnit]:
    return mask_document(ir, unique_tokens=False)


def by_text(units: list[TranslationUnit], needle: str) -> TranslationUnit:
    return next(u for u in units if needle in u.source_text)


def test_only_translatable_blocks_masked(ir: DocumentIR, units: list[TranslationUnit]) -> None:
    ids = {u.id for u in units}
    for b in ir.iter_blocks_in_reading_order():
        if not b.translatable:
            assert b.id not in ids
            assert mask_block(b) is None


def test_roundtrip_reproduces_source(units: list[TranslationUnit]) -> None:
    v = IntegrityValidator()
    for u in units:
        back = unmask(u.masked_text, u.placeholders, translate_refs=False, keep_style_tags=False)
        assert re.sub(r"\s+", " ", back).strip() == re.sub(r"\s+", " ", u.source_text).strip(), u.id
        assert v.check(u, u.masked_text).ok, u.id


def test_inline_code_span_is_code_placeholder(units: list[TranslationUnit], sample_book: SampleManifest) -> None:
    u = by_text(units, sample_book.inline_code)
    codes = [p for p in u.placeholders if p.kind is PlaceholderKind.CODE]
    assert [p.original for p in codes] == [sample_book.inline_code]
    assert codes[0].span_font is not None and codes[0].span_font.is_monospace


def test_caption_label_is_ref_and_bold(units: list[TranslationUnit], sample_book: SampleManifest) -> None:
    u = by_text(units, sample_book.caption_text)
    assert u.masked_text.startswith("<b><REF_001></b> ")
    assert u.placeholders[0].original == sample_book.caption_label
    assert unmask(u.masked_text, u.placeholders).startswith("<b>ŞEKİL 1-7</b>")


def test_italic_word_tagged(units: list[TranslationUnit], sample_book: SampleManifest) -> None:
    u = by_text(units, "Figure 1-7 shows")
    assert f"<i>{sample_book.italic_word}</i>" in u.masked_text
    assert u.masked_text.startswith("<REF_001> shows")


def test_verbal_equation_symbols_and_running_header(units: list[TranslationUnit]) -> None:
    u = by_text(units, "Torque = Force")
    assert u.masked_text == "Torque <SYM_001> Force <SYM_002> Radius"
    eq = by_text(units, "Percent slip = (1200")
    assert eq.masked_text.startswith("Percent slip <SYM_001> (1200 <SYM_002> 1140) <SYM_003> (1200)")
    hdr = by_text(units, "THE DC SHUNT MOTOR")
    assert unmask(hdr.masked_text, hdr.placeholders) == "ÜNİTE 1 THE DC SHUNT MOTOR"


def test_url_in_wrap_paragraph(units: list[TranslationUnit], sample_book: SampleManifest) -> None:
    u = by_text(units, sample_book.url)
    assert sample_book.url in [p.original for p in u.placeholders if p.kind is PlaceholderKind.URL]


def test_index_entries_keep_numbers_visible(ir: DocumentIR) -> None:
    # Dizin sayfa numaraları yer tutucuya girmez; sayısal denetim onları korur
    for b in ir.pages[4].blocks:
        if b.kind is BlockKind.INDEX_ENTRY:
            u = mask_block(b)
            assert u is not None
            assert not [p for p in u.placeholders if p.kind is PlaceholderKind.UNIT], u.masked_text


def test_document_tokens_are_unique_across_units(ir: DocumentIR) -> None:
    units = mask_document(ir)
    seen: dict[str, str] = {}
    for u in units:
        for p in u.placeholders:
            assert p.token not in seen, (p.token, u.id, seen.get(p.token))
            seen[p.token] = u.id
    assert any(p.token != f"<{p.kind.value}_001>" for u in units for p in u.placeholders)
