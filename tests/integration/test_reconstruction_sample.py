"""Sentetik 6 sayfalık kitap: çeviri (FakeTranslator, 0 LLM) → tek/çift dilli PDF değişmezleri."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from typer.testing import CliRunner

from techbook_tr.cli import app
from techbook_tr.glossary import load_seeds
from techbook_tr.reconstruction import TranslateSummary, translate_pdf
from techbook_tr.reconstruction.redact import drawings_signature
from techbook_tr.schemas import TranslationUnit
from techbook_tr.schemas.glossary import Glossary
from techbook_tr.schemas.qa import IssueCode
from techbook_tr.translation import FakeTranslator
from tests.fixtures.sample_book import SampleManifest

DOMAINS = ["electrical", "electronics", "mechanical", "programming"]


def fake_for(g: Glossary) -> FakeTranslator:
    def fn(u: TranslationUnit) -> str:
        targets = [e.target or e.source for s in u.active_terms if (e := g.lookup(s))]
        return f"ÇEVİRİ: {u.masked_text}" + (f" ({', '.join(targets)})" if targets else "")

    return FakeTranslator(fn=fn)


@pytest.fixture(scope="module")
def run(sample_book: SampleManifest, tmp_path_factory: pytest.TempPathFactory
        ) -> TranslateSummary:
    out = tmp_path_factory.mktemp("recon") / "out.pdf"
    g = load_seeds(DOMAINS)
    return translate_pdf(sample_book.path, out, translator=fake_for(g), domains=DOMAINS, glossary=g,
                         review_path=out.with_suffix(".review.json"))


@pytest.fixture(scope="module")
def out_doc(run: TranslateSummary) -> pymupdf.Document:
    return pymupdf.open(run.out)


@pytest.fixture(scope="module")
def src_doc(sample_book: SampleManifest) -> pymupdf.Document:
    return pymupdf.open(sample_book.path)


def text_of(doc: pymupdf.Document) -> str:
    return "\n".join(p.get_text() for p in doc)


def test_all_units_translated(run: TranslateSummary, out_doc: pymupdf.Document) -> None:
    assert run.failed == 0 and run.translated == run.units > 0
    assert out_doc.page_count == 6
    assert "ÇEVİRİ:" in text_of(out_doc)


def test_vector_graphics_unchanged(src_doc: pymupdf.Document, out_doc: pymupdf.Document) -> None:
    """Başlık şeridi, formül kutusu, şemalar: redaction çizimlere dokunmaz (fill=False)."""
    for i in range(src_doc.page_count):
        assert drawings_signature(out_doc[i]) == drawings_signature(src_doc[i]), f"sayfa {i + 1}"


def test_band_strip_not_painted_white(src_doc: pymupdf.Document, out_doc: pymupdf.Document) -> None:
    """Ünite şeridinin dolgu rengi render sonrası da aynı (beyaz redaction kutusu yok)."""
    page = 1
    strip = next(d for d in src_doc[page].get_drawings()
                 if d.get("fill") and d["rect"].y0 < 5 and d["rect"].width > 300)
    r = strip["rect"]
    pt = pymupdf.Rect(r.x0 + 2, r.y0 + 2, r.x0 + 6, r.y0 + 6)
    a = src_doc[page].get_pixmap(clip=pt).pixel(1, 1)
    b = out_doc[page].get_pixmap(clip=pt).pixel(1, 1)
    assert a == b and a != (255, 255, 255)


def test_protected_text_survives(out_doc: pymupdf.Document, sample_book: SampleManifest) -> None:
    txt = text_of(out_doc)
    for s in [sample_book.copyright_text, sample_book.vertical_text, sample_book.display_formula,
              sample_book.greek_formula, *sample_book.terminal_codes, *sample_book.component_labels]:
        assert s in txt, s
    for line in [*sample_book.code_lines, *sample_book.hl_code_lines]:
        assert line.strip() in txt, line
    # sayfa numaraları yerinde
    for i, n in enumerate(sample_book.page_numbers):
        assert n in out_doc[i].get_text().split()


def test_original_body_text_removed(out_doc: pymupdf.Document, sample_book: SampleManifest) -> None:
    p2 = out_doc[1].get_text()
    assert "ÇEVİRİ:" in p2
    # Çevrilen paragraf orijinal konumda iki kez basılmaz
    assert p2.count("A shunt motor has its field winding") == 1


def test_turkish_glyphs_and_no_errors(run: TranslateSummary, out_doc: pymupdf.Document) -> None:
    assert "ŞEKİL" in text_of(out_doc) or "Şekil" in text_of(out_doc)
    codes = run.qa.totals
    for bad in (IssueCode.TOFU_GLYPH, IssueCode.GRAPHICS_CHANGED, IssueCode.FIGURE_COLLISION):
        assert bad not in codes, run.qa.issues
    assert run.qa.passed


def test_fonts_embedded_are_bundled(out_doc: pymupdf.Document) -> None:
    names = {f[3] for p in out_doc for f in p.get_fonts()}
    assert any("Noto Serif" in n or "Noto Sans" in n for n in names), names


def test_render_plans_respect_limits(run: TranslateSummary) -> None:
    assert run.qa.totals.get(IssueCode.OVERFLOW, 0) == 0


def test_pages_and_bilingual(sample_book: SampleManifest, tmp_path: Path) -> None:
    g = load_seeds(DOMAINS)
    out = tmp_path / "bi.pdf"
    s = translate_pdf(sample_book.path, out, translator=fake_for(g), domains=DOMAINS, glossary=g,
                      pages=[1, 3], bilingual=True)
    assert s.pages == [1, 3]
    with pymupdf.open(out) as d, pymupdf.open(sample_book.path) as src:
        assert d.page_count == 2
        assert d[0].rect.width == pytest.approx(src[1].rect.width * 2)
        left = d[0].get_text(clip=pymupdf.Rect(0, 0, src[1].rect.width, src[1].rect.height))
        right = d[0].get_text(clip=pymupdf.Rect(src[1].rect.width, 0, d[0].rect.width,
                                                 d[0].rect.height))
        assert "ÇEVİRİ:" not in left and "ÇEVİRİ:" in right


def test_keep_all_translates_only_selected(sample_book: SampleManifest, tmp_path: Path) -> None:
    g = load_seeds(DOMAINS)
    out = tmp_path / "keep.pdf"
    translate_pdf(sample_book.path, out, translator=fake_for(g), domains=DOMAINS, glossary=g,
                  pages=[0], keep_all_pages=True)
    with pymupdf.open(out) as d:
        assert d.page_count == 6
        assert "ÇEVİRİ:" in d[0].get_text() and "ÇEVİRİ:" not in d[1].get_text()


def test_cli_translate(sample_book: SampleManifest, tmp_path: Path) -> None:
    out = tmp_path / "cli.pdf"
    wd = tmp_path / "work"
    r = CliRunner().invoke(app, ["translate", str(sample_book.path), "-o", str(out), "--fake",
                                 "--pages", "2", "--domain", "electrical", "--bilingual",
                                 "--preview", str(tmp_path / "png"), "--work-dir", str(wd)])
    assert r.exit_code == 0, r.output
    assert out.exists() and (wd / "qa_report.json").exists() and (wd / "qa_report.html").exists()
    assert list((tmp_path / "png").glob("*.png"))


def test_cropbox_outside_mediabox_keeps_positions(sample_book: SampleManifest, tmp_path: Path) -> None:
    """CropBox MediaBox'ın 33 pt dışında; çeviri yukarı kaymamalı."""
    src = tmp_path / "crop.pdf"
    with pymupdf.open(sample_book.path) as d:
        for p in d:
            r = p.mediabox
            d.xref_set_key(p.xref, "MediaBox", f"[33 33 {r.width + 33:g} {r.height}]")
            d.xref_set_key(p.xref, "CropBox", f"[33 33 {r.width + 33:g} {r.height + 33:g}]")
        d.save(src)
    g = load_seeds(DOMAINS)
    out = tmp_path / "crop_tr.pdf"
    translate_pdf(src, out, translator=fake_for(g), domains=DOMAINS, glossary=g, pages=[1])

    def first_y(doc: pymupdf.Document, needle: str) -> float:
        for b in doc[0].get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                for s in ln["spans"]:
                    if needle in s["text"]:
                        return float(s["origin"][1])
        raise AssertionError(needle)

    with pymupdf.open(src) as a, pymupdf.open(out) as b:
        a.select([1])
        # v1.2.0: tohum sözlüğe "supply" vb. eklendi; sahte çevirinin eklediği terim listesi uzadığı
        # için paragraf biraz küçülür ve ilk taban çizgisi ≤ 2 pt oynar (33 pt'lik kayma ayrıdır)
        assert first_y(b, "ÇEVİRİ: A shunt") == pytest.approx(first_y(a, "A shunt motor"), abs=2.5)
