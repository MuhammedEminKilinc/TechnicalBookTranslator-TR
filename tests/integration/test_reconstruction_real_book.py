"""Gerçek kitap kesitinde yeniden oluşturma değişmezleri (FakeTranslator, 0 LLM).

    TECHBOOK_REAL_BOOK=books/ornek_kitap.pdf pytest tests/integration/test_reconstruction_real_book.py -v
"""

from __future__ import annotations

import os
from pathlib import Path

import pymupdf
import pytest

from techbook_tr.glossary import load_seeds
from techbook_tr.reconstruction import TranslateSummary, translate_pdf
from techbook_tr.reconstruction.redact import drawings_signature
from techbook_tr.schemas.qa import IssueCode
from tests.integration.test_reconstruction_sample import DOMAINS, fake_for

REAL = os.environ.get("TECHBOOK_REAL_BOOK")
pytestmark = pytest.mark.skipif(not REAL or not Path(REAL).exists(), reason="TECHBOOK_REAL_BOOK yok")


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> TranslateSummary:
    out = tmp_path_factory.mktemp("real") / "out.pdf"
    g = load_seeds(DOMAINS)
    return translate_pdf(Path(REAL or ""), out, translator=fake_for(g), domains=DOMAINS,
                         glossary=g, preview_dir=out.parent / "png")


def test_translates_and_keeps_pages(run: TranslateSummary) -> None:
    with pymupdf.open(REAL) as src, pymupdf.open(run.out) as d:
        assert d.page_count == src.page_count
        assert run.translated > 0 and run.failed == 0
        assert "ÇEVİRİ:" in "".join(p.get_text() for p in d)


def test_graphics_unchanged(run: TranslateSummary) -> None:
    with pymupdf.open(REAL) as src, pymupdf.open(run.out) as d:
        for i in range(src.page_count):
            assert drawings_signature(d[i]) == drawings_signature(src[i]), f"sayfa {i + 1}"


def test_no_tofu_or_graphics_errors(run: TranslateSummary) -> None:
    totals = run.qa.totals
    print("QA:", {k.value: v for k, v in totals.items()})
    assert IssueCode.TOFU_GLYPH not in totals, [i.message for i in run.qa.issues
                                                if i.code is IssueCode.TOFU_GLYPH]
    assert IssueCode.GRAPHICS_CHANGED not in totals


def test_qa_report_and_resume(run: TranslateSummary) -> None:
    """Adım 7: QA raporu (JSON + HTML) yazılır; --resume hiçbir adımı yeniden çalıştırmaz."""
    assert run.work_dir is not None and run.qa_html is not None and run.qa_html.exists()
    assert (run.work_dir / "qa_report.json").exists()
    print("QA HTML:", run.qa_html, "hata:", [i.message for i in run.qa.issues
                                              if i.severity.value == "error"][:10])
    g = load_seeds(DOMAINS)
    fake = fake_for(g)
    again = translate_pdf(Path(REAL or ""), run.out, translator=fake, domains=DOMAINS, glossary=g,
                          resume=True)
    assert fake.batch_calls == [] and {"ingest", "translate", "render", "qa"} <= set(again.reused)
