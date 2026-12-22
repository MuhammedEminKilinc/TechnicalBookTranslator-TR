"""Sentetik taranmış PDF: OCR hattı (sahte dedektör + sahte OCR) → IR → çeviri → yeniden basım."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pymupdf
import pytest
from typer.testing import CliRunner

from techbook_tr.cli import app
from techbook_tr.config import OcrSettings
from techbook_tr.ingestion import OcrBackend
from techbook_tr.ingestion.base import DetectedRegion
from techbook_tr.ingestion.ocr_backend import IsolatedDetector, invisible_text_ratio
from techbook_tr.reconstruction import TranslateSummary, translate_pdf
from techbook_tr.schemas import BBox, BlockKind, DocumentIR, PageKind
from techbook_tr.translation import FakeTranslator
from tests.fixtures.scanned_book import (
    CREAM,
    FakeDetector,
    FakeOcrEngine,
    ScannedManifest,
    build_scanned_pdf,
)

OCR_PAGES = (0, 1, 3)


@pytest.fixture(scope="module")
def scanned(tmp_path_factory: pytest.TempPathFactory) -> ScannedManifest:
    return build_scanned_pdf(tmp_path_factory.mktemp("scan") / "scanned.pdf")


def fakes(m: ScannedManifest, **kw: object) -> tuple[FakeDetector, FakeOcrEngine]:
    det = FakeDetector([m.truth[i].regions for i in OCR_PAGES])
    eng = FakeOcrEngine([m.truth[i].lines for i in OCR_PAGES], detector=det, **kw)  # type: ignore[arg-type]
    return det, eng


@pytest.fixture(scope="module")
def ir(scanned: ScannedManifest) -> DocumentIR:
    det, eng = fakes(scanned)
    backend = OcrBackend(detector=det, engine=eng)
    out = backend.analyze(scanned.path)
    assert backend.ocr_pages == list(OCR_PAGES)
    assert det.released == 1 and eng.released == 1  # layout bitti → GPU/oturum bırakıldı
    return out


def test_scanned_pdf_has_no_text(scanned: ScannedManifest) -> None:
    with pymupdf.open(scanned.path) as d:
        assert d[0].get_text().strip() == "" and d[1].get_text().strip() == ""
        assert invisible_text_ratio(d[3]) == 1.0 and invisible_text_ratio(d[2]) == 0.0


def test_routing(ir: DocumentIR) -> None:
    kinds = {p.index: p.kind for p in ir.pages}
    assert kinds[0] is PageKind.SCANNED and kinds[1] is PageKind.SCANNED
    assert kinds[3] is PageKind.SCANNED  # görünmez katmanlı MIXED → OCR
    assert kinds[2] is PageKind.VECTOR
    assert all(b.detector == "pymupdf" for b in ir.pages[2].blocks)
    assert all(b.detector == "ocr" for i in OCR_PAGES for b in ir.pages[i].blocks)


def test_page0_blocks_order_and_protection(ir: DocumentIR, scanned: ScannedManifest) -> None:
    p = ir.pages[0]
    blocks = sorted(p.blocks, key=lambda b: b.reading_order)
    texts = [b.source_text for b in blocks if b.translatable]
    assert texts[0].startswith("CAPACITORS")
    assert texts[1].startswith("2.4 RC circuits")
    left = [t for t in texts if t.startswith(("Circuits whose", "This section looks", "Figure 2.7"))]
    right = [t for t in texts if t.startswith(("The product", "This is a differential"))]
    assert [texts.index(t) for t in left] == sorted(texts.index(t) for t in left)
    assert max(texts.index(t) for t in left) < min(texts.index(t) for t in right)
    kinds = {b.source_text[:10]: b.kind for b in blocks if b.translatable}
    assert kinds["2.4 RC cir"] is BlockKind.HEADING
    assert kinds["Figure 2.7"] is BlockKind.CAPTION
    assert kinds["CAPACITORS"] is BlockKind.RUNNING_HEADER
    page_no = [b for b in blocks if b.kind is BlockKind.PAGE_NUMBER]
    assert len(page_no) == 1 and not page_no[0].translatable
    assert p.columns == 2
    # şekil + formül korunur; şekil içindeki "R1" metin bölgesi blok olmaz
    assert scanned.figure in p.figure_regions and scanned.formula in p.figure_regions
    assert not any("R1" in b.source_text for b in blocks)
    # font boyutu satır mürekkebinden (%10 içinde)
    body = next(b for b in blocks if b.source_text.startswith("Circuits whose"))
    assert body.lines[0].spans[0].font.size == pytest.approx(6.5, rel=0.1)
    head = next(b for b in blocks if b.kind is BlockKind.HEADING)
    assert head.lines[0].spans[0].font.size == pytest.approx(13, rel=0.12)
    assert head.lines[0].spans[0].font.is_bold


def test_low_confidence_line_becomes_protected_formula(scanned: ScannedManifest) -> None:
    det, eng = fakes(scanned, low_score_words=("amplitude against",))
    ir = OcrBackend(detector=det, engine=eng).analyze(scanned.path, [0])
    p = ir.pages[0]
    f = [b for b in p.blocks if b.kind is BlockKind.FORMULA]
    assert len(f) == 1 and not f[0].translatable and f[0].bbox in p.figure_regions
    # paragraf formül satırının üstü ve altı olarak ikiye ayrılır
    assert any(b.source_text.startswith("Circuits whose") for b in p.blocks)
    assert not any("amplitude against" in b.source_text for b in p.blocks if b.translatable)


def test_mode_off_and_always(scanned: ScannedManifest) -> None:
    det, eng = fakes(scanned)
    off = OcrBackend(detector=det, engine=eng, settings=OcrSettings(mode="off")).analyze(scanned.path)
    assert off.pages[0].blocks == [] and det.calls == 0
    det, eng = fakes(scanned)
    always = OcrBackend(detector=det, engine=eng, settings=OcrSettings(mode="always"))
    always.analyze(scanned.path, [2])
    assert always.ocr_pages == [2]


def test_no_detector_fallback_ocr_full_page(scanned: ScannedManifest) -> None:
    _, eng = fakes(scanned)
    eng.per_page = [scanned.truth[1].lines]
    ir = OcrBackend(engine=eng, auto_detector=False).analyze(scanned.path, [1])
    texts = [b.source_text for b in sorted(ir.pages[0].blocks, key=lambda b: b.reading_order)]
    assert len(texts) == 2 and texts[0].startswith("Capacitors are used")


# ------------------------------------------------------------------ yeniden basım


@pytest.fixture(scope="module")
def run(scanned: ScannedManifest, tmp_path_factory: pytest.TempPathFactory) -> TranslateSummary:
    det, eng = fakes(scanned)
    out = tmp_path_factory.mktemp("scanout") / "out.pdf"
    return translate_pdf(scanned.path, out, domains=["electronics"],
                         translator=FakeTranslator(fn=lambda u: f"ÇEVİRİ: {u.masked_text}"),
                         backend=OcrBackend(detector=det, engine=eng))


def _pixels(path: Path, page: int, box: BBox, dpi: int = 200) -> np.ndarray:
    with pymupdf.open(path) as d:
        pix = d[page].get_pixmap(dpi=dpi, clip=pymupdf.Rect(*box.as_tuple()), alpha=False)
        return np.frombuffer(pix.samples, dtype=np.uint8).copy()


def test_translated_text_inserted(run: TranslateSummary) -> None:
    assert run.failed == 0 and run.translated == run.units > 0
    with pymupdf.open(run.out) as d:
        assert d.page_count == 4
        t0 = d[0].get_text()
        assert "ÇEVİRİ: 2.4 RC circuits" in t0.replace("\n", " ")
        assert "ÇEVİRİ:" in d[3].get_text()
        # MIXED sayfanın görünmez İngilizce katmanı çevrilen kutularda silindi
        assert "Capacitors are used" not in d[3].get_text().replace("ÇEVİRİ: Capacitors are used", "")


def test_figure_and_formula_pixels_untouched(run: TranslateSummary, scanned: ScannedManifest) -> None:
    for box in (scanned.figure, scanned.formula):
        a, b = _pixels(scanned.path, 0, box), _pixels(run.out, 0, box)
        assert np.array_equal(a, b), f"korunan bölge değişti: {box}"


def test_text_covered_with_paper_color(run: TranslateSummary, scanned: ScannedManifest) -> None:
    line = next(bb for bb, t in scanned.truth[0].lines if t.startswith("approaches."))
    # satırın sonu (Türkçe metin kısa kalırsa) kâğıt rengi olmalı: siyah İngilizce mürekkep yok
    with pymupdf.open(run.out) as d:
        pix = d[0].get_pixmap(dpi=100, clip=pymupdf.Rect(*line.as_tuple()), alpha=False)
    px = np.frombuffer(pix.samples, dtype=np.uint8).reshape(-1, 3)
    cream = np.array([round(c * 255) for c in CREAM])
    near_paper = (np.abs(px.astype(int) - cream).max(axis=1) <= 4).mean()
    assert near_paper > 0.6  # büyük kısmı krem (beyaz değil); kalan Türkçe metin
    assert not (np.abs(px.astype(int) - 255).max(axis=1) <= 2).any()  # beyaz yama yok


def test_qa_has_no_graphics_error(run: TranslateSummary) -> None:
    from techbook_tr.schemas.qa import IssueCode, Severity

    errs = [i for p in run.qa.pages for i in p.issues
            if i.code is IssueCode.GRAPHICS_CHANGED and i.severity is Severity.ERROR]
    assert errs == []


def test_cli_ocr_off_leaves_scanned_untranslated(scanned: ScannedManifest, tmp_path: Path) -> None:
    r = CliRunner().invoke(app, ["translate", str(scanned.path), "--fake", "--ocr", "off",
                                 "--pages", "1-2", "--work-dir", str(tmp_path / "wd")])
    assert r.exit_code == 0, r.output
    assert "taranmış sayfada metin yok" in r.output


# ------------------------------------------------------------------ GPU yalıtımı


class PicklableDetector:
    def detect(self, page_png: bytes, page_size: tuple[float, float]) -> list[DetectedRegion]:
        import os

        return [DetectedRegion("figure", BBox(x0=0, y0=0, x1=page_size[0], y1=float(os.getpid())), 1.0)]

    def release(self) -> None:
        pass


def test_isolated_detector_runs_in_child_and_shuts_down() -> None:
    import os

    iso = IsolatedDetector(PicklableDetector())
    r = iso.detect(b"", (100.0, 50.0))
    assert r[0].bbox.y1 != float(os.getpid())  # alt süreçte çalıştı
    iso.release()
    assert iso._pool is None


def test_overlapping_duplicate_regions_read_once(scanned: ScannedManifest) -> None:
    from dataclasses import replace

    det, eng = fakes(scanned)
    cap = next(r for r in scanned.truth[0].regions if r.label == "figure_caption")
    dup = replace(cap, label="plain text", bbox=cap.bbox.expand(3), score=0.5)
    det.per_call = [[*scanned.truth[0].regions, dup]]
    ir = OcrBackend(detector=det, engine=eng).analyze(scanned.path, [0])
    texts = [b.source_text for b in ir.pages[0].blocks]
    assert sum(t.startswith("Figure 2.7") for t in texts) == 1


def test_missed_region_text_is_recovered(scanned: ScannedManifest) -> None:
    """Dedektörün kaçırdığı (eşik altı) paragraf, bölge dışı mürekkep taramasıyla okunur."""
    det, eng = fakes(scanned)
    det.per_call = [[r for r in scanned.truth[0].regions
                     if not (r.label == "plain text" and r.bbox.y0 > 200 and r.bbox.x0 > 250)]]
    ir = OcrBackend(detector=det, engine=eng).analyze(scanned.path, [0])
    blocks = ir.pages[0].blocks
    rec = [b for b in blocks if b.source_text.startswith("This is a differential")]
    assert len(rec) == 1 and rec[0].translatable
    # korunan şekil/formül içindeki "R1", "dV" gibi metinler bu yolla eklenmez
    assert not any(b.source_text.startswith(("R1", "dV", "dt")) for b in blocks if b.translatable)
