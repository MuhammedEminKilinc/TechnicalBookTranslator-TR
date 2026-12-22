"""Taranmış sayfalarda şekil içi metin (--translate-images) ve tablo metni (--translate-tables)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pymupdf
import pytest

from techbook_tr.config import MediaSettings, Settings
from techbook_tr.domains.rules import get_ruleset
from techbook_tr.ingestion import OcrBackend
from techbook_tr.media import attach_image_labels
from techbook_tr.reconstruction import translate_pdf
from techbook_tr.schemas import BlockKind, DocumentIR
from techbook_tr.translation import FakeTranslator
from tests.fixtures.scan_media_book import (
    DPI,
    FIG_LABELS,
    ROT_TABLE_AT,
    TABLE_AT,
    TABLE_CELLS,
    TABLE_SIZE,
    ScanMediaManifest,
    ScanMediaOcr,
    build_scan_media_pdf,
)
from tests.fixtures.scanned_book import FakeDetector, FakeOcrEngine

DOMAINS = ["electrical"]
RULES = get_ruleset(tuple(DOMAINS))
MS = MediaSettings(ocr_target_px=400)
TR = {"Brush holders": "Fırça tutucular", "Graphite carbon brush": "Grafit karbon fırça",
      "Plate spring": "Yaprak yay", "Torque constant": "Tork sabiti", "Inertia": "Eylemsizlik",
      "Classes of insulation": "Yalıtım sınıfları"}
FIG_TEXTS = {t for t, _, tr in FIG_LABELS if tr}
CELL_TEXTS = {t for t, _, tr in TABLE_CELLS if tr}


@pytest.fixture(scope="module")
def book(tmp_path_factory: pytest.TempPathFactory) -> ScanMediaManifest:
    return build_scan_media_pdf(tmp_path_factory.mktemp("scanmedia") / "scan_media.pdf")


def backend(book: ScanMediaManifest) -> OcrBackend:
    det = FakeDetector([book.regions[0], book.regions[1]])
    eng = FakeOcrEngine([[], []], detector=det)
    return OcrBackend(detector=det, engine=eng)


def labels(ir: DocumentIR, page: int | None = None):
    return [b for p in ir.pages for b in p.blocks if b.kind is BlockKind.IMAGE_LABEL
            and (page is None or p.index == page)]


@pytest.fixture(scope="module")
def ir(book: ScanMediaManifest) -> DocumentIR:
    return backend(book).analyze(book.path)


def attach(book: ScanMediaManifest, ir: DocumentIR, *, images: bool, tables: bool,
           ocr: ScanMediaOcr | None = None) -> tuple[DocumentIR, int]:
    fresh = DocumentIR.model_validate_json(ir.model_dump_json())
    n = attach_image_labels(fresh, book.path, RULES, ocr or ScanMediaOcr(book), MS,
                            images=images, scanned_tables=tables)
    return fresh, n


def test_ingestion_keeps_region_kinds(ir: DocumentIR) -> None:
    kinds = {p.index: sorted(t.label for t in p.region_tags) for p in ir.pages}
    assert kinds == {0: ["figure", "table"], 1: ["table"]}


def test_figure_and_table_labels_found_on_scanned_pages(book: ScanMediaManifest, ir: DocumentIR) -> None:
    fresh, n = attach(book, ir, images=True, tables=True)
    found = labels(fresh)
    assert n == len(found) == len(FIG_TEXTS) + 2 * len(CELL_TEXTS)
    p0 = {b.source_text: b for b in labels(fresh, 0)}
    assert set(p0) == FIG_TEXTS | CELL_TEXTS
    assert {b.source_text for b in labels(fresh, 1)} == CELL_TEXTS  # dönük tablo okundu
    for kept in ("R1", "Tr1", "(a)", "12 V", "0.098 07", "UGJMED-10M", "10^-6 kg m^2", "4500"):
        assert kept not in {b.source_text for b in found}
    assert p0["Brush holders"].image_label.source == "figure"
    assert p0["Inertia"].image_label.source == "table"
    assert labels(fresh, 1)[0].image_label.rotate in (1, 3)


def test_label_page_boxes_follow_the_drawn_text(book: ScanMediaManifest, ir: DocumentIR) -> None:
    fresh, _ = attach(book, ir, images=True, tables=True)
    k = 72.0 / DPI
    b = next(b for b in labels(fresh, 0) if b.source_text == "Brush holders")
    assert b.bbox.x0 == pytest.approx(400 * k, abs=2) and b.bbox.y0 == pytest.approx(380 * k, abs=2)
    tx, ty = TABLE_AT
    c = next(b for b in labels(fresh, 0) if b.source_text == "Inertia")
    assert c.bbox.x0 == pytest.approx((tx + 30) * k, abs=2) and c.bbox.y0 == pytest.approx((ty + 260) * k, abs=2)
    # dönük tabloda aynı hücre, tablo tuvalinin 90° saat yönü dönüşünde: x = th − y, y = x
    rx, ry = ROT_TABLE_AT
    r = next(b for b in labels(fresh, 1) if b.source_text == "Inertia")
    th = TABLE_SIZE[1]
    assert r.bbox.x1 == pytest.approx((rx + th - 260) * k, abs=2)
    assert r.bbox.y0 == pytest.approx((ry + 30) * k, abs=2)


def test_flags_select_figures_or_tables_independently(book: ScanMediaManifest, ir: DocumentIR) -> None:
    only_img, _ = attach(book, ir, images=True, tables=False)
    assert {b.source_text for b in labels(only_img)} == FIG_TEXTS
    only_tab, _ = attach(book, ir, images=False, tables=True)
    assert {b.source_text for b in labels(only_tab)} == CELL_TEXTS
    none, n = attach(book, ir, images=False, tables=False)
    assert n == 0 and not labels(none)


def test_low_confidence_label_stays_original(book: ScanMediaManifest, ir: DocumentIR) -> None:
    fresh, _ = attach(book, ir, images=True, tables=True, ocr=ScanMediaOcr(book, low=("Plate spring",)))
    assert "Plate spring" not in {b.source_text for b in labels(fresh)}


def run(book: ScanMediaManifest, tmp: Path, *, images: bool, tables: bool, tr=None, repair=None):
    st = Settings(layout={"domains": DOMAINS, "translate_tables": tables},
                  media={"translate_images": images, "ocr_target_px": 400})
    return translate_pdf(
        book.path, tmp / "out.pdf", translator=FakeTranslator(
            fn=tr or (lambda u: TR.get(u.source_text, "TR: " + u.source_text)),
            **({"repair_fn": repair} if repair else {})),
        domains=DOMAINS, settings=st, work_dir=tmp / "wd", backend=backend(book),
        media_ocr=ScanMediaOcr(book))


def render(pdf: Path, page: int) -> np.ndarray:
    with pymupdf.open(pdf) as d:
        pix = d[page].get_pixmap(dpi=DPI, colorspace=pymupdf.csRGB, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)
        return arr[:, : pix.width * 3].reshape(pix.height, pix.width, 3).astype(np.int16)


def ink(arr: np.ndarray, box: tuple[int, int, int, int]) -> int:
    x0, y0, x1, y1 = box
    return int((arr[y0:y1, x0:x1].sum(axis=2) < 300).sum())


def changed(a: np.ndarray, b: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = box
    return float(np.abs(a[y0:y1, x0:x1] - b[y0:y1, x0:x1]).mean())


def test_end_to_end_translates_labels_and_keeps_everything_else(book: ScanMediaManifest,
                                                               tmp_path: Path) -> None:
    s = run(book, tmp_path, images=True, tables=True, tr=lambda u: "Çeviri")
    assert s.failed == 0
    before, after = render(book.path, 0), render(s.out, 0)
    fx, fy = book.figure_rect_px[:2]
    for text, (x0, y0, x1, y1), translate in FIG_LABELS:
        box = (x0, y0, x1, y1)
        if translate:
            assert changed(before, after, box) > 8, f"{text} değişmeli"
        else:
            assert changed(before, after, box) < 2, f"{text} aynen kalmalı"
    tx, ty = TABLE_AT
    for text, (x0, y0, x1, y1), translate in TABLE_CELLS:
        box = (tx + x0, ty + y0, tx + x1, ty + y1)
        assert (changed(before, after, box) > 8) == translate, text
    # şekil ve tablo çizgileri (hücre dışı) ve sayfanın geri kalanı değişmez
    assert changed(before, after, (0, 0, 2100, 280)) == 0
    assert changed(before, after, (0, 2200, 2100, 2900)) == 0
    assert changed(before, after, (fx + 640, fy + 340, fx + 680, fy + 600)) < 2  # dikey çizgi
    assert changed(before, after, (tx, ty + 195, tx + 1300, ty + 207)) < 2  # tablo yatay çizgisi


def test_rotated_table_cells_are_translated_in_place(book: ScanMediaManifest, tmp_path: Path) -> None:
    s = run(book, tmp_path, images=False, tables=True, tr=lambda u: "Çeviri")
    before, after = render(book.path, 1), render(s.out, 1)
    rx, ry = ROT_TABLE_AT
    th = TABLE_SIZE[1]
    for text, (x0, y0, x1, y1), translate in TABLE_CELLS:  # kutu: saat yönü 90° dönüşü
        box = (rx + th - y1, ry + x0, rx + th - y0, ry + x1)
        assert (changed(before, after, box) > 8) == translate, text
    assert changed(before, after, (0, 0, 2100, 450)) == 0


def test_tables_flag_alone_does_not_touch_figures(book: ScanMediaManifest, tmp_path: Path) -> None:
    s = run(book, tmp_path, images=False, tables=True, tr=lambda u: "Çeviri")
    before, after = render(book.path, 0), render(s.out, 0)
    assert changed(before, after, book.figure_rect_px) == 0
    tx, ty = TABLE_AT
    assert changed(before, after, (tx, ty, tx + 1300, ty + 700)) > 0


def test_both_options_off_leave_scanned_pages_identical(book: ScanMediaManifest, tmp_path: Path) -> None:
    s = run(book, tmp_path, images=False, tables=False)
    for page in (0, 1):
        assert changed(render(book.path, page), render(s.out, page), (0, 0, 2100, 2900)) == 0


def test_untranslated_labels_keep_original_pixels(book: ScanMediaManifest, tmp_path: Path) -> None:
    s = run(book, tmp_path, images=True, tables=True, tr=lambda u: u.source_text)
    assert changed(render(book.path, 0), render(s.out, 0), (0, 0, 2100, 2900)) == 0


def test_label_that_cannot_fit_stays_original_and_warns(book: ScanMediaManifest, tmp_path: Path) -> None:
    long = "ÇOKUZUNBİRAÇIKLAMA" * 3  # tek kelime, < 60 karakter: etiket-taşması kapısına takılmaz
    s = run(book, tmp_path, images=True, tables=True,
            tr=lambda u: long if u.source_text == "Brush holders" else TR.get(u.source_text, "x"),
            repair=lambda u, prev, fixes: long if u.source_text == "Brush holders" else prev)
    before, after = render(book.path, 0), render(s.out, 0)
    assert changed(before, after, FIG_LABELS[0][1]) < 2
    assert any("sığmadı" in i.message for p in s.qa.pages for i in p.issues)


def test_original_ink_is_erased_before_the_translation_is_drawn(book: ScanMediaManifest,
                                                               tmp_path: Path) -> None:
    s = run(book, tmp_path, images=True, tables=True, tr=lambda u: "I")
    before, after = render(book.path, 0), render(s.out, 0)
    for _text, box, translate in FIG_LABELS:
        if translate:
            assert ink(after, box) < 0.3 * ink(before, box)



def test_table_labels_share_one_size_and_stay_close_to_the_original_size(
        book: ScanMediaManifest, tmp_path: Path) -> None:
    """Hücre metni özgün harf boyundan şişmez; aynı sütundaki satırlar birbirine yapışmaz."""
    s = run(book, tmp_path, images=False, tables=True,
            tr=lambda u: {"Torque constant": "Tork sabiti", "Inertia": "Eylemsizlik",
                          "Classes of insulation": "Yalıtım sınıfları"}[u.source_text])
    before, after = render(book.path, 0), render(s.out, 0)
    tx, ty = TABLE_AT
    heights = []
    for text, (x0, y0, x1, y1), translate in TABLE_CELLS:
        if not translate:
            continue
        box = (tx + x0, ty + y0 - 10, tx + x1 + 40, ty + y1 + 10)
        rows = np.flatnonzero((after[box[1]:box[3], box[0]:box[2]].sum(axis=2) < 300).any(axis=1))
        heights.append(rows.max() - rows.min() + 1)
    assert max(heights) <= 1.15 * min(heights) + 8  # ortak punto: satır boyları yakın
    orig = np.flatnonzero((before[ty + 60:ty + 120, tx + 30:tx + 450].sum(axis=2) < 300).any(axis=1))
    assert max(heights) <= 1.15 * (orig.max() - orig.min() + 1)  # özgünden iri değil
