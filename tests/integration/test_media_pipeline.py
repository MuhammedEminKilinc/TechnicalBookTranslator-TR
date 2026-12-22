"""Gömülü raster diyagram çevirisi: tespit → IR → çeviri → replace_image → QA."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image

from techbook_tr.config import Settings
from techbook_tr.domains.rules import get_ruleset
from techbook_tr.ingestion import PyMuPDFBackend
from techbook_tr.media import attach_image_labels
from techbook_tr.reconstruction import translate_pdf
from techbook_tr.schemas import BlockKind
from techbook_tr.translation import FakeTranslator
from tests.fixtures.media_book import (
    IMG_H,
    IMG_W,
    LABELS,
    FakeMediaOcr,
    MediaManifest,
    build_media_pdf,
)

def _ocr_installed() -> bool:
    import importlib.util

    return any(importlib.util.find_spec(m) for m in ("rapidocr", "rapidocr_onnxruntime"))


#: OCR ekstrası kurulu değilse bu dosyadaki uçtan uca testler hata değil atlama olur
pytestmark = pytest.mark.skipif(not _ocr_installed(),
                                reason='OCR kurulu değil: pip install -e ".[ocr]"')

TR = {"COOLING FAN": "SOĞUTMA FANI", "POWER SUPPLY": "GÜÇ KAYNAĞI",
      "INPUT SIGNAL": "GİRİŞ SİNYALİ", "CARBON BRUSH": "KARBON FIRÇA"}
DOMAINS = ["electrical"]


@pytest.fixture(scope="module")
def book(tmp_path_factory: pytest.TempPathFactory) -> MediaManifest:
    return build_media_pdf(tmp_path_factory.mktemp("media") / "media_book.pdf")


def labels(ir):
    return [b for p in ir.pages for b in p.blocks if b.kind is BlockKind.IMAGE_LABEL]


def image_of(pdf: Path, page: int) -> np.ndarray:
    with pymupdf.open(pdf) as d:
        xref = d[page].get_image_info(xrefs=True)[0]["xref"]
        pix = pymupdf.Pixmap(d, xref)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)
        return arr[:, : pix.width * 3].reshape(pix.height, pix.width, 3).copy()


def dark_in(arr: np.ndarray, box: tuple[int, int, int, int]) -> int:
    x0, y0, x1, y1 = box
    return int((arr[y0:y1, x0:x1].sum(axis=2) < 300).sum())


def run(book: MediaManifest, tmp: Path, translator=None, *, on: bool = True, ocr=None, **kw):
    st = Settings(layout={"domains": DOMAINS}, media={"translate_images": on})
    return translate_pdf(book.path, tmp / "out.pdf",
                         translator=translator or FakeTranslator(fn=lambda u: TR.get(u.source_text, "TR: " + u.source_text)),
                         domains=DOMAINS, settings=st, work_dir=tmp / "wd",
                         media_ocr=ocr or FakeMediaOcr(), **kw)


def test_detection_selects_only_translatable_labels_on_nonscanned_pages(book: MediaManifest) -> None:
    ir = PyMuPDFBackend().analyze(book.path)
    n = attach_image_labels(ir, book.path, get_ruleset(tuple(DOMAINS)), FakeMediaOcr())
    found = labels(ir)
    assert n == len(found) == 8  # sayfa 0 ve 1: 4'er etiket; sayfa 2 (SCANNED) dokunulmaz
    assert {b.page_index for b in found} == {0, 1}
    assert {b.source_text for b in found} == set(TR)
    for kept in ("R1", "VCC", "12V", "SIDE VIEW", "© ACME 2014"):
        assert kept not in {b.source_text for b in found}
    b = next(b for b in found if b.source_text == "COOLING FAN" and b.page_index == 0)
    # görsel (72,120)-(472,360) pt, 800x480 px → 0.5 pt/px
    assert b.bbox.x0 == pytest.approx(72 + 60 * 0.5, abs=1) and b.bbox.y0 == pytest.approx(120 + 60 * 0.5, abs=1)
    assert b.image_label is not None and b.image_label.image_size == (IMG_W, IMG_H)


def test_scanned_page_images_are_never_touched(book: MediaManifest, tmp_path: Path) -> None:
    ocr = FakeMediaOcr()
    s = run(book, tmp_path, ocr=ocr)
    assert s.failed == 0
    with pymupdf.open(book.path) as a, pymupdf.open(s.out) as b:
        sx = a[2].get_image_info(xrefs=True)[0]["xref"]
        assert pymupdf.Pixmap(a, sx).samples == pymupdf.Pixmap(b, b[2].get_image_info(xrefs=True)[0]["xref"]).samples


def test_end_to_end_replaces_embedded_image_and_preserves_the_rest(book: MediaManifest, tmp_path: Path) -> None:
    s = run(book, tmp_path)
    assert s.failed == 0 and s.qa.passed
    for page in (0, 1):
        before, after = image_of(book.path, page), image_of(s.out, page)
        assert before.shape == after.shape
        for text, box, translate in LABELS:
            if text in ("SIDE VIEW", "© ACME 2014") or not translate:
                region = (slice(box[1], box[3]), slice(box[0], box[2]))
                assert (before[region] == after[region]).all(), f"{text} değişmemeli (sayfa {page})"
        # çizgi/çerçeve korunur
        assert (before[78:82, 330:450] == after[78:82, 330:450]).all()
        assert (before[0:30] == after[0:30]).all()
    # Türkçe metin görselde var: özgün kutu içinde yeni koyu pikseller
    after0 = image_of(s.out, 0)
    assert dark_in(after0, (60, 60, 300, 100)) > 150


def test_translated_pixels_differ_and_original_ink_is_gone(book: MediaManifest, tmp_path: Path) -> None:
    s = run(book, tmp_path, translator=FakeTranslator(fn=lambda u: "X" if u.source_text in TR else "-"))
    after = image_of(s.out, 0)
    # "X" çok daha az mürekkep kullanır: özgün "POWER SUPPLY" mürekkebi silinmiş olmalı
    before = image_of(book.path, 0)
    assert dark_in(after, (60, 200, 330, 240)) < 0.3 * dark_in(before, (60, 200, 330, 240))


def test_protected_labels_and_vertical_text_survive_in_output(book: MediaManifest, tmp_path: Path) -> None:
    s = run(book, tmp_path)
    before, after = image_of(book.path, 0), image_of(s.out, 0)
    for text, box, _ in LABELS:
        if text in ("R1", "VCC", "12V", "SIDE VIEW", "© ACME 2014"):
            assert (before[box[1]:box[3], box[0]:box[2]] == after[box[1]:box[3], box[0]:box[2]]).all(), text


def test_untranslated_labels_keep_original_pixels(book: MediaManifest, tmp_path: Path) -> None:
    # çeviri = kaynak (çevrilemeyen etiket) → görsel özgün haliyle kalır (fail-closed)
    s = run(book, tmp_path, translator=FakeTranslator(fn=lambda u: u.source_text))
    assert image_of(book.path, 0).tobytes() == image_of(s.out, 0).tobytes()
    assert image_of(book.path, 1).tobytes() == image_of(s.out, 1).tobytes()


def test_label_that_cannot_fit_stays_original_and_warns(book: MediaManifest, tmp_path: Path) -> None:
    long = "ÇOKUZUNBİRAÇIKLAMA" * 3  # tek kelime, < 60 karakter: etiket-taşması kapısına takılmaz
    s = run(book, tmp_path, translator=FakeTranslator(
        fn=lambda u: long if u.source_text == "COOLING FAN" else TR.get(u.source_text, "TR: " + u.source_text),
        repair_fn=lambda u, prev, fixes: long if u.source_text == "COOLING FAN" else prev))  # kısa-çeviri turu da sığdıramaz
    before, after = image_of(book.path, 0), image_of(s.out, 0)
    assert (before[60:100, 60:300] == after[60:100, 60:300]).all()
    msgs = [i.message for p in s.qa.pages for i in p.issues if "etiket" in i.message]
    assert any("sığmadı" in m for m in msgs)


def test_option_is_off_by_default_and_changes_nothing(book: MediaManifest, tmp_path: Path) -> None:
    s = run(book, tmp_path, on=False)
    assert image_of(book.path, 0).tobytes() == image_of(s.out, 0).tobytes()
    ir = PyMuPDFBackend().analyze(book.path)
    assert not labels(ir)


def test_low_confidence_boxes_are_left_alone(book: MediaManifest, tmp_path: Path) -> None:
    ir = PyMuPDFBackend().analyze(book.path)
    attach_image_labels(ir, book.path, get_ruleset(tuple(DOMAINS)), FakeMediaOcr(low=("POWER SUPPLY",)))
    assert "POWER SUPPLY" not in {b.source_text for b in labels(ir)}


def test_resume_reuses_checkpoint_without_ocr(book: MediaManifest, tmp_path: Path) -> None:
    run(book, tmp_path)
    ocr2 = FakeMediaOcr()
    s2 = run(book, tmp_path, ocr=ocr2, resume=True)
    assert "ingest" in s2.reused and ocr2.calls == 0


def test_output_is_valid_png_and_pdf_reopens(book: MediaManifest, tmp_path: Path) -> None:
    s = run(book, tmp_path)
    with pymupdf.open(s.out) as d:
        xref = d[0].get_image_info(xrefs=True)[0]["xref"]
        img = Image.open(io.BytesIO(d.extract_image(xref)["image"]))
        assert img.size == (IMG_W, IMG_H)


def test_non_turkish_characters_in_label_translation_keep_original(book: MediaManifest, tmp_path: Path) -> None:
    def bad(u):
        return "KIVIŁCIM" if u.source_text == "COOLING FAN" else TR.get(u.source_text, "TR: " + u.source_text)

    s = run(book, tmp_path, translator=FakeTranslator(fn=bad, repair_fn=lambda u, prev, fixes: bad(u)))
    before, after = image_of(book.path, 0), image_of(s.out, 0)
    assert (before[60:100, 60:300] == after[60:100, 60:300]).all()
    # Doğrulayıcı Türkçe dışı harfi (Ł) yakalar: birim FAILED olur, özgün etiket olduğu gibi kalır
    assert any(i.code.value in ("untranslated", "tofu_glyph") or "Türkçe dışı" in i.message
               for p in s.qa.pages for i in p.issues)


def test_image_labels_share_figure_group_and_prompt_hint(book: MediaManifest, tmp_path: Path) -> None:
    from techbook_tr.translation.llm_translator import BatchRequest, batch_messages  # noqa: F401

    tr = FakeTranslator(fn=lambda u: TR.get(u.source_text, "TR: " + u.source_text))
    run(book, tmp_path, translator=tr)
    units = [u for req in tr.batch_calls for u in req.batch.units if u.id in
             {b.id for b in labels(PyMuPDFBackend().analyze(book.path))} or u.group_id]
    groups = {u.group_id for u in units if u.group_id and "-img" in u.group_id}
    assert len(groups) == 2  # sayfa 0 ve 1: her görsel kendi grubunda
    fig_reqs = [req for req in tr.batch_calls
                if any(u.group_id and "-img" in u.group_id for u in req.batch.units)]
    assert fig_reqs
    msgs = batch_messages(fig_reqs[0])
    assert any("inside one technical figure" in m["content"] for m in msgs)
