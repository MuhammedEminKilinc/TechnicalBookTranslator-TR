"""Sentetik kitabın hedeflenen yerleşim zorluklarını gerçekten içerdiğini PyMuPDF ile doğrular.

Bu testler, sonraki adımlardaki ingestion/reconstruction testlerinin dayanacağı
"ground truth"un sağlam olduğunu garanti eder.
"""

from __future__ import annotations

from typing import Any

import pymupdf
import pytest

from techbook_tr.schemas import BBox
from tests.fixtures.sample_book import SampleManifest


def lines(page: pymupdf.Page) -> list[dict[str, Any]]:
    d = page.get_text("dict")
    return [ln for b in d["blocks"] for ln in b.get("lines", [])]


def spans(page: pymupdf.Page) -> list[dict[str, Any]]:
    return [s for ln in lines(page) for s in ln["spans"]]


@pytest.fixture(scope="module")
def doc(sample_book: SampleManifest) -> pymupdf.Document:
    return pymupdf.open(sample_book.path)


def test_page_count(doc: pymupdf.Document, sample_book: SampleManifest) -> None:
    assert doc.page_count == sample_book.page_count


def test_unit_band_mixes_white_header_and_black_page_number(
    doc: pymupdf.Document, sample_book: SampleManifest
) -> None:
    for i, page in enumerate(doc):
        top = [s for s in spans(page) if s["bbox"][1] < 40]
        header = [s for s in top if s["text"].strip() and s["text"].strip()[0] == "U"]
        number = [s for s in top if s["text"] == sample_book.page_numbers[i]]
        assert header and header[0]["color"] == 0xFFFFFF
        assert number and number[0]["color"] == 0x000000


def test_two_columns_on_page1(doc: pymupdf.Document, sample_book: SampleManifest) -> None:
    body = [ln for ln in lines(doc[0]) if ln["spans"][0]["font"] == "Times-Roman"]
    lx0, lx1 = sample_book.left_column_x
    rx0, rx1 = sample_book.right_column_x
    left = [ln for ln in body if lx0 - 1 <= ln["bbox"][0] and ln["bbox"][2] <= lx1 + 1]
    right = [ln for ln in body if rx0 - 1 <= ln["bbox"][0] and ln["bbox"][2] <= rx1 + 1]
    assert len(left) >= 6 and len(right) >= 4
    assert len(left) + len(right) == len(body)  # hiçbir gövde satırı oluğu (gutter) aşmıyor


def test_inline_italic(doc: pymupdf.Document, sample_book: SampleManifest) -> None:
    it = [s for s in spans(doc[0]) if sample_book.italic_word in s["text"] and s["font"] == "Times-Italic"]
    assert it


def test_verbal_equation_mixes_math_font(doc: pymupdf.Document, sample_book: SampleManifest) -> None:
    eq = next(ln for ln in lines(doc[0]) if any(s["text"] == "Torque" for s in ln["spans"]))
    words = [s["text"].strip() for s in eq["spans"] if s["font"] != "Symbol"]
    symbols = [s["text"].strip() for s in eq["spans"] if s["font"] == "Symbol"]
    assert words == sample_book.verbal_equation_words
    assert symbols == sample_book.verbal_equation_symbols


def test_display_formula(doc: pymupdf.Document, sample_book: SampleManifest) -> None:
    texts = ["".join(s["text"] for s in ln["spans"]) for ln in lines(doc[0])]
    assert sample_book.display_formula in texts


def test_code_block_is_monospace(doc: pymupdf.Document, sample_book: SampleManifest) -> None:
    mono = [s["text"] for s in spans(doc[0]) if s["flags"] & pymupdf.TEXT_FONT_MONOSPACED]
    assert mono == sample_book.code_lines


def test_tiny_copyright_and_vertical_text(doc: pymupdf.Document, sample_book: SampleManifest) -> None:
    for page in list(doc)[:3]:
        tiny = [s for s in spans(page) if s["text"] == sample_book.copyright_text]
        assert tiny and tiny[0]["size"] < 5
        vertical = [ln for ln in lines(page) if ln["dir"] != (1.0, 0.0)]
        assert sample_book.vertical_text in ["".join(s["text"] for s in ln["spans"]) for ln in vertical]


def test_figure_has_vectors_and_terminal_codes(
    doc: pymupdf.Document, sample_book: SampleManifest
) -> None:
    page = doc[1]
    fig = BBox.from_tuple(sample_book.figure_bbox)
    drawings = [d for d in page.get_drawings() if fig.expand(1).contains(BBox.from_tuple(tuple(d["rect"])))]
    assert len(drawings) >= 8
    codes = [s["text"] for s in spans(page) if fig.contains(BBox.from_tuple(s["bbox"]))]
    assert sorted(codes) == sorted(sample_book.terminal_codes)
    assert all(len(c) <= 4 for c in codes)


def test_caption_bold_label_plus_regular(doc: pymupdf.Document, sample_book: SampleManifest) -> None:
    cap = next(ln for ln in lines(doc[1]) if ln["spans"][0]["text"] == sample_book.caption_label)
    assert cap["spans"][0]["flags"] & pymupdf.TEXT_FONT_BOLD
    assert cap["spans"][1]["text"].strip() == sample_book.caption_text
    assert not cap["spans"][1]["flags"] & pymupdf.TEXT_FONT_BOLD


def test_wraparound_paragraph(doc: pymupdf.Document, sample_book: SampleManifest) -> None:
    fig = BBox.from_tuple(sample_book.figure_bbox)
    para = [ln for ln in lines(doc[1]) if ln["spans"][0]["font"] == "Times-Roman"]
    n = sample_book.wrap_full_width_lines
    full, narrow = para[:n], para[n:]
    assert all(ln["bbox"][2] > fig.x0 for ln in full)  # şeklin üstünden tam genişlik
    assert all(ln["bbox"][1] < fig.y0 for ln in full)
    assert narrow and all(ln["bbox"][2] < fig.x0 for ln in narrow)  # şeklin yanında dar
    assert any(fig.y0 <= ln["bbox"][1] <= fig.y1 for ln in narrow)
    text = " ".join("".join(s["text"] for s in ln["spans"]) for ln in para)
    assert sample_book.url in text and sample_book.cross_ref in text


def test_page3_multidomain_features(doc: pymupdf.Document, sample_book: SampleManifest) -> None:
    page = doc[2]
    sp = spans(page)
    sch = BBox.from_tuple(sample_book.schematic_bbox)
    in_sch = [s["text"] for s in sp if sch.contains(BBox.from_tuple(s["bbox"]))]
    assert set(sample_book.component_labels) <= set(in_sch)
    texts = ["".join(s["text"] for s in ln["spans"]).replace("\u2126", "\u03a9") for ln in lines(page)]
    for label in sample_book.value_labels + sample_book.drawing_callouts + sample_book.dimension_labels:
        assert label in texts, label
    assert any(s["text"] == sample_book.inline_code and s["font"] == "Courier" for s in sp)
    # renkli kod: satır başına birden çok span, en az 3 farklı renk
    code_lines = [ln for ln in lines(page) if all(s["font"] == "Courier" for s in ln["spans"])
                  and len(ln["spans"]) > 1]
    assert len(code_lines) >= 3
    assert len({s["color"] for ln in code_lines for s in ln["spans"]}) >= 3
    norm = [t.replace("\u2206", "\u0394") for t in texts]
    assert sample_book.mech_verbal_equation in norm
    assert sample_book.greek_formula in norm
