"""PyMuPDF backend'inin sentetik kitap üzerindeki davranışı (ground truth: SampleManifest)."""

from __future__ import annotations

import pytest

from techbook_tr.ingestion import PyMuPDFBackend, code_text
from techbook_tr.schemas import BBox, BlockKind, DocumentIR, LayoutBlock, SkipReason, SpanRole
from tests.fixtures.sample_book import SampleManifest


@pytest.fixture(scope="module")
def ir(sample_book: SampleManifest) -> DocumentIR:
    return PyMuPDFBackend().analyze(sample_book.path)


def blocks_of(ir: DocumentIR, page: int, kind: BlockKind | None = None) -> list[LayoutBlock]:
    return [b for b in ir.pages[page].blocks if kind is None or b.kind is kind]


def text_of(b: LayoutBlock) -> str:
    return " ".join(ln.text.strip() for ln in b.lines)


def test_document_basics(ir: DocumentIR, sample_book: SampleManifest) -> None:
    assert ir.page_count == len(ir.pages) == sample_book.page_count
    assert len(ir.source_sha256) == 64
    again = DocumentIR.model_validate_json(ir.model_dump_json())
    assert again == ir
    for p in ir.pages:
        orders = [b.reading_order for b in p.blocks]
        assert orders == list(range(len(p.blocks)))


def test_header_band_split_into_header_and_page_number(ir: DocumentIR, sample_book: SampleManifest) -> None:
    for i in range(sample_book.page_count):
        headers = blocks_of(ir, i, BlockKind.RUNNING_HEADER)
        numbers = blocks_of(ir, i, BlockKind.PAGE_NUMBER)
        assert [b.source_text for b in headers] == [sample_book.unit_header_normalized]
        # Ham metin harf aralıklı okundu; düzeltme raw_text'te iz bırakır
        assert any(s.raw_text for ln in headers[0].lines for s in ln.spans)
        assert [text_of(b) for b in numbers] == [sample_book.page_numbers[i]]
        assert not numbers[0].translatable
        assert ir.pages[i].blocks[0].kind is BlockKind.RUNNING_HEADER


def test_two_column_reading_order(ir: DocumentIR, sample_book: SampleManifest) -> None:
    page = ir.pages[0]
    assert page.columns == 2
    flow = [b for b in page.blocks if b.kind in (BlockKind.PARAGRAPH, BlockKind.VERBAL_EQUATION,
                                                  BlockKind.FORMULA, BlockKind.CODE)]
    cols = [b.column for b in flow]
    assert cols == sorted(cols), "sol sütun bitmeden sağ sütuna geçilmemeli"
    heading = blocks_of(ir, 0, BlockKind.HEADING)
    assert [text_of(h) for h in heading] == [sample_book.heading]
    assert heading[0].reading_order < flow[0].reading_order


def test_paragraph_dehyphenation_and_italic_kept(ir: DocumentIR, sample_book: SampleManifest) -> None:
    paras = blocks_of(ir, 0, BlockKind.PARAGRAPH)
    assert any(sample_book.italic_word in p.source_text for p in paras)
    italic = [s for p in paras for ln in p.lines for s in ln.spans
              if s.font.is_italic and sample_book.italic_word in s.text]
    assert italic


def test_verbal_vs_symbolic_equations(ir: DocumentIR, sample_book: SampleManifest) -> None:
    verbal = blocks_of(ir, 0, BlockKind.VERBAL_EQUATION) + blocks_of(ir, 2, BlockKind.VERBAL_EQUATION)
    assert [b.source_text for b in verbal] == ["Torque = Force × Radius", sample_book.mech_verbal_equation]
    assert all(b.translatable for b in verbal)
    roles = [s.role for s in verbal[0].lines[0].spans]
    assert roles.count(SpanRole.MATH_SYMBOL) == 2

    formulas = blocks_of(ir, 0, BlockKind.FORMULA) + blocks_of(ir, 2, BlockKind.FORMULA)
    assert [text_of(b) for b in formulas] == [sample_book.display_formula, sample_book.greek_formula]
    assert not any(b.translatable for b in formulas)


def test_code_blocks_grouped_and_untouched(ir: DocumentIR, sample_book: SampleManifest) -> None:
    code1 = blocks_of(ir, 0, BlockKind.CODE)
    assert len(code1) == 1 and not code1[0].translatable
    assert code_text(code1[0].lines) == sample_book.code_lines

    code3 = blocks_of(ir, 2, BlockKind.CODE)
    assert len(code3) == 1, "renkli, çok span'li kod satırları tek blok olmalı"
    lines = code_text(code3[0].lines)
    assert [ln.strip() for ln in lines] == [t.strip() for t in sample_book.hl_code_lines]
    assert [len(ln) - len(ln.lstrip()) for ln in lines] == sample_book.hl_code_indents


def test_inline_code_span_role(ir: DocumentIR, sample_book: SampleManifest) -> None:
    para = next(b for b in blocks_of(ir, 2, BlockKind.PARAGRAPH) if sample_book.inline_code in b.source_text)
    inline = [s for ln in para.lines for s in ln.spans if s.role is SpanRole.INLINE_CODE]
    assert [s.text for s in inline] == [sample_book.inline_code]


def test_figure_regions_and_labels(ir: DocumentIR, sample_book: SampleManifest) -> None:
    fig = BBox.from_tuple(sample_book.figure_bbox)
    p2 = ir.pages[1]
    assert any(r.iou(fig) > 0.9 for r in p2.figure_regions)
    labels = [text_of(b) for b in blocks_of(ir, 1, BlockKind.DIAGRAM_LABEL)]
    assert sorted(labels) == sorted(sample_book.terminal_codes)
    assert all(not b.translatable and b.skip_reason is SkipReason.DIAGRAM_LABEL
               for b in blocks_of(ir, 1, BlockKind.DIAGRAM_LABEL))


def test_multidomain_labels_page3(ir: DocumentIR, sample_book: SampleManifest) -> None:
    labels = {text_of(b) for b in blocks_of(ir, 2, BlockKind.DIAGRAM_LABEL)}
    expected = set(sample_book.component_labels + sample_book.value_labels + sample_book.dimension_labels
                   + [sample_book.rotated_figure_label])
    assert labels == expected
    callouts = [text_of(b) for b in blocks_of(ir, 2, BlockKind.DRAWING_CALLOUT)]
    assert sorted(callouts) == sorted(sample_book.drawing_callouts)
    assert all(b.translatable for b in blocks_of(ir, 2, BlockKind.DRAWING_CALLOUT))
    regions = ir.pages[2].figure_regions
    for expected_box in (sample_book.schematic_bbox, sample_book.drawing_bbox):
        assert any(r.iou(BBox.from_tuple(expected_box)) > 0.9 for r in regions)


def test_caption_label_role(ir: DocumentIR, sample_book: SampleManifest) -> None:
    cap = blocks_of(ir, 1, BlockKind.CAPTION)
    assert len(cap) == 1 and cap[0].translatable
    spans = cap[0].lines[0].spans
    assert spans[0].role is SpanRole.CAPTION_LABEL and spans[0].text == sample_book.caption_label
    assert spans[1].role is SpanRole.BODY


def test_wraparound_line_bands(ir: DocumentIR, sample_book: SampleManifest) -> None:
    fig = BBox.from_tuple(sample_book.figure_bbox)
    para = next(b for b in blocks_of(ir, 1, BlockKind.PARAGRAPH) if sample_book.url in b.source_text)
    assert sample_book.cross_ref in para.source_text
    assert len(para.line_bands) == len(para.lines)
    n = sample_book.wrap_full_width_lines
    full, narrow = para.line_bands[:n], para.line_bands[n:]
    assert all(band.x1 > fig.x0 for band in full)
    assert narrow and all(band.x1 <= fig.x0 for band in narrow)
    assert not any(band.intersects(fig) for band in para.line_bands)


def test_tiny_and_vertical_text_skipped(ir: DocumentIR) -> None:
    for p in ir.pages[:3]:  # 4–5. sayfalar regresyon/dizin sayfaları
        reasons = {b.skip_reason for b in p.blocks if b.kind is BlockKind.COPYRIGHT}
        assert {SkipReason.TINY_FONT, SkipReason.VERTICAL_TEXT} <= reasons
        assert p.blocks[-1].kind is BlockKind.COPYRIGHT


def test_no_translatable_text_inside_figures_except_callouts(ir: DocumentIR) -> None:
    allowed = {BlockKind.DRAWING_CALLOUT, BlockKind.CAPTION}
    for p in ir.pages:
        for b in p.blocks:
            if b.translatable and b.kind not in allowed:
                assert not any(r.contains(b.bbox) for r in p.figure_regions), b.id


def test_domain_selection_changes_labels(sample_book: SampleManifest) -> None:
    ir = PyMuPDFBackend(domains=("programming",)).analyze(sample_book.path, pages=[2])
    # Şekil içinde ≤4 karakterli büyük harf etiketleri her profilde korunur
    labels = {text_of(b) for b in ir.pages[0].blocks if b.kind is BlockKind.DIAGRAM_LABEL}
    assert {"R1", "VCC", "GND"} <= labels


def test_drop_cap_merged(ir: DocumentIR, sample_book: SampleManifest) -> None:
    heads = [b for b in blocks_of(ir, 2, BlockKind.HEADING) if b.source_text == sample_book.drop_cap_heading]
    assert len(heads) == 1
    assert heads[0].lines[0].spans[0].font.size > 20  # büyük ilk harf span'i korunur


def test_copyright_notice_and_rotated_label_in_figure(ir: DocumentIR, sample_book: SampleManifest) -> None:
    blocks = ir.pages[2].blocks
    notice = [b for b in blocks if text_of(b) == sample_book.figure_copyright]
    assert len(notice) == 1 and notice[0].skip_reason is SkipReason.COPYRIGHT_NOTICE
    rotated = [b for b in blocks if text_of(b) == sample_book.rotated_figure_label]
    assert len(rotated) == 1 and not rotated[0].translatable
    assert rotated[0].skip_reason is SkipReason.VERTICAL_TEXT


def test_big_number_heading_not_translatable(sample_book: SampleManifest, tmp_path) -> None:  # type: ignore[no-untyped-def]
    import pymupdf

    from techbook_tr.ingestion import PyMuPDFBackend

    pdf = tmp_path / "unit.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 200), "1", fontsize=75, fontname="helv")
    page.insert_text((72, 260), "UNIT", fontsize=48, fontname="helv")
    for i in range(6):
        page.insert_text((72, 320 + i * 14), "Body text line about direct current motors.", fontsize=10)
    doc.save(pdf)
    ir = PyMuPDFBackend().analyze(pdf)
    one = next(b for b in ir.pages[0].blocks if text_of(b) == "1")
    assert one.kind is BlockKind.HEADING and not one.translatable
    assert one.skip_reason is SkipReason.NO_LETTERS


# --- Sayfa 4: yerleşim regresyonları ------------------------------------------


def test_p4_heading_not_merged_into_paragraph(ir: DocumentIR) -> None:
    headings = [b.source_text for b in blocks_of(ir, 3, BlockKind.HEADING)]
    assert "ROTATION" in headings
    for b in blocks_of(ir, 3, BlockKind.PARAGRAPH):
        assert not b.source_text.startswith("ROTATION")


def test_p4_bullets_one_block_per_item(ir: DocumentIR) -> None:
    items = blocks_of(ir, 3, BlockKind.LIST_ITEM)
    assert len(items) == 3
    assert all(b.source_text.startswith("•") for b in items)
    # Çok satırlı madde tek blokta kalır
    assert any(len(b.lines) > 1 for b in items)


def test_p4_figure_reference_sentence_is_paragraph(ir: DocumentIR) -> None:
    sentence = [b for b in blocks_of(ir, 3) if b.source_text.startswith("Figure 1-7 shows")]
    assert sentence and sentence[0].kind is BlockKind.PARAGRAPH and sentence[0].translatable


def test_p4_units_equation_is_formula(ir: DocumentIR) -> None:
    formulas = blocks_of(ir, 3, BlockKind.FORMULA)
    assert any("ft-lbs" in text_of(b) and not b.translatable for b in formulas)


def test_p4_fraction_linearized(ir: DocumentIR) -> None:
    eqs = [b for b in blocks_of(ir, 3, BlockKind.VERBAL_EQUATION) if "slip" in b.source_text]
    assert len(eqs) == 1
    assert eqs[0].source_text == (
        "Percent slip = (Synchronous speed - Rotor speed) / (Synchronous speed) × 100"
    )


def test_p4_table_is_single_block_not_fraction(ir: DocumentIR) -> None:
    tables = blocks_of(ir, 3, BlockKind.TABLE)
    assert len(tables) == 1
    t = text_of(tables[0])
    assert "H1" in t and "H2" in t  # sayı/kod hücreleri korunan TABLE bloğunda
    assert not tables[0].translatable
    # "Heater" başlık hücresi doğal dil: kendi hücre bloğunda çevrilir (Adım 5)
    cells = blocks_of(ir, 3, BlockKind.TABLE_CELL)
    assert [c.source_text for c in cells] == ["Heater"] and cells[0].translatable
    assert not any("Heater" in b.source_text for b in blocks_of(ir, 3, BlockKind.VERBAL_EQUATION))


def test_p4_footer_zone_body_line_stays_in_paragraph(ir: DocumentIR) -> None:
    last_para = [b for b in blocks_of(ir, 3, BlockKind.PARAGRAPH) if "torque output" in b.source_text]
    assert last_para and last_para[0].translatable
    assert not any("torque output" in b.source_text for b in blocks_of(ir, 3, BlockKind.RUNNING_HEADER))


def test_p4_five_point_copyright_not_header(ir: DocumentIR) -> None:
    last = blocks_of(ir, 3)[-1]
    assert last.kind is BlockKind.COPYRIGHT and last.skip_reason is SkipReason.TINY_FONT


# --- Sayfa 5: dizin ------------------------------------------------------------------------------


def test_p5_index_entries(ir: DocumentIR, sample_book: SampleManifest) -> None:
    blocks = blocks_of(ir, 4)
    body = [b for b in blocks if b.kind not in (BlockKind.RUNNING_HEADER, BlockKind.PAGE_NUMBER)]
    assert body[0].kind is BlockKind.HEADING and body[0].source_text == "INDEX"
    entries = [b.source_text for b in blocks_of(ir, 4, BlockKind.INDEX_ENTRY)]
    # Taşan numara, asılı girintili devam satırı ve 'c ontroller' artefaktı düzeltilmiş
    assert entries == sample_book.index_entries
    # Harf altı çizgisi kesir sanılıp sütunlar birleşmedi
    assert not blocks_of(ir, 4, BlockKind.VERBAL_EQUATION)
    assert not blocks_of(ir, 4, BlockKind.FORMULA)
    letters = [b for b in blocks if b.skip_reason is SkipReason.SECTION_LETTER]
    assert [text_of(b) for b in letters] == ["C", "D"]
    assert all(not b.translatable for b in letters)


# --- Sayfa 6: ek yerleşim regresyonları -------------------------------------------------------


def test_p6_chapter_opener_headings(ir: DocumentIR, sample_book: SampleManifest) -> None:
    headings = [b.source_text for b in blocks_of(ir, 5, BlockKind.HEADING)]
    assert "UNIT" in headings
    assert " ".join(sample_book.p6_opener) in headings
    assert "OBJECTIVES" in headings  # daire olarak çizilmiş 'O' geri kazanıldı
    assert ir.pages[5].figure_regions  # açılış şeridi + fotoğraf şekil bölgesi
    others = blocks_of(ir, 5)
    for b in blocks_of(ir, 5, BlockKind.HEADING):
        # Başlık bantları komşu bloklara (ör. ünite numarası rozeti) taşmaz
        for band in b.line_bands:
            for o in others:
                if o is not b and not o.bbox.intersects(b.lines[0].bbox):
                    assert not band.intersects(o.bbox.expand(-1)), (b.id, o.id)


def test_p6_prose_line_not_figure_text(ir: DocumentIR, sample_book: SampleManifest) -> None:
    b = [b for b in blocks_of(ir, 5) if b.source_text == sample_book.p6_prose]
    assert b and b[0].kind is BlockKind.PARAGRAPH


def test_p6_numeric_fraction_linearized(ir: DocumentIR, sample_book: SampleManifest) -> None:
    eqs = [b.source_text for b in blocks_of(ir, 5) if "Percent slip" in b.source_text]
    assert eqs == [sample_book.p6_fraction_linear]


def test_p6_small_mixed_fraction(ir: DocumentIR, sample_book: SampleManifest) -> None:
    assert any(b.source_text.startswith(sample_book.p6_mixed_fraction) for b in blocks_of(ir, 5))


def test_p6_zero_advance_space_removed(ir: DocumentIR, sample_book: SampleManifest) -> None:
    assert any(b.source_text == sample_book.p6_zero_space for b in blocks_of(ir, 5))


def test_p6_offset_baseline_labels_split(ir: DocumentIR) -> None:
    texts = [text_of(b) for b in blocks_of(ir, 5)]
    assert "L3" in texts and "STOP" in texts
    stop = [b for b in blocks_of(ir, 5) if text_of(b) == "STOP"][0]
    assert stop.kind is BlockKind.DRAWING_CALLOUT and stop.translatable  # START ile tutarlı
    assert "25 POUNDS OF FORCE" in [b.source_text for b in blocks_of(ir, 5, BlockKind.DRAWING_CALLOUT)]
    assert not any("L3 STOP" in t for t in texts)


def test_p6_caption_single_block_outside_figure(ir: DocumentIR, sample_book: SampleManifest) -> None:
    caps = blocks_of(ir, 5, BlockKind.CAPTION)
    assert [b.source_text for b in caps] == [sample_book.p6_caption]
    for f in ir.pages[5].figure_regions:
        assert not f.intersects(caps[0].bbox.expand(-1))
    paras = [b for b in blocks_of(ir, 5, BlockKind.PARAGRAPH) if "armature rotation" in b.source_text]
    assert len(paras) == 1 and paras[0].source_text == sample_book.p6_body
    # Gövde bantları altyazıya taşmaz (altyazı bitince sağa genişleyebilir)
    assert not any(band.intersects(caps[0].bbox.expand(-1)) for band in paras[0].line_bands)
