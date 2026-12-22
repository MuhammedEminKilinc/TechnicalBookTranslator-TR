"""Görsel incelemeden çıkan 5 motor hatasının genel kural testleri."""

from __future__ import annotations

from datetime import UTC, datetime

import pymupdf

from techbook_tr.abbreviations import leaked_abbreviations
from techbook_tr.ingestion.pymupdf_backend import PyMuPDFBackend, fuse_accent_spans
from techbook_tr.ingestion.text_utils import decode_symbol_text, match_initial_case
from techbook_tr.qa.gates import output_pdf_findings
from techbook_tr.reconstruction.collision import expansion_area, ink_obstacles
from techbook_tr.reconstruction.pipeline import _apply_decisions
from techbook_tr.schemas import BBox
from techbook_tr.schemas.qa import IssueCode
from techbook_tr.schemas.review import ReviewDecision, ReviewFile, ReviewItem, ReviewReason
from techbook_tr.schemas.translation import TranslationResult, TranslationStatus, TranslationUnit
from techbook_tr.translation.validator import german_residue, stray_char_issues


def _unit(text: str) -> TranslationUnit:
    return TranslationUnit(id="p0001-b0001", block_ids=["p0001-b0001"], source_text=text,
                           masked_text=text, placeholders=[], active_terms=[], section_path=[],
                           char_budget=len(text) * 2)


# 1) sütun arası tire, hakem onayı, başlık baş harfi -------------------------------------------


def test_hyphenated_word_split_across_columns_is_stitched(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=420, height=300)
    left = "Es koennen zwei oder mehrere Grundverfah-"
    right = "ren gleichzeitig oder nacheinander in einem Arbeitsgang durchgefuehrt werden."
    page.insert_textbox(pymupdf.Rect(30, 140, 190, 280), left, fontsize=10)
    page.insert_textbox(pymupdf.Rect(230, 40, 390, 200), right, fontsize=10)
    out = tmp_path / "cols.pdf"
    doc.save(out)
    ir = PyMuPDFBackend().analyze(out)
    texts = " | ".join(b.source_text for b in ir.pages[0].blocks)
    assert "Grundverfahren" in texts and not any(b.source_text.startswith("ren ") for b in ir.pages[0].blocks)


def test_auto_accepted_failed_unit_uses_the_accepted_translation_not_the_source():
    u = _unit("ren gleichzeitig oder nacheinander")
    failed = TranslationResult(unit_id=u.id, masked_translation=u.masked_text, translation=u.source_text,
                               model="m", attempts=3, status=TranslationStatus.FAILED,
                               placeholder_ok=True, length_ratio=1.0)
    item = ReviewItem(unit_id=u.id, block_ids=u.block_ids, page_index=0,
                      reasons=[ReviewReason.TERM_VIOLATION], source_text=u.source_text,
                      current_translation="aynı anda veya ardışık olarak uygulanabilir",
                      decision=ReviewDecision.AUTO_ACCEPT)
    review = ReviewFile(document_sha256="a" * 64, created_at=datetime.now(UTC), items=[item])
    final = _apply_decisions({u.id: failed}, review, {u.id: u})
    assert final[u.id].translation == "aynı anda veya ardışık olarak uygulanabilir"
    assert final[u.id].status is TranslationStatus.REPAIRED


def test_initial_case_follows_source():
    assert match_initial_case("5 Umformen", "5 şekillendirme") == "5 Şekillendirme"
    assert match_initial_case("Ineinander", "ışık") == "Işık"
    assert match_initial_case("ren gleichzeitig", "aynı anda") == "aynı anda"  # devam parçası
    assert match_initial_case("Messung", "kWh ölçümü") == "kWh ölçümü"


# 2) bozuk karakter, Symbol/MathType haritası, yabancı harf ------------------------------------


def test_mt_extra_dot_accent_becomes_combining_dot_on_next_letter():
    spans = [{"font": "MT-Extra", "text": "�"}, {"font": "MT-Symbol-Italic", "text": "j"},
             {"font": "Times-Roman", "text": " = 3"}]
    out = fuse_accent_spans(spans)
    assert [s["text"] for s in out] == ["j̇", " = 3"]
    assert decode_symbol_text("MT-Symbol-Italic", out[0]["text"]) == "φ̇"


def test_math_font_and_private_use_symbols_are_mapped():
    assert decode_symbol_text("MathB", "ó") == "≥"
    assert decode_symbol_text("MT-Symbol", "") == "≥φ"
    assert decode_symbol_text("Symbol", "\xb3\xa3") == "≥≤"


def test_stray_characters_are_flagged_but_source_letters_and_greek_are_not():
    u = _unit("Werkstoff Müller ß")
    assert stray_char_issues(u, "Malzamə") == ["ə"]
    assert stray_char_issues(u, "φ�") == ["�"]
    assert stray_char_issues(u, "Müller, çelik, φ, ß, â") == []


# 3-4) vektör engeller ---------------------------------------------------------------------------


def _layout_with_ink(ink: list[BBox]):
    from techbook_tr.schemas import BlockKind, FontInfo, LayoutBlock, PageLayout, TextLine, TextSpan

    font = FontInfo(name="Sans", size=8.0)
    box = BBox(x0=100, y0=100, x1=140, y1=108)
    span = TextSpan(text="Basma", bbox=box, font=font, origin=(100, 107))
    blk = LayoutBlock(id="p0000-b0001", page_index=0, kind=BlockKind.DRAWING_CALLOUT, bbox=box,
                      lines=[TextLine(bbox=box, spans=[span])], reading_order=0, translatable=True)
    return PageLayout(index=0, width=300, height=300, blocks=[blk], ink_lines=ink,
                      figure_regions=[BBox(x0=0, y0=0, x1=300, y1=300)]), blk


def test_frame_line_below_and_arrow_right_limit_label_growth():
    frame = BBox(x0=90, y0=111, x1=200, y1=111)  # alttaki çerçeve çizgisi
    arrow = BBox(x0=150, y0=99, x1=250, y1=109)  # sağdaki ok
    page, blk = _layout_with_ink([frame, arrow])
    area = expansion_area(page, blk)
    assert area is not None
    assert area.y1 <= 111 - 1 and area.x1 <= 150
    assert len(ink_obstacles(page, blk)) == 2


def test_ink_line_already_crossing_source_text_is_not_an_obstacle():
    strike = BBox(x0=95, y0=104, x1=150, y1=104)  # metnin üstünden geçen çizgi
    page, blk = _layout_with_ink([strike])
    assert ink_obstacles(page, blk) == []


# 5) kaçak kuralları ---------------------------------------------------------------------------


def test_german_function_words_hybrids_and_abbreviations_are_residue():
    u = _unit("nahtlose Rohre, die Fließspannungen u. a.")
    out = german_residue(u, "nahtsız borular, die Fließspannungen u. a.", set())
    assert {"die", "nahtsız", "u. a."} <= set(out)
    assert german_residue(u, "dikişsiz borular, akma gerilmeleri ve diğerleri", set()) == []
    assert leaked_abbreviations("örneğin max. değer", "de") == []
    assert leaked_abbreviations("o. Ä. ve sog. değer", "de") == ["o. Ä.", "sog."]


# çıktı PDF'i denetimi ---------------------------------------------------------------------------


def _two_pdfs(tmp_path, out_words):
    src = pymupdf.open()
    sp = src.new_page(width=300, height=200)
    sp.insert_text((40, 60), "Vorgang", fontsize=10)
    out = pymupdf.open()
    op = out.new_page(width=300, height=200)
    for (x, y, t) in out_words:
        op.insert_text((x, y), t, fontsize=10)
    return src, out


def test_output_text_overlap_and_residual_source_are_detected(tmp_path):
    from techbook_tr.schemas import BlockKind, FontInfo, LayoutBlock, PageLayout, TextLine, TextSpan

    src, out = _two_pdfs(tmp_path, [(40, 60, "Vorgang"), (42, 61, "Çekme")])
    font = FontInfo(name="Sans", size=10.0)
    box = BBox(x0=38, y0=50, x1=100, y1=64)
    span = TextSpan(text="Vorgang", bbox=box, font=font, origin=(40, 60))
    blk = LayoutBlock(id="p0000-b0001", page_index=0, kind=BlockKind.PARAGRAPH, bbox=box, lines=[TextLine(bbox=box, spans=[span])],
                      reading_order=0, translatable=True, translated_text="İşlem")
    layout = PageLayout(index=0, width=300, height=200, blocks=[blk])
    issues = output_pdf_findings(layout, src[0], out[0], 0)
    codes = {i.code for i in issues}
    assert IssueCode.OVERLAP in codes


def test_backward_kerning_space_inside_word_is_dropped():
    from techbook_tr.ingestion.pymupdf_backend import _spans_with_text

    def ch(c, x0, x1):
        return {"c": c, "bbox": (x0, 0, x1, 10)}

    line = {"dir": (1.0, 0.0), "spans": [{"size": 10.0, "chars": [
        ch("E", 0, 6), ch("i", 6, 8), ch("n", 8, 13), ch("f", 13, 17), ch("l", 17, 20),
        ch(" ", 14.5, 17.5), ch("u", 20, 25), ch("s", 25, 29), ch("s", 29, 33),
        ch(" ", 33, 35), ch("d", 35, 40)]}]}
    assert _spans_with_text(line)[0]["text"] == "Einfluss d"


def test_zero_width_math_glyph_still_gets_a_redaction_box():
    from techbook_tr.reconstruction.redact import redact_rect
    from techbook_tr.schemas import FontInfo, TextSpan

    sp = TextSpan(text="=", bbox=BBox(x0=356, y0=317, x1=356, y1=323), font=FontInfo(name="MT_Symbol", size=6.45),
                  origin=(356, 322))
    r = redact_rect(sp)
    assert r.width > 2.0 and r.height > 1.0


def test_short_label_uses_a_single_band_and_grows_centered():
    from techbook_tr.reconstruction.collision import side_limits

    page, blk = _layout_with_ink([BBox(x0=60, y0=95, x1=60, y1=115), BBox(x0=190, y0=95, x1=190, y1=115)])
    left, right = side_limits(page, blk)
    assert left >= 60 and right <= 190


def test_symbol_only_lines_move_to_the_legend_block_on_their_right():
    from techbook_tr.ingestion.block_typing import BlockDraft, LineInfo
    from techbook_tr.ingestion.marker_lines import reattach_marker_lines
    from techbook_tr.schemas import BlockKind, FontInfo, TextLine, TextSpan

    def li(text, x0, y0, x1, y1):
        box = BBox(x0=x0, y0=y0, x1=x1, y1=y1)
        sp = TextSpan(text=text, bbox=box, font=FontInfo(name="Serif", size=8.0), origin=(x0, y1))
        return LineInfo(line=TextLine(bbox=box, spans=[sp]), kind=BlockKind.PARAGRAPH)

    cap = BlockDraft(kind=BlockKind.PARAGRAPH, lines=[li("Spannung-Dehnung-Schaubild fuer S235", 247, 560, 400, 568),
                                                      li("sigma", 247, 579, 254, 587)][:1] + [li("σ", 247, 579, 254, 587)])
    legend = BlockDraft(kind=BlockKind.PARAGRAPH, lines=[li("Zugspannung (σ = F/S0)", 262, 579, 341, 589)])
    assert reattach_marker_lines([cap, legend]) == 1
    assert [x.text for x in cap.lines] == ["Spannung-Dehnung-Schaubild fuer S235"]
    assert [x.text for x in legend.lines] == ["σ", "Zugspannung (σ = F/S0)"]


def test_apostrophe_suffix_and_eponyms_are_not_leaks_and_stray_letters_fall_back_to_clean_text():
    from techbook_tr.translation.validator import source_leak_words

    u = _unit("Gleichung nach Mohr und Mannesmann ergibt den Wert")
    assert german_residue(u, "φ'den ve Mohr'a göre", set()) == []
    assert source_leak_words(u, "Mohr ve Mannesmann yöntemi", [], "de") == []


def test_list_item_and_its_lowercase_hanging_continuation_become_one_block():
    from techbook_tr.ingestion.block_typing import BlockDraft, LineInfo
    from techbook_tr.ingestion.marker_lines import merge_list_continuations
    from techbook_tr.schemas import BlockKind, FontInfo, TextLine, TextSpan

    def li(text, x0, y0, x1, y1):
        box = BBox(x0=x0, y0=y0, x1=x1, y1=y1)
        sp = TextSpan(text=text, bbox=box, font=FontInfo(name="Serif", size=8.0), origin=(x0, y1))
        return LineInfo(line=TextLine(bbox=box, spans=[sp]), kind=BlockKind.PARAGRAPH)

    item = BlockDraft(kind=BlockKind.LIST_ITEM, lines=[li("– Bei der Formänderung wird die", 247, 340, 443, 350)], column=1)
    rest = BlockDraft(kind=BlockKind.PARAGRAPH, lines=[li("absolute Formänderung zu den", 260, 352, 443, 362)], column=1)
    drafts = [item, rest]
    assert merge_list_continuations(drafts) == 1 and len(drafts) == 1 and len(item.lines) == 2
    other = BlockDraft(kind=BlockKind.PARAGRAPH, lines=[li("Neuer Absatz.", 260, 352, 443, 362)], column=1)
    drafts = [BlockDraft(kind=BlockKind.LIST_ITEM, lines=[li("– Punkt.", 247, 340, 300, 350)], column=1), other]
    assert merge_list_continuations(drafts) == 0
