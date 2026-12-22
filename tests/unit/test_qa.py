"""Adım 7 birim testleri: QA kapıları/rapor, sözlük yeniden hedefleme, büyük harf, serif satır aralığı."""

from __future__ import annotations

import numpy as np
import pytest

from techbook_tr.config import FitSettings, Settings
from techbook_tr.glossary import load_seeds
from techbook_tr.glossary.matcher import TermMatcher
from techbook_tr.protection import mask_text
from techbook_tr.protection.masker import is_all_caps, upper_outside_tokens
from techbook_tr.qa import build_html, changed_outside, collect, pick_visual_pages
from techbook_tr.qa.gates import numbers_in, translation_gates
from techbook_tr.reconstruction import Fitter, FontRegistry
from techbook_tr.schemas import BBox, BlockKind, LayoutBlock, TextLine, TextSpan
from techbook_tr.schemas.document import FontInfo, SpanRole
from techbook_tr.schemas.qa import IssueCode, PageQA, QAIssue, QAReport, Severity
from techbook_tr.schemas.translation import TranslationResult, TranslationStatus
from techbook_tr.translation import FakeTranslator, TranslationEngine
from techbook_tr.translation.retarget import retarget, suffix_compatible

SHA = "0" * 64


def bb(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1)


# ------------------------------------------------------------------ BÜYÜK HARF


def test_all_caps_detection_ignores_tokens() -> None:
    assert is_all_caps("TORQUE OF <UNIT_001>")
    assert is_all_caps("<b>FIGURE</b> SHOWS <REF_001>")
    assert not is_all_caps("Torque of <UNIT_001>")
    assert not is_all_caps("<UNIT_001> A")  # çok kısa


def test_upper_outside_tokens_turkish() -> None:
    assert upper_outside_tokens("<b>şift</b> değeri <UNIT_001> ile ı") == \
        "<b>ŞİFT</b> DEĞERİ <UNIT_001> İLE I"


def test_engine_keeps_source_uppercase() -> None:
    u = mask_text("TORQUE OF 25 FOOT-POUNDS")
    fake = FakeTranslator(fn=lambda _u: "25 fit-libre tork değeri")
    out = TranslationEngine(fake, settings=Settings().translation).translate_units_sync([u])
    assert out.results[0].translation == "25 FİT-LİBRE TORK DEĞERİ"


def test_engine_mixed_case_untouched() -> None:
    u = mask_text("Torque of 25 foot-pounds")
    fake = FakeTranslator(fn=lambda _u: "25 fit-libre tork")
    out = TranslationEngine(fake, settings=Settings().translation).translate_units_sync([u])
    assert out.results[0].translation == "25 fit-libre tork"


# ------------------------------------------------------------------ tohum sözlük


def test_seed_pound_and_ft_lbs() -> None:
    for dom in ("electrical", "mechanical"):
        m = TermMatcher(load_seeds([dom]))
        found = {e.source: e.target for e in m.find("25 pounds and 30 ft-lbs")}
        assert found.get("pound") == "libre"
        assert found.get("ft-lb") == "fit-libre"


# ------------------------------------------------------------------ serif satır aralığı


def make_block(lines: int, *, serif: bool, size: float = 10, width: float = 300,
               kind: BlockKind = BlockKind.PARAGRAPH, gap: float = 1.0) -> LayoutBlock:
    font = FontInfo(name="Times-Roman" if serif else "Helvetica", size=size, is_serif=serif)
    tls = []
    for k in range(lines):
        y = 100 + k * size * gap
        box = bb(50, y, 50 + width, y + size * 0.95)
        tls.append(TextLine(bbox=box, spans=[TextSpan(text="word " * 10, bbox=box, font=font,
                                                      origin=(50, y + size * 0.8),
                                                      role=SpanRole.BODY)]))
    return LayoutBlock(id="p0000-b0001", page_index=0, kind=kind,
                       bbox=bb(50, 100, 50 + width, 100 + lines * size * gap), lines=tls,
                       reading_order=0)


@pytest.fixture(scope="module")
def reg() -> FontRegistry:
    return FontRegistry.load()


def test_serif_body_keeps_line_height_floor(reg: FontRegistry) -> None:
    """Kaynak 1.0 aralıklı serif paragraf: sığdırma 1.15 altına inmeden ölçekle çözmeli."""
    s = FitSettings()
    fr = Fitter(reg, s).fit(make_block(4, serif=True), "çeviri metni ğüşç " * 9)
    assert fr.fitted
    assert fr.plan.line_height >= s.serif_min_line_height - 1e-6
    assert "tight" not in fr.steps


def test_sans_block_may_use_tight_line_height(reg: FontRegistry) -> None:
    s = FitSettings()
    fr = Fitter(reg, s).fit(make_block(4, serif=False), "çeviri metni ğüşç " * 9)
    assert fr.fitted and fr.plan.line_height < s.serif_min_line_height


def test_serif_tight_only_as_last_resort(reg: FontRegistry) -> None:
    s = FitSettings()
    fr = Fitter(reg, s).fit(make_block(3, serif=True), "çok uzun Türkçe çeviri " * 14)
    if "tight" in fr.steps:  # kullanıldıysa ölçek tükenmiş olmalı
        assert fr.plan.line_height < s.serif_min_line_height
        assert "scale" in fr.steps


# ------------------------------------------------------------------ sözlük yeniden hedefleme


@pytest.mark.parametrize(("text", "old", "new", "expected"), [
    ("Motorun torku arttı.", "tork", "burulma", None),  # tork→burulma: bitiş uyumsuz (k/a)
    ("kaymanın etkisi", "kayma", "akma", "akmanın etkisi"),
    ("KAYMA DEĞERİ", "kayma", "akma", "AKMA DEĞERİ"),
    ("Kayma hızı", "kayma", "akma", "Akma hızı"),
    ("bir kasnak (tork)", "tork", "moment", "bir kasnak (moment)"),
    ("rotorda", "rotor", "endüvi", None),  # ünlü uyumu değişiyor → yeniden çevir
    ("başka metin", "kayma", "akma", None),  # eski karşılık yok
])
def test_retarget(text: str, old: str, new: str, expected: str | None) -> None:
    assert retarget(text, old, new) == expected


def test_suffix_softening_is_unsafe() -> None:
    assert not suffix_compatible("rotor", "kasnak", "u")
    assert suffix_compatible("kayma", "akma", "nın")


# ------------------------------------------------------------------ kapılar ve rapor


def test_translation_gates_flags_integrity_and_untranslated() -> None:
    u1, u2 = mask_text("Apply 25 volts.", unit_id="p0001-b0001"), mask_text("Hello.", unit_id="p0001-b0002")
    results = {
        u1.id: TranslationResult(unit_id=u1.id, masked_translation="Uygula volt.", translation="x",
                                 model="m", attempts=1, status=TranslationStatus.OK,
                                 placeholder_ok=True, length_ratio=1.0),
        u2.id: TranslationResult(unit_id=u2.id, masked_translation="", translation="Hello.",
                                 model="m", attempts=1, status=TranslationStatus.FAILED,
                                 placeholder_ok=False, length_ratio=1.0),
    }
    codes = {(i.code, i.page_index) for i in translation_gates([u1, u2], results)}
    assert (IssueCode.PLACEHOLDER_MISSING, 1) in codes
    assert (IssueCode.UNTRANSLATED, 1) in codes


def test_numbers_in_canonical() -> None:
    assert numbers_in("1,000 rpm ve 2.5 A, 25") == numbers_in("25; 1,000 rpm 2.5")


def test_changed_outside_ignores_masks() -> None:
    a = np.full((100, 100), 255, np.uint8)
    b = a.copy()
    b[10:20, 10:20] = 0  # maskeli metin bölgesi
    b[80:85, 80:90] = 0  # maske dışı değişim
    n, box = changed_outside(a, b, [bb(0, 0, 30, 30)], dpi=72, tol=60)
    assert n == 50 and box is not None and box.x0 == pytest.approx(80)
    n2, _ = changed_outside(a, b, [bb(0, 0, 30, 30), bb(75, 75, 95, 95)], dpi=72, tol=60)
    assert n2 == 0


def test_collect_dedups_and_sorts() -> None:
    i1 = QAIssue(code=IssueCode.OVERFLOW, severity=Severity.WARN, page_index=0, message="a")
    i2 = QAIssue(code=IssueCode.TOFU_GLYPH, severity=Severity.ERROR, page_index=0, message="b")
    pages = collect([0, 1], [i1, i2], [i1])
    assert [len(p.issues) for p in pages] == [2, 0]
    assert pages[0].issues[0].severity is Severity.ERROR


def test_pick_visual_pages_prioritises_errors() -> None:
    def issue(p: int, sev: Severity) -> QAIssue:
        return QAIssue(code=IssueCode.OVERLAP, severity=sev, page_index=p, message="x")

    pages = [PageQA(page_index=0, issues=[issue(0, Severity.WARN)]),
             PageQA(page_index=1, issues=[issue(1, Severity.ERROR)]),
             PageQA(page_index=2), PageQA(page_index=3, issues=[issue(3, Severity.INFO)])]
    assert pick_visual_pages(pages, limit=1) == [1]
    assert pick_visual_pages(pages, extra=[2], limit=2) == [1, 2]
    assert pick_visual_pages(pages, limit=10) == [0, 1, 3]


def test_html_report_escapes_and_lists() -> None:
    rep = QAReport(document_sha256=SHA, source_pdf="kitap.pdf", output_pdf="out.pdf", units=3,
                   pages=[PageQA(page_index=0, preview_png="qa/page_0001.png", issues=[
                       QAIssue(code=IssueCode.OVERFLOW, severity=Severity.WARN, page_index=0,
                               block_id="p0000-b0001", message="<script>taşma</script>")])])
    html = build_html(rep)
    assert "<script>taşma" not in html and "&lt;script&gt;" in html
    assert "qa/page_0001.png" in html and "Taşma" in html and "GEÇTİ" in html


def test_caps_ascii_i_passes_term_check_and_is_recased() -> None:
    """'TORQUE OF 25 FOOT-POUNDS' → '25 FIT-LIBRE TORK' (ASCII I) terim ihlali sayılmamalı."""
    g = load_seeds(["mechanical"])
    u = mask_text("TORQUE OF 25 FOOT-POUNDS")
    fake = FakeTranslator(fn=lambda _u: "25 FIT-LIBRE TORK")
    out = TranslationEngine(fake, glossary=g, settings=Settings().translation,
                            domains=["mechanical"]).translate_units_sync([u])
    r = out.results[0]
    assert r.status is TranslationStatus.OK, out.review_items
    assert r.translation == "25 FİT-LİBRE TORK"
