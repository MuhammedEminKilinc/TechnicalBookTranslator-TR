"""v1.2.0: taranmış PDF kalite kurallarının birim testleri."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
import pytest

from techbook_tr.config import FitSettings, TranslationSettings, default_profiles
from techbook_tr.glossary import TermCandidate, TermSource
from techbook_tr.glossary.auto import BookGlossaryBuilder
from techbook_tr.glossary.builder import FakeTermTranslator, is_unusable_target
from techbook_tr.glossary.extractor import TermExtractor
from techbook_tr.glossary.morph import is_common_word
from techbook_tr.ingestion.ocr_backend import (
    OcrBackend,
    OcrPageAnalyzer,
    _Draft,
    code_line_flags,
    ink_color,
    is_toc_row,
    normalize_body_sizes,
    ocr_item,
    tabular_runs,
)
from techbook_tr.protection import mask_text
from techbook_tr.reconstruction import Fitter, FontRegistry
from techbook_tr.reconstruction.monolingual import draw_fit, plan_page
from techbook_tr.schemas import (
    BBox,
    BlockKind,
    DocumentIR,
    DomainProfile,
    Glossary,
    GlossaryEntry,
    LayoutBlock,
    PageKind,
    PageLayout,
    TermOrigin,
    TermPolicy,
    TextLine,
    TextSpan,
)
from techbook_tr.schemas.document import FontInfo
from techbook_tr.translation import FakeTranslator, TranslationEngine, TranslationValidator
from techbook_tr.translation.validator import is_soft_term, target_pattern, term_violations, tr_lower

NEGATIVE = re.compile(r"\b(?:not|never|don't|do not|avoid|without|no)\b", re.IGNORECASE)


def bb(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1)


def entry(src: str, tgt: str, **kw: Any) -> GlossaryEntry:
    return GlossaryEntry(source=src, target=tgt, policy=TermPolicy.FIXED, **kw)


# ------------------------------------------------------------------ 1. otomatik sözlük + doğrulama


def test_soft_terms_do_not_fail_validation_but_locked_do() -> None:
    soft = entry("armature", "endüvi")  # kilitsiz otomatik
    locked = entry("brush", "fırça", locked=True, origin=TermOrigin.SEED)
    assert is_soft_term(soft) and not is_soft_term(locked)
    text = "Rotorda sargı var."
    assert term_violations(text, [soft, locked]) == [soft, locked]  # çıplak çağrı: eskisi gibi katı
    assert term_violations(text, [soft, locked], only_locked=True) == [locked]
    u = mask_text("The armature and brush.", unit_id="a")
    assert not TranslationValidator().check(u, "Rotor ve fırça.", [soft]).ok
    assert TranslationValidator(strict_only_locked=True).check(u, "Rotor ve fırça.", [soft]).ok
    assert not TranslationValidator(strict_only_locked=True).check(u, "Rotor ve kıl.", [locked]).ok


def test_engine_keeps_good_paragraph_when_only_auto_term_missing() -> None:
    soft = entry("armature", "endüvi")
    g = Glossary(domain=DomainProfile(domain="electrical", rule_profiles=["electrical"]),
                 entries=[soft])
    u = mask_text("The armature has 12 coils.", unit_id="a")
    fake = FakeTranslator(fn=lambda x: "Rotorda 12 bobin var.")
    eng = TranslationEngine(fake, glossary=g, profile=default_profiles()["local"],
                            settings=TranslationSettings(), strict_only_locked=True)
    r = eng.translate_units_sync([u]).results[0]
    assert r.status.value == "ok" and r.translation == "Rotorda 12 bobin var."
    assert fake.repair_calls == []


@pytest.mark.parametrize("target,text", [
    ("servo yükselteç", "servo yükselteçleri"),
    ("servo yükselteci", "servo yükselteçleri"),
    ("ferrit mıknatıs", "ferrit mıknatıslar"),
    ("ferrit mıknatısı", "ferrit mıknatıslar"),
    ("rotor çubuğu", "rotor çubukları"),
    ("alan sargısı", "alan sargıları"),
    ("DC motoru", "DC motorları"),
    ("kitabı", "kitaplar"),
    ("kanadı", "kanatlar"),
])
def test_target_pattern_softening_and_possessive_plural(target: str, text: str) -> None:
    assert target_pattern(target).search(tr_lower(text))


def test_target_pattern_still_rejects_other_words() -> None:
    assert not target_pattern("servo yükselteç").search("servo sürücü")
    assert not target_pattern("ferrit mıknatıs").search("ferrit çubuk")


def test_common_words_never_become_auto_candidates() -> None:
    for w in ("obtain", "substituting", "hand", "hence", "directly", "less", "lower", "change",
              "action", "state", "work", "rise", "zero", "south", "drop", "wave", "datum"):
        assert is_common_word(w), w
    from techbook_tr.schemas.document import PageLayout as PL

    def blk(i: int, text: str) -> LayoutBlock:
        font = FontInfo(name="Times", size=10, is_serif=True)
        box = bb(50, 100 + 14 * i, 400, 112 + 14 * i)
        ln = TextLine(bbox=box, spans=[TextSpan(text=text, bbox=box, font=font,
                                                origin=(50, 110 + 14 * i))])
        return LayoutBlock(id=f"p0000-b{i + 1:04d}", page_index=0, kind=BlockKind.PARAGRAPH,
                           bbox=box, lines=[ln], reading_order=i)

    texts = ["We obtain the rise directly when the wave drop changes; the datum is zero. " * 3] * 5
    ir = DocumentIR(source_path="x.pdf", source_sha256="0" * 64, page_count=1,
                    pages=[PL(index=0, width=500, height=700, kind=PageKind.VECTOR,
                              blocks=[blk(i, t) for i, t in enumerate(texts)])])
    found = {c.source for c in TermExtractor().extract(ir)}
    assert not found & {"obtain", "rise", "directly", "wave", "drop", "datum", "zero", "change"}


@pytest.mark.parametrize("src,policy,target,bad", [
    ("magnet", "fixed", "magnet", True),  # sıradan kelime kaynakla aynı
    ("datum", "fixed", "datum", True),
    ("obtain", "fixed", "elde etmek", True),  # mastar
    ("wave", "fixed", "dalganın", True),  # çekimli
    ("armature", "fixed", "endüvi", False),
    ("PWM", "fixed", "PWM", False),  # kısaltma
    ("Hall", "fixed", "Hall", False),  # özel ad
    ("hand", "keep", None, True),  # genel kelime keep ile de girmez
])
def test_unusable_auto_targets(src: str, policy: str, target: str | None, bad: bool) -> None:
    c = TermCandidate(source=src, sources=[TermSource.BODY])
    assert is_unusable_target(c, policy, target) is bad


def test_auto_glossary_drops_bad_llm_rows(tmp_path: Path) -> None:
    from techbook_tr.glossary.builder import build_glossary

    cands = [TermCandidate(source=s, score=2.0, sources=[TermSource.BODY])
             for s in ("magnet", "armature", "obtain")]
    tr = FakeTermTranslator({"magnet": "magnet", "armature": "endüvi", "obtain": "elde etmek"})
    g = build_glossary(cands, DomainProfile(domain="electrical", rule_profiles=["electrical"]),
                       translator=tr)
    assert [e.source for e in g.entries] == ["armature"]
    assert BookGlossaryBuilder(["electrical"], auto=True).auto  # sınıf içe aktarılabilir


def test_motor_seed_terms_are_locked() -> None:
    from techbook_tr.glossary.seed import load_seeds

    seed = load_seeds(["electrical"], [])
    want = {"slot": "oluk", "slotted": "oluklu", "slotless": "oluksuz", "coreless": "çekirdeksiz",
            "moving-coil": "hareketli bobinli", "flux": "akı", "flux density": "akı yoğunluğu",
            "magnet": "mıknatıs", "permanent magnet": "sabit mıknatıs",
            "permanent-magnet": "sabit mıknatıs", "ferrite magnet": "ferrit mıknatıs",
            "coercive force": "koersitif kuvvet", "loss": "kayıp", "supply": "besleme",
            "emitter": "emiter", "driven": "sürülen", "deadpoint": "ölü nokta",
            "tachogenerator": "takojeneratör", "transfer function": "transfer fonksiyonu",
            "terminal voltage": "uç gerilimi", "cogging": "vuruntu"}
    by = {e.source: e for e in seed.entries}
    for src, tgt in want.items():
        assert by[src].target == tgt and by[src].locked, src


# ------------------------------------------------------------------ 2. CJK / Kiril sızıntısı


def test_foreign_script_is_a_validation_error_with_positive_repair() -> None:
    u = mask_text("A large batch of magnets for field excitation.", unit_id="a")
    rep = TranslationValidator().check(u, "Alan için 大批 mıknatıs ve 励磁 sargısı.")
    assert not rep.ok and rep.foreign_script == ["大批", "励磁"]
    assert any("Write all words in Turkish Latin script." in f for f in rep.repair_instructions())
    assert not NEGATIVE.search(" ".join(rep.repair_instructions()))
    cyr = TranslationValidator().check(u, "Büyük обмотка mıknatıs yığını.")
    assert cyr.foreign_script == ["обмотка"]
    assert TranslationValidator().check(u, "Büyük bir mıknatıs yığını.").ok


def test_foreign_script_in_source_is_tolerated() -> None:
    u = mask_text("The Chinese term 励磁 means excitation of the field winding.", unit_id="a")
    assert TranslationValidator().check(u, "Çince 励磁 terimi alan sargısının uyarılması demektir.").ok


def test_engine_repairs_foreign_script() -> None:
    u = mask_text("The brush rides on the commutator surface smoothly.", unit_id="a")
    fake = FakeTranslator(fn=lambda x: "Fırça komütatör 编辑 yüzeyinde düzgün gezer.",
                          repair_fn=lambda x, prev, fixes: "Fırça komütatör yüzeyinde düzgün gezer.")
    eng = TranslationEngine(fake, profile=default_profiles()["local"],
                            settings=TranslationSettings(), strict_only_locked=True)
    r = eng.translate_units_sync([u]).results[0]
    assert r.status.value == "repaired" and "编辑" not in r.translation


# ------------------------------------------------------------------ 3. punto / font tutarlılığı


def _scan_block(bid: int, kind: BlockKind, y0: float, n_lines: int, size: float, text: str,
                width: float = 300.0) -> LayoutBlock:
    bold = kind is BlockKind.HEADING
    font = FontInfo(name="OCR-Serif-Bold" if bold else "OCR-Serif", size=size, is_serif=True,
                    is_bold=bold)
    lines = []
    for k in range(n_lines):
        y = y0 + k * size * 1.2
        box = bb(50, y, 50 + width, y + size * 1.1)
        lines.append(TextLine(bbox=box, spans=[TextSpan(text="word " * 10, bbox=box, font=font,
                                                        origin=(50, y + size * 0.85))]))
    block = LayoutBlock(id=f"p0000-b{bid:04d}", page_index=0, kind=kind,
                        bbox=bb(50, y0, 50 + width, y0 + n_lines * size * 1.2), lines=lines,
                        reading_order=bid, detector="ocr")
    return block.model_copy(update={"translated_text": text})


@pytest.fixture(scope="module")
def reg() -> FontRegistry:
    return FontRegistry.load()


def _page(blocks: list[LayoutBlock]) -> PageLayout:
    return PageLayout(index=0, width=439.2, height=666.0, kind=PageKind.SCANNED, blocks=blocks)


def test_scanned_page_body_paragraphs_share_one_size(reg: FontRegistry) -> None:
    short = "Kısa bir paragraf. " * 8
    long_ = "Bu paragraf özgün metinden belirgin biçimde daha uzun bir Türkçe çeviri içerir. " * 6
    blocks = [_scan_block(1, BlockKind.PARAGRAPH, 100, 4, 10.0, short),
              _scan_block(2, BlockKind.PARAGRAPH, 200, 4, 10.0, long_),
              _scan_block(3, BlockKind.PARAGRAPH, 300, 4, 10.0, short)]
    page = _page(blocks)
    res = plan_page(page, Fitter(reg, FitSettings()))
    sizes = {round(b.render_plan.font_size, 1) for b in page.blocks if b.render_plan}
    assert len(res.fits) == 3 and len(sizes) == 1, sizes


def test_extremely_squeezed_paragraph_stays_separate(reg: FontRegistry) -> None:
    ok = "Normal uzunlukta bir paragraf metni. " * 5
    huge = "Çok uzun çeviri metni sıkıştırma gerektirir. " * 30
    blocks = [_scan_block(1, BlockKind.PARAGRAPH, 100, 5, 10.0, ok),
              _scan_block(2, BlockKind.PARAGRAPH, 200, 5, 10.0, ok),
              _scan_block(3, BlockKind.PARAGRAPH, 300, 2, 10.0, huge)]
    page = _page(blocks)
    plan_page(page, Fitter(reg, FitSettings()))
    sz = [b.render_plan.font_size for b in page.blocks if b.render_plan]
    assert sz[0] == sz[1] and sz[2] <= sz[0]


def test_heading_never_smaller_than_body(reg: FontRegistry) -> None:
    body = "Gövde paragrafı Türkçe metni. " * 6
    heading = "Çok uzun bir bölüm başlığı çevirisi burada yer alır ve daha da uzar gider"
    blocks = [_scan_block(1, BlockKind.HEADING, 80, 1, 10.5, heading, width=200),
              _scan_block(2, BlockKind.PARAGRAPH, 140, 5, 10.0, body),
              _scan_block(3, BlockKind.PARAGRAPH, 260, 5, 10.0, body)]
    page = _page(blocks)
    plan_page(page, Fitter(reg, FitSettings()))
    by = {b.id: b.render_plan for b in page.blocks}
    body_size = by["p0000-b0002"].font_size  # type: ignore[union-attr]
    assert by["p0000-b0001"].font_size >= body_size - 0.05  # type: ignore[union-attr]


def _draft(size: float, n_lines: int, y0: float, kind: BlockKind = BlockKind.PARAGRAPH) -> _Draft:
    lines = []
    for i in range(n_lines):
        y = y0 + i * 14
        box = bb(50, y, 300, y + 12)
        font = FontInfo(name="OCR-Serif", size=size, is_serif=True)
        lines.append(TextLine(bbox=box, spans=[TextSpan(text="t", bbox=box, font=font,
                                                        origin=(50, y + 10))]))
    return _Draft(kind, bb(50, y0, 300, y0 + n_lines * 14), lines, 0.9)


def test_ocr_heading_font_is_serif_bold_and_not_below_body() -> None:
    a = OcrPageAnalyzer(engine=None)  # type: ignore[arg-type]
    white = np.full((200, 400, 3), 255, dtype=np.uint8)
    ln = a._text_line(bb(10, 10, 200, 24), 21, "Preface", BlockKind.HEADING, white, 1.0, 14.0)
    f = ln.spans[0].font
    assert f.name == "OCR-Serif-Bold" and f.is_serif and f.is_bold
    drafts = [_draft(10.0, 5, 100), _draft(10.0, 5, 200), _draft(10.0, 5, 300),
              _draft(8.0, 1, 40, kind=BlockKind.HEADING)]
    med = normalize_body_sizes(drafts)
    assert med is not None and drafts[3].lines[0].spans[0].font.size >= med


# ------------------------------------------------------------------ 4. koyu zemin yazı rengi


def test_ink_color_on_dark_cover_is_light_text() -> None:
    img = np.zeros((40, 200, 3), dtype=np.uint8)
    img[:] = (40, 52, 30)  # koyu zeytin yeşili zemin
    img[12:24, 20:180] = (225, 205, 150)  # krem/sarı yazı (≈ %36 alan değil: ince şeritler)
    img[16:20, 20:180] = (40, 52, 30)
    c = ink_color(img)
    r, g, b = (c >> 16) & 255, (c >> 8) & 255, c & 255
    assert r > 180 and g > 160 and b > 100


def test_ink_color_light_paper_unchanged() -> None:
    img = np.full((40, 200, 3), 250, dtype=np.uint8)
    img[15:22, 20:180] = (10, 10, 10)
    assert ink_color(img) == 0


# ------------------------------------------------------------------ 5. içindekiler / kod / OCR yönlendirme


@pytest.mark.parametrize("text,ok", [
    ("1.1 Names of the machine parts 2", True),
    ("2 STRUCTURE OF PERMANENT-MAGNET DC MOTORS 19", True),
    ("Preface to the first edition vii", True),
    ("Index of terms ........ 201", True),
    ("Copper 8.96 12", False),  # veri satırı
    ("10 kg 12", False),
    ("Rotor", False),
])
def test_toc_row_detection(text: str, ok: bool) -> None:
    assert is_toc_row(text) is ok


def _toc_items() -> list[Any]:
    rows = [("1.1 Names of the machine parts", "2"), ("1.2 Force on a live conductor", "3"),
            ("1.3 Voltage, speed and torque", "5"), ("1.4 Reading a nameplate", "6")]
    items = []
    for n, (title, page) in enumerate(rows):
        y = 100 + 12 * n
        items.append(ocr_item(bb(50, y, 200, y + 10), title, 0.95, [(50, 200)]))
        items.append(ocr_item(bb(340, y, 350, y + 10), page, 0.95, [(340, 350)]))
    return items


def test_toc_rows_are_not_tables_and_stay_separate_lines() -> None:
    items = _toc_items()
    assert all(not f for f, _ in tabular_runs(items))
    a = OcrPageAnalyzer(engine=None)  # type: ignore[arg-type]
    white = np.full((800, 600, 3), 255, dtype=np.uint8)
    drafts = a._drafts_for(items, BlockKind.PARAGRAPH, None, white, 1.0)
    assert len(drafts) == 4 and all(d.kind is BlockKind.PARAGRAPH and len(d.lines) == 1
                                    for d in drafts)
    assert drafts[0].lines[0].text.endswith("parts 2")
    blk = a._block(drafts[0], 6, 0, 0)
    assert blk.translatable


def test_line_numbered_listing_becomes_protected_code_block() -> None:
    texts = ["100 '******", "140 V = 12", "370 IF A > B THEN 410", "410 END"]
    assert code_line_flags(texts) == [True] * 4
    assert code_line_flags(["100 only one", "A normal line", "7 apples"]) == [False] * 3
    items = [ocr_item(bb(60, 100 + 12 * i, 250, 110 + 12 * i), t, 0.95) for i, t in enumerate(texts)]
    para = [ocr_item(bb(60, 200, 330, 210), "The program above computes the characteristic.", 0.95)]
    a = OcrPageAnalyzer(engine=None)  # type: ignore[arg-type]
    white = np.full((800, 600, 3), 255, dtype=np.uint8)
    drafts = a._drafts_for(items + para, BlockKind.PARAGRAPH, None, white, 1.0)
    code = [d for d in drafts if d.kind is BlockKind.CODE]
    assert len(code) == 1 and len(code[0].lines) == 4
    blk = a._block(code[0], 122, 0, 0)
    assert blk.kind is BlockKind.CODE and not blk.translatable


def _invisible_text_pdf(tmp_path: Path, rotate: int = 0) -> pymupdf.Document:
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    page.insert_text((40, 100), "invisible ocr layer text " * 3, fontsize=10, render_mode=3)
    page.set_rotation(rotate)
    return doc


@pytest.mark.parametrize("kind", [PageKind.MIXED, PageKind.VECTOR])
def test_invisible_text_pages_go_to_ocr_for_vector_too(tmp_path: Path, kind: PageKind) -> None:
    doc = _invisible_text_pdf(tmp_path)
    page = doc[0]
    layout = PageLayout(index=0, width=300, height=400, kind=kind, blocks=[])
    assert OcrBackend().needs_ocr(page, layout)
    visible = pymupdf.open()
    vp = visible.new_page(width=300, height=400)
    vp.insert_text((40, 100), "normal visible text " * 3, fontsize=10)
    assert not OcrBackend().needs_ocr(vp, PageLayout(index=0, width=300, height=400,
                                                     kind=PageKind.VECTOR, blocks=[]))


def test_rotated_page_text_lands_at_display_coordinates(reg: FontRegistry, tmp_path: Path) -> None:
    doc = _invisible_text_pdf(tmp_path, rotate=90)
    page = doc[0]
    assert page.rect.width == 400  # görüntülenen uzay döndürülmüş
    block = _scan_block(1, BlockKind.PARAGRAPH, 120, 2, 10.0, "Dönük sayfada Türkçe metin satırı.",
                        width=250)
    fr = Fitter(reg, FitSettings()).fit(block, block.translated_text or "")
    draw_fit(page, fr, set())
    words = [w for w in page.get_text("words") if "Türkçe" in w[4]]
    assert words, page.get_text("words")
    # get_text döndürülmemiş sayfa uzayında okur: görüntülenen uzaya çevrilir
    x0, y0, x1, y1 = (pymupdf.Rect(*words[0][:4]) * page.rotation_matrix).normalize()
    assert 40 <= x0 <= 320 and 110 <= y0 <= 150 and (x1 - x0) > 20  # yatay okunur, blokta durur


def test_checked_in_json_examples_are_valid() -> None:
    # tohum dosyası geçerli JSON ve tekrarlı anahtar yok
    p = Path(__file__).resolve().parents[2] / "src/techbook_tr/glossary/seeds/electrical.json"
    keys = [e["source"].casefold() for e in json.loads(p.read_text(encoding="utf-8"))["entries"]]
    assert len(keys) == len(set(keys))


# ------------------------------------------------------------------ 5d. tablo altyazısı / tablo altı paragraf çakışması


def test_long_caption_above_table_does_not_flow_below_the_table(reg: FontRegistry) -> None:
    """Tablo altyazısı tablonun altına sürülüp 192 pt taşıyordu."""
    cap = _scan_block(1, BlockKind.CAPTION, 269, 1, 8.5,
                      "Tablo 4.2. Hesaplarda kullanılan büyüklükler ve bunların formüldeki "
                      "simgelerle olan anlamları ile ilişkileri", width=215)
    table = bb(70, 283, 400, 420)
    page = PageLayout(index=0, width=439.2, height=666.0, kind=PageKind.SCANNED,
                      blocks=[cap], figure_regions=[table])
    res = plan_page(page, Fitter(reg, FitSettings()))
    used = res.fits[0].layout.used_bbox()
    assert used is not None and used.y1 <= table.y0 + 1.0
    assert all(f.plan.overflow_pt < 20 for f in res.fits)


def test_one_line_paragraph_above_neighbour_shrinks_instead_of_overlapping(reg: FontRegistry) -> None:
    """Tablo altındaki tek satırlık paragraf Türkçede uzayıp alttakine biniyordu."""
    top = _scan_block(1, BlockKind.PARAGRAPH, 174, 1, 10.0,
                      "önerilen değerler Tablo 4.15'teki gibidir; örnekler şunlardır:", width=313)
    below = _scan_block(2, BlockKind.PARAGRAPH, 187, 3, 10.0, "Alttaki paragraf metni. " * 6,
                        width=313)
    page = _page([top, below])
    res = plan_page(page, Fitter(reg, FitSettings()))
    assert not [i for i in res.issues if i.code.value == "overlap"], res.issues


# ---------------------------------------------------------------- v1.5.0: tutarlı gövde puntosu


def test_digital_page_body_paragraphs_share_one_size(reg: FontRegistry) -> None:
    """Dijital (OCR olmayan) sayfada da yan yana/alt alta gövde blokları 10/12 pt karışmaz."""
    short = "Kısa bir paragraf. " * 8
    long_ = "Bu paragraf özgün metinden belirgin biçimde daha uzun bir Türkçe çeviri içerir. " * 6
    blocks = [_scan_block(1, BlockKind.PARAGRAPH, 100, 4, 10.0, short),
              _scan_block(2, BlockKind.PARAGRAPH, 200, 4, 10.0, long_),
              _scan_block(3, BlockKind.PARAGRAPH, 300, 4, 10.0, short)]
    page = _page(blocks).model_copy(update={"kind": PageKind.VECTOR})
    for b in page.blocks:
        b.detector = "pdf"
    plan_page(page, Fitter(reg, FitSettings()))
    sizes = {round(b.render_plan.font_size, 1) for b in page.blocks if b.render_plan}
    assert len(sizes) == 1, sizes
    off = FitSettings(unify_body=False)
    page2 = page.model_copy(deep=True)
    plan_page(page2, Fitter(reg, off))
    assert len({round(b.render_plan.font_size, 1) for b in page2.blocks if b.render_plan}) >= 1


def test_document_body_cap_pulls_pages_to_similar_size(reg: FontRegistry) -> None:
    from techbook_tr.reconstruction.monolingual import document_body_cap

    s = FitSettings()
    assert document_body_cap([9.0, 9.5], s) is None  # <3 sayfa: tavan yok
    cap = document_body_cap([10.0, 10.0, 9.8, 10.0, 8.0, 10.0, 9.9], s)
    assert cap is not None and 9.0 <= cap <= 10.0  # tek yoğun sayfa (8.0) herkesi küçültmez
    assert document_body_cap([10, 10, 10], FitSettings(doc_body_cap=False)) is None
    capped = _page([_scan_block(1, BlockKind.PARAGRAPH, 100, 4, 10.0, "Kısa metin. " * 6),
                    _scan_block(2, BlockKind.PARAGRAPH, 200, 4, 10.0, "Kısa metin. " * 6)])
    plan_page(capped, Fitter(reg, FitSettings()), body_cap=8.0)
    assert all(b.render_plan.font_size <= 8.05 for b in capped.blocks if b.render_plan)
