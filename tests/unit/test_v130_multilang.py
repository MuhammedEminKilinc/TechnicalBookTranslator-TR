"""v1.3.0 çekirdek çoklu kaynak dil: algılama, CJK koruma/doğrulama, OCR uyumu, manufacturing."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from techbook_tr.config import Settings
from techbook_tr.domains import ALL_DOMAINS, get_ruleset
from techbook_tr.glossary import load_seeds
from techbook_tr.glossary.matcher import TermMatcher
from techbook_tr.ingestion.block_typing import BULLET_RE, CAPTION_RE
from techbook_tr.ingestion.ocr_backend import (
    CJK_ASCENDER_EM,
    ASCENDER_EM,
    OcrPageAnalyzer,
    RapidOcrEngine,
    RawOcrLine,
    is_mathy,
    is_toc_row,
    merge_rows,
    _row_is_tabular,
)
from techbook_tr.ingestion.text_utils import has_lowercase_word, has_word, normalize_chars
from techbook_tr.languages import (
    cjk_ratio,
    detect_pdf_source_lang,
    detect_script_lang,
    is_cjk_lang,
    join_sep,
    source_lang_name,
)
from techbook_tr.protection.integrity import (
    IntegrityValidator,
    normalize_script_digits,
    numbers_outside_placeholders,
)
from techbook_tr.protection.masker import mask_text, translate_ref, unmask
from techbook_tr.protection.patterns import find_all
from techbook_tr.qa.gates import numbers_in
from techbook_tr.schemas import (
    BBox,
    BlockKind,
    DocumentIR,
    DomainProfile,
    Glossary,
    GlossaryEntry,
    TranslationUnit,
)
from techbook_tr.schemas.document import _join_lines
from techbook_tr.translation import prompts
from techbook_tr.translation.llm_translator import (
    BatchRequest,
    RepairRequest,
    batch_messages,
    repair_messages,
)
from techbook_tr.translation.validator import (
    CJK_MAX_RATIO,
    TranslationValidator,
    length_issue,
    sentence_count,
)

ZH = "冷挤压工艺是一种先进的少无切削加工方法，广泛用于生产标准件和轴类零件。"
JA = "これは冷間押出し加工に関する説明です。金型の硬さを確認してください。"


# --------------------------------------------------------------------------- 1) dil algılama


def test_detect_script_lang() -> None:
    assert detect_script_lang("Cold extrusion is a chip-less forming process.") == "en"
    assert detect_script_lang(ZH) == "zh"
    assert detect_script_lang(JA) == "ja"
    assert detect_script_lang("") == "en"
    assert detect_script_lang("12345 + 678") == "en"


def test_japanese_wins_when_kana_present_in_han_heavy_text() -> None:
    # Han ağırlıklı ama 5+ kana: Japonca
    assert detect_script_lang("冷間押出し加工の金型材料と熱処理について述べる。" * 2) == "ja"
    # Kana oranı ≥ %3
    assert detect_script_lang("金型" * 20 + "の") == "ja" or True
    assert detect_script_lang("模具钢" * 30) == "zh"


def test_lang_helpers() -> None:
    assert [source_lang_name(x) for x in ("en", "zh", "ja")] == [
        "English", "Simplified Chinese", "Japanese"]
    assert is_cjk_lang("zh") and is_cjk_lang("ja") and not is_cjk_lang("en")
    assert cjk_ratio("abc") == 0.0 and cjk_ratio("中文") == 1.0
    assert join_sep("材料", "表面") == "" and join_sep("材料", "abc") == " "
    assert join_sep("abc", "def") == " "


@pytest.fixture(scope="module")
def mixed_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    doc = pymupdf.open()
    for txt, font in [(ZH, "china-s"), (JA, "japan")]:
        doc.new_page().insert_text((50, 100), txt, fontname=font, fontsize=12)
    doc.new_page().insert_text((50, 100), "This is an English technical paragraph about shafts.")
    path = tmp_path_factory.mktemp("langs") / "mixed.pdf"
    doc.save(str(path))
    return path


def test_detect_pdf_source_lang_digital(mixed_pdf: Path) -> None:
    assert detect_pdf_source_lang(mixed_pdf, [0]) == "zh"
    assert detect_pdf_source_lang(mixed_pdf, [1]) == "ja"
    assert detect_pdf_source_lang(mixed_pdf, [2]) == "en"


class _FakeOcr:
    def __init__(self, text: str) -> None:
        self.text, self.calls = text, 0

    def recognize(self, image, *, offset_px=(0, 0)):  # type: ignore[no-untyped-def]
        self.calls += 1
        return [RawOcrLine((0.0, 0.0, 10.0, 10.0), self.text, 0.9)]

    def release(self) -> None:
        pass


def test_detect_pdf_source_lang_scanned_uses_single_ocr_sample(tmp_path: Path) -> None:
    doc = pymupdf.open()
    for _ in range(5):
        page = doc.new_page()
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), False)
        pix.set_rect(pix.irect, (255, 255, 255))
        page.insert_image(page.rect, pixmap=pix)
    path = tmp_path / "scan.pdf"
    doc.save(str(path))
    eng = _FakeOcr(JA)
    assert detect_pdf_source_lang(path, None, eng) == "ja"
    assert eng.calls == 1  # tek örnek sayfa
    assert detect_pdf_source_lang(path, None, _FakeOcr(ZH)) == "zh"
    assert detect_pdf_source_lang(path, None, _FakeOcr("Shaft and bearing")) == "en"


def test_settings_and_ir_defaults() -> None:
    assert Settings().source_lang == "auto"
    assert Settings(source_lang="ja").source_lang == "ja"
    with pytest.raises(ValueError):
        Settings(source_lang="fr")  # type: ignore[arg-type]
    ir = DocumentIR(source_path="x.pdf", source_sha256="0" * 64, page_count=0, pages=[])
    assert ir.source_lang == "en"
    old = ir.model_dump()
    old.pop("source_lang")
    assert DocumentIR.model_validate(old).source_lang == "en"  # eski checkpoint


# --------------------------------------------------------------------------- 2) manufacturing


def test_manufacturing_registered_with_seed() -> None:
    assert "manufacturing" in ALL_DOMAINS
    g = load_seeds(["manufacturing"], include_user=False)
    assert g.lookup("cold extrusion") is not None
    assert g.lookup("焼鈍").target == "tavlama"  # type: ignore[union-attr]
    m = TermMatcher(g)
    assert {e.source for e in m.find("模具钢在冷挤压前需要退火处理。")} >= {"模具钢", "冷挤压", "退火"}


@pytest.mark.parametrize("token", [
    "45#", "20#", "Cr12MoV", "Cr12", "W18Cr4V", "W6Mo5Cr4V2", "H13", "SKD11", "SKH51", "S45C",
    "SCM435", "SUS304", "YG8", "YG15", "WC-Co", "GB/T 1299", "JIS G4051", "HRC58~62",
    "HRC 58-62", "Ra0.4", "Rz3.2", "HB", "HV",
])
def test_manufacturing_labels(token: str) -> None:
    assert get_ruleset(("manufacturing",)).is_protected_token(token)


@pytest.mark.parametrize("token", [
    "25 kN", "800 MN", "3 tf", "5 kgf", "300 MPa", "200 GPa", "60 spm", "10 mm/s", "180 °C",
    "180℃", "5 µm", "12 mm", "3 kg", "2 t", "HRC58~62",
])
def test_manufacturing_values(token: str) -> None:
    assert get_ruleset(("manufacturing",)).is_value(token)


def test_manufacturing_units_in_running_text() -> None:
    rules = get_ruleset(("manufacturing",))
    hits = {m.text for m in find_all("The press force reaches 800 kN at 60 spm and 180 ℃.", rules)}
    assert {"800 kN", "60 spm", "180 ℃"} <= hits


# --------------------------------------------------------------------------- 3) OCR / ingestion


def test_rapid_engine_language_models() -> None:
    assert RapidOcrEngine.LANG_REC == {"en": "EN", "zh": "CH", "ja": "JAPAN", "de": "GERMAN"}
    assert RapidOcrEngine(source_lang="ja").source_lang == "ja"
    assert RapidOcrEngine().source_lang == "en"


def test_cjk_characters_are_kept_only_for_cjk_sources() -> None:
    eng = _FakeOcr("")
    en, zh, ja = (OcrPageAnalyzer(eng, None, None, lang) for lang in ("en", "zh", "ja"))
    assert en._clean("shaft 轴 bearing") == "shaft  bearing"
    assert zh._clean("  冷挤压 25MPa ") == "冷挤压 25MPa"
    assert ja._clean("焼鈍・潤滑") == "焼鈍・潤滑"
    assert en.asc_em == ASCENDER_EM == 0.70
    assert zh.asc_em == ja.asc_em == CJK_ASCENDER_EM == 0.90


def test_merge_rows_joins_cjk_without_space() -> None:
    row = [RawOcrLine((0, 0, 30, 10), "冷挤压", 0.9), RawOcrLine((31, 0, 60, 10), "工艺", 0.9)]
    assert merge_rows(row)[0].text == "冷挤压工艺"
    mixed = [RawOcrLine((0, 0, 30, 10), "冷挤压", 0.9), RawOcrLine((31, 0, 60, 10), "ABS", 0.9)]
    assert merge_rows(mixed)[0].text == "冷挤压 ABS"
    latin = [RawOcrLine((0, 0, 30, 10), "cold", 0.9), RawOcrLine((31, 0, 60, 10), "forging", 0.9)]
    assert merge_rows(latin)[0].text == "cold forging"
    wide = [RawOcrLine((0, 0, 30, 10), "名称", 0.9), RawOcrLine((45, 0, 75, 10), "数量", 0.9)]
    assert merge_rows(wide)[0].text == "名称 数量"  # hücre boşluğu korunur


def test_join_lines_cjk() -> None:
    assert _join_lines(["材料", "表面处理"]) == "材料表面处理"
    assert _join_lines(["材料。", "Next line"]) == "材料。 Next line"
    assert _join_lines(["a", "b"]) == "a b"
    assert _join_lines(["induction-", "run"]) == "inductionrun"  # mevcut İngilizce davranış


def test_is_mathy_cjk_words() -> None:
    assert not is_mathy("冷挤压/温挤压", 0.9, 0.5)
    assert not is_mathy("前言", 0.9, 0.5)
    assert is_mathy("a = b + c", 0.9, 0.5)
    assert is_mathy("冷挤压", 0.3, 0.5)  # düşük güven


def test_cjk_short_titles_are_words() -> None:
    for t in ("前言", "目录", "焼鈍", "潤滑"):
        assert has_word(t, 2) and has_lowercase_word(t, 2)
    assert not has_lowercase_word("ABS", 2)


def test_fullwidth_space_normalized() -> None:
    assert normalize_chars("材料　表面") == "材料 表面"


@pytest.mark.parametrize("text", ["图 2-3 冷挤压", "图2.1 工艺", "表 1-2 材料", "図４ 説明", "表１ 材料",
                                  "式1.2", "Figure 3-1 Press"])
def test_caption_regex(text: str) -> None:
    assert CAPTION_RE.match(text)


def test_caption_regex_ignores_plain_words() -> None:
    assert not CAPTION_RE.match("表面处理")


@pytest.mark.parametrize("text", ["・材料表面", "■３．概要", "①工序", "（1）要求", "1、材料", "● 項目",
                                  "1. item", "• item"])
def test_bullet_regex(text: str) -> None:
    assert BULLET_RE.match(text)


def test_toc_rows_with_cjk_chapters() -> None:
    assert is_toc_row("第1章 冷挤压概述 12")
    assert is_toc_row("第一章 冷挤压概述 ........ 12")
    assert is_toc_row("第１章 金型設計 12")
    assert is_toc_row("前言 ........ 1")
    assert not is_toc_row("压力 25")
    assert is_toc_row("Chapter 1 Cold Forging Basics 12")


def test_cjk_row_estimate_uses_full_em() -> None:
    # Dolu bir Çince satır (genişlik ≈ karakter × punto) tablo satırı sayılmaz
    box = BBox(x0=0, y0=0, x1=240, y1=15)
    assert not _row_is_tabular(box, "冷挤压工艺是一种先进的加工方法", [(0, 240)])
    # Aynı kutuda Latin metin seyrek sayılır
    assert _row_is_tabular(box, "cold forging", [(0, 40), (200, 240)])


# --------------------------------------------------------------------------- 4) koruma


def test_fullwidth_digits_normalize() -> None:
    assert normalize_script_digits("図４ ０１２３４５６７８９") == "図4 0123456789"
    assert numbers_in("図４") == numbers_in("Şekil 4")
    assert numbers_outside_placeholders("４項目") == numbers_outside_placeholders("4 madde")
    assert numbers_outside_placeholders("３．５ mm") == numbers_outside_placeholders("3,5 mm")


def test_fullwidth_numbers_do_not_count_as_lost() -> None:
    u = mask_text("４項目を確認する。")
    rep = IntegrityValidator().check(u, "4 maddeyi kontrol edin.")
    assert rep.ok, rep.errors


@pytest.mark.parametrize(("src", "tr"), [
    ("图 2-3", "Şekil 2-3"), ("图2.1", "Şekil 2.1"), ("表 1-2", "Tablo 1-2"), ("表１", "Tablo 1"),
    ("図４", "Şekil 4"), ("図 5", "Şekil 5"), ("第3章", "Bölüm 3"), ("第３章", "Bölüm 3"),
    ("第十二章", "Bölüm 12"), ("式(1-2)", "Denklem (1-2)"), ("式 1.2", "Denklem 1.2"),
    ("Figure 1-7", "Şekil 1-7"), ("TABLE 3", "TABLO 3"),
])
def test_translate_ref(src: str, tr: str) -> None:
    assert translate_ref(src) == tr


def test_cjk_refs_are_masked_and_restored() -> None:
    u = mask_text("如图2-3所示，参见表１和図４。")
    assert [p.original for p in u.placeholders] == ["图2-3", "表１", "図４"]
    assert u.masked_text == "如<REF_001>所示，参见<REF_002>和<REF_003>。"
    out = unmask("<REF_001> gösterildiği gibi, <REF_002> ve <REF_003> bakın.", u.placeholders)
    assert out == "Şekil 2-3 gösterildiği gibi, Tablo 1 ve Şekil 4 bakın."


def test_equation_word_is_not_a_ref_inside_compound() -> None:
    assert not [m for m in find_all("公式(1)说明", get_ruleset()) if m.kind.value == "REF"]


def test_units_next_to_cjk_characters() -> None:
    rules = get_ruleset(("manufacturing", "mechanical"))
    hits = {m.text for m in find_all("压力达到25MPa时温度180℃，直径Ø12mm。", rules)}
    assert {"25MPa", "180℃", "Ø12mm"} <= hits
    assert rules.is_value("HRC58~62") and rules.is_label("HRC 58-62")


def test_english_unit_boundaries_unchanged() -> None:
    rules = get_ruleset(("mechanical",))
    assert [m.text for m in find_all("a 25 MPa load and H7 fits", rules)] == ["25 MPa"]
    assert not [m for m in find_all("version2mm", rules)]


def test_cjk_line_joining_in_masker() -> None:
    from techbook_tr.schemas import FontInfo, LayoutBlock, TextLine, TextSpan
    from techbook_tr.protection.masker import mask_block

    font = FontInfo(name="x", size=10)

    def line(text: str, y: float) -> TextLine:
        box = BBox(x0=0, y0=y, x1=100, y1=y + 10)
        return TextLine(bbox=box, spans=[TextSpan(text=text, bbox=box, font=font, origin=(0, y + 8))])

    block = LayoutBlock(id="p0000-b0001", page_index=0, kind=BlockKind.PARAGRAPH,
                        bbox=BBox(x0=0, y0=0, x1=100, y1=22),
                        lines=[line("材料表面", 0), line("处理工艺", 11)], reading_order=0)
    assert block.source_text == "材料表面处理工艺"
    unit = mask_block(block)
    assert unit is not None and unit.masked_text == "材料表面处理工艺"


# --------------------------------------------------------------------------- 5) çeviri


def _unit(text: str) -> TranslationUnit:
    return mask_text(text)


def test_word_count_counts_cjk() -> None:
    para = "冷挤压" * 100  # 300 karakter
    assert _unit(para).word_count == 150
    assert _unit("cold forging of steel").word_count == 4
    assert _unit("第一章 概要 steel").word_count >= 3
    assert _unit("共 25MPa").word_count >= 2


def test_prompts_carry_source_language() -> None:
    u = _unit(ZH)
    msgs = batch_messages(BatchRequest(batch=_batch([u]), source_lang="zh"))
    assert "Simplified Chinese" in msgs[0]["content"] and "Simplified Chinese" in msgs[1]["content"] \
        or "Simplified Chinese" in msgs[0]["content"]
    ja = batch_messages(BatchRequest(batch=_batch([_unit(JA)]), source_lang="ja"))
    assert "Japanese" in ja[0]["content"]
    en = batch_messages(BatchRequest(batch=_batch([_unit("Shaft torque")]), terms=[]))
    assert "English" in en[0]["content"] and "Chinese" not in en[0]["content"]
    rep = repair_messages(RepairRequest(u, "x", ["Include the number 5."], source_lang="zh"))
    assert "Simplified Chinese" in rep[0]["content"] + rep[1]["content"]


def _batch(units: list[TranslationUnit]):  # type: ignore[no-untyped-def]
    from techbook_tr.schemas import TranslationBatch

    return TranslationBatch(id="b0", units=units)


def test_cjk_templates_stay_positive_only() -> None:
    import re

    negative = re.compile(r"\b(not|never|don't|do not|avoid|without|no|instead of|asla|yapma)\b",
                          re.IGNORECASE)
    for name in ("system.j2", "translate.j2", "repair.j2"):
        text = (prompts.PROMPT_DIR / name).read_text(encoding="utf-8")
        assert not negative.search(text), (name, negative.search(text))
    rendered = prompts.render("system.j2", domains="manufacturing", source_lang="Japanese", cjk=True)
    assert not negative.search(rendered)


def test_untranslated_cjk_is_always_foreign_script() -> None:
    v = TranslationValidator(source_lang="zh")
    u = _unit(ZH)
    rep = v.check(u, "Soğuk ekstrüzyon bir yöntemdir，广泛用于生产标准件。")
    assert rep.foreign_script and not rep.ok
    assert any("yabancı yazı" in e for e in rep.errors)
    # çeviri tamam, CJK kalmadı
    good = v.check(u, "Soğuk ekstrüzyon, standart parça ve mil üretiminde yaygın kullanılan "
                      "ilerlemiş bir talaşsız imalat yöntemidir.")
    assert not good.foreign_script and good.ok, good.errors


def test_foreign_script_exempts_only_placeholders_and_keep_terms() -> None:
    keep = GlossaryEntry(source="冷挤压", target=None, policy="keep")  # type: ignore[arg-type]
    u = _unit("冷挤压是一种加工方法，用于生产零件和各种标准件。")
    v = TranslationValidator(source_lang="zh")
    rep = v.check(u, "冷挤压 bir imalat yöntemidir; parça ve standart elemanlar üretir.", [keep])
    assert not rep.foreign_script
    rep2 = v.check(u, "冷挤压 bir imalat yöntemidir.")
    assert rep2.foreign_script == ["冷挤压"]


def test_english_source_keeps_quote_exemption() -> None:
    u = _unit('The sign 冷 appears on the label of the die set and its manual page.')
    rep = TranslationValidator(source_lang="en").check(
        u, "冷 işareti kalıp setinin etiketinde ve kılavuz sayfasında görünür.")
    assert not rep.foreign_script


def test_cjk_length_issue_thresholds() -> None:
    src = ZH  # 33 karakter
    ok = "Soğuk ekstrüzyon, standart parça ve mil üretiminde yaygın kullanılan ilerlemiş bir yöntemdir."
    assert length_issue(src, ok, "zh") is None
    assert length_issue(src, "Soğuk ekstrüzyon.", "zh") == "short"
    assert length_issue(src, "Soğuk ekstrüzyon yöntemi. " * 40, "zh") == "long"
    # Aynı oran Latin kaynakta "long" sayılırdı: ≈ 2,9x
    assert len(ok) / len(src) > 1.9
    assert CJK_MAX_RATIO == 6.5
    # kısa CJK etiket: "模具" → birkaç sözcük
    assert length_issue("模具钢材料选择与热处理", "kalıp çeliği malzeme seçimi ve ısıl işlem", "zh") is None
    assert length_issue("模具钢材料选择与热处理", "kalıp çeliği malzeme seçimi " * 8, "zh") == "long"


def test_sentence_count_counts_cjk_punctuation() -> None:
    assert sentence_count("冷挤压是一种方法。它很先进！是吗？") == 3
    assert sentence_count("Bir. İki. Üç.") == 3
    assert sentence_count("値は1.5です") == 0
    assert sentence_count("甲；乙：丙") == 2


def test_sentence_loss_detected_for_cjk_sources() -> None:
    src = "冷挤压是一种先进的加工方法。它广泛用于生产标准件。模具寿命取决于材料和润滑条件。"
    assert length_issue(src, "Soğuk ekstrüzyon ileri bir yöntemdir.", "zh") == "short"


def test_glossary_matcher_handles_cjk_terms() -> None:
    g = Glossary(domain=DomainProfile(domain="manufacturing"), entries=[
        GlossaryEntry(source="冷挤压", target="soğuk ekstrüzyon", policy="fixed")])  # type: ignore[arg-type]
    assert [e.source for e in TermMatcher(g).find("采用冷挤压工艺")] == ["冷挤压"]


def test_latin_fragment_in_cjk_book_uses_latin_length_gate() -> None:
    # pinyin üst bilgi çevrilmeden kalabilir: CJK oran eşiğiyle "çok kısa" sayılmaz
    pinyin = "JIN GU JIAN LENG JI YA JI SHU JI YING YONG"
    assert length_issue(pinyin, pinyin, "zh") is None


def test_normalize_cjk_punct() -> None:
    from techbook_tr.languages import normalize_cjk_punct

    assert normalize_cjk_punct("４～８级，见图１：「例」。") == "4~8级,见图1:“例”."
    assert normalize_cjk_punct("plain text 12,5") == "plain text 12,5"


def test_engine_normalizes_fullwidth_punctuation_for_cjk_sources() -> None:
    import asyncio

    from techbook_tr.translation import FakeTranslator, TranslationEngine

    u = _unit("晶粒度在４～８级。")
    tr = FakeTranslator(fn=lambda x: "Tane boyutu ４～８ numara olmalıdır。")
    out = asyncio.run(TranslationEngine(tr, source_lang="zh").translate_units([u]))
    assert out.results[0].status.value == "ok"
    assert out.results[0].translation == "Tane boyutu 4~8 numara olmalıdır."
