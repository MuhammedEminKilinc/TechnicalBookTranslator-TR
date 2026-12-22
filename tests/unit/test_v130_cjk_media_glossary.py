"""v1.3.0 Konu 2: CJK tablo/görsel/CAD etiketleri, CJK otomatik sözlük, çoklu dil TERM_PROMPT,
1,5× CJK satır aralığı ve tam referans tekilleştirme."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from techbook_tr.config import MediaSettings
from techbook_tr.domains import get_ruleset
from techbook_tr.glossary import (
    BookGlossaryBuilder,
    FakeTermTranslator,
    LLMTermTranslator,
    TermCandidate,
    TermSource,
    load_seeds,
)
from techbook_tr.glossary.builder import (
    TERM_PROMPT,
    _matching_locked_roots,
    is_unusable_target,
    render_term_prompt,
)
from techbook_tr.glossary.cjk_terms import split_cjk_chunks
from techbook_tr.glossary.extractor import extract_candidates
from techbook_tr.ingestion.block_typing import PageContext, classify_line, group_lines
from techbook_tr.ingestion.ocr_backend import RawOcrLine
from techbook_tr.ingestion.tables import is_natural_language
from techbook_tr.media import detector
from techbook_tr.media.detector import is_translatable_label
from techbook_tr.media.inpaint import plan_text
from techbook_tr.media.scanned import (
    _CAPTION_NO,
    _readable,
    is_translatable_cell,
    is_translatable_figure_label,
    read_region,
)
from techbook_tr.schemas import (
    BBox,
    BlockKind,
    DocumentIR,
    DomainProfile,
    FontInfo,
    GlossaryEntry,
    LayoutBlock,
    PageLayout,
    Placeholder,
    PlaceholderKind,
    TermPolicy,
    TextLine,
    TextSpan,
    TranslationUnit,
)
from tests.fixtures.media_book import FONT
from techbook_tr.translation import drop_duplicate_ref_labels

RULES = get_ruleset(("manufacturing", "mechanical"))
S = MediaSettings()
NEGATIVE = re.compile(r"\b(not|never|don't|do not|avoid|without|no|instead of|asla|yapma)\b",
                      re.IGNORECASE)

# --------------------------------------------------------------------------- 1) motor düzeltmeleri

SIZE = 10.0


def _line(text: str, x0: float, y0: float, width: float | None = None) -> TextLine:
    width = width if width is not None else len(text) * SIZE
    box = BBox(x0=x0, y0=y0, x1=x0 + width, y1=y0 + SIZE)
    span = TextSpan(text=text, bbox=box, font=FontInfo(name="Mincho", size=SIZE),
                    origin=(x0, y0 + 0.8 * SIZE))
    return TextLine(bbox=box, spans=[span])


def _blocks(lines: list[TextLine]):  # type: ignore[no-untyped-def]
    ctx = PageContext(width=600, height=800, body_size=SIZE, figures=[], tables=[],
                      rules=get_ruleset(("mechanical",)))
    return group_lines([classify_line(ln, ctx) for ln in lines], ctx)


P1 = "鍛造技術は広範囲な生産技術の総称であり多くの工程を含んでいる"
P2 = "冷間鍛造は常温で材料を塑性変形させる加工方法として広く使われる"


def test_wide_cjk_leading_one_point_three_stays_one_paragraph() -> None:
    # 1,3× aralık: satır arası 3 pt boşluk (puntonun 0,3'ü) değil, 13 pt adım → boşluk 3 pt
    lines = [_line(P1, 60, 100), _line(P2, 60, 100 + SIZE * 2.3)]  # gap = 1,3 × punto
    assert len(_blocks(lines)) == 1


def test_cjk_gap_above_one_point_five_splits() -> None:
    lines = [_line(P1, 60, 100), _line(P2, 60, 100 + SIZE * 2.8)]  # gap = 1,8 × punto
    assert len(_blocks(lines)) == 2


def test_cjk_full_width_space_still_starts_new_paragraph() -> None:
    lines = [_line(P1, 60, 100), _line("　" + P2, 60 + SIZE, 100 + SIZE * 2.3)]
    assert len(_blocks(lines)) == 2


def _ref_unit(original: str) -> TranslationUnit:
    return TranslationUnit(
        id="u", block_ids=["b"], source_text=f"see {original}", masked_text="see <REF_001>",
        placeholders=[Placeholder(token="<REF_001>", kind=PlaceholderKind.REF, original=original)])


@pytest.mark.parametrize("masked,expected", [
    ("Şekil <REF_001>'de", "<REF_001>'de"),
    ("Şekil 5 <REF_001>'te görülür", "<REF_001>'te görülür"),
    ("Şekil 5. <REF_001> gösterir", "<REF_001> gösterir"),
    ("ŞEKİL 12 <REF_001>", "<REF_001>"),
    ("Bkz. Şekil 5 ve <REF_001>", "Bkz. Şekil 5 ve <REF_001>"),
])
def test_full_ref_duplicate_removed_figure(masked: str, expected: str) -> None:
    assert drop_duplicate_ref_labels(masked, _ref_unit("图5")) == expected


def test_full_ref_duplicate_removed_table_and_decimal() -> None:
    u = _ref_unit("Table 2.1")
    assert drop_duplicate_ref_labels("Tablo 2.1 <REF_001> uyarınca", u) == "<REF_001> uyarınca"
    assert drop_duplicate_ref_labels("Tablo 2.1: <REF_001>", u) == "<REF_001>"
    assert drop_duplicate_ref_labels("Tablo <REF_001>", u) == "<REF_001>"


# --------------------------------------------------------------------------- 2) tablo hücreleri


@pytest.mark.parametrize("text,header", [
    ("序号", True), ("简图", True), ("尺寸计算", False), ("计算方法", False),
    ("材料及热处理", False), ("寸法", True), ("焼入れ後の硬さ", False), ("表2.5-1 模具材料", False),
])
def test_cjk_cells_are_natural_language(text: str, header: bool) -> None:
    assert is_natural_language(text, is_header=header)


@pytest.mark.parametrize("text", ["45#", "Cr12MoV", "SKD11", "HRC58~62", "Ø12", "M8", "12°~10°",
                                  "D1=45.2", "tg α/2=0.35", "H=120", "0.05", "GB/T 70.1", ""])
def test_cjk_codes_numbers_stay(text: str) -> None:
    assert not is_natural_language(text, is_header=False)


def test_single_cjk_letter_only_for_headers() -> None:
    assert is_natural_language("号", is_header=True)
    assert not is_natural_language("号", is_header=False)


def _cell(text: str, lang: str = "zh") -> bool:
    return is_translatable_cell(text, (0.0, 0.0, 300.0, 40.0), 0.95, RULES, S, lang)


@pytest.mark.parametrize("text", ["序号", "简图", "尺寸计算", "计算方法", "表2.5-1 模具材料",
                                  "表１ 冷挤压件", "材料及热处理", "注：未注圆角R3"])
def test_scanned_cjk_table_cells_translated(text: str) -> None:
    assert _cell(text)


@pytest.mark.parametrize("text", ["D1=45.2", "H=120", "tg α/2=0.35", "45#", "Cr12MoV", "HRC58~62",
                                  "Ø60", "12.9", "401", "GB/T 70.1-2000"])
def test_scanned_cjk_formulas_and_codes_stay(text: str) -> None:
    assert not _cell(text)


def test_cjk_cells_rejected_for_english_source() -> None:
    assert not _cell("尺寸计算", "en")
    assert is_translatable_cell("Torque constant", (0, 0, 300, 40), 0.95, RULES, S, "en")


def test_caption_prefix_recognises_cjk() -> None:
    for t in ("表 2.5-1 模具", "表2.5-1模具", "表１ 冷挤压", "Table 2.1 Motors", "图3.2 示意图"):
        assert _CAPTION_NO.match(t), t
    assert _CAPTION_NO.sub("", "表2.5-1 模具材料") == "模具材料"


def _lines(texts: list[str], vertical: bool = False) -> list[RawOcrLine]:
    out = []
    for i, t in enumerate(texts):
        box = (10.0, 10.0 + 40 * i, 30.0, 190.0 + 40 * i) if vertical else (10.0, 10.0 + 40 * i, 210.0, 40.0 + 40 * i)
        out.append(RawOcrLine(box, t, 0.95))
    return out


def test_readable_counts_cjk_lines_only_for_cjk_source() -> None:
    lines = _lines(["序号", "尺寸计算", "材料", "D1=45", "45#"])
    assert _readable(lines, S) == 0
    assert _readable(lines, S, cjk=True) == 3


class _OrientEngine:
    """Kırpığın sol-üst köşesi işaretliyse (doğru yön) yatay CJK satırları, değilse dikey kutular verir."""

    def __init__(self) -> None:
        self.calls = 0

    def recognize(self, image: np.ndarray, *, offset_px: tuple[int, int] = (0, 0)) -> list[RawOcrLine]:
        self.calls += 1
        if image[0, 0, 0] < 60:
            return _lines(["图名", "零件名称", "材料", "比例", "设计", "审核"])
        return _lines(["xx"] * 4, vertical=True)

    def release(self) -> None:
        pass


def test_rotated_cjk_figure_is_read_upright() -> None:
    crop = np.full((120, 300, 3), 255, dtype=np.uint8)
    crop[0:20, 280:300] = 0  # np.rot90(·, 1): sağ-üst köşe sol-üste gelir
    rot, img, lines = read_region(_OrientEngine(), crop, S, try_rotations=False, cjk=True)
    assert rot == 1 and img[0, 0, 0] == 0
    assert sum(1 for ln in lines if "零件名称" in ln.text) == 1


def test_horizontal_figure_is_not_rotated() -> None:
    class Eng(_OrientEngine):
        def recognize(self, image, *, offset_px=(0, 0)):  # type: ignore[no-untyped-def]
            self.calls += 1
            return _lines(["图名", "零件名称", "材料", "比例", "设计"])

    eng = Eng()
    rot, _img, _lines_ = read_region(eng, np.zeros((100, 100, 3), np.uint8), S,
                                     try_rotations=False, cjk=True)
    assert rot == 0 and eng.calls == 1


# --------------------------------------------------------------------------- 3) görsel etiketleri

BOX = (0.0, 0.0, 200.0, 30.0)


def test_cjk_label_rejected_for_english_but_translated_for_cjk() -> None:
    assert not is_translatable_label("冷挤压模具", BOX, 0.95, RULES, S)
    assert not is_translatable_label("冷挤压模具", BOX, 0.95, RULES, S, source_lang="en")
    assert is_translatable_label("冷挤压模具", BOX, 0.95, RULES, S, source_lang="zh")
    assert is_translatable_label("プレス機械の構造", BOX, 0.95, RULES, S, source_lang="ja")


@pytest.mark.parametrize("text", ["401", "Ø60", "110", "12.9", "45#", "Cr12MoV", "GB/T 70.1", "S", "冷"])
def test_cjk_drawing_balloons_dimensions_codes_stay(text: str) -> None:
    assert not is_translatable_label(text, BOX, 0.95, RULES, S, source_lang="zh")
    assert not is_translatable_figure_label(text, BOX, 0.95, RULES, S, "zh")


def test_cjk_label_vertical_or_low_score_stays() -> None:
    assert not is_translatable_label("冷挤压模具", (0, 0, 20, 200), 0.95, RULES, S, source_lang="zh")
    assert not is_translatable_label("冷挤压模具", BOX, 0.5, RULES, S, source_lang="zh")


def test_source_lang_flows_to_scanned_labels(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, object] = {}

    def fake(ir, pdf, rules, engine, settings, *, figures, tables, source_lang="en"):  # type: ignore[no-untyped-def]
        seen["lang"] = source_lang
        return 0

    import techbook_tr.media.scanned as scanned

    monkeypatch.setattr(scanned, "attach_scanned_labels", fake)
    ir = DocumentIR(source_path="x.pdf", source_sha256="0" * 64, page_count=0, pages=[],
                    source_lang="ja")
    detector.attach_image_labels(ir, tmp_path / "x.pdf", RULES, _OrientEngine(), images=False)  # type: ignore[arg-type]
    assert seen["lang"] == "ja"
    detector.attach_image_labels(ir, tmp_path / "x.pdf", RULES, _OrientEngine(), images=False,  # type: ignore[arg-type]
                                 source_lang="zh")
    assert seen["lang"] == "zh"


def test_pipeline_media_engine_uses_source_lang() -> None:
    from techbook_tr.ingestion.ocr_backend import RapidOcrEngine

    assert RapidOcrEngine(source_lang="zh").LANG_REC["zh"] == "CH"
    assert RapidOcrEngine(source_lang="ja").LANG_REC["ja"] == "JAPAN"


def test_cjk_label_expansion_wraps_and_shrinks_more() -> None:
    turkish = "SOĞUK EKSTRÜZYON KALIP SETİ"
    box = [(20.0, 80.0, 100.0, 112.0)]  # 4 harflik CJK satırı: dar ve alçak
    s = MediaSettings(max_grow=0.35)
    assert plan_text(turkish, box, "left", FONT, (400, 200), s) is None
    grown = s.model_copy(update={"max_grow": 1.5, "min_scale": 0.5})
    plan = plan_text(turkish, box, "left", FONT, (400, 200), grown, cjk=True)
    assert plan is not None and 1 < len(plan.lines) <= 3
    assert plan.box[2] <= 400 and plan.box[3] <= 200


def test_cjk_blocks_get_cjk_media_settings() -> None:
    from techbook_tr.media.apply import CJK_MAX_GROW, _cjk_settings, is_cjk_block

    s = _cjk_settings(MediaSettings())
    assert s.max_grow == CJK_MAX_GROW and s.min_scale <= 0.5
    assert is_cjk_block(SimpleNamespace(source_text="零件名称"))  # type: ignore[arg-type]
    assert not is_cjk_block(SimpleNamespace(source_text="Part name"))  # type: ignore[arg-type]


# --------------------------------------------------------------------------- 4) otomatik sözlük

ZH_PARA = ["冷挤压工艺是一种先进的少无切削加工方法。冷挤压工艺可以提高材料的利用率。",
           "凹模采用硬质合金，凸模采用高速钢。凹模的寿命取决于润滑条件，凸模承受很大的挤压力。",
           "硬质合金凹模的寿命比高速钢凹模长，凸模材料也选用硬质合金。",
           "冷挤压工艺中，坯料需要进行磷化皂化处理，以改善润滑。",
           "行星减速机用于驱动飞轮，行星减速机的传动比由齿数决定。"]
JA_PARA = ["冷間押出し加工は、金型の中で材料を塑性変形させる方法である。",
           "冷間押出し加工では、遊星減速機とフライホイールを用いたサーボプレスが使われる。",
           "サーボプレスは、フライホイールの慣性を利用して成形力を得る。",
           "遊星減速機の減速比は歯数によって決まる。"]


def _ir(lang: str, body: list[str], heads: list[str] | None = None) -> DocumentIR:
    blocks = []
    for i, t in enumerate(heads or []):
        blocks.append(LayoutBlock(id=f"p0000-b{i:04d}", page_index=0, kind=BlockKind.HEADING,
                                  bbox=BBox(x0=0, y0=i * 20, x1=500, y1=i * 20 + 10),
                                  reading_order=i, linear_text=t))
    off = len(blocks)
    for j, t in enumerate(body):
        i = off + j
        blocks.append(LayoutBlock(id=f"p0000-b{i:04d}", page_index=0, kind=BlockKind.PARAGRAPH,
                                  bbox=BBox(x0=0, y0=i * 20, x1=500, y1=i * 20 + 10),
                                  reading_order=i, linear_text=t))
    return DocumentIR(source_path="x.pdf", source_sha256="0" * 64, page_count=1, source_lang=lang,
                      pages=[PageLayout(index=0, width=600, height=800, blocks=blocks)])


def test_split_cjk_chunks_on_particles() -> None:
    assert split_cjk_chunks("冷挤压工艺的特点是和与硬质合金", "zh") == ["冷挤压工艺", "特点", "硬质合金"]
    assert split_cjk_chunks("金型の硬さを確認する", "ja") == ["金型", "硬さ", "確認"]
    assert split_cjk_chunks("D1=45 冷挤压 M8", "zh") == ["冷挤压"]


def test_chinese_extractor_finds_compound_terms() -> None:
    cands = {c.source: c for c in extract_candidates(_ir("zh", ZH_PARA, ["冷挤压工艺"]))}
    assert "冷挤压工艺" in cands
    assert "行星减速机" in cands and cands["行星减速机"].frequency >= 2
    assert "凹模" in cands and "凸模" in cands or "硬质合金" in cands
    for noise in ("的", "可以", "以改善润滑", "进行"):
        assert noise not in cands
    assert all(" " not in s for s in cands)


def test_japanese_extractor_finds_katakana_and_kanji_terms() -> None:
    cands = {c.source: c for c in extract_candidates(_ir("ja", JA_PARA))}
    assert "冷間押出し加工" in cands or "冷間押出し" in cands
    assert "サーボプレス" in cands and cands["サーボプレス"].frequency >= 2
    assert "フライホイール" in cands
    assert "遊星減速機" in cands
    assert not any(c.endswith(("の", "は", "を", "に")) for c in cands)


def test_english_extraction_unchanged_by_cjk_module() -> None:
    ir = _ir("en", ["The planetary gear reducer drives the flywheel. The planetary gear reducer is small."])
    assert any(c.source == "planetary gear reducer" for c in extract_candidates(ir))


def test_term_prompt_names_source_language_and_stays_positive() -> None:
    cand = TermCandidate(source="冷挤压工艺", frequency=3, sources=[TermSource.BODY])
    profile = DomainProfile(domain="manufacturing", rule_profiles=["manufacturing"])
    zh = render_term_prompt([cand], profile, [], "zh")
    ja = render_term_prompt([cand], profile, [], "ja")
    en = render_term_prompt([cand], profile, [])
    assert "Simplified Chinese→Turkish" in zh and "Japanese→Turkish" in ja
    assert "English→Turkish" in en and "- 冷挤压工艺" in zh
    assert "compound" in zh and "compound" not in en
    for text in (TERM_PROMPT, zh, ja, en):
        assert not NEGATIVE.search(text), NEGATIVE.search(text)


def test_llm_term_translator_sends_source_language() -> None:
    captured: list[str] = []

    def completion(**kw):  # type: ignore[no-untyped-def]
        captured.append(kw["messages"][0]["content"])
        from types import SimpleNamespace as NS

        return NS(choices=[NS(message=NS(content='{"terms":[{"source":"冷挤压工艺","target":"soğuk ekstrüzyon prosesi","policy":"fixed"}]}'))])

    from techbook_tr.config import default_profiles

    prof = next(iter(default_profiles().values()))
    tr = LLMTermTranslator(prof, completion, source_lang="zh")
    profile = DomainProfile(domain="manufacturing", rule_profiles=["manufacturing"])
    rows = tr.translate([TermCandidate(source="冷挤压工艺", sources=[TermSource.BODY])], profile, [])
    assert rows[0]["target"] == "soğuk ekstrüzyon prosesi"
    assert "Simplified Chinese→Turkish" in captured[0]


def test_unusable_target_for_cjk_terms() -> None:
    c = TermCandidate(source="冷挤压工艺", frequency=3, sources=[TermSource.BODY])
    assert is_unusable_target(c, "keep", None)  # CJK terim Türkçe metinde aynen kalamaz
    assert is_unusable_target(c, "fixed", "冷挤压工艺")
    assert is_unusable_target(c, "fixed", "elde etmek")
    assert not is_unusable_target(c, "fixed", "soğuk ekstrüzyon prosesi")


def test_matching_locked_roots_for_unspaced_compounds() -> None:
    locked = [GlossaryEntry(source="冷挤压", target="soğuk ekstrüzyon", policy=TermPolicy.FIXED, locked=True),
              GlossaryEntry(source="模具", target="kalıp", policy=TermPolicy.FIXED, locked=True),
              GlossaryEntry(source="冷挤压工艺", target="x", policy=TermPolicy.FIXED, locked=True)]
    roots = {e.source for e in _matching_locked_roots("冷挤压工艺", locked)}
    assert roots == {"冷挤压"}
    assert {e.source for e in _matching_locked_roots("冷挤压模具", locked)} == {"冷挤压", "模具"}


class _Spy(FakeTermTranslator):
    pass


def test_book_builder_runs_cjk_auto_glossary(tmp_path: Path) -> None:
    tr = _Spy(fallback=lambda s: f"terim{len(s)}")
    b = BookGlossaryBuilder(["manufacturing", "mechanical"], auto=True, max_terms=20,
                            translator=tr, seed_dirs=[], user_seed_dir=tmp_path)
    g = b(_ir("zh", ZH_PARA, ["冷挤压工艺"]))
    assert tr.source_lang == "zh"  # kaynak dil çevirmene taşındı
    new = [e for e in g.entries if e.origin.value == "extracted"]
    assert new and all(re.search(r"[一-鿿]", e.source) for e in new)
    assert {e.source for e in new} & {"冷挤压工艺", "行星减速机"}
    seed_hit = {e.source: e.frequency for e in g.entries if e.origin.value == "seed"}
    assert seed_hit.get("凹模", 0) >= 1  # CJK tohum terimleri kitaptaki geçişle sayılır


def test_book_builder_explicit_source_lang_overrides_ir(tmp_path: Path) -> None:
    tr = _Spy(fallback=lambda s: f"terim{len(s)}")
    b = BookGlossaryBuilder(["manufacturing"], auto=True, max_terms=10, translator=tr,
                            user_seed_dir=tmp_path, source_lang="ja")
    b(_ir("en", JA_PARA))
    assert tr.source_lang == "ja" and tr.calls and any("冷間押出し加工" in s for s in tr.calls[0])
    assert b.key["source_lang"] == "ja"


# --------------------------------------------------------------------------- 5) tohum sözlükler

SEED = load_seeds(("manufacturing", "mechanical"), include_user=False)
_CJK = re.compile(r"[一-鿿぀-ヿ]")


def _count(lang: str) -> int:
    kana = re.compile(r"[぀-ヿ]")
    n = 0
    for e in SEED.entries:
        if not _CJK.search(e.source):
            continue
        is_ja = bool(kana.search(e.source))
        if lang == "ja" and is_ja:
            n += 1
        if lang == "zh" and not is_ja:
            n += 1
    return n


def test_seed_has_comprehensive_cjk_coverage() -> None:
    assert _count("zh") >= 100 and _count("ja") >= 80


@pytest.mark.parametrize("src,tgt", [
    ("冷挤压", "soğuk ekstrüzyon"), ("冷間押出し", "soğuk ekstrüzyon"), ("冷镦", "soğuk dövme"),
    ("冷間鍛造", "soğuk dövme"), ("凹模", "dişi kalıp"), ("凸模", "zımba"), ("パンチ", "zımba"),
    ("模具", "kalıp"), ("金型", "kalıp"), ("紧固件", "bağlantı elemanı"), ("预镦", "ön dövme"),
    ("退火", "tavlama"), ("焼鈍", "tavlama"), ("润滑", "yağlama"), ("飞轮", "volan"),
    ("フライホイール", "volan"), ("行星减速机", "gezegen dişli redüktörü"),
    ("遊星減速機", "gezegen dişli redüktörü"), ("曲轴", "krank mili"), ("曲軸", "krank mili"),
    ("クランク軸", "krank mili"), ("伺服压力机", "servo pres"), ("サーボプレス", "servo pres"),
    ("油圧バランサー", "hidrolik dengeleyici"), ("下ノックアウト", "alt itici"), ("晶粒", "tane"),
    ("晶界", "tane sınırı"), ("滑移面", "kayma düzlemi"), ("剪切应力", "kesme gerilmesi"),
    ("塑性变形", "plastik şekil değiştirme"), ("硬度", "sertlik"), ("表面粗糙度", "yüzey pürüzlülüğü"),
])
def test_seed_core_terms(src: str, tgt: str) -> None:
    hit = [e for e in SEED.entries if e.source == src]
    assert hit and hit[0].target == tgt and hit[0].locked


def test_seed_targets_are_plain_singular_lowercase() -> None:
    for e in SEED.entries:
        if not _CJK.search(e.source) or not e.target:
            continue
        assert e.target == e.target.lower() and len(e.target.split()) <= 4, (e.source, e.target)
        assert not _CJK.search(e.target), e.source
        assert not re.search(r"(?:mek|mak)$", e.target), (e.source, e.target)
    dup = [k for k, n in Counter(e.key() for e in SEED.entries).items() if n > 1]
    assert not dup


# --------------------------------------------------------------------------- 6) ek düzeltmeler


def _ctx_fig(fig: BBox) -> PageContext:
    return PageContext(width=600, height=800, body_size=SIZE, figures=[fig], tables=[],
                       rules=get_ruleset(("manufacturing",)))


def test_cjk_text_inside_figure_is_translatable_callout() -> None:
    fig = BBox(x0=100, y0=100, x1=300, y1=250)  # küçük şema: arka plan değil
    ln = _line("温間鍛造", 120, 150)
    info = classify_line(ln, _ctx_fig(fig))
    assert info.kind is BlockKind.DRAWING_CALLOUT and info.translatable


def test_background_figure_ratio_covers_two_thirds_page() -> None:
    fig = BBox(x0=60, y0=60, x1=540, y1=740)  # sayfanın ~%68'i
    ln = _line("鍛造という工法は非常に広範囲な製造技術の総称である", 100, 300)
    assert classify_line(ln, _ctx_fig(fig)).kind is BlockKind.PARAGRAPH


def test_short_last_line_on_background_stays_in_paragraph() -> None:
    fig = BBox(x0=60, y0=60, x1=540, y1=740)
    lines = [_line(P1, 100, 100), _line("たものである。", 100, 100 + SIZE * 2.3)]
    ctx = _ctx_fig(fig)
    blocks = group_lines([classify_line(ln, ctx) for ln in lines], ctx)
    assert len(blocks) == 1 and blocks[0].kind is BlockKind.PARAGRAPH


def test_parenthesised_range_mid_sentence_is_not_a_bullet() -> None:
    lines = [_line("鍛造という工法は非常に広範囲な製造技術の総称である。本文", 60, 100),
             _line("（1）～（3）にて述べるようにその工法を具現化する鍛造設備はその", 60, 100 + SIZE * 2.3)]
    assert len(_blocks(lines)) == 1


def test_cjk_figure_with_only_digits_tries_rotations() -> None:
    crop = np.full((120, 300, 3), 255, dtype=np.uint8)
    crop[0:20, 280:300] = 0

    class Eng(_OrientEngine):
        def recognize(self, image, *, offset_px=(0, 0)):  # type: ignore[no-untyped-def]
            self.calls += 1
            if image[0, 0, 0] < 60:
                return _lines(["图名", "零件名称", "材料", "比例", "设计", "审核"])
            return _lines(["401", "402", "103"])  # yatay okumada yalnızca balon numaraları

    rot, _img, _l = read_region(Eng(), crop, S, try_rotations=False, cjk=True)
    assert rot == 1


def test_suffix_fragments_shared_by_several_compounds_are_dropped() -> None:
    body = ["冷間鍛造は常温で行う。温間鍛造は中間温度で行う。熱間鍛造は高温で行う。",
            "冷間鍛造と温間鍛造と熱間鍛造を比較する。冷間鍛造、温間鍛造、熱間鍛造。"]
    cands = {c.source for c in extract_candidates(_ir("ja", body))}
    assert "間鍛造" not in cands and "冷間鍛造" in cands


def test_llm_term_target_is_stripped() -> None:
    tr = FakeTermTranslator(mapping={"晶体": " kristal"})
    b = BookGlossaryBuilder(["manufacturing"], auto=True, max_terms=5, translator=tr,
                            source_lang="zh")
    g = b(_ir("zh", ["晶体和晶体的结构，晶体很重要，晶体。"]))
    hit = [e for e in g.entries if e.source == "晶体"]
    assert hit and hit[0].target == "kristal"


# ---------------------------------------------------------------- v1.3.0 son 4 genel kural


def _term(src: str, tgt: str):
    from techbook_tr.schemas.glossary import GlossaryEntry as GE, TermPolicy as TP
    return GE(source=src, target=tgt, policy=TP.FIXED)


def _tline(text: str, x0: float, y0: float, x1: float, y1: float):
    from techbook_tr.schemas import BBox as BB
    from techbook_tr.schemas.document import FontInfo, TextLine, TextSpan
    box = BB(x0=x0, y0=y0, x1=x1, y1=y1)
    span = TextSpan(text=text, bbox=box, font=FontInfo(name="F", size=10), origin=(x0, y1))
    return TextLine(bbox=box, spans=[span])


def test_dedupe_substring_copy_removed():
    from techbook_tr.ingestion.pymupdf_backend import dedupe_overlapping_lines
    full = _tline("ダイ サーボ モータ の 説明", 10, 10, 200, 20)
    part = _tline("サーボ モータ", 60, 10, 130, 20)
    out = dedupe_overlapping_lines([full, part])
    assert out == [full]
    assert dedupe_overlapping_lines([part, full]) == [full]


def test_dedupe_identical_keeps_first_and_distinct_kept():
    from techbook_tr.ingestion.pymupdf_backend import dedupe_overlapping_lines
    a = _tline("Aynı satır", 10, 10, 100, 20)
    b = _tline("Aynı satır", 10, 10, 100, 20)
    c = _tline("Başka satır", 10, 40, 100, 50)
    d = _tline("Satır", 10, 12, 60, 22)  # örtüşür ama alt dize değil
    e = _tline("Farklı", 10, 10, 60, 20)
    out = dedupe_overlapping_lines([a, b, c, e])
    assert out == [a, c, e]
    assert dedupe_overlapping_lines([a, d]) == [a, d]


def test_katakana_term_needs_word_boundary():
    from techbook_tr.glossary.matcher import TermMatcher
    from techbook_tr.schemas.glossary import DomainProfile, Glossary
    m = TermMatcher(Glossary(domain=DomainProfile(domain="manufacturing"), entries=[_term("ダイ", "dişi kalıp"), _term("鍛造", "dövme")]))
    assert [e.source for e in m.find("ダイレクト駆動")] == []
    assert [e.source for e in m.find("上ダイ側")] == ["ダイ"]
    assert [e.source for e in m.find("ダイ・サーボ")] == ["ダイ"]
    assert [e.source for e in m.find("冷間鍛造加工")] == ["鍛造"]  # Kanji serbest


def test_normalize_term_i_fixes_dotted_capital():
    from techbook_tr.translation.engine import normalize_term_i
    terms = [_term("温間鍛造", "ılık dövme"), _term("熱間鍛造", "sıcak dövme")]
    assert normalize_term_i("Sıcak Dövme, İlık Dövme", terms) == "Sıcak Dövme, Ilık Dövme"
    assert normalize_term_i("ilık dövme", terms) == "ılık dövme"
    assert normalize_term_i("alakasız metin", terms) == "alakasız metin"


def test_repair_instruction_counts_repeated_numbers():
    from techbook_tr.protection.integrity import IntegrityReport
    from techbook_tr.translation.validator import ValidationReport
    rep = IntegrityReport(unit_id="u", missing_numbers=["2", "2"], source_number_counts={"2": 3, "5": 1})
    fixes = ValidationReport(integrity=rep).repair_instructions()
    assert any("number 2" in f and "3 times in total" in f for f in fixes)
    rep1 = IntegrityReport(unit_id="u", missing_numbers=["5"], source_number_counts={"5": 1})
    assert any("number 5" in f and "times" not in f for f in ValidationReport(integrity=rep1).repair_instructions())


def test_free_check_rejects_overlap_with_placed():
    from techbook_tr.media.apply import _free_check, boxes_overlap
    arr = np.full((100, 200, 3), 255, np.uint8)
    union = (10.0, 10.0, 60.0, 30.0)
    free = _free_check(arr, union, "left", [], (255, 255, 255), 0.03, 0.0, [(50.0, 20.0, 90.0, 40.0)])
    assert not free((10.0, 10.0, 70.0, 30.0))
    assert free((10.0, 10.0, 40.0, 30.0))
    assert boxes_overlap((0, 0, 10, 10), (5, 5, 20, 20)) and not boxes_overlap((0, 0, 10, 10), (10, 0, 20, 10))


# ---------------------------------------------------------------- bozuk kodlamalı bölge kurtarma


from techbook_tr.schemas import BlockKind, LayoutBlock, PageKind, PageLayout  # noqa: E402


def _gline(text: str, x0: float, y0: float, x1: float, y1: float):
    return _tline(text, x0, y0, x1, y1)


def test_garbled_chars_counted():
    from techbook_tr.ingestion.pymupdf_backend import garbled_count
    assert garbled_count("ab��c\x01") == 3
    assert garbled_count("通常の日本語\tabc\n") == 0


def test_garbled_region_tags_figure_table_and_clean():
    from techbook_tr.ingestion.figures import GraphicItem
    from techbook_tr.ingestion.pymupdf_backend import garbled_region_tags
    from techbook_tr.schemas import BBox as BB
    fig = BB(x0=0, y0=0, x1=200, y1=100)
    bad = _gline("�" * 8, 10, 10, 90, 20)
    clean = _gline("Clean", 10, 50, 80, 60)
    tags = garbled_region_tags([bad, clean], [fig], [], [])
    assert [t.label for t in tags] == ["figure"] and tags[0].garbled == [bad.bbox]
    # ızgara çizgileri: tablo
    grid = [GraphicItem(bbox=BB(x0=0, y0=y, x1=200, y1=y), kind="stroke", curves=0) for y in (0, 30, 60, 100)]
    grid += [GraphicItem(bbox=BB(x0=x, y0=0, x1=x, y1=100), kind="stroke", curves=0) for x in (0, 100, 200)]
    assert garbled_region_tags([bad], [fig], [], grid)[0].label == "table"
    # temiz sayfa ve 5'ten az bozuk karakter: etiket yok
    assert garbled_region_tags([clean], [fig], [], []) == []
    assert garbled_region_tags([_gline("��", 10, 10, 40, 20)], [fig], [], []) == []


def test_vector_page_ocr_only_on_garbled_and_clean_block_kept(tmp_path):
    import pymupdf
    from techbook_tr.media.scanned import SCAN_DPI, attach_scanned_labels
    from techbook_tr.schemas import BBox as BB
    from techbook_tr.schemas.document import RegionTag
    pdf = tmp_path / "v.pdf"
    d = pymupdf.open()
    d.new_page(width=300, height=200)
    d.save(pdf)
    k = SCAN_DPI / 72.0
    garbled = BB(x0=20, y0=20, x1=120, y1=40)
    clean_box = BB(x0=20, y0=100, x1=120, y1=120)
    clean_blk = LayoutBlock(id="p0000-b0000", page_index=0, kind=BlockKind.PARAGRAPH, bbox=clean_box,
                            lines=[_tline("冷間鍛造", 20, 100, 120, 120)], reading_order=0)
    layout = PageLayout(index=0, width=300, height=200, kind=PageKind.VECTOR, blocks=[clean_blk],
                        region_tags=[RegionTag(bbox=BB(x0=10, y0=10, x1=290, y1=190), label="figure",
                                               garbled=[garbled])])
    ir = DocumentIR(source_path="x.pdf", source_sha256="0" * 64, page_count=1, source_lang="ja",
                    pages=[layout])

    class Eng:
        def recognize(self, image, *, offset_px=(0, 0)):  # type: ignore[no-untyped-def]
            ox, oy = (10 * k, 10 * k)  # kırpık (10,10) noktasından başlar
            def px(b): return ((b.x0 * k) - ox, (b.y0 * k) - oy, (b.x1 * k) - ox, (b.y1 * k) - oy)
            return [RawOcrLine(px(garbled), "金型の冷却", 0.95), RawOcrLine(px(clean_box), "冷間鍛造", 0.95)]

        def release(self) -> None:
            pass

    n = attach_scanned_labels(ir, pdf, RULES, Eng(), S, figures=True, tables=True, source_lang="ja")
    labels = [b for b in layout.blocks if b.kind is BlockKind.IMAGE_LABEL]
    assert n == 1 and len(labels) == 1
    assert labels[0].lines[0].text == "金型の冷却"


def test_clean_vector_page_gets_no_ocr(tmp_path):
    import pymupdf
    from techbook_tr.media.scanned import attach_scanned_labels
    from techbook_tr.schemas import BBox as BB
    from techbook_tr.schemas.document import RegionTag
    pdf = tmp_path / "c.pdf"
    d = pymupdf.open()
    d.new_page(width=300, height=200)
    d.save(pdf)
    layout = PageLayout(index=0, width=300, height=200, kind=PageKind.VECTOR,
                        region_tags=[RegionTag(bbox=BB(x0=10, y0=10, x1=290, y1=190), label="figure")])
    ir = DocumentIR(source_path="x.pdf", source_sha256="0" * 64, page_count=1, source_lang="ja",
                    pages=[layout])

    class Eng:
        def recognize(self, *a, **k):  # type: ignore[no-untyped-def]
            raise AssertionError("temiz sayfa OCR'a girmemeli")

        def release(self) -> None:
            pass

    assert attach_scanned_labels(ir, pdf, RULES, Eng(), S, figures=True, tables=True, source_lang="ja") == 0


def test_vector_region_patch_is_limited_to_changed_label(tmp_path):
    import pymupdf
    from techbook_tr.media.apply import apply_image_labels
    from techbook_tr.media.scanned import SCAN_DPI, attach_scanned_labels
    from techbook_tr.reconstruction.fonts import FontRegistry
    from techbook_tr.schemas import BBox as BB
    from techbook_tr.schemas.document import RegionTag
    pdf = tmp_path / "p.pdf"
    d = pymupdf.open()
    pg = d.new_page(width=300, height=200)
    pg.insert_text((22, 36), "XXXX XXXX XXXX", fontsize=12)  # bozuk kodlamalı metnin görsel karşılığı
    pg.insert_text((22, 116), "clean vector text", fontsize=12)
    d.save(pdf)
    k = SCAN_DPI / 72.0
    garbled = BB(x0=20, y0=22, x1=120, y1=40)
    layout = PageLayout(index=0, width=300, height=200, kind=PageKind.VECTOR,
                        region_tags=[RegionTag(bbox=BB(x0=10, y0=10, x1=290, y1=190), label="figure",
                                               garbled=[garbled])])
    ir = DocumentIR(source_path=str(pdf), source_sha256="0" * 64, page_count=1, source_lang="ja",
                    pages=[layout])

    class Eng:
        def recognize(self, image, *, offset_px=(0, 0)):  # type: ignore[no-untyped-def]
            return [RawOcrLine(((garbled.x0 - 10) * k, (garbled.y0 - 10) * k,
                                (garbled.x1 - 10) * k, (garbled.y1 - 10) * k), "金型の冷却", 0.95)]

        def release(self) -> None:
            pass

    assert attach_scanned_labels(ir, pdf, RULES, Eng(), S, figures=True, tables=True, source_lang="ja") == 1
    blk = layout.blocks[0]
    blk.translated_text = "Kalıp soğutma"
    doc = pymupdf.open(pdf)
    res = apply_image_labels(doc, doc[0], layout, FontRegistry.load(), S)
    assert res.replaced_images == 1
    infos = doc[0].get_image_info()
    assert len(infos) == 1
    r = pymupdf.Rect(infos[0]["bbox"])
    assert r.width < 200 and r.y1 < 80  # yalnızca etiket yaması; temiz metin satırına (y≈116) dokunmaz


def test_drawable_text_accepts_symbols_with_glyphs_and_maps_missing_ones():
    from techbook_tr.media.apply import drawable_text
    from techbook_tr.reconstruction.fonts import FontRegistry
    font = FontRegistry.load().face("sans")
    assert drawable_text("·Şekil, ölçü", font) == "·Şekil, ölçü"
    assert drawable_text("Sıcaklık(℃)", font) == "Sıcaklık(℃)"
    assert drawable_text("Düşük çelik ⇒ ultra çelik", font) == "Düşük çelik => ultra çelik"
    assert drawable_text("・Şekil：ölçü", font) == "·Şekil:ölçü"
    assert drawable_text("Kalıp 冷却", font) is None
    assert drawable_text("Привет", font) is None


def test_cover_garbled_extends_ocr_box_to_garbled_line():
    from techbook_tr.media.scanned import RegionFrame, _cover_garbled
    from techbook_tr.schemas import BBox as BB
    from techbook_tr.schemas.document import RegionTag
    frame = RegionFrame(BB(x0=0, y0=0, x1=100, y1=50), 72, 0, 100, 50)
    tag = RegionTag(bbox=BB(x0=0, y0=0, x1=100, y1=50), label="figure",
                    garbled=[BB(x0=10, y0=10, x1=90, y1=20)])
    ln = RawOcrLine((10.0, 10.0, 80.0, 20.0), "三次元形", 0.9)  # son harf OCR'da eksik
    assert _cover_garbled(ln, tag, frame, (50, 100, 3)).box[2] == 90.0
    part = RawOcrLine((10.0, 10.0, 30.0, 20.0), "三次", 0.9)  # bölünmüş satır: genişlemez
    assert _cover_garbled(part, tag, frame, (50, 100, 3)).box == part.box


def test_counter_number_may_be_written_as_turkish_word():
    from techbook_tr.protection.integrity import IntegrityValidator
    from techbook_tr.schemas import TranslationUnit
    src = "また、鍛造の目的は １）材料組織の改善と ２）成形の２つである。"
    u = TranslationUnit(id="p0000-b0000", block_ids=["p0000-b0000"], source_text=src, masked_text=src)
    ok = "Dövmenin amacı 1) malzeme yapısının iyileştirilmesi ve 2) şekillendirme olmak üzere ikidir."
    assert IntegrityValidator().check(u, ok).missing_numbers == []
    bad = "Dövmenin amacı 1) malzeme yapısının iyileştirilmesi ve şekillendirmedir."
    rep = IntegrityValidator().check(u, bad)
    assert rep.missing_numbers == [] and rep.soft_missing_numbers == ["2", "2"] and rep.warnings


def test_line_band_stops_at_figure_overlapping_line_tail():
    from techbook_tr.ingestion.reading_order import compute_line_bands
    from techbook_tr.schemas import BBox as BB
    ln = _tline("また、鍛造の目的は", 20, 100, 120, 110)
    draft = SimpleNamespace(kind=BlockKind.PARAGRAPH, translatable=True, lines=[ln], column=None,
                            linear_text=None)
    fig = BB(x0=100, y0=90, x1=300, y1=200)  # satır kuyruğuna biniyor
    bands = compute_line_bands(draft, [], [fig], 400.0)  # type: ignore[arg-type]
    assert bands[0].x1 <= 120.0 + 1e-6 and bands[0].x0 == 20.0


def test_drawable_text_strips_foreign_accents_but_keeps_rejecting_unmappable_letters():
    from techbook_tr.media.apply import drawable_text
    from techbook_tr.reconstruction.fonts import FontRegistry
    font = FontRegistry.load().face("sans")
    assert drawable_text("Transfér presi", font) == "Transfer presi"
    assert drawable_text("KIVIŁCIM", font) is None


def test_is_all_caps_false_for_cjk_text_with_latin_abbreviation():
    from techbook_tr.protection.masker import is_all_caps
    assert not is_all_caps("耐熱合金、MMC材料の等温鍛造")
    assert not is_all_caps("CAD/CAM 設計 CNC")
    assert is_all_caps("TORQUE OF <UNIT_001> MMC")
    assert not is_all_caps("Torque of MMC")


def test_cjk_plan_text_tries_top_and_bottom_anchor_for_extra_line():
    arr_free = []

    def free(box):
        arr_free.append(box)
        return box[1] <= 100.5  # yalnızca üste hizalı kutu boş

    plan = plan_text("Malzeme tasarrufu ve enerji tasarrufu sağlamak", [(10.0, 100.0, 60.0, 114.0)], "left",
                     FONT, (400, 300), S, ink_h=10, free=free, cjk=True)
    assert plan is not None and plan.box[1] <= 100.5 and len(plan.lines) >= 2
