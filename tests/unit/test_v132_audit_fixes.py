"""v1.3.2 genel hata denetimi regresyon testleri (Kritik + Yüksek bulgular)."""

from __future__ import annotations

import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from techbook_tr.glossary.builder import _contradicts_locked_root, parse_term_response
from techbook_tr.glossary.io import import_reviewed
from techbook_tr.glossary.matcher import TermMatcher
from techbook_tr.glossary.morph import plural_variants
from techbook_tr.ingestion.block_typing import _is_verbal_equation
from techbook_tr.ingestion.pymupdf_backend import PyMuPDFBackend
from techbook_tr.ingestion.xycut import xy_cut
from techbook_tr.languages import detect_script_lang
from techbook_tr.media.inpaint import ring
from techbook_tr.media.scanned import media_regions
from techbook_tr.protection.integrity import counted_by_word
from techbook_tr.protection.masker import (
    is_figure_group,
    mask_block,
    mask_text,
    translate_ref,
    unmask,
)
from techbook_tr.reconstruction.bilingual import side_by_side
from techbook_tr.reconstruction.collision import check_collisions, figure_obstacles
from techbook_tr.reconstruction.fit import Fitter, PlacedLine, PlacedPiece, TextLayout
from techbook_tr.reconstruction.fonts import FontRegistry
from techbook_tr.reconstruction.redact import is_redactable
from techbook_tr.schemas import (
    BBox,
    BlockKind,
    DomainProfile,
    FontInfo,
    Glossary,
    GlossaryEntry,
    ImageLabelInfo,
    LayoutBlock,
    PageKind,
    PageLayout,
    Placeholder,
    PlaceholderKind,
    RegionTag,
    TermOrigin,
    TermPolicy,
    TextLine,
    TextSpan,
    TranslationBatch,
    TranslationUnit,
)
from techbook_tr.translation.engine import normalize_term_i, recase_terms
from techbook_tr.translation.llm_translator import BatchRequest, batch_messages
from techbook_tr.translation.retarget import retarget
from techbook_tr.translation.segmenter import make_batches
from techbook_tr.translation.validator import length_issue


def _entry(source: str, target: str | None = None, *, policy: TermPolicy = TermPolicy.FIXED,
           case_sensitive: bool = False, locked: bool = True) -> GlossaryEntry:
    return GlossaryEntry(source=source, target=target, policy=policy,
                         case_sensitive=case_sensitive, locked=locked, origin=TermOrigin.SEED)


def _glossary(entries: list[GlossaryEntry]) -> Glossary:
    return Glossary(domain=DomainProfile(domain="electrical", rule_profiles=["electrical"]),
                    entries=entries)


# ------------------------------------------------------------------ C-01 / C-02 / Y-45: Font & Fit


def test_symbol_fallback_faces_have_unique_aliases() -> None:
    reg = FontRegistry.load()
    primary_aliases = {f.alias for f in reg.faces.values()}
    sym_aliases = [f.alias for f in reg.symbol_faces]
    assert len(sym_aliases) == len(set(sym_aliases))
    assert primary_aliases.isdisjoint(sym_aliases)


def test_fitter_hard_break_fallback_glyphs_no_infinite_loop() -> None:
    reg = FontRegistry.load()
    bb = BBox(x0=10, y0=10, x1=26, y1=40)
    sp = TextSpan(text="V↑↑↑↑↑", bbox=bb, font=FontInfo(name="Helvetica", size=10.0), origin=(10, 20))
    blk = LayoutBlock(id="p0000-b0000", page_index=0, kind=BlockKind.PARAGRAPH,
                      bbox=bb, lines=[TextLine(bbox=bb, spans=[sp])], reading_order=0)
    t0 = time.monotonic()
    fr = Fitter(reg).fit(blk, "V↑↑↑↑↑")
    assert time.monotonic() - t0 < 2.0
    assert fr.layout is not None


def test_used_bbox_uses_min_baseline_for_fractions() -> None:
    reg = FontRegistry.load()
    face = reg.face("sans")
    # lines[0] is LHS (y=50), lines[1] is numerator (y=35, higher on page)
    lines = [
        PlacedLine(baseline=50.0, x0=10.0, x1=40.0, pieces=[PlacedPiece(10.0, "s =", face)], width=30.0),
        PlacedLine(baseline=35.0, x0=45.0, x1=65.0, pieces=[PlacedPiece(45.0, "a", face)], width=20.0),
    ]
    lay = TextLayout(lines=lines, size=10.0, line_height=1.0, bottom=65.0)
    ub = lay.used_bbox()
    assert ub is not None and ub.y0 < 35.0


# ------------------------------------------------------------------ C-04 / C-05: Rotated pages


def test_side_by_side_preserves_rotated_page_content() -> None:
    src = pymupdf.open()
    p = src.new_page(width=400, height=600)
    p.insert_text((100, 150), "LEFT_SIDE_TEXT", fontsize=18)
    p.set_rotation(90)
    tr = pymupdf.open()
    tr.insert_pdf(src)
    bi = side_by_side(src, tr)
    try:
        assert bi.page_count == 1
        assert bi[0].rect.width == pytest.approx(1200.0)
        assert bi[0].rect.height == pytest.approx(400.0)
        txt = bi[0].get_text("text")
        assert txt.count("LEFT_SIDE_TEXT") == 2
    finally:
        src.close()
        tr.close()
        bi.close()


# ------------------------------------------------------------------ C-08: Soft hyphen crash


def test_pymupdf_backend_soft_hyphen_whitespace_line_does_not_crash(tmp_path: Path) -> None:
    pdf = tmp_path / "shy.pdf"
    doc = pymupdf.open()
    p = doc.new_page(width=400, height=400)
    p.insert_text((50, 80), "Normal paragraph heading", fontsize=14)
    p.insert_text((50, 110), "\xad   ", fontsize=10)
    p.insert_text((50, 140), "Second normal line of text.", fontsize=10)
    doc.save(pdf)
    doc.close()
    ir = PyMuPDFBackend().analyze(pdf)
    assert len(ir.pages) == 1


# ------------------------------------------------------------------ C-09 / Y-26 / O-15: Masker


def test_masker_handles_literal_html_and_placeholder_tokens() -> None:
    bb = BBox(x0=10, y0=10, x1=200, y1=30)
    sp = TextSpan(text="Use <b> in HTML and List<i> or <CODE_001> safely.", bbox=bb,
                  font=FontInfo(name="Helvetica", size=10.0), origin=(10, 24))
    blk = LayoutBlock(id="p0000-b0000", page_index=0, kind=BlockKind.PARAGRAPH,
                      bbox=bb, lines=[TextLine(bbox=bb, spans=[sp])], reading_order=0)
    u = mask_block(blk)
    assert u is not None
    restored = unmask(u.masked_text, u.placeholders, keep_style_tags=False)
    assert "<b>" in restored and "<i>" in restored and "<CODE_001>" in restored

    u2 = mask_text("Type List<i> in Java")
    assert "<i>" in unmask(u2.masked_text, u2.placeholders, keep_style_tags=False)


def test_translate_ref_handles_nbsp() -> None:
    assert translate_ref("Figure\xa01-7") == "Şekil 1-7"
    assert translate_ref("TABLE\xa03") == "TABLO 3"


def test_unmask_keep_style_tags_false_preserves_code_tags() -> None:
    ph = Placeholder(token="<CODE_001>", kind=PlaceholderKind.CODE, original="`<b>`")
    assert unmask("<b>Kod:</b> <CODE_001>", [ph], keep_style_tags=False) == "Kod: `<b>`"


# ------------------------------------------------------------------ C-10 / C-11: Engine & Retarget


def test_normalize_term_i_and_recase_terms_preserve_unrelated_words_and_placeholders() -> None:
    t_tooth = [_entry("tooth", "diş")]
    assert normalize_term_i("Dış çap ve diş profili", t_tooth) == "Dış çap ve diş profili"
    t_work = [_entry("work", "iş")]
    assert normalize_term_i("Işık kaynağı ve iş", t_work) == "Işık kaynağı ve iş"
    t_unit = [_entry("unit", "unit")]
    assert recase_terms("BİRİM <UNIT_001>", t_unit) == "BİRİM <UNIT_001>"


def test_retarget_safety_apostrophe_prefix_longest_and_slash() -> None:
    assert retarget("CPU'nun hızı", "CPU", "işlemci") is None
    assert retarget("25 milimetre çaplı mil", "mil", "eksen") == "25 milimetre çaplı eksen"
    assert retarget("Manyetik akı ve akım", "akı", "dalga") == "Manyetik dalga ve akım"
    assert retarget("motor mili döner", "motor / motor mili", "sürücü") == "sürücü döner"
    assert retarget("sargı yanar", "sargı", "bobin / sargı") == "bobin yanar"


# ------------------------------------------------------------------ Y-14 / Y-15 / Y-30: Groups


def test_scanned_figure_region_key_and_prompt_classification() -> None:
    fig_info = ImageLabelInfo(image_size=(200, 100), line_boxes=[(0, 0, 50, 20)],
                              region=BBox(x0=10.0, y0=20.0, x1=110.0, y1=80.0),
                              region_dpi=300, source="figure")
    tbl_info = ImageLabelInfo(image_size=(200, 100), line_boxes=[(0, 0, 50, 20)],
                              region=BBox(x0=10.2, y0=20.1, x1=150.0, y1=90.0),
                              region_dpi=300, source="table")
    assert fig_info.region_key != tbl_info.region_key
    assert is_figure_group(f"p0000-{fig_info.region_key}") is True
    assert is_figure_group(f"p0000-{tbl_info.region_key}") is False

    u_fig = TranslationUnit(id="u1", block_ids=["p0000-b0001"], source_text="Rotor",
                            masked_text="Rotor", group_id=f"p0000-{fig_info.region_key}")
    u_prose = TranslationUnit(id="u2", block_ids=["p0000-b0002"], source_text="A normal sentence.",
                              masked_text="A normal sentence.")
    batches = make_batches([u_prose, u_fig], min_words=400, max_words=600)
    assert len(batches) == 2
    msgs = batch_messages(BatchRequest(batches[1]))
    assert "figure" in msgs[1]["content"].lower() and "cells of one table" not in msgs[1]["content"].lower()


# ------------------------------------------------------------------ Y-16 / Y-17 / Y-18 / Y-20 / Y-23 / Y-24 / Y-27


def test_plural_variants_handles_s_singulars_with_es() -> None:
    assert "stresses" in plural_variants("stress")
    assert "presses" in plural_variants("press")
    assert "losses" in plural_variants("loss")
    assert "classes" in plural_variants("class")
    assert plural_variants("series") == {"series"}


def test_matcher_no_cross_unit_match_and_cjk_bold() -> None:
    g = _glossary([
        _entry("field", "alan"),
        _entry("winding", "sargı"),
        _entry("field winding", "uyartım sargısı"),
        _entry("冷挤压工艺", "soğuk ekstrüzyon işlemi"),
        _entry("armature", "endüvi"),
    ])
    m = TermMatcher(g)
    u1 = TranslationUnit(id="u1", block_ids=["b1"], source_text="field", masked_text="field")
    u2 = TranslationUnit(id="u2", block_ids=["b2"], source_text="winding", masked_text="winding")
    b = TranslationBatch(id="t1", units=[u1, u2])
    names = [e.source for e in m.batch_terms(b)]
    assert "field" in names and "winding" in names and "field winding" not in names
    assert [e.source for e in m.find("<b>冷挤压</b>工艺")] == ["冷挤压工艺"]
    assert [e.source for e in m.find("if x < armature and y > z")] == ["armature"]


def test_counted_by_word_turkish_case_and_word_boundaries() -> None:
    assert counted_by_word("２つの方法", "İki yöntem vardır.", Counter({"2": 1})) == Counter()
    assert counted_by_word("6個", "ALTI parça", Counter({"6": 1})) == Counter()
    # "onaylandı" must NOT satisfy missing number 10!
    assert counted_by_word("10個の部品", "Parçalar onaylandı.", Counter({"10": 1})) == Counter({"10": 1})


def test_contradicts_locked_root_turkish_i_and_parse_term_response() -> None:
    locked = [_entry("induction", "indüksiyon"), _entry("heat treatment", "ısıl işlem")]
    assert not _contradicts_locked_root("induction motor", "İndüksiyon motoru", locked)
    assert not _contradicts_locked_root("heat treatment furnace", "Isıl işlem fırını", locked)
    assert parse_term_response('{"terms": null}') == []
    assert parse_term_response('[1] Note: {"terms": [{"source": "die", "target": "kalıp"}]}') == [
        {"source": "die", "target": "kalıp"}
    ]


def test_import_reviewed_non_string_and_case_sensitive_dedupe() -> None:
    base = _glossary([_entry("PLC", None, policy=TermPolicy.KEEP, case_sensitive=True)])
    g, rep = import_reviewed('[{"source": 123, "target": "x"}, {"source": "PLC", "policy": "keep"}]', base)
    assert len(rep.errors) == 1
    assert len(g.entries) == 1 and g.entries[0].case_sensitive is True


def test_length_issue_ignores_placeholder_tokens_for_cjk() -> None:
    src = "图：<REF_001>，<UNIT_001>，<UNIT_002>，<UNIT_003>"
    dst = "<REF_001>: <UNIT_001>, <UNIT_002>, <UNIT_003>"
    assert length_issue(src, dst, source_lang="zh") is None


# ------------------------------------------------------------------ Y-28..Y-39 / Y-44: Media, Lang, OCR, Collision, Redact


def test_media_inpaint_ring_out_of_bounds_and_dedupe_regions() -> None:
    img = np.full((50, 50, 3), 255, dtype=np.uint8)
    assert ring(img, (60.0, 10.0, 80.0, 20.0)).shape == (0, 3)
    assert ring(img, (-30.0, 10.0, -10.0, 20.0)).shape == (0, 3)

    page = PageLayout(
        index=0, width=400, height=600, kind=PageKind.SCANNED,
        region_tags=[
            RegionTag(bbox=BBox(x0=10, y0=10, x1=200, y1=200), label="figure"),
            RegionTag(bbox=BBox(x0=12, y0=12, x1=198, y1=198), label="figure"),
        ],
    )
    assert len(media_regions(page, figures=True, tables=True)) == 1


def test_chinese_with_middle_dot_bullets_not_classified_as_japanese() -> None:
    zh = "冷挤压工艺特点：\n・变形抗力大\n・模具寿命长\n・表面质量好\n・材料利用率高\n・生产效率高\n・尺寸精度高"
    assert detect_script_lang(zh) == "zh"


def test_xy_cut_preserves_two_column_order_with_top_left_figure() -> None:
    boxes = [
        BBox(x0=20, y0=10, x1=380, y1=40),   # 0: H (full width)
        BBox(x0=210, y0=60, x1=380, y1=110), # 1: R1
        BBox(x0=210, y0=130, x1=380, y1=180),# 2: R2
        BBox(x0=20, y0=200, x1=190, y1=260), # 3: L1 (below figure)
        BBox(x0=210, y0=200, x1=380, y1=260),# 4: R3
    ]
    order, _col = xy_cut(boxes, min_gap_x=10.0)
    assert order == [0, 3, 1, 2, 4]


def test_cjk_prose_with_equals_not_verbal_equation() -> None:
    bb = BBox(x0=10, y0=10, x1=300, y1=24)
    txt = "当变形程度ε=0.5时，材料的抗拉强度显著提高，此时需要"
    ln = TextLine(bbox=bb, spans=[TextSpan(text=txt, bbox=bb, font=FontInfo(name="SimSun", size=10.0), origin=(10, 20))])
    assert not _is_verbal_equation(txt, ln)


def test_collision_handles_thin_figure_regions_and_redact_allows_small_translatable() -> None:
    thin = BBox(x0=10, y0=10, x1=12.5, y1=300)  # width 2.5 < 4.0
    bb = BBox(x0=30, y0=30, x1=200, y1=50)
    sp = TextSpan(text="2", bbox=BBox(x0=30, y0=30, x1=35, y1=34),
                  font=FontInfo(name="Helvetica", size=4.2), origin=(30, 34), translatable=True)
    blk = LayoutBlock(id="p0000-b0000", page_index=0, kind=BlockKind.PARAGRAPH,
                      bbox=bb, lines=[TextLine(bbox=bb, spans=[sp])], reading_order=0)
    page = PageLayout(index=0, width=400, height=600, blocks=[blk], figure_regions=[thin])
    assert figure_obstacles(page, blk) == [thin]
    assert check_collisions(page, {blk.id: [bb]}) == []
    assert is_redactable(sp, horizontal=True, allow_small=True) is True


# ------------------------------------------------------------------ C-15 / Y-01 / Y-04: Web Queue, CSRF, Tracker


def test_inprocess_queue_resubmits_during_running_finish() -> None:
    from techbook_tr.web.queue import InProcessQueue

    runs: list[str] = []
    entered = threading.Event()
    release = threading.Event()

    def handler(jid: str) -> None:
        runs.append(jid)
        if len(runs) == 1:
            entered.set()
            release.wait(2.0)

    q = InProcessQueue(handler)
    q.start()
    try:
        q.submit("job1")
        assert entered.wait(2.0)
        q.submit("job1")  # re-submit while handler is still running!
        release.set()
        for _ in range(40):
            if len(runs) == 2:
                break
            time.sleep(0.05)
        assert runs == ["job1", "job1"]
    finally:
        q.stop()


def test_progress_tracker_snapshot_returns_counters_copy() -> None:
    from techbook_tr.progress import EventKind, ProgressEvent, Stage
    from techbook_tr.web.tracker import ProgressTracker

    tr = ProgressTracker()
    tr.on_event(ProgressEvent(stage=Stage.TRANSLATE, kind=EventKind.PROGRESS, done=1, total=5,
                              data={"batch": 1, "batches": 2}))
    snap = tr.snapshot()
    snap["counters"]["mutated"] = 99
    assert "mutated" not in tr.counters


def test_web_csrf_blocks_cross_origin_post(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from techbook_tr.web import create_app

    with TestClient(create_app(tmp_path / "web")) as c:
        bad = c.post("/api/storage/clean", json={"mode": "cache"},
                     headers={"Origin": "https://evil.example"})
        assert bad.status_code == 403
        ok = c.post("/api/storage/clean", json={"mode": "cache"},
                    headers={"Origin": "http://testserver"})
        assert ok.status_code == 200
