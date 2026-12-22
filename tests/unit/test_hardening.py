"""Faz 2 Adım 2: taranmış PDF hattının sağlamlaştırma kuralları."""

from __future__ import annotations

import asyncio
import re
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from techbook_tr.config import FitSettings, TranslationSettings, default_profiles
from techbook_tr.ingestion.ocr_backend import (
    OcrPageAnalyzer,
    RawOcrLine,
    _Draft,
    is_vertical_box,
    merge_rows,
    normalize_body_sizes,
    ocr_item,
    tabular_runs,
)
from techbook_tr.protection import mask_text
from techbook_tr.reconstruction import Fitter, FontRegistry
from techbook_tr.reconstruction.collision import expansion_area
from techbook_tr.schemas import BBox, BlockKind, LayoutBlock, PageLayout, TextLine, TextSpan
from techbook_tr.schemas.document import FontInfo, PageKind, SkipReason
from techbook_tr.schemas.translation import TranslationStatus, TranslationUnit
from techbook_tr.translation import (
    BatchRequest,
    FakeTranslator,
    ModelRouter,
    TranslationEngine,
    TranslationValidator,
)
from techbook_tr.translation.engine import normalize_placeholders
from techbook_tr.translation.router import is_retryable
from techbook_tr.translation.validator import length_issue

NEGATIVE = re.compile(r"\b(?:do not|don't|never|avoid|without)\b", re.IGNORECASE)


def bb(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1)


def unit(uid: str, text: str) -> TranslationUnit:
    return mask_text(text, unit_id=uid)


# ------------------------------------------------------------------ 1. dikey OCR kutuları


def analyzer() -> OcrPageAnalyzer:
    return OcrPageAnalyzer(engine=None)  # type: ignore[arg-type]


WHITE = np.full((800, 600, 3), 255, dtype=np.uint8)


def test_vertical_box_rule() -> None:
    assert is_vertical_box(bb(480, 200, 487.2, 466), "Note: forward voltage drop at 25 °C")
    assert not is_vertical_box(bb(50, 100, 300, 112), "a normal horizontal line")
    assert not is_vertical_box(bb(50, 100, 54, 112), "l")  # tek uzun harf


def test_vertical_ocr_line_is_skipped_not_translated() -> None:
    a = analyzer()
    items = [ocr_item(bb(50, 100, 300, 112), "A normal horizontal line of text here.", 0.95),
             ocr_item(bb(480, 200, 487.2, 466), "Note: forward voltage drop at 25 C", 0.9)]
    drafts = a._drafts_for(items, BlockKind.PARAGRAPH, None, WHITE, 1.0)
    vert = [d for d in drafts if d.skip is SkipReason.VERTICAL_TEXT]
    assert len(vert) == 1 and vert[0].bbox.height == pytest.approx(266)
    # dikey kutu sayfa font boyutunu şişirmez (eskiden 50 pt tahmin)
    horiz = next(d for d in drafts if d.skip is None)
    assert horiz.lines[0].spans[0].font.size < 12
    blk = a._block(vert[0], 69, 0, 0)
    assert not blk.translatable and blk.skip_reason is SkipReason.VERTICAL_TEXT
    assert all(not s.translatable for ln in blk.lines for s in ln.spans)


# ------------------------------------------------------------------ 2. fit() dar kutu


@pytest.fixture(scope="module")
def reg() -> FontRegistry:
    return FontRegistry.load()


def narrow_block(width: float, size: float = 10.0, spans: bool = True) -> LayoutBlock:
    font = FontInfo(name="Times-Roman", size=size, is_serif=True)
    box = bb(100, 100, 100 + width, 100 + size * 1.2)
    lines = [TextLine(bbox=box, spans=[TextSpan(text="x", bbox=box, font=font,
                                                origin=(100, 100 + size))])] if spans else []
    return LayoutBlock(id="p0000-b0001", page_index=0, kind=BlockKind.PARAGRAPH, bbox=box,
                       lines=lines, reading_order=0)


@pytest.mark.parametrize("width", [0.5, 2.0, 7.2, 20.0])
def test_fit_never_asserts_on_narrow_box(reg: FontRegistry, width: float) -> None:
    fr = Fitter(reg, FitSettings()).fit(narrow_block(width), "Çok uzun bir Türkçe çeviri metni burada")
    words = " ".join(p.text for ln in fr.layout.lines for p in ln.pieces)
    assert "Türkçe" in words.replace(" ", "") or "Türkçe" in words  # metin kaybolmaz
    assert fr.layout.lines
    if width < 30:  # < 3 * size: eskiden layout() None → AssertionError
        assert "emergency" in fr.steps


def test_fit_narrow_box_with_obstacles_covering_everything(reg: FontRegistry) -> None:
    blk = narrow_block(40)
    fr = Fitter(reg).fit(blk, "Engellerle tamamen kaplı kutu", obstacles=[bb(0, 0, 600, 800)])
    assert fr.layout.lines and not fr.fitted


def test_fit_block_without_spans_uses_fallback_font(reg: FontRegistry) -> None:
    fr = Fitter(reg).fit(narrow_block(200, spans=False), "Metin")
    assert fr.layout.lines


# ------------------------------------------------------------------ 3. font normalizasyonu


def _draft(size: float, n_lines: int, y0: float, kind: BlockKind = BlockKind.PARAGRAPH,
           pitch: float = 14.0) -> _Draft:
    lines = []
    for i in range(n_lines):
        y = y0 + i * pitch
        box = bb(50, y, 300, y + 12)
        font = FontInfo(name="OCR-Serif", size=size, is_serif=True)
        lines.append(TextLine(bbox=box, spans=[TextSpan(text="text", bbox=box, font=font,
                                                        origin=(50, y + 10))]))
    return _Draft(kind, bb(50, y0, 300, y0 + n_lines * pitch), lines, 0.9)


def test_body_sizes_snap_to_page_median_and_line_pitch() -> None:
    drafts = [_draft(10.5, 6, 100), _draft(10.3, 5, 200), _draft(13.9, 3, 300),  # şişmiş
              _draft(8.0, 2, 400, pitch=10.0),  # küçük yazı kendi boyutunda
              _draft(18.0, 1, 40, kind=BlockKind.HEADING)]
    med = normalize_body_sizes(drafts)
    assert med is not None
    sizes = [d.lines[0].spans[0].font.size for d in drafts]
    assert sizes[0] == sizes[1] == sizes[2] == med and med <= 12.7  # pitch/1.1 sınırı
    assert sizes[3] == 8.0 and sizes[4] == 18.0


def test_running_header_does_not_grow_down() -> None:
    font = FontInfo(name="OCR-Serif", size=9)

    def blk(bid: str, kind: BlockKind, box: BBox) -> LayoutBlock:
        ln = TextLine(bbox=box, spans=[TextSpan(text="Signals", bbox=box, font=font,
                                                origin=(box.x0, box.y1 - 2))])
        return LayoutBlock(id=bid, page_index=0, kind=kind, bbox=box, lines=[ln], reading_order=0)

    head = blk("p0000-b0001", BlockKind.RUNNING_HEADER, bb(300, 30, 450, 42))
    body = blk("p0000-b0002", BlockKind.PARAGRAPH, bb(40, 80, 460, 600))
    page = PageLayout(index=0, width=504, height=696, kind=PageKind.SCANNED, blocks=[head, body])
    area = expansion_area(page, head)
    assert area is None or area.y1 == head.bbox.y1


# ------------------------------------------------------------------ 4. uzunluk oranı kapısı


SRC_LONG = ("The voltage across the resistor is proportional to the current. "
            "This is Ohm's law, valid for most metals.")


def test_length_issue_thresholds() -> None:
    assert length_issue(SRC_LONG, "Direnç gerilimi akımla.") == "short"  # 0.19 cümle yutma
    assert length_issue(SRC_LONG, "x" * int(len(SRC_LONG) * 3.17)) == "long"  # komşu kopya
    assert length_issue(SRC_LONG, "Direncin uçlarındaki gerilim akımla orantılıdır. Bu, çoğu "
                                  "metal için geçerli olan Ohm yasasıdır.") is None
    assert length_issue("CEMF", "zıt elektromotor kuvvet") is None  # kısa etiket muaf
    short = "goes from A to"
    assert length_issue(short + " B quickly", "A'dan B'ye hızla gider ve sağ sütundaki "
                        "bütün paragraf da buraya eklenmiş") == "long"


def test_validator_length_gate_repair_is_positive() -> None:
    u = unit("p0060-b0002", SRC_LONG)
    rep = TranslationValidator().check(u, "Direnç gerilimi akımla.")
    assert not rep.ok and rep.length == "short" and any("uzunluk" in e for e in rep.errors)
    fixes = rep.repair_instructions()
    assert fixes and all(not NEGATIVE.search(f) for f in fixes)
    rep2 = TranslationValidator().check(u, "y" * 300)
    assert rep2.length == "long"
    assert any("ends where the source block ends" in f for f in rep2.repair_instructions())


def test_engine_repairs_swallowed_sentence() -> None:
    u = unit("p0060-b0002", SRC_LONG)
    good = ("Direncin uçlarındaki gerilim akımla orantılıdır. Bu, çoğu metal için geçerli "
            "olan Ohm yasasıdır.")
    fake = FakeTranslator(fn=lambda x: "Direnç gerilimi akımla.", repair_fn=lambda *_: good)
    eng = TranslationEngine(fake, profile=default_profiles()["local"],
                            settings=TranslationSettings())
    r = eng.translate_units_sync([u]).results[0]
    assert r.status is TranslationStatus.REPAIRED and r.translation == good
    assert any("every sentence" in f for f in fake.repair_calls[0].fixes)


# ------------------------------------------------------------------ 5. çizgisiz tablo


def test_borderless_prefix_table_detected() -> None:
    rows = [("Multiple Prefix Symbol", 100), ("10¹² tera T", 112), ("10⁹ giga G", 124),
            ("10⁶ mega M", 136), ("10³ kilo k", 148)]
    # sütunlar arası geniş boşluk: kutu 200 pt, metin ~11 karakter
    items = [ocr_item(bb(60, y, 260, y + 11), t, 0.95, [(60, 90), (140, 170), (240, 260)])
             for t, y in rows]
    para = [ocr_item(bb(60, y, 300, y + 11), t, 0.95) for t, y in [
        ("The prefixes in the table below are used with all units of the", 170),
        ("metric system; they make large and small numbers easy to write.", 182)]]
    runs = tabular_runs(items + para)
    assert [(f, len(it)) for f, it in runs] == [(True, 5), (False, 2)]
    a = analyzer()
    drafts = a._drafts_for(items + para, BlockKind.PARAGRAPH, None, WHITE, 1.0)
    table = [d for d in drafts if d.kind is BlockKind.TABLE]
    assert len(table) == 1 and len(table[0].lines) == 5
    blk = a._block(table[0], 29, 0, 0)
    assert not blk.translatable and blk.kind is BlockKind.TABLE


def test_table_cells_survive_row_merge() -> None:
    raw = [RawOcrLine((10, 10, 40, 30), "10¹²", 0.9), RawOcrLine((70, 10, 100, 30), "tera", 0.9),
           RawOcrLine((130, 10, 140, 30), "T", 0.9)]
    (row,) = merge_rows(raw)
    assert row.text == "10¹² tera T" and len(row.cells) == 3


def test_plain_paragraph_not_table() -> None:
    lines = ["A control panel groups the switches and indicator lamps of a machine so",
             "the operator can see its state at a glance. The wiring behind it can",
             "connect relays, timers and contactors in many different ways."]
    items = [ocr_item(bb(60, 100 + 12 * i, 330, 111 + 12 * i), t, 0.95) for i, t in enumerate(lines)]
    assert all(not f for f, _ in tabular_runs(items))


# ------------------------------------------------------------------ 6. yer tutucu + retry


def test_bracketed_placeholder_normalized() -> None:
    u = unit("p0056-b0009", "Use 10 kΩ with V = IR in the loop.")
    fixed = normalize_placeholders("Döngüde [MATH_001] ile {UNIT_001} kullanın.", u)
    assert fixed == "Döngüde <MATH_001> ile <UNIT_001> kullanın."
    assert normalize_placeholders("<MATH_001> (<UNIT_001>)", u) == "<MATH_001> (<UNIT_001>)"
    assert normalize_placeholders("[MATH_009]", u) == "[MATH_009]"  # bilinmeyen dokunulmaz
    assert TranslationValidator().check(u, fixed).ok


def test_engine_accepts_square_bracket_placeholder_without_repair() -> None:
    u = unit("p0056-b0009", "Use 10 kΩ with V = IR in the loop.")
    fake = FakeTranslator(fn=lambda x: "Döngüde [MATH_001] ile [UNIT_001] kullanın.")
    eng = TranslationEngine(fake, profile=default_profiles()["local"],
                            settings=TranslationSettings())
    r = eng.translate_units_sync([u]).results[0]
    assert r.status is TranslationStatus.OK and fake.repair_calls == []


class InternalServerError(Exception):  # litellm sınıfının adını taklit eder
    status_code = 500


class OllamaError(Exception):
    def __init__(self, msg: str, status_code: int | None = None) -> None:
        super().__init__(msg)
        self.status_code = status_code


def test_is_retryable_ollama_variants() -> None:
    assert is_retryable(InternalServerError("prediction aborted"))
    assert is_retryable(OllamaError("boom", 503))
    assert is_retryable(RuntimeError("litellm.APIError: prediction aborted"))
    assert not is_retryable(ValueError("400 bad request"))


class FakeLLM:
    def __init__(self, replies: list[Any]) -> None:
        self.replies = replies

    async def __call__(self, **kw: Any) -> Any:
        r = self.replies.pop(0)
        if isinstance(r, BaseException):
            raise r
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=r))])


def test_router_retries_ollama_internal_server_error() -> None:
    llm = FakeLLM([InternalServerError("prediction aborted"), OllamaError("x", 500), "ok"])
    r = ModelRouter(default_profiles()["local"], acompletion=llm, wait_min=0, wait_max=0)
    assert asyncio.run(r.complete([])).text == "ok" and r.calls == 3


def test_engine_splits_batch_after_call_error() -> None:
    units = [unit(f"u{i}", f"Line number {i}.") for i in range(4)]

    class Flaky(FakeTranslator):
        async def translate_batch(self, req: BatchRequest) -> Any:
            if len(req.batch.units) == 4:
                raise InternalServerError("prediction aborted")
            return await super().translate_batch(req)

    fake = Flaky()
    out = TranslationEngine(fake, profile=default_profiles()["local"],
                            settings=TranslationSettings()).translate_units_sync(units)
    assert all(r.status is TranslationStatus.OK for r in out.results)
    assert [len(c.batch.units) for c in fake.batch_calls] == [2, 2]


def test_vertical_piece_not_merged_into_horizontal_row() -> None:
    raw = [RawOcrLine((10, 10, 300, 30), "a horizontal line", 0.9),
           RawOcrLine((305, 0, 315, 200), "vertical footnote text", 0.9)]
    rows = merge_rows(raw)
    assert sorted(r.text for r in rows) == ["a horizontal line", "vertical footnote text"]


# ------------------------------------------------------------------ ek regresyonlar


def test_sentence_loss_caught_below_point_seven() -> None:
    src = ("Every branch between two nodes shows the same potential difference, whatever its parts. "
           "A loop version of the rule is also handy: adding all voltages in a loop gives zero. "
           "The rule is named after Kirchhoff.")
    lost = ("Kuralın çevrim biçimi de kullanışlıdır: bir çevrimdeki tüm gerilimlerin "
            "toplamı sıfırdır. Kural adını Kirchhoff'tan alır.")
    assert length_issue(src, lost) == "short"
    assert length_issue("One. Two? 1.5 is a number.", "x") is None  # kısa kaynak


def test_qa_extra_number_copied_from_masked_source_is_ignored() -> None:
    from techbook_tr.qa.gates import translation_gates
    from techbook_tr.schemas.translation import TranslationResult

    u = unit("p0029-b0016", "A 1mW signal is a milliwatt.")
    masked = "<UNIT_001>'lık sinyal, 1 miliwatt'tır."
    r = TranslationResult(unit_id=u.id, masked_translation=masked, translation=masked,
                          model="m", attempts=1, status=TranslationStatus.OK,
                          placeholder_ok=True, length_ratio=1.0)
    assert translation_gates([u], {u.id: r}) == []
    r2 = r.model_copy(update={"masked_translation": "<UNIT_001>'lık sinyal, 7 miliwatt'tır."})
    (issue,) = translation_gates([u], {u.id: r2})
    assert issue.severity.value == "warn"


def test_collapsed_small_size_restored_from_line_pitch() -> None:
    drafts = [_draft(10.9, 6, 100, pitch=13.0), _draft(10.9, 5, 200, pitch=13.0),
              _draft(5.2, 4, 300, pitch=13.0)]  # çökmüş punto ölçümü
    normalize_body_sizes(drafts)
    assert drafts[2].lines[0].spans[0].font.size >= 10.0


def test_split_table_neighbors_absorbed() -> None:
    from techbook_tr.ingestion.ocr_backend import absorb_table_neighbors

    def rows(texts: list[str], y0: float, kind: BlockKind = BlockKind.PARAGRAPH) -> _Draft:
        d = _draft(9.0, len(texts), y0, kind, pitch=12.0)
        d.lines = [ln.model_copy(update={"spans": [ln.spans[0].model_copy(update={"text": t})]})
                   for ln, t in zip(d.lines, texts, strict=True)]
        return d

    header = rows(["Multiple Prefix Symbol"], 460)
    middle = rows(["10¹² tera T", "10⁹ giga G", "10⁶ mega M", "10³ kilo k"], 473, BlockKind.TABLE)
    bottom = rows(["10⁻³ milli m", "10⁻⁶ micro µ", "10⁻⁹ nano n", "10⁻¹² pico p"], 522)
    prose = rows(["The prefixes are used with all units of the metric system as shown"], 580)
    drafts = [header, middle, bottom, prose]
    assert absorb_table_neighbors(drafts) == 2
    assert [d.kind for d in drafts] == [BlockKind.TABLE] * 3 + [BlockKind.PARAGRAPH]


def test_running_header_stays_on_one_line(reg: FontRegistry) -> None:
    font = FontInfo(name="Times-Roman", size=9, is_serif=True)
    box = bb(380, 30, 460, 41)
    ln = TextLine(bbox=box, spans=[TextSpan(text="2.5 Filter circuits", bbox=box, font=font,
                                            origin=(380, 38))])
    blk = LayoutBlock(id="p0051-b0008", page_index=51, kind=BlockKind.RUNNING_HEADER, bbox=box,
                      lines=[ln], reading_order=0)
    fr = Fitter(reg).fit(blk, "Bölüm 2.5 Süzgeç Devreleri ve Bunların Uygulamaları")
    assert len(fr.layout.lines) == 1 and fr.layout.size >= 6.5
    assert fr.layout.lines[0].x0 >= 0


def test_collapsed_single_line_caption_restored() -> None:
    drafts = [_draft(10.9, 6, 100, pitch=13.0), _draft(10.9, 5, 200, pitch=13.0),
              _draft(5.2, 1, 300, kind=BlockKind.CAPTION)]
    normalize_body_sizes(drafts)
    assert drafts[2].lines[0].spans[0].font.size == 10.8  # aralık 13 / 1,2 sınırı (v1.2.0)


def test_collapsed_size_with_collapsed_pitch_uses_median() -> None:
    drafts = [_draft(10.9, 6, 100, pitch=13.0), _draft(10.9, 5, 200, pitch=13.0),
              _draft(4.8, 2, 300, pitch=5.8)]  # punto ve aralık birlikte çökmüş
    normalize_body_sizes(drafts)
    assert drafts[2].lines[0].spans[0].font.size == 10.8  # aralık 13 / 1,2 sınırı (v1.2.0)


def test_two_line_running_header_printed_on_one_line(reg: FontRegistry) -> None:
    font = FontInfo(name="Times-Roman", size=9.8, is_serif=True)
    l1, l2 = bb(300, 30, 460, 41), bb(300, 42, 360, 53)
    lines = [TextLine(bbox=b, spans=[TextSpan(text=t, bbox=b, font=font, origin=(b.x0, b.y1 - 2))])
             for b, t in ((l1, "BASIC CIRCUITS"), (l2, "10 Chapter 1"))]
    blk = LayoutBlock(id="p0036-b0001", page_index=36, kind=BlockKind.RUNNING_HEADER,
                      bbox=bb(300, 30, 460, 53), lines=lines, reading_order=0)
    fr = Fitter(reg).fit(blk, "TEMEL DEVRELER 10 Bölüm 1")
    assert len(fr.layout.lines) == 1
