"""v1.1.0 hız ve kalite optimizasyonları için birim testleri."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from techbook_tr.config import OcrSettings, TranslationSettings, default_profiles
from techbook_tr.glossary.auto import BookGlossaryBuilder
from techbook_tr.glossary.builder import FakeTermTranslator, LLMTermTranslator, build_glossary
from techbook_tr.glossary.extractor import TermCandidate, TermSource
from techbook_tr.ingestion.ocr_backend import OcrBackend
from techbook_tr.ingestion.tables import find_table_geoms
from techbook_tr.protection import mask_text
from techbook_tr.reconstruction.fit import Fitter, split_fraction
from techbook_tr.reconstruction.fonts import FontRegistry
from techbook_tr.schemas import (
    BBox,
    BlockKind,
    DocumentIR,
    DomainProfile,
    FontInfo,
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
from techbook_tr.schemas.translation import TranslationStatus, TranslationUnit
from techbook_tr.translation import (
    FakeTranslator,
    LLMTranslator,
    ModelRouter,
    TranslationEngine,
    make_batches,
)
from techbook_tr.translation.llm_translator import soften_all_caps
from tests.fixtures.scanned_book import FakeDetector, FakeOcrEngine, build_scanned_pdf


def _unit(uid: str, text: str) -> TranslationUnit:
    return mask_text(text, unit_id=uid)


# ------------------------------------------------------------------ 1. find_tables 2-stage gate


def test_find_table_geoms_skips_layout_when_fast_pass_empty() -> None:
    calls: list[bool] = []

    class StubPage:
        def find_tables(self, *, use_layout: bool = True) -> Any:
            calls.append(use_layout)
            return SimpleNamespace(tables=[])

    assert find_table_geoms(StubPage()) == []  # type: ignore[arg-type]
    assert calls == [False]  # ağır ONNX (use_layout=True) hiç çağrılmadı


def test_find_table_geoms_verifies_candidates_with_layout() -> None:
    calls: list[bool] = []

    class StubTable:
        bbox = (10.0, 10.0, 200.0, 100.0)
        rows = (
            SimpleNamespace(cells=[(10, 10, 100, 50), (100, 10, 200, 50)]),
            SimpleNamespace(cells=[(10, 50, 100, 100), (100, 50, 200, 100)]),
        )

        @staticmethod
        def extract() -> list[list[str]]:
            return [["Size", "Code"], ["1", "H1"]]

    class StubPage:
        def find_tables(self, *, use_layout: bool = True) -> Any:
            calls.append(use_layout)
            return SimpleNamespace(tables=[StubTable()])

    geoms = find_table_geoms(StubPage())  # type: ignore[arg-type]
    assert len(geoms) == 1 and len(geoms[0].cells) == 4
    assert calls == [False, True]


# ------------------------------------------------------------------ 2. single-pass OCR & use_cls


def test_ocr_defaults_and_single_pass_calls_engine_once_per_page(tmp_path: Path) -> None:
    s = OcrSettings()
    assert s.use_cls is False and s.single_pass_ocr is True

    m = build_scanned_pdf(tmp_path / "scan.pdf")
    det = FakeDetector([m.truth[0].regions])
    eng = FakeOcrEngine([m.truth[0].lines], detector=det)
    ir = OcrBackend(detector=det, engine=eng).analyze(m.path, [0])
    assert eng.calls == 1  # eskiden bölge başına 10+ kırpık çağrısı yapılıyordu
    texts = [b.source_text for b in ir.pages[0].blocks if b.translatable]
    assert any(t.startswith("2.4 RC circuits") for t in texts)
    assert not any("R1" in b.source_text for b in ir.pages[0].blocks)


# ------------------------------------------------------------------ 3. batch_max_units & Ollama options


def test_make_batches_enforces_max_units() -> None:
    units = [_unit(f"u{i}", f"Entry {i}") for i in range(60)]
    batches = make_batches(units, min_words=400, max_words=600, max_units=25)
    assert [len(b.units) for b in batches] == [25, 25, 10]


def test_local_profile_nested_options_merge() -> None:
    p = default_profiles()["local"]
    assert p.batch_max_units == 25
    normal = p.request_extra_body(repair=False)
    rep = p.request_extra_body(repair=True)
    assert normal["keep_alive"] == "15m" and normal["options"]["num_ctx"] == 8192
    assert rep["keep_alive"] == "15m" and rep["options"]["num_ctx"] == 8192
    # Özel repair options anahtarı temel options ile iç içe birleşir
    p2 = p.model_copy(update={"extra_body_repair": {"options": {"temperature": 0.1}}})
    assert p2.request_extra_body(repair=True)["options"] == {"num_ctx": 8192, "seed": 42, "temperature": 0.1}


# ------------------------------------------------------------------ 4. two-tier fast-first repair


def test_engine_tries_fast_repair_before_deep_repair() -> None:
    g = Glossary(
        domain=DomainProfile(domain="electrical", rule_profiles=["electrical"]),
        entries=[GlossaryEntry(source="armature", target="endüvi", policy=TermPolicy.FIXED)],
    )
    u = _unit("p0000-b0001", "The armature turns.")
    fake = FakeTranslator(
        fn=lambda _u: "Rotor döner.",
        repair_fn=lambda _u, _prev, _fixes: "Rotor döner.",
    )
    eng = TranslationEngine(fake, glossary=g, profile=default_profiles()["local"],
                            settings=TranslationSettings(max_repair_attempts=2))
    eng.translate_units_sync([u])
    assert [c.fast for c in fake.repair_calls] == [True, False]


def test_llm_translator_fast_repair_uses_think_false() -> None:
    seen: list[dict[str, Any]] = []

    async def fake_llm(**kw: Any) -> Any:
        seen.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="[b001]Endüvi döner.[/b001]"))])

    tr = LLMTranslator(ModelRouter(default_profiles()["local"], acompletion=fake_llm, wait_min=0))
    from techbook_tr.translation import RepairRequest

    u = _unit("u1", "The armature turns.")
    asyncio.run(tr.repair_unit(RepairRequest(u, "Rotor döner.", ["Use 'endüvi'"], fast=True)))
    asyncio.run(tr.repair_unit(RepairRequest(u, "Rotor döner.", ["Use 'endüvi'"], fast=False)))
    assert seen[0]["extra_body"]["think"] is False
    assert seen[1]["extra_body"]["think"] is True


# ------------------------------------------------------------------ 5. unit deduplication


def test_engine_deduplicates_repeated_short_units_preserving_placeholders() -> None:
    units = [
        _unit("p0000-b0001", "UNIT 1 THE DC SHUNT MOTOR"),
        _unit("p0001-b0001", "UNIT 2 THE DC SHUNT MOTOR"),
        _unit("p0002-b0001", "UNIT 3 THE DC SHUNT MOTOR"),
        _unit("p0003-b0001", "OBJECTIVES"),
        _unit("p0004-b0001", "OBJECTIVES"),
    ]
    fake = FakeTranslator(fn=lambda u: u.masked_text.replace("THE DC SHUNT MOTOR", "DC ŞÖNT MOTOR")
                          .replace("OBJECTIVES", "AMAÇLAR"))
    out = TranslationEngine(fake, profile=default_profiles()["local"]).translate_units_sync(units)
    sent_ids = [u.id for c in fake.batch_calls for u in c.batch.units]
    assert sent_ids == ["p0000-b0001", "p0003-b0001"]  # 5 birim yerine yalnızca 2 benzersiz birim!
    res = out.by_unit()
    assert res["p0000-b0001"].translation == "ÜNİTE 1 DC ŞÖNT MOTOR"
    assert res["p0001-b0001"].translation == "ÜNİTE 2 DC ŞÖNT MOTOR"
    assert res["p0002-b0001"].translation == "ÜNİTE 3 DC ŞÖNT MOTOR"
    assert res["p0004-b0001"].translation == "AMAÇLAR"
    assert all(r.status is TranslationStatus.OK for r in out.results)


# ------------------------------------------------------------------ 6. ALL-CAPS softening


def test_soften_all_caps_preserves_tokens_and_acronyms() -> None:
    assert soften_all_caps("<REF_001> STARTING THREE-PHASE AC INDUCTION MOTORS") == (
        "<REF_001> Starting three-phase AC induction motors"
    )
    assert soften_all_caps("THE DC SHUNT MOTOR AND CEMF") == "The DC shunt motor and CEMF"
    assert soften_all_caps("Normal mixed case heading") == "Normal mixed case heading"
    assert soften_all_caps("DC") == "DC"


# ------------------------------------------------------------------ 7. auto-glossary guards


def test_auto_glossary_injects_matching_roots_and_blocks_seed_conflict() -> None:
    profile = DomainProfile(domain="electrical", rule_profiles=["electrical"])
    seed = Glossary(domain=profile, entries=[
        GlossaryEntry(source="armature", target="endüvi", policy=TermPolicy.FIXED, locked=True,
                      origin=TermOrigin.SEED),
        GlossaryEntry(source="shunt", target="şönt", policy=TermPolicy.FIXED, locked=True,
                      origin=TermOrigin.SEED),
        GlossaryEntry(source="slip", target="kayma", policy=TermPolicy.FIXED, locked=True,
                      origin=TermOrigin.SEED),
    ])
    seen_prompts: list[str] = []

    def fake_completion(**kw: Any) -> Any:
        seen_prompts.append(kw["messages"][0]["content"])
        content = (
            '{"terms": ['
            '{"source": "DC shunt motor", "target": "DC paralel motor", "policy": "fixed"},'
            '{"source": "percent slip", "target": "yüzde kayma", "policy": "fixed"}'
            ']}'
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    tr = LLMTermTranslator(default_profiles()["local"], completion=fake_completion)
    cands = [
        TermCandidate(source="DC shunt motor", score=5.0, sources=[TermSource.HEADING], frequency=3),
        TermCandidate(source="percent slip", score=4.0, sources=[TermSource.BODY], frequency=2),
    ]
    g = build_glossary(cands, profile, seed=seed, translator=tr, n_examples=1)
    assert "shunt → şönt" in seen_prompts[0] and "slip → kayma" in seen_prompts[0]
    assert g.lookup("DC shunt motor") is None  # çelişen otomatik tahmin elendi
    assert g.lookup("percent slip") is not None
    assert g.lookup("percent slip").target == "yüzde kayma"  # type: ignore[union-attr]


def test_llm_term_translator_retries_transient_error() -> None:
    calls = 0

    def flaky(**_kw: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ConnectionError("ollama busy")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content='{"terms": [{"source": "end bell", "target": "yan kapak", "policy": "fixed"}]}'
        ))])

    tr = LLMTermTranslator(default_profiles()["local"], completion=flaky, wait_min=0, wait_max=0)
    out = tr.translate(
        [TermCandidate(source="end bell", score=2.0, sources=[TermSource.BODY], frequency=2)],
        DomainProfile(domain="electrical", rule_profiles=["electrical"]),
        [],
    )
    assert calls == 2 and out[0]["target"] == "yan kapak"


def test_auto_glossary_skips_zero_freq_index_only_candidates(tmp_path: Path) -> None:
    font = FontInfo(name="Times", size=10)
    def mkblock(bid: str, kind: BlockKind, text: str, order: int) -> LayoutBlock:
        box = BBox(x0=10, y0=order * 15, x1=200, y1=order * 15 + 12)
        sp = TextSpan(text=text, bbox=box, font=font, origin=(10, order * 15 + 10))
        return LayoutBlock(id=bid, page_index=0, kind=kind, bbox=box,
                           lines=[TextLine(bbox=box, spans=[sp])], reading_order=order)

    ir = DocumentIR(source_path="x.pdf", source_sha256="0" * 64, page_count=1, pages=[
        PageLayout(index=0, width=500, height=700, kind=PageKind.VECTOR, blocks=[
            mkblock("p0000-b0001", BlockKind.PARAGRAPH, "The end bell holds the end bell rotor.", 0),
            mkblock("p0000-b0002", BlockKind.PARAGRAPH, "Check the end bell alignment.", 1),
            mkblock("p0000-b0003", BlockKind.INDEX_ENTRY, "Phantom exciter gadget, 187", 2),
        ]),
    ])
    tr = FakeTermTranslator(fallback=lambda s: f"tr-{s}")
    g = BookGlossaryBuilder(["electrical"], auto=True, max_terms=10, translator=tr,
                            user_seed_dir=tmp_path)(ir)
    sent = {t.casefold() for call in tr.calls for t in call}
    assert "end bell" in sent
    assert "phantom exciter gadget" not in sent
    assert g.lookup("end bell") is not None


# ------------------------------------------------------------------ 8. multi-span stacked fraction


def test_fit_fraction_handles_multi_span_numerator() -> None:
    font = FontInfo(name="Times", size=10)
    def sp(text: str, x0: float, y0: float, x1: float, y1: float) -> TextSpan:
        return TextSpan(text=text, bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1), font=font, origin=(x0, y1 - 2))

    spans = [
        sp("Percent slip ", 100, 110, 155, 122),
        sp("=", 156, 110, 163, 122),
        sp(" ", 163, 110, 166, 122),
        sp("Synchronous speed ", 170, 100, 250, 112),
        sp("−", 252, 100, 260, 112),
        sp(" Rotor speed", 261, 100, 320, 112),
        sp("Synchronous speed", 205, 118, 285, 130),
        sp("× ", 326, 110, 336, 122),
        sp("100", 336, 110, 355, 122),
    ]
    box = BBox(x0=100, y0=100, x1=355, y1=130)
    block = LayoutBlock(
        id="p0002-b0004", page_index=2, kind=BlockKind.VERBAL_EQUATION, bbox=box,
        lines=[TextLine(bbox=box, spans=spans)], reading_order=3,
        linear_text="Percent slip = (Synchronous speed − Rotor speed) / (Synchronous speed) × 100",
    )
    fitter = Fitter(FontRegistry.load())
    fr = fitter.fit_fraction(
        block, "Yüzde kayma = (Senkron hız − Rotor hızı)/(Senkron hız) × 100",
    )
    assert fr is not None and fr.steps == ["fraction"]
    assert len(fr.layout.lines) == 4
    # Pay (üst) paydadan (alt) yukarıda olmalı
    assert fr.layout.lines[1].baseline < fr.layout.lines[2].baseline
    assert split_fraction("Y = (A)/(B) × 100") == ("Y =", "A", "B", " × 100")


# ------------------------------------------------------------------ 9. possessive-plural & ambiguous units


def test_target_pattern_matches_turkish_possessive_plurals() -> None:
    from techbook_tr.translation.validator import target_pattern, tr_lower

    assert target_pattern("rotor çubuğu").search(tr_lower("rotor çubuklarında daha yüksek akım"))
    assert target_pattern("alan sargısı").search(tr_lower("alan sargıları paralel bağlanır"))
    assert target_pattern("DC motoru").search(tr_lower("DC motorları yüksek tork üretir"))
    assert not target_pattern("rotor çubuğu").search(tr_lower("rotor mili döner"))


def test_auto_glossary_skips_ambiguous_unit_stopwords(tmp_path: Path) -> None:
    font = FontInfo(name="Times", size=10)
    box = BBox(x0=10, y0=10, x1=300, y1=22)
    sp = TextSpan(text="A shaft 2 in wide and 5 in long turns the end bell; end bell.", bbox=box,
                  font=font, origin=(10, 20))
    ir = DocumentIR(source_path="x.pdf", source_sha256="0" * 64, page_count=1, pages=[
        PageLayout(index=0, width=500, height=700, kind=PageKind.VECTOR, blocks=[
            LayoutBlock(id="p0000-b0001", page_index=0, kind=BlockKind.PARAGRAPH, bbox=box,
                        lines=[TextLine(bbox=box, spans=[sp])], reading_order=0),
        ]),
    ])
    tr = FakeTermTranslator(fallback=lambda s: f"tr-{s}")
    BookGlossaryBuilder(["electrical"], auto=True, max_terms=10, translator=tr,
                        user_seed_dir=tmp_path)(ir)
    sent = {t.casefold() for call in tr.calls for t in call}
    assert "in" not in sent
    assert "end bell" in sent
