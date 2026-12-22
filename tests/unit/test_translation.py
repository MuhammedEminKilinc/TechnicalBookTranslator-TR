"""Adım 5 çeviri motoru: LLM'siz, tamamen deterministik testler."""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from techbook_tr.config import LLMProfile, Settings, TranslationSettings, default_profiles
from techbook_tr.glossary import TermMatcher
from techbook_tr.protection import mask_text
from techbook_tr.schemas.glossary import DomainProfile, Glossary, GlossaryEntry, TermPolicy
from techbook_tr.schemas.review import ReviewDecision, ReviewFile, ReviewItem, ReviewReason
from techbook_tr.schemas.translation import TranslationBatch, TranslationStatus, TranslationUnit
from techbook_tr.translation import (
    BatchRequest,
    ContextTracker,
    FakeTranslator,
    LLMTranslator,
    ModelRouter,
    RepairRequest,
    TranslationCache,
    TranslationEngine,
    TranslationValidator,
    batch_messages,
    extract_single,
    load_needs_review,
    make_batches,
    prepare_batch,
    repair_messages,
    split_batch,
    strip_think,
    term_violations,
)
from techbook_tr.translation.prompts import PROMPT_DIR, TEMPLATE_NAMES

SHA = "0" * 64


def unit(uid: str, text: str, section: list[str] | None = None) -> TranslationUnit:
    u = mask_text(text, unit_id=uid)
    return u.model_copy(update={"section_path": section or []})


def words(uid: str, n: int, section: list[str] | None = None) -> TranslationUnit:
    return unit(uid, " ".join(["motor"] * n), section)


def glossary(*entries: GlossaryEntry) -> Glossary:
    return Glossary(domain=DomainProfile(domain="electrical", rule_profiles=["electrical"]),
                    entries=list(entries))


ARM = GlossaryEntry(source="armature", target="endüvi", policy=TermPolicy.FIXED)
PULLEY = GlossaryEntry(source="pulley", target="kasnak", policy=TermPolicy.FIXED)


def local_profile(**kw: Any) -> LLMProfile:
    return default_profiles()["local"].model_copy(update=kw)


# ----------------------------------------------------------------- segmenter


def test_batches_respect_max_words() -> None:
    units = [words(f"u{i}", 150) for i in range(10)]
    batches = make_batches(units, min_words=400, max_words=600)
    assert [b.word_count for b in batches] == [600, 600, 300]
    assert [u.id for b in batches for u in b.units] == [u.id for u in units]
    assert batches[0].to_tagged_text().startswith("[b001]motor")


def test_oversized_unit_alone_and_section_break() -> None:
    big = words("big", 900)
    units = [words("a", 100), big, words("b", 450, ["1"]), words("c", 100, ["2"])]
    batches = make_batches(units, min_words=400, max_words=600)
    assert [[u.id for u in b.units] for b in batches] == [["a"], ["big"], ["b"], ["c"]]
    # min_words altında bölüm değişimi paketi kapatmaz
    small = make_batches([words("x", 50, ["1"]), words("y", 50, ["2"])], min_words=400, max_words=600)
    assert len(small) == 1


def test_split_batch() -> None:
    b = make_batches([words(f"u{i}", 10) for i in range(5)])[0]
    a, c = split_batch(b)
    assert [u.id for u in a.units] == ["u0", "u1"] and [u.id for u in c.units] == ["u2", "u3", "u4"]
    with pytest.raises(ValueError):
        split_batch(a.model_copy(update={"units": a.units[:1]}))


# ----------------------------------------------------------------- context


def test_context_tracker_previous_two_translated() -> None:
    t = ContextTracker(["a", "b", "c", "d"], n=2)
    t.record("a", "<b>Bir</b>")
    t.record("b", "İki")
    batch = TranslationBatch(id="t", units=[unit("c", "three")])
    assert t.context_for(batch) == ["Bir", "İki"]
    t.record("b", "")  # boş kayıt eklenmez, önceki kalır
    assert t.context_for(TranslationBatch(id="t", units=[unit("a", "x")])) == []


def test_prepare_batch_injects_only_batch_terms() -> None:
    m = TermMatcher(glossary(ARM, PULLEY))
    batch = make_batches([unit("a", "The armature turns."), unit("b", "It spins fast.")])[0]
    batch, terms = prepare_batch(batch, ContextTracker(["a", "b"]), m)
    assert [e.source for e in terms] == ["armature"]
    assert batch.units[0].active_terms == ["armature"] and batch.units[1].active_terms == []


# ----------------------------------------------------------------- prompts


NEGATIVE = re.compile(r"\b(not|never|don't|do not|avoid|without|no|instead of|asla|yapma)\b",
                      re.IGNORECASE)


@pytest.mark.parametrize("name", TEMPLATE_NAMES)
def test_prompt_templates_positive_only(name: str) -> None:
    text = (PROMPT_DIR / name).read_text(encoding="utf-8")
    assert not NEGATIVE.search(text), NEGATIVE.search(text)


def test_batch_prompt_contents() -> None:
    batch = TranslationBatch(id="t", units=[unit("a", "See Figure 1-7 for the armature.")],
                             context_before=["Önceki paragraf."])
    msgs = batch_messages(BatchRequest(batch, [ARM], ["electrical"]))
    assert msgs[0]["role"] == "system" and "electrical" in msgs[0]["content"]
    assert "<REF_001>'de" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "armature → endüvi" in user and "Önceki paragraf." in user
    assert "[b001]See <REF_001> for the armature.[/b001]" in user
    rep = repair_messages(RepairRequest(batch.units[0], "x", ["Include the token <REF_001>"], [ARM]))
    assert "- Include the token <REF_001>" in rep[1]["content"] and "[b001]x[/b001]" in rep[1]["content"]


# ----------------------------------------------------------------- validator


def test_term_violation_turkish_suffix_and_softening() -> None:
    assert term_violations("Kasnağın çapı", [PULLEY]) == []
    assert term_violations("ENDÜVİNİN sargısı", [ARM]) == []
    assert term_violations("Makara döner", [PULLEY]) == [PULLEY]
    keep = GlossaryEntry(source="PLC", policy=TermPolicy.KEEP, case_sensitive=True)
    assert term_violations("PLC'nin girişi", [keep]) == []


def test_validator_errors_and_repair_instructions() -> None:
    u = unit("a", "Divide by 192 as in Figure 2-1 with the <b>armature</b>.")
    rep = TranslationValidator().check(u, "192'ye böl, <b>rotor</b>.", [ARM])
    assert not rep.ok
    assert any("<REF_001>" in e for e in rep.errors) and any("terim" in e for e in rep.errors)
    fixes = rep.repair_instructions()
    assert any("<REF_001>" in f for f in fixes) and any("'endüvi'" in f for f in fixes)
    assert all(not NEGATIVE.search(f) for f in fixes)
    assert TranslationValidator().check(u, "<REF_001>'deki gibi 192'ye bölün, <b>endüvi</b>.", [ARM]).ok


# ----------------------------------------------------------------- router / LLMTranslator / cache


class FakeLLM:
    def __init__(self, replies: list[Any]) -> None:
        self.replies = replies
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, **kw: Any) -> Any:
        self.calls.append(kw)
        r = self.replies.pop(0)
        if isinstance(r, BaseException):
            raise r
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=r))])


def test_router_think_flags_and_models() -> None:
    llm = FakeLLM(["<think>x</think>[b001]a[/b001]", "[b001]b[/b001]"])
    r = ModelRouter(local_profile(strong_model="ollama_chat/strong"), acompletion=llm, wait_min=0)
    asyncio.run(r.complete([{"role": "user", "content": "q"}]))
    asyncio.run(r.complete([{"role": "user", "content": "q"}], repair=True))
    first, second = llm.calls
    assert first["model"] == "ollama_chat/qwen3:8b"
    assert first["extra_body"] == {"keep_alive": "15m", "options": {"num_ctx": 8192, "seed": 42}, "think": False}
    assert first["api_base"] == "http://localhost:11434" and first["temperature"] == 0
    assert second["model"] == "ollama_chat/strong"
    assert second["extra_body"] == {
        "keep_alive": "15m", "options": {"num_ctx": 8192, "seed": 42}, "think": True,
    }
    assert strip_think("<think>uzun\nakıl</think> sonuç") == "sonuç"


def test_router_retries_transient_errors() -> None:
    llm = FakeLLM([ConnectionError("down"), TimeoutError(), "ok"])
    r = ModelRouter(local_profile(), acompletion=llm, wait_min=0, wait_max=0)
    assert asyncio.run(r.complete([])).text == "ok" and r.calls == 3
    bad = ModelRouter(local_profile(), acompletion=FakeLLM([ValueError("4xx")]), wait_min=0)
    with pytest.raises(ValueError):
        asyncio.run(bad.complete([]))


def test_llm_translator_uses_cache(tmp_path: Path) -> None:
    llm = FakeLLM(["[b001]Endüvi döner.[/b001]"])
    cache = TranslationCache(tmp_path / "c" / "cache.sqlite")
    tr = LLMTranslator(ModelRouter(local_profile(), acompletion=llm, wait_min=0), cache)
    batch = TranslationBatch(id="t", units=[unit("a", "The armature turns.")])
    r1 = asyncio.run(tr.translate_batch(BatchRequest(batch, [ARM])))
    r2 = asyncio.run(tr.translate_batch(BatchRequest(batch, [ARM])))
    assert r1.text == r2.text and not r1.cached and r2.cached and len(llm.calls) == 1
    assert len(cache) == 1
    cache.close()
    assert len(TranslationCache(tmp_path / "c" / "cache.sqlite")) == 1  # kalıcı


def test_extract_single_lenient() -> None:
    assert extract_single("bla [b001] Merhaba [/b001]") == "Merhaba"
    assert extract_single("[b001]Merhaba") == "Merhaba"


# ----------------------------------------------------------------- engine


def engine(fake: FakeTranslator, g: Glossary | None = None, **kw: Any) -> TranslationEngine:
    return TranslationEngine(fake, glossary=g, profile=local_profile(),
                             settings=TranslationSettings(**kw))


def test_engine_happy_path_and_context() -> None:
    units = [words("a", 300), words("b", 300), unit("c", "See Figure 1-7 at 25 MPa.")]
    fake = FakeTranslator()
    out = engine(fake).translate_units_sync(units)
    assert [r.status for r in out.results] == [TranslationStatus.OK] * 3 and not out.review_items
    assert out.batches == 2 and fake.repair_calls == []
    assert out.by_unit()["c"].translation == "TR: See Şekil 1-7 at 25 MPa."
    assert fake.batch_calls[1].batch.context_before == ["TR: " + " ".join(["motor"] * 300)] * 2


def test_engine_repairs_with_targeted_prompt() -> None:
    u = unit("a", "Divide by 192 as in Figure 2-1.")
    fake = FakeTranslator(fn=lambda x: "Bölün.")
    out = engine(fake).translate_units_sync([u])
    r = out.results[0]
    assert r.status is TranslationStatus.REPAIRED and r.attempts == 2
    assert len(fake.repair_calls) == 1 and fake.repair_calls[0].previous == "Bölün."
    assert any("192" in f for f in fake.repair_calls[0].fixes)


def test_engine_fail_closed_writes_review(tmp_path: Path) -> None:
    g = glossary(ARM)
    u = unit("p0002-b0003", "The armature has 12 coils.")
    fake = FakeTranslator(fn=lambda x: "Rotorda 12 bobin var.",
                          repair_fn=lambda x, prev, fixes: "Rotorda 12 bobin var.")
    out = engine(fake, g, max_repair_attempts=2).translate_units_sync([u])
    r = out.results[0]
    assert r.status is TranslationStatus.FAILED and r.translation == u.source_text
    assert r.term_violations == ["armature"] and r.attempts == 3
    item = out.review_items[0]
    assert item.page_index == 2 and item.reasons == [ReviewReason.TERM_VIOLATION]
    assert item.current_translation == "Rotorda 12 bobin var."
    path = tmp_path / "needs_review.json"
    out.write_review(path, SHA)
    rf = load_needs_review(path)
    assert [i.unit_id for i in rf.pending] == ["p0002-b0003"]


def test_engine_splits_batch_on_broken_tags() -> None:
    units = [unit(f"u{i}", f"Line {i}.") for i in range(4)]

    def raw(batch: TranslationBatch) -> str | None:
        return "[b001]bozuk" if len(batch.units) == 4 else None

    fake = FakeTranslator(raw_batch_fn=raw)
    out = engine(fake).translate_units_sync(units)
    assert all(r.status is TranslationStatus.OK for r in out.results)
    assert [len(c.batch.units) for c in fake.batch_calls] == [4, 2, 2]


def test_engine_call_error_fail_closed() -> None:
    class Boom(FakeTranslator):
        async def translate_batch(self, req: BatchRequest) -> Any:
            raise ConnectionError("ollama kapalı")

    out = engine(Boom()).translate_units_sync([unit("a", "Hello.")])
    assert out.results[0].status is TranslationStatus.FAILED and out.review_items[0].reasons == [
        ReviewReason.CALL_ERROR]


def test_engine_resume_applies_review_decisions(tmp_path: Path) -> None:
    units = [unit("a", "First."), unit("b", "Second."), unit("c", "Third.")]
    prev = ReviewFile(document_sha256=SHA, created_at=datetime.now(UTC), items=[
        ReviewItem(unit_id="a", block_ids=["a"], page_index=0, reasons=[ReviewReason.QA_ERROR],
                   source_text="First.", decision=ReviewDecision.EDITED, edited_translation="Birinci."),
        ReviewItem(unit_id="b", block_ids=["b"], page_index=0, reasons=[ReviewReason.QA_ERROR],
                   source_text="Second.", decision=ReviewDecision.KEEP_SOURCE),
    ])
    fake = FakeTranslator()
    out = engine(fake).translate_units_sync(units, review=prev)
    res = out.by_unit()
    assert res["a"].status is TranslationStatus.HUMAN_EDITED and res["a"].translation == "Birinci."
    assert res["b"].translation == "Second."
    assert [u.id for c in fake.batch_calls for u in c.batch.units] == ["c"]
    assert fake.batch_calls[0].batch.context_before == ["Birinci.", "Second."]
    rf = out.write_review(tmp_path / "r.json", SHA, previous=prev)
    assert {i.unit_id for i in rf.items} == {"a", "b"}  # kararlı maddeler korunur


def test_translation_settings_in_config() -> None:
    s = Settings()
    assert s.translation.max_repair_attempts == 2 and s.translation.context_units == 2
    assert s.active_profile.request_extra_body() == {
        "keep_alive": "15m", "options": {"num_ctx": 8192, "seed": 42}, "think": False,
    }
    assert s.active_profile.request_extra_body(repair=True) == {
        "keep_alive": "15m", "options": {"num_ctx": 8192, "seed": 42}, "think": True,
    }


def test_duplicate_ref_label_removed() -> None:
    from techbook_tr.translation import drop_duplicate_ref_labels

    u = unit("a", "As shown in Figure 1-7, it turns.")
    assert drop_duplicate_ref_labels("Şekil <REF_001>'de görüldüğü gibi", u) == "<REF_001>'de görüldüğü gibi"
    assert drop_duplicate_ref_labels("ŞEKİL <REF_001>", u) == "<REF_001>"
    out = engine(FakeTranslator(fn=lambda x: "Şekil <REF_001>'de döner.")).translate_units_sync([u])
    assert out.results[0].translation == "Şekil 1-7'de döner."
