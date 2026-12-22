"""Adım 4: glossary birim testleri (LLM'siz)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from techbook_tr.config import default_profiles
from techbook_tr.domains import ALL_DOMAINS
from techbook_tr.glossary import (
    FakeTermTranslator,
    LLMTermTranslator,
    TermCandidate,
    TermMatcher,
    TermSource,
    build_glossary,
    build_prompt_pack,
    dumps_glossary,
    format_terms_for_prompt,
    import_reviewed,
    load_glossary,
    load_seeds,
    pending_candidates,
    promote_to_seed,
    save_glossary,
)
from techbook_tr.glossary.builder import TERM_PROMPT, parse_term_response, render_term_prompt
from techbook_tr.glossary.extractor import TermExtractor
from techbook_tr.glossary.morph import plural_variants, singularize, term_key
from techbook_tr.schemas import (
    DomainProfile,
    Glossary,
    GlossaryEntry,
    Placeholder,
    TermOrigin,
    TermPolicy,
    TranslationBatch,
    TranslationUnit,
)

PROFILE = DomainProfile(domain="electrical", rule_profiles=["electrical", "mechanical"])


def entry(src: str, tgt: str | None, **kw: object) -> GlossaryEntry:
    pol = TermPolicy.KEEP if tgt is None else TermPolicy.FIXED
    return GlossaryEntry(source=src, target=tgt, policy=pol, **kw)  # type: ignore[arg-type]


def cand(src: str, score: float = 1.0, **kw: object) -> TermCandidate:
    return TermCandidate(source=src, score=score, sources=[TermSource.BODY], **kw)  # type: ignore[arg-type]


# --- morph ------------------------------------------------------------------------------
@pytest.mark.parametrize("pl,sg", [
    ("pulleys", "pulley"), ("shafts", "shaft"), ("batteries", "battery"), ("switches", "switch"),
    ("brushes", "brush"), ("losses", "loss"), ("PLCs", "PLC"), ("axes", "axis"), ("feet", "foot"),
    ("series", "series"), ("bus", "bus"), ("CEMF", "CEMF"), ("ft", "ft"), ("slip", "slip"),
    ("electronics", "electronics"), ("stress", "stress"),
])
def test_singularize(pl: str, sg: str) -> None:
    assert singularize(pl) == sg


def test_plural_variants() -> None:
    assert plural_variants("pulley") == {"pulley", "pulleys"}
    assert plural_variants("battery") == {"battery", "batteries"}
    assert plural_variants("ft") == {"ft"}
    assert plural_variants("lb") == {"lb", "lbs"}
    assert term_key("Field Windings") == "field winding"


# --- matcher ----------------------------------------------------------------------------
def gloss(*entries: GlossaryEntry) -> Glossary:
    return Glossary(domain=PROFILE, entries=list(entries))


def test_matcher_plural_and_word_boundary() -> None:
    m = TermMatcher(gloss(entry("pulley", "kasnak"), entry("shaft", "mil")))
    found = [e.source for e in m.find("Two pulleys drive the shafts; the shafting is long.")]
    assert found == ["pulley", "shaft"]
    assert m.find("The shafting and pulleyx parts.") == []


def test_matcher_longest_match_and_case() -> None:
    m = TermMatcher(gloss(entry("field winding", "alan sargısı"), entry("winding", "sargı"),
                          entry("ft", None, case_sensitive=True), entry("CEMF", "zıt EMK", case_sensitive=True)))
    assert [e.source for e in m.find("The field windings are cool.")] == ["field winding"]
    assert [e.source for e in m.find("Field winding and armature winding.")] == ["field winding", "winding"]
    assert [e.source for e in m.find("A 10 ft cable, CEMF rises.")] == ["ft", "CEMF"]
    assert m.find("FT and cemf in lower case.") == []


def test_matcher_ignores_placeholders_and_tags() -> None:
    m = TermMatcher(gloss(entry("unit", "birim"), entry("torque", "tork")))
    assert [e.source for e in m.find("<b>Torque</b> is <UNIT_001> here.")] == ["torque"]


def make_batch() -> TranslationBatch:
    u1 = TranslationUnit(id="u1", block_ids=["p0000-b0001"], source_text="x",
                         masked_text="The pulleys turn the shaft at <UNIT_001>.",
                         placeholders=[Placeholder(token="<UNIT_001>", kind="UNIT", original="10 rpm")])
    u2 = TranslationUnit(id="u2", block_ids=["p0000-b0002"], source_text="x",
                         masked_text="Armature current rises.")
    return TranslationBatch(id="B1", units=[u1, u2])


def test_inject_only_terms_present_in_each_unit() -> None:
    g = gloss(entry("pulley", "kasnak"), entry("shaft", "mil"), entry("armature", "endüvi"),
              entry("bearing", "rulman"))
    m = TermMatcher(g)
    b = m.inject(make_batch())
    assert b.units[0].active_terms == ["pulley", "shaft"]
    assert b.units[1].active_terms == ["armature"]
    assert [e.source for e in m.batch_terms(b)] == ["pulley", "shaft", "armature"]
    txt = format_terms_for_prompt(m.batch_terms(b))
    assert "pulley → kasnak" in txt and "bearing" not in txt


# --- seeds ------------------------------------------------------------------------------
def test_all_domain_seeds_load_locked() -> None:
    for d in ALL_DOMAINS:
        g = load_seeds([d])
        assert g.entries, d
        assert all(e.locked and e.origin is TermOrigin.SEED and d in e.domains for e in g.entries)
        assert g.seeded_from == [f"package:{d}.json"]


def test_seed_merge_across_domains_and_user_override(tmp_path: Path) -> None:
    g = load_seeds(["electrical", "electronics"])
    cap = g.lookup("capacitor")
    assert cap is not None and set(cap.domains) == {"electrical", "electronics"}
    user = Glossary(domain=DomainProfile(domain="mechanical"),
                    entries=[entry("pulley", "makara", locked=True)])
    save_glossary(user, tmp_path / "mechanical.json")
    g2 = load_seeds(["mechanical"], [tmp_path])
    assert g2.lookup("pulley").target == "makara"  # type: ignore[union-attr]


def test_promote_to_seed(tmp_path: Path) -> None:
    g = gloss(entry("idler pulley", "avare kasnak", locked=True), entry("gizmo", "alet"))
    assert promote_to_seed(g, "mechanical", tmp_path) == 1
    s = load_seeds(["mechanical"], [tmp_path])
    assert s.lookup("idler pulley").target == "avare kasnak"  # type: ignore[union-attr]
    assert s.lookup("gizmo") is None


# --- builder ----------------------------------------------------------------------------
def test_build_translates_only_new_terms_in_batches() -> None:
    seed = load_seeds(["electrical", "mechanical"])
    cands = [cand("pulleys"), cand("armature"), cand("idler pulley", 5), cand("end bell", 4),
             cand("slip ring", 3), cand("lb-ft", 2, case_sensitive=True)]
    fake = FakeTermTranslator({"idler pulley": "avare kasnak", "end bell": "yan kapak",
                               "slip ring": "bilezik", "lb-ft": None, "hallucinated": "x"})
    g = build_glossary(cands, PROFILE, seed=seed, translator=fake, batch_size=2)
    sent = [t for call in fake.calls for t in call]
    assert "armature" not in sent and "pulleys" not in sent  # seed'de var (çoğul dahil)
    assert all(len(c) <= 2 for c in fake.calls)
    assert sent == ["idler pulley", "end bell", "slip ring", "lb-ft"]  # puan sırası
    assert g.lookup("idler pulley").origin is TermOrigin.EXTRACTED  # type: ignore[union-attr]
    assert g.lookup("lb-ft").policy is TermPolicy.KEEP  # type: ignore[union-attr]
    assert g.lookup("armature").locked  # type: ignore[union-attr]
    assert pending_candidates(cands, g) == []


def test_build_never_overrides_locked_or_human() -> None:
    base = gloss(entry("slip", "kayma oranı", locked=True, origin=TermOrigin.HUMAN))
    fake = FakeTermTranslator({"slip": "kayıp"})
    g = build_glossary([cand("slip")], PROFILE, base=base, translator=fake)
    assert g.lookup("slip").target == "kayma oranı"  # type: ignore[union-attr]
    assert fake.calls == []


def test_llm_translator_with_fake_completion() -> None:
    seen: dict[str, object] = {}

    def completion(**kw: object) -> SimpleNamespace:
        seen.update(kw)
        content = '<think>…</think>{"terms": [{"source": "pulley", "target": "kasnak", "policy": "fixed"},' \
                  ' {"source": "ft", "target": null, "policy": "keep"}]}'
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    tr = LLMTermTranslator(default_profiles()["local"], completion=completion)
    g = build_glossary([cand("pulley"), cand("ft", case_sensitive=True)], PROFILE, translator=tr)
    assert seen["model"] == "ollama_chat/qwen3:8b"
    assert seen["extra_body"] == {"keep_alive": "15m", "options": {"num_ctx": 8192, "seed": 42}, "think": False}
    assert g.lookup("pulley").target == "kasnak"  # type: ignore[union-attr]
    assert g.lookup("ft").policy is TermPolicy.KEEP  # type: ignore[union-attr]


def test_parse_term_response_tolerant() -> None:
    assert parse_term_response("nothing here") == []
    assert parse_term_response('[{"source": "a", "target": "b"}]') == [{"source": "a", "target": "b"}]


_NEGATIVE = re.compile(r"\b(?:not|never|don't|do not|avoid|without|no)\b", re.IGNORECASE)


def test_prompts_use_only_positive_rules() -> None:
    """Kullanıcı kuralı: prompt şablonlarında olumsuz/yasaklı yönerge ya da örnek kelime yok."""
    p = render_term_prompt([cand("pulley")], PROFILE, [entry("shaft", "mil")])
    assert not _NEGATIVE.search(TERM_PROMPT) and not _NEGATIVE.search(p)
    pack = build_prompt_pack([cand("pulley")], PROFILE, [entry("shaft", "mil")])
    assert not _NEGATIVE.search(pack)


# --- io ---------------------------------------------------------------------------------
def test_glossary_json_is_stable(tmp_path: Path) -> None:
    g1 = gloss(entry("shaft", "mil"), entry("bearing", "rulman"))
    g2 = gloss(entry("bearing", "rulman"), entry("shaft", "mil"))
    assert dumps_glossary(g1) == dumps_glossary(g2)
    save_glossary(g1, tmp_path / "g.json")
    assert load_glossary(tmp_path / "g.json") == Glossary.model_validate_json(dumps_glossary(g1))


def test_import_reviewed_from_chat_text() -> None:
    base = build_glossary([], PROFILE, seed=load_seeds(["mechanical"]))
    chat = """Tabii, işte liste:
```json
[{"source": "idler pulley", "target": "avare kasnak", "policy": "fixed"},
 {"source": "pulley", "target": "makara", "policy": "fixed"},
 {"source": "NEMA", "target": null, "policy": "keep"},
 {"source": "bad", "policy": "fixed"},
 {"target": "x"}]
```"""
    g, rep = import_reviewed(chat, base)
    assert rep.added == ["idler pulley", "NEMA"] and rep.updated == ["pulley"]
    assert len(rep.errors) == 2
    e = g.lookup("pulley")
    assert e is not None and e.target == "makara" and e.origin is TermOrigin.HUMAN and e.locked


def test_import_accepts_full_glossary_file(tmp_path: Path) -> None:
    save_glossary(gloss(entry("gear", "dişli")), tmp_path / "r.json")
    g, rep = import_reviewed(tmp_path / "r.json", gloss())
    assert rep.added == ["gear"] and g.lookup("gear").locked  # type: ignore[union-attr]


def test_prompt_pack_contains_candidates_and_drafts() -> None:
    draft = gloss(entry("idler pulley", "avare kasnak"))
    pack = build_prompt_pack([cand("idler pulley"), cand("end bell")], PROFILE, [], draft=draft)
    rows = json.loads(re.findall(r"```json\n(.*?)```", pack, re.DOTALL)[1])
    assert [r["source"] for r in rows] == ["end bell", "idler pulley"]
    assert rows[1]["target"] == "avare kasnak"


# --- extractor (küçük birimler) --------------------------------------------------------
@pytest.mark.parametrize("text,terms", [
    ("Brushholder, 5f", ["Brushholder"]),
    ("Brush-riding, repulsion-start induction-run motor, 126f",
     ["Brush-riding", "repulsion-start induction-run motor"]),
    ("conductor size, 214–215", ["conductor size"]),
    ("Commutator(s), 3f", ["Commutator"]),
    ("Slip, 12, 45–47. See also Speed", ["Slip"]),
    ("C", []),
    ("Cox, Richard A., 186", []),
    ("control coil M, 88", ["control coil"]),
    ("slips behind, 12", ["slips"]),
])
def test_index_entry_parsing(text: str, terms: list[str]) -> None:
    assert TermExtractor._index_terms(text) == terms


def test_unit_and_noise_filters() -> None:
    from techbook_tr.schemas import BBox, BlockKind, DocumentIR, FontInfo, LayoutBlock, PageLayout

    def blk(i: int, kind: BlockKind, text: str) -> LayoutBlock:
        return LayoutBlock(id=f"p0000-b{i:04d}", page_index=0, kind=kind,
                           bbox=BBox(x0=0, y0=i * 20, x1=500, y1=i * 20 + 10),
                           reading_order=i, linear_text=text)

    texts = [
        (BlockKind.PARAGRAPH, "The pulley is 10 in wide. Place 5 in the box. The electric drive "
                              "uses a 3 ft belt and the control coil M closes. Starting torque rises."),
        (BlockKind.PARAGRAPH, "The electric thermal pulley moves the belt; electric thermal belt."),
        (BlockKind.CAPTION, "FIGURE 2-1 Belt center distance. (Courtesy of Richard Cox)"),
    ]
    ir = DocumentIR(source_path="x.pdf", source_sha256="0" * 64, page_count=1, pages=[
        PageLayout(index=0, width=600, height=800,
                   blocks=[blk(i, k, t) for i, (k, t) in enumerate(texts)])])
    c = {x.source: x for x in TermExtractor().extract(ir)}
    assert c["in"].frequency == 0 and TermSource.UNIT in c["in"].sources
    assert c["ft"].case_sensitive
    for noise in ("electric", "thermal", "richard", "cox", "center", "control coil M", "starting"):
        assert noise not in c, noise
    assert "belt center distance" in c
