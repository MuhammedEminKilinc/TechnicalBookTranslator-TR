"""Canlı: yerel Ollama qwen3:8b ile kısa çeviri. Çalıştırma: pytest -m live -s tests/live

Uç nokta TECHBOOK_PROFILES__LOCAL__API_BASE ile değiştirilebilir (varsayılan localhost:11434).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pytest

from techbook_tr.config import Settings
from techbook_tr.protection import mask_text
from techbook_tr.schemas.glossary import DomainProfile, Glossary, GlossaryEntry, TermPolicy
from techbook_tr.schemas.translation import TranslationStatus
from techbook_tr.translation import LLMTranslator, ModelRouter, TranslationCache, TranslationEngine

pytestmark = pytest.mark.live

TEXTS = [
    "As shown in Figure 1-7, the <b>armature</b> rotates inside the magnetic field of the stator.",
    "A 2 in. pulley drives the belt; slip between the belt and the pulley reduces efficiency.",
    "The motor draws 12 A at 230 V when the load is 5 kΩ.",
]


def test_ollama_qwen3_translates(tmp_path: Path) -> None:
    profile = Settings(profile="local").active_profile
    base = (profile.api_base or "http://localhost:11434").rstrip("/")
    try:
        urllib.request.urlopen(f"{base}/api/tags", timeout=3).read()
    except OSError as exc:
        pytest.skip(f"Ollama erişilemiyor: {exc}")
    g = Glossary(domain=DomainProfile(domain="electrical", rule_profiles=["electrical", "mechanical"]),
                 entries=[
                     GlossaryEntry(source="armature", target="endüvi", policy=TermPolicy.FIXED),
                     GlossaryEntry(source="pulley", target="kasnak", policy=TermPolicy.FIXED),
                     GlossaryEntry(source="belt", target="kayış", policy=TermPolicy.FIXED),
                     GlossaryEntry(source="slip", target="kayma", policy=TermPolicy.FIXED),
                     GlossaryEntry(source="stator", target="stator", policy=TermPolicy.FIXED),
                 ])
    units = [mask_text(t, unit_id=f"p0000-b{i:04d}") for i, t in enumerate(TEXTS)]
    cache = TranslationCache(tmp_path / "cache.sqlite")
    engine = TranslationEngine(LLMTranslator(ModelRouter(profile), cache), glossary=g, profile=profile)
    out = engine.translate_units_sync(units)
    for u, r in zip(units, out.results, strict=True):
        print(f"\n[{r.status} x{r.attempts}] {u.masked_text}\n  → {r.masked_translation}\n  = {r.translation}")
    for item in out.review_items:
        print(f"\nREVIEW {item.unit_id}: {item.reviewer_note}\n  güncel: {item.current_translation}")
    assert len(out.results) == len(units)
    ok = [r for r in out.results if r.status in (TranslationStatus.OK, TranslationStatus.REPAIRED)]
    assert len(ok) >= 2, "qwen3:8b en az 2/3 birimi doğrulamadan geçirmeli"
    assert len(cache) >= 1
