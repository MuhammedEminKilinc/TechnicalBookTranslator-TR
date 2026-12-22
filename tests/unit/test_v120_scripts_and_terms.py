"""Üst/alt simge rakamları sayı denetiminde ASCII sayılır; noktayla biten terimler eşleşir."""

from __future__ import annotations

import pytest

from techbook_tr.glossary.matcher import TermMatcher
from techbook_tr.protection.integrity import normalize_script_digits, numbers_outside_placeholders
from techbook_tr.qa.gates import numbers_in
from techbook_tr.schemas import DomainProfile, Glossary, GlossaryEntry


@pytest.mark.parametrize("source,target", [
    ("1 N m A-1", "1 N m A⁻¹"),
    ("10-6 kg m2", "10⁻⁶ kg m²"),
    ("V s rad−1", "V s rad⁻¹"),
    ("H2O ve CO2", "H₂O ve CO₂"),
])
def test_script_digits_equal_ascii_digits(source: str, target: str) -> None:
    assert numbers_outside_placeholders(source) == numbers_outside_placeholders(target)
    assert numbers_in(source) == numbers_in(target)


def test_script_digits_normalize_to_ascii() -> None:
    assert normalize_script_digits("m² A⁻¹ ₁₂") == "m2 A⁻1 12"


def _matcher(*sources: str) -> TermMatcher:
    return TermMatcher(Glossary(domain=DomainProfile(domain="electrical"), entries=[
        GlossaryEntry(source=s, target="x", policy="fixed", case_sensitive=False)  # type: ignore[arg-type]
        for s in sources]))


def found(text: str, *sources: str) -> set[str]:
    return {e.source for e in _matcher(*sources).find(text)}


def test_term_ending_with_a_dot_matches_before_a_space() -> None:
    assert found("Back-e.m.f. constant K", "back-e.m.f.") == {"back-e.m.f."}
    assert found("the e.m.f. is induced", "e.m.f.") == {"e.m.f."}
    assert found("an a.c. motor and a d.c. motor", "a.c.", "d.c.") == {"a.c.", "d.c."}


def test_word_boundaries_still_reject_partial_words() -> None:
    assert found("the shafting is long", "shaft") == set()
    assert found("the shaft is long", "shaft") == {"shaft"}
    assert found("preshaft", "shaft") == set()
