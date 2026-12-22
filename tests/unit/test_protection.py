"""protection: desen tespiti, maskeleme, geri koyma ve bütünlük doğrulaması."""

from __future__ import annotations

import pytest

from techbook_tr.domains import get_ruleset
from techbook_tr.protection import IntegrityValidator, mask_text, translate_ref, unmask
from techbook_tr.protection.integrity import canonical_number, numbers_outside_placeholders
from techbook_tr.schemas import PlaceholderKind


def originals(text: str, kind: PlaceholderKind | None = None, domains: tuple[str, ...] | None = None) -> list[str]:
    rules = get_ruleset(domains) if domains else None
    u = mask_text(text, rules)
    return [p.original for p in u.placeholders if kind is None or p.kind is kind]


# --- Birimler -------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "in the motor", "A motor starts", "The field is weak.", "Use a 3 m long cable" * 0 + "go in s",
    "a W shape", "The IN terminal", "Section A of the book",
])
def test_units_never_masked_without_number(text: str) -> None:
    assert originals(text, PlaceholderKind.UNIT) == []


@pytest.mark.parametrize(("text", "expected"), [
    ("Resistor 4.7 kΩ and 10 µF", ["4.7 kΩ", "10 µF"]),
    ("Stress 250 MPa at 45 HRC", ["250 MPa", "45 HRC"]),
    ("Torque 12 N·m", ["12 N·m"]),
    ("Ripple 3 Vpp", ["3 Vpp"]),
    ("Supply 120 V at 10 A", ["120 V", "10 A"]),
    ("Range 0.35–0.39 A", ["0.35–0.39 A"]),
])
def test_symbolic_units_masked_with_number(text: str, expected: list[str]) -> None:
    assert originals(text, PlaceholderKind.UNIT) == expected


def test_units_case_sensitive() -> None:
    # 'a' / 'IN' birim değildir; yalnızca tanımlı yazımı eşleşir
    assert originals("Choose 2 a b", PlaceholderKind.UNIT) == []
    assert originals("Pin 2 IN high", PlaceholderKind.UNIT) == []
    # Kısaltma noktası birimle birlikte korunur (model cümle sonu sanmasın)
    assert originals("The shaft is 2 in. in diameter", PlaceholderKind.UNIT) == ["2 in."]
    assert originals("A 2 in pipe", PlaceholderKind.UNIT) == ["2 in"]


def test_compound_and_rpm_units_whole() -> None:
    assert originals("torque is 25 ft-lbs.", PlaceholderKind.UNIT) == ["25 ft-lbs"]
    assert originals("10 oz-in and 5 lb-ft at 1200 RPM", PlaceholderKind.UNIT) == ["10 oz-in", "5 lb-ft", "1200 RPM"]
    # Birim tanımlı değilse parçası da maskelenmez: '25 ft-xyz'
    assert originals("25 ft-xyz", PlaceholderKind.UNIT) == []


def test_in_followed_by_number_is_preposition() -> None:
    assert originals("1 in 10 motors fail", PlaceholderKind.UNIT) == []


def test_verbal_units_left_for_translation() -> None:
    text = "A force of 25 pounds gives 25 foot-pounds; 3 inches and 40 ounce-inches."
    assert originals(text, PlaceholderKind.UNIT) == []


def test_prefixed_and_tolerance_values() -> None:
    got = originals("Ø12 bore, ±0.05 mm, 25 H7/g6 fit", PlaceholderKind.UNIT)
    assert got == ["Ø12", "±0.05 mm", "25 H7/g6"]
    # Tolerans sınıfı yalnızca makine profili etkinken
    assert originals("25 H7 fit", PlaceholderKind.UNIT, ("electronics",)) == []


# --- Matematik, kod, URL, referans --------------------------------------------------------


def test_inline_math() -> None:
    assert originals("If P = V × I, the power rises.", PlaceholderKind.MATH) == ["P = V × I"]
    assert originals("divided by 192 (N = 120f/P).", PlaceholderKind.MATH) == ["(N = 120f/P)"]
    assert originals("Stress = Force / Area", PlaceholderKind.MATH) == []  # sözel denklem


def test_code_and_url() -> None:
    text = "Call digitalWrite(13, HIGH) in loop_main from config.py; see www.example.com/motors."
    assert originals(text, PlaceholderKind.CODE) == ["digitalWrite(13, HIGH)", "loop_main", "config.py"]
    assert originals(text, PlaceholderKind.URL) == ["www.example.com/motors"]
    assert originals("Capacitor(s) and motor(s)", PlaceholderKind.CODE) == []


def test_refs_and_translation() -> None:
    assert originals("as shown in Figure 1–7 and Table 13-4", PlaceholderKind.REF) == ["Figure 1–7", "Table 13-4"]
    assert originals("SECTION A-A", PlaceholderKind.REF) == []
    assert translate_ref("FIGURE 1-7") == "ŞEKİL 1-7"
    assert translate_ref("Figure 1–7") == "Şekil 1–7"
    assert translate_ref("UNIT 1") == "ÜNİTE 1"
    assert translate_ref("Listing 3") == "Liste 3"


def test_verbal_equation_symbols() -> None:
    u = mask_text("Torque = Force × Radius", verbal_equation=True)
    assert u.masked_text == "Torque <SYM_001> Force <SYM_002> Radius"
    eq = mask_text("Percent slip = (1200 − 1140) / (1200) × 100", verbal_equation=True)
    assert eq.masked_text == "Percent slip <SYM_001> (1200 <SYM_002> 1140) <SYM_003> (1200) <SYM_004> 100"


def test_unmask_roundtrip_and_ref_translation() -> None:
    u = mask_text("See Figure 1-7: P = V × I at 120 V.")
    assert unmask(u.masked_text, u.placeholders, translate_refs=False) == u.source_text
    tr = unmask("<REF_001>'e bakın: <UNIT_001> değerinde <MATH_001>.", u.placeholders)
    assert tr == "Şekil 1-7'e bakın: 120 V değerinde P = V × I."


# --- Bütünlük -----------------------------------------------------------------------------


def test_style_tags_skip_bare_punctuation() -> None:
    from techbook_tr.protection.masker import _build_unit, _Char
    from techbook_tr.schemas import FontInfo

    reg, it = FontInfo(name="R", size=8), FontInfo(name="I", size=8, is_italic=True)
    chars = [_Char(c, font=reg) for c in "259"] + [_Char(c, italic=True, font=it) for c in "f,"] + [
        _Char(c, font=reg) for c in " 260"]
    u = _build_unit("u", ["u"], "259f, 260", chars, get_ruleset(), False)
    assert u.masked_text == "259<i>f</i>, 260"


def test_percent_order_change_is_same_number() -> None:
    u = mask_text("slip is 5% and 2% to 6%")
    assert IntegrityValidator().check(u, "kayma %5, %2 ile %6 arası").ok


def test_canonical_numbers() -> None:
    assert canonical_number("0.05") == canonical_number("0,05")
    assert canonical_number("1,200") == canonical_number("1.200")
    assert canonical_number("1.5") == canonical_number("1,5") != canonical_number("15")
    assert canonical_number("31.4") != canonical_number("3.14")
    assert canonical_number("1.234,56") == canonical_number("1,234.56") == "1234.56"
    assert canonical_number("1.234.567") == "1234567"
    assert numbers_outside_placeholders("<UNIT_001> and 25, 0.05") == {"25": 1, "0.05": 1}


def test_integrity_missing_number_fails() -> None:
    u = mask_text("divided by 192 (N = 120f/P) and 25")
    v = IntegrityValidator()
    bad = v.check(u, "<MATH_001> ile bölünür ve 25")
    assert not bad.ok and bad.missing_numbers == ["192"]
    assert "kaybolan sayı: 192" in bad.errors
    good = v.check(u, "192'ye bölünür (<MATH_001>) ve 25")
    assert good.ok


def test_integrity_turkish_decimal_ok_and_extra_number_warns() -> None:
    u = mask_text("The slip is 0.05 at 1,200 turns")
    v = IntegrityValidator()
    rep = v.check(u, "Kayma 1.200 devirde 0,05 olur, yani 5")
    assert rep.ok and rep.extra_numbers == ["5"] and rep.warnings


def test_integrity_placeholders_and_tags() -> None:
    u = mask_text("See Figure 1-7 at 120 V")
    v = IntegrityValidator()
    assert v.check(u, "<REF_001> bakın").missing_placeholders == ["<UNIT_001>"]
    assert v.check(u, "<REF_001> <UNIT_001> <UNIT_002>").extra_placeholders == ["<UNIT_002>"]
    assert not v.check(u, "<b><REF_001> <UNIT_001>").style_tags_ok
    assert v.check(u, "   ").empty
