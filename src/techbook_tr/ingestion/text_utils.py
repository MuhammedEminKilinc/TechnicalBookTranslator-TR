"""Metin ve font normalizasyonu (PyMuPDF'ten bağımsız, saf fonksiyonlar)."""

from __future__ import annotations

import re
import unicodedata

from techbook_tr.domains import MATH_FONT_HINTS, MONO_FONT_HINTS, SERIF_FONT_HINTS

# PDF'lerde sık görülen eşdeğer kod noktaları → kanonik karakter
_CHAR_MAP = str.maketrans({
    "\u3000": " ",  # tam genişlik ideografik boşluk
    "∆": "Δ",  # ∆ INCREMENT → Δ
    "Ω": "Ω",  # Ω OHM SIGN → Ω
    " ": " ",
    " ": " ", " ": " ", " ": " ", " ": " ",
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
    "­": "",  # yumuşak tire
})

# "U N I T 1", "C H A P T E R  3": 3+ tek karakterin tek boşlukla ayrıldığı diziler
_SPACED_RUN = re.compile(r"(?<!\S)(?=(?:\S ){0,}[A-Z] (?:\S ){0,}[A-Z])(?:[A-Z0-9] ){2,}[A-Z0-9](?!\S)")


# Adobe Symbol kodlaması: MathType gibi fontlar Yunan harflerini Latin kod noktalarıyla verir
# ('j' = φ, 'a' = α, 'g' = γ). Font adı "symbol" içeriyorsa harfler gerçek Yunan harfine çevrilir.
_SYMBOL_GREEK = str.maketrans({
    **dict(zip("abgdezhqiklmnxoprstufcyw", "αβγδεζηθικλμνξοπρστυφχψω", strict=True)),
    **dict(zip("ABGDEZHQIKLMNXOPRSTUFCYW", "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ", strict=True)),
    "j": "φ", "J": "ϑ", "v": "ϖ", "V": "ς",
    "\u00da": "∫", "\u25ca": "⋅",  # MathType integral ve çarpma noktası glifleri
    # Adobe Symbol'ün Latin-1 bölgesindeki matematik işaretleri (ToUnicode olmayan fontlarda ham kod)
    "\u00b3": "≥", "\u00a3": "≤", "\u00b9": "≠", "\u00bb": "≈", "\u00b4": "×", "\u00b7": "·",
    "\u00a5": "∞", "\u00b6": "∂", "\u00d1": "∇", "\u00d6": "√", "\u00b1": "±",
})
#: Özel kodlamalı matematik fontlarında (MathB, MathematicalPi …) bilinen ham kodlar
_MATH_FONT_MAP = str.maketrans({"\u00f3": "≥", "\u00f2": "≤"})
_PUA_SYMBOL = re.compile("[\uf020-\uf0ff]")


def is_symbol_font(name: str) -> bool:
    return "symbol" in name.split("+", 1)[-1].lower()


def decode_symbol_text(font_name: str, text: str) -> str:
    """Symbol kodlu fontlarda Latin harf kodlarını Yunan harflerine çevirir ('j' → 'φ')."""
    base = font_name.split("+", 1)[-1].lower()
    if is_symbol_font(font_name):
        text = _PUA_SYMBOL.sub(lambda m: chr(ord(m.group(0)) - 0xF000), text)  # MathType PUA: F0xx → xx
        return text.translate(_SYMBOL_GREEK)
    if base.startswith(("math", "mt-math")) and "symbol" not in base:
        return text.translate(_MATH_FONT_MAP)
    return text


def normalize_chars(text: str) -> str:
    return text.translate(_CHAR_MAP)


def normalize_spaced_letters(text: str) -> str:
    """'U N I T 1' → 'UNIT 1'; 'C H A P T E R  3' → 'CHAPTER 3'.

    İki veya daha fazla boşluk kelime sınırı sayılır; harf→rakam geçişine boşluk konur.
    """
    def fix(m: re.Match[str]) -> str:
        joined = m.group(0).replace(" ", "")
        return re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ", joined)

    parts = re.split(r"( {2,})", text)
    fixed = [p if p.startswith("  ") else _SPACED_RUN.sub(fix, p) for p in parts]
    changed = [not p.startswith("  ") and f != p for p, f in zip(parts, fixed, strict=True)]
    out = []
    for i, f in enumerate(fixed):
        is_sep = parts[i].startswith("  ")
        near_fix = (i > 0 and changed[i - 1]) or (i + 1 < len(parts) and changed[i + 1])
        out.append(" " if is_sep and near_fix else f)  # yalnızca düzeltilen dizinin yanını daralt
    return "".join(out)


def normalize_text(text: str, monospace: bool = False) -> str:
    """Kod (monospace) metninde yalnızca karakter eşlemesi yapılır; boşluklar korunur."""
    chars = normalize_chars(text)
    return chars if monospace else normalize_spaced_letters(chars)


def has_word(text: str, min_letters: int = 3) -> bool:
    """En az `min_letters` harfli bir kelime içeriyor mu (sembol/etiket ayrımı için)."""
    if re.search(rf"[^\W\d_]{{{min_letters},}}", text) is not None:
        return True
    # CJK'da iki karakter bir kelimedir ("前言", "焼鈍")
    return min_letters <= 3 and re.search(r"[\u4e00-\u9fff\u3040-\u30ff]{2,}", text) is not None


def has_lowercase_word(text: str, min_letters: int = 3) -> bool:
    if re.search(rf"[a-zçğıöşü]{{{min_letters},}}", text) is not None:
        return True
    # CJK'da küçük/büyük harf ayrımı yoktur: iki karakterli sözcük "küçük harfli kelime" yerine geçer
    return re.search(r"[\u4e00-\u9fff\u3040-\u30ff]{2,}", text) is not None


def font_name_flags(name: str) -> dict[str, bool]:
    """Font adından stil sezgisi (PyMuPDF bayrakları eksik/yanlış olabildiği için)."""
    base = name.split("+", 1)[-1].lower().replace("-", "").replace(" ", "").replace("_", "")
    return {
        "is_math": any(h.replace(" ", "") in base for h in MATH_FONT_HINTS),
        "is_monospace": any(h in base for h in MONO_FONT_HINTS),
        "is_serif": any(h.replace(" ", "") in base for h in SERIF_FONT_HINTS),
        "is_bold": any(k in base for k in ("bold", "black", "heavy", "semibold", "demi"))
        or base.endswith(("bd", "bdit")),
        "is_italic": is_strictly_italic_name(name),
    }


def is_strictly_italic_name(name: str) -> bool:
    base = name.split("+", 1)[-1].lower()
    return any(k in base for k in ("italic", "oblique", "slanted")) or base.endswith(
        ("-it", "-bi", "-i", "-bdit", "-boldit", "-mediumit")
    )


def unicode_category_ratio(text: str, prefix: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(unicodedata.category(c).startswith(prefix) for c in chars) / len(chars)


def is_letterspaced(text: str) -> bool:
    """Satırın çoğu tek karakterlik büyük harf/rakam parçalarından mı oluşuyor ('U N I T 1').

    Formüller ('P = V × I') hariç: parçaların ≥%85'i harf/rakam ve en az 4 tek harf olmalı.
    """
    tokens = text.split()
    if len(tokens) < 4:
        return False
    alnum = [t for t in tokens if t.isalnum()]
    single_letters = [t for t in alnum if len(t) == 1 and t.isalpha()]
    if len(alnum) < 0.85 * len(tokens) or len(single_letters) < 4:
        return False
    singles = [t for t in alnum if len(t) == 1]
    return len(singles) >= 0.6 * len(tokens) and all(t.isupper() or t.isdigit() for t in alnum)


def _first_alpha(text: str) -> int | None:
    """İlk harfin dizini; baştaki numara/noktalama/boşluk atlanır (yer tutucu `<` ile başlarsa None)."""
    for i, ch in enumerate(text):
        if ch.isalpha():
            return i
        if not (ch.isdigit() or ch in " .\t–—-)(§[]• "):
            return None
    return None


def match_initial_case(source: str, translation: str) -> str:
    """Kaynak büyük harfle başlıyorsa çevirinin ilk harfini de (Türkçe kurallarıyla) büyütür.

    "5 Umformen" → "5 şekillendirme" yerine "5 Şekillendirme". Kaynak küçük harfle başlıyorsa
    (devam parçası) ya da çevirinin ilk sözcüğünde başka büyük harf varsa (kWh, pH) dokunulmaz.
    """
    si, ti = _first_alpha(source), _first_alpha(translation)
    if si is None or ti is None or not source[si].isupper() or not translation[ti].islower():
        return translation
    word = re.match(r"\w+", translation[ti:])
    if word is None or any(c.isupper() for c in word.group(0)[1:]):
        return translation
    ch = translation[ti]
    up = {"i": "İ", "ı": "I"}.get(ch, ch.upper())
    return translation[:ti] + up + translation[ti + 1:]
