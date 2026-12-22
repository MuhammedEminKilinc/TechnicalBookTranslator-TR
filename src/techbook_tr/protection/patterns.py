"""Metin içinde çevrilmemesi gereken parçaların tespiti (yalnızca tespit; maskeleme `masker`).

Öncelik (çakışmada önce gelen kazanır, eşitlikte uzun olan):
    URL > CODE/CMD > REF > MATH > UNIT

Birim kuralları:
- Birim YALNIZCA önünde sayı varsa maskelenir ("25 MPa", "4.7 kΩ"); "in the motor",
  "A motor" gibi düz metin asla maskelenmez.
- Büyük/küçük harf duyarlıdır: "in" ≠ "IN", "A" ≠ "a".
- Sözel birimler (pounds, inches, foot-pounds, ounce-inches) maskelenmez, çevrilir.
- Ø12, ±0.05 gibi önekli değerler sayı + birim bütünüyle korunur.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache

from techbook_tr.domains import RuleSet
from techbook_tr.schemas import PlaceholderKind

#: Latin/rakam "kelime" karakteri: `\w` eksi CJK (Han, kana). Python'da `\w` CJK'yı da kapsar;
#: "达到25MPa时" gibi bitişik yazımda sayı/birim sınırları bu sınıfla belirlenir.
_W = r"[^\W\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]"
#: Sayının başlangıcı: önünde harf/rakam/nokta yok ("H7" içindeki 7 sayı başlangıcı değil)
NUM = rf"(?<!{_W})(?<![.,])[-+−]?\d+(?:[.,]\d+)*"
_SP = r"[    ]?"

URL_RE = re.compile(
    r"\b(?:https?://|ftp://|www\.)[^\s<>()\"']+[^\s<>()\"'.,;:!?]"
    r"|\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"
)

REF_WORDS = (
    "Figure", "Figures", "FIGURE", "FIGURES", "Fig.", "FIG.", "Table", "Tables", "TABLE",
    "Listing", "LISTING", "Equation", "Eq.", "EQUATION", "Example", "EXAMPLE", "Section",
    "SECTION", "Chapter", "CHAPTER", "Unit", "UNIT", "Appendix", "APPENDIX",
    # Almanca kaynak (v1.5.0)
    "Abbildung", "Abbildungen", "ABBILDUNG", "Abb.", "ABB.", "Bild", "BILD", "Tabelle", "Tabellen",
    "TABELLE", "Gleichung", "GLEICHUNG", "Formel", "FORMEL", "Beispiel", "BEISPIEL", "Abschnitt",
    "ABSCHNITT", "Kapitel", "KAPITEL", "Anhang", "ANHANG",
)
#: Çince/Japonca referanslar: 图 2-3, 表１, 図４, 第3章, 式(1-2); tam genişlik rakamlar dahil
_D = r"[\d０-９]"
_DNUM = rf"{_D}+(?:[-–—.．:：]{_D}+)*"
CJK_REF_RE = re.compile(
    rf"[图圖表図]\s*{_DNUM}(?![\d０-９])"
    rf"|第\s*(?:{_D}+|[一二三四五六七八九十百]+)\s*[章节節]"
    rf"|(?<![公方算数數正等程])式\s*[(（]\s*{_DNUM}\s*[)）]"
    rf"|(?<![公方算数數正等程])式\s*{_DNUM}(?![\d０-９])"
)
REF_RE = re.compile(
    r"(?<![\w])(?:" + "|".join(re.escape(w) for w in REF_WORDS) + r")"
    r"\s+\d+(?:[-–—.:]\d+)*[a-z]?(?![\w])"
    r"|(?<![\w])(?:Appendix|APPENDIX|Anhang|ANHANG)\s+[A-Z](?![\w])"  # Ek A; 'SECTION A-A' resim çağrısıdır
    r"|" + CJK_REF_RE.pattern
)

_IDENT_CALL = r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\([^()\n]{0,60}\)"
CODE_RE = re.compile(
    r"`[^`\n]+`"  # `kod`
    r"|\b0x[0-9A-Fa-f]+\b"  # 0x1F
    r"|\b[\w-]+\.(?:py|pyw|c|h|cpp|hpp|cs|java|js|ts|jsx|tsx|json|yaml|yml|toml|ino|txt|md|sh|ps1|"
    r"bat|csv|xml|html|css|sql|ini|cfg|log)\b"  # dosya adı
    r"|\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b"  # snake_case
    r"|\b[a-z]+(?:[A-Z][a-z0-9]*)+\b"  # camelCase
    r"|(?<![\w-])--?[a-z][\w-]*(?=\s|$)"  # --flag, -v
)
CALL_RE = re.compile(r"\b" + _IDENT_CALL)
CMD_WORDS = ("pip", "python", "py", "git", "npm", "npx", "ollama", "cd", "sudo", "apt", "winget",
             "conda", "pytest", "uv", "docker", "make", "techbook-tr")

#: Matematik ifadesi belirteçleri
_VAR = r"[A-Za-zΑ-Ωα-ωµΩ]{1,2}(?:[₀-₉0-9]{0,2}|_[\w]{1,4})['′]?"
_NUMTOK = r"\d+(?:[.,]\d+)?[A-Za-zΩ%]{0,2}"
_OP = r"[=×÷±√≈≠≤≥+−\-*/^·<>]"
_MATH_TOKEN_RE = re.compile(
    rf"^[(\[]*(?:{_VAR}|{_NUMTOK}|{_OP}|{_VAR}/{_VAR}|{_NUMTOK}/{_VAR}|√{_VAR})[)\]]*[²³]?$"
)
_STRONG_OPS = set("=≈≠≤≥×÷±√")
_STOP_WORDS = {"a", "A", "I", "an", "as", "at", "be", "by", "do", "if", "in", "is", "it", "of",
               "on", "or", "to", "we", "up", "so", "no", "go", "my", "me", "he", "us", "am"}

_TOLERANCE_RE = re.compile(
    rf"{NUM}{_SP}[A-HJ-NP-Za-hj-np-z]\d{{1,2}}(?:/[a-z]\d{{1,2}})?(?!{_W})"  # 25 H7, 20 g6, 25 H7/g6
    rf"|(?<!{_W})[A-H]\d{{1,2}}/[a-h]\d{{1,2}}(?!{_W})"  # H7/g6
)

#: Maskelenmeyen sözel birimler (çevrilir)
VERBAL_UNITS = frozenset({
    "pound", "pounds", "inch", "inches", "foot", "feet", "foot-pounds", "pound-feet",
    "ounce-inches", "ounces", "ounce", "yard", "yards", "mile", "miles", "degrees", "degree",
    "volts", "amps", "amperes", "watts", "ohms", "seconds", "minutes", "hours", "turns",
})


#: Ardından kısaltma noktası gelebilen birimler: '2 in. in diameter'
ABBREV_DOT_UNITS = frozenset({"in", "ft", "lb", "lbs", "oz", "yd"})


@dataclass(frozen=True, order=True)
class Match:
    start: int
    end: int
    kind: PlaceholderKind
    text: str


_PRIORITY = {
    PlaceholderKind.URL: 0, PlaceholderKind.CMD: 1, PlaceholderKind.CODE: 1,
    PlaceholderKind.REF: 2, PlaceholderKind.MATH: 3, PlaceholderKind.SYM: 3,
    PlaceholderKind.UNIT: 4, PlaceholderKind.TERM: 5,
}


@cache
def _unit_re(units: frozenset[str]) -> re.Pattern[str] | None:
    symbolic = sorted((u for u in units if u.lower() not in VERBAL_UNITS), key=len, reverse=True)
    if not symbolic:
        return None
    alt = "|".join(re.escape(u) for u in symbolic)
    # Birimden sonra harf/rakam gelmez; 'in' için ayrıca sayı ile başlayan devam ('1 in 10') hariç
    return re.compile(
        rf"(?:(?<!{_W})[Ø⌀±]{_SP}[-+−]?\d+(?:[.,]\d+)*|{NUM})(?:{_SP}(?:[-–~～]|to){_SP}{NUM})?{_SP}(?P<u>{alt})"
        rf"(?!{_W}|[°/²³-])"
    )


_PREFIX_VALUE_RE = re.compile(rf"(?<!{_W})[Ø⌀±]{_SP}\d+(?:[.,]\d+)*")


def find_units(text: str, rules: RuleSet) -> list[Match]:
    out: list[Match] = []
    rx = _unit_re(rules.units)
    if rx is not None:
        for m in rx.finditer(text):
            # '1 in 10 motors': 'in' burada edat (ardından sayı geliyor)
            if m.group("u") == "in" and re.match(r"\s*\d", text[m.end():]):
                continue
            end = m.end()
            # Kısaltma noktası birimle birlikte ('2 in.'); aksi hâlde model cümle sonu sanabilir
            if m.group("u") in ABBREV_DOT_UNITS and text[end:end + 1] == "." and re.match(
                r"\.\s+[a-z(]", text[end:end + 3]
            ):
                end += 1
            out.append(Match(m.start(), end, PlaceholderKind.UNIT, text[m.start():end]))
    out += [Match(m.start(), m.end(), PlaceholderKind.UNIT, m.group(0))
            for m in _PREFIX_VALUE_RE.finditer(text)]
    if "mechanical" in rules.domains:
        out += [Match(m.start(), m.end(), PlaceholderKind.UNIT, m.group(0))
                for m in _TOLERANCE_RE.finditer(text)]
    return out


def find_math(text: str) -> list[Match]:
    """Düzyazı içindeki satır içi formüller: 'P = V × I', 'σ = F / A', 'N = 120f/P'."""
    out: list[Match] = []
    tokens = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"\S+", text)]
    i = 0
    while i < len(tokens):
        j = i
        while j < len(tokens) and _is_math_token(tokens[j][2]):
            j += 1
        run = _trim_operands(tokens[i:j])
        if _is_math_run(run):
            start, end = run[0][0], run[-1][1]
            # Sondaki noktalama ve eşleşmemiş parantez dahil edilmez
            seg = text[start:end]
            trimmed = seg.rstrip(".,;:")
            while trimmed.endswith(")") and trimmed.count("(") < trimmed.count(")"):
                trimmed = trimmed[:-1]
            lead = len(trimmed) - len(trimmed.lstrip("("))
            if trimmed.count("(") - trimmed.count(")") >= lead > 0:
                trimmed, start = trimmed[lead:], start + lead
            out.append(Match(start, start + len(trimmed), PlaceholderKind.MATH, trimmed))
        i = max(j, i + 1)
    return out


def _is_op(tok: str) -> bool:
    return bool(re.fullmatch(_OP, tok.rstrip(".,;:").strip("()[]")))


def _trim_operands(run: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Baştaki/sondaki, araya işlem girmeyen işlenenleri at: '192 (N = 120f/P)' → '(N = 120f/P)'."""
    while len(run) >= 2 and not _is_op(run[0][2]) and not _is_op(run[1][2]):
        run = run[1:]
    while len(run) >= 2 and not _is_op(run[-1][2]) and not _is_op(run[-2][2]):
        run = run[:-1]
    return run


def _is_math_token(tok: str) -> bool:
    core = tok.rstrip(".,;:")
    if not core:
        return False
    if core in ("I", "A"):
        return True  # akım / alan sembolü olabilir
    return core.lower() not in _STOP_WORDS and bool(_MATH_TOKEN_RE.match(core))


def _is_math_run(run: list[tuple[int, int, str]]) -> bool:
    if len(run) < 3:
        return False
    toks = [t.rstrip(".,;:").strip("()[]") for _, _, t in run]
    has_strong = any(ch in _STRONG_OPS for t in toks for ch in t)
    has_var = any(re.fullmatch(_VAR, t) and t.lower() not in _STOP_WORDS for t in toks) or any(
        re.search(r"[A-Za-zΑ-Ωα-ω]", t) and "/" in t for t in toks
    )
    # Tümü tek harfli kelimelerden oluşan cümle parçası ('I am a') matematik değildir
    return has_strong and has_var


def find_refs(text: str) -> list[Match]:
    return [Match(m.start(), m.end(), PlaceholderKind.REF, m.group(0)) for m in REF_RE.finditer(text)]


def find_urls(text: str) -> list[Match]:
    return [Match(m.start(), m.end(), PlaceholderKind.URL, m.group(0)) for m in URL_RE.finditer(text)]


def find_code(text: str) -> list[Match]:
    out = [Match(m.start(), m.end(), PlaceholderKind.CODE, m.group(0)) for m in CODE_RE.finditer(text)]
    for m in CALL_RE.finditer(text):
        name, _, args = m.group(0).partition("(")
        args = args[:-1]
        code_like = (
            "_" in name or "." in name or re.search(r"[a-z][A-Z]", name) is not None
            or args == "" or re.search(r"[\d,\"'=]", args) is not None
        )
        # 'Capacitor(s)', 'motor(s)' gibi çoğul ekleri kod değildir
        if code_like and not re.fullmatch(r"[A-Za-z]+\((?:s|es|a|an)\)", m.group(0)):
            out.append(Match(m.start(), m.end(), PlaceholderKind.CODE, m.group(0)))
    return out


def classify_code_span(text: str) -> PlaceholderKind:
    """Monospace span: kabuk komutu mu, kod mu?"""
    first = text.strip().lstrip("$> ").split(" ", 1)[0]
    return PlaceholderKind.CMD if first in CMD_WORDS else PlaceholderKind.CODE


def find_all(text: str, rules: RuleSet, *, verbal_equation: bool = False) -> list[Match]:
    """Tüm tespitleri çakışmasız, soldan sağa sıralı döndürür."""
    units = find_units(text, rules)
    # "800 kN": camelCase deseni 'kN'yi kod sanar; sayıyla birlikte bilinen birim ise birim kazanır
    code = [c for c in find_code(text) if not (
        c.text in rules.units and any(u.start <= c.start and c.end <= u.end and u.end - u.start > len(c.text)
                                      for u in units))]
    cands = [*find_urls(text), *code, *find_refs(text), *units]
    if not verbal_equation:
        cands += find_math(text)
    else:
        # Sözel denklemde kelimeler çevrilir; işlem sembolleri korunur
        cands += [Match(m.start(), m.end(), PlaceholderKind.SYM, m.group(0))
                  for m in re.finditer(r"(?<=\s)[=×÷±≈≠≤≥·−+/-](?=\s)", text)]
    return resolve_overlaps(cands)


def resolve_overlaps(cands: list[Match]) -> list[Match]:
    ranked = sorted(cands, key=lambda m: (_PRIORITY[m.kind], -(m.end - m.start), m.start))
    taken: list[Match] = []
    for m in ranked:
        if m.end <= m.start:
            continue
        if all(m.end <= t.start or m.start >= t.end for t in taken):
            taken.append(m)
    return sorted(taken)


__all__ = [
    "CMD_WORDS",
    "VERBAL_UNITS",
    "Match",
    "classify_code_span",
    "find_all",
    "find_code",
    "find_math",
    "find_refs",
    "find_units",
    "find_urls",
    "resolve_overlaps",
]
