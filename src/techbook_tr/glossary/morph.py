"""Basit İngilizce biçim bilgisi: tekilleştirme, çoğul varyantları, durak kelimeleri.

Sözlük anahtarları tekil ve küçük harflidir (kısaltmalar hariç); eşleştirici her terim için
çoğul varyantları üretir (pulley/pulleys, shaft/shafts, battery/batteries, switch/switches).
"""

from __future__ import annotations

import re

#: Kelime: harfle başlar; tire/kesme ile birleşik biçimler tek kelime (lb-ft, brush-riding).
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-'’][A-Za-z0-9]+)*")

IRREGULAR_PLURALS: dict[str, str] = {
    "axis": "axes", "matrix": "matrices", "index": "indices", "vertex": "vertices",
    "radius": "radii", "datum": "data", "criterion": "criteria", "phenomenon": "phenomena",
    "foot": "feet", "tooth": "teeth", "child": "children", "man": "men", "mouse": "mice",
    "analysis": "analyses", "basis": "bases", "hypothesis": "hypotheses", "apparatus": "apparatus",
    "series": "series", "species": "species", "chassis": "chassis",
}
#: Birim kısaltmalarının çoğulu (ft ve in çoğul eki almaz).
UNIT_PLURALS: dict[str, str] = {"lb": "lbs", "oz": "ozs", "hr": "hrs", "yd": "yds", "min": "mins"}
_SINGULAR_OF = {p: s for s, p in IRREGULAR_PLURALS.items()}
#: Tekil/çoğul biçimi aynı kalan veya çoğul eki almayan -s kelimeleri (physics, series, lbs…)
_INVARIANT_PLURALS = frozenset({
    "thus", "always", "towards", "physics", "electronics", "mechanics",
    "mechatronics", "dynamics", "statics", "kinematics", "hydraulics", "pneumatics", "robotics",
    "thermodynamics", "mathematics", "graphics", "optics", "acoustics", "economics", "ethics",
    "news", "means", "lbs", "ohms", "amps", "volts", "watts", "is", "was", "has", "this", "its",
    "us", "yes", "less", "unless", "across", "chaos", "brass", "gauss", "apparatus", "chassis",
    "series", "species", "emphasis", "consensus",
})
#: -s ile biten ama tekil olan kelimeler (tekilleştirilmez; çoğulda -es alabilenler dahil).
_S_SINGULARS = _INVARIANT_PLURALS | frozenset({
    "bus", "gas", "lens", "bias", "plus", "minus", "virus", "status", "focus", "corpus",
    "atlas", "canvas", "process", "access", "class", "glass", "pass", "mass", "loss", "stress",
    "press", "boss", "torus", "stimulus", "radius", "nucleus", "modulus", "terminus",
    "analysis", "basis", "axis", "thesis", "synthesis",
})


def singularize(word: str) -> str:
    """Bir kelimeyi tekile indirger; harf büyüklüğü korunur (`PLCs` → `PLC`, `Pulleys` → `Pulley`)."""
    if word.isupper():
        return word  # kısaltma: PLC, CEMF
    if len(word) > 2 and word[-1] == "s" and word[:-1].isupper():
        return word[:-1]  # PLCs → PLC
    lw = word.lower()
    if lw in _SINGULAR_OF:
        return _keep_case(word, _SINGULAR_OF[lw])
    if lw in _S_SINGULARS or len(lw) <= 3 or not lw.endswith("s"):
        return word
    if lw.endswith("ies") and len(lw) > 4:
        return word[:-3] + "y"
    if lw.endswith(("sses", "xes", "ches", "shes", "zzes")):
        return word[:-2]
    if lw.endswith(("ss", "us", "is")):
        return word
    return word[:-1]


def plural_variants(word: str) -> set[str]:
    """Bir kelimenin tekil ve olası çoğul biçimleri (eşleştirme için)."""
    base = singularize(word)
    out = {word, base}
    lw = base.lower()
    if lw in IRREGULAR_PLURALS:
        out.add(_keep_case(base, IRREGULAR_PLURALS[lw]))
    elif lw in UNIT_PLURALS:
        out.add(UNIT_PLURALS[lw])
    elif len(lw) <= 2 or lw in _INVARIANT_PLURALS or not lw[-1].isalpha():
        pass  # ft, in, mm, lbs, series, physics: çoğul eki almaz
    elif base.isupper():
        out.add(base + "s")
    elif lw.endswith("y") and len(lw) > 2 and lw[-2] not in "aeiou":
        out.add(base[:-1] + "ies")
    elif lw.endswith(("s", "x", "z", "ch", "sh")):
        out.add(base + "es")
    else:
        out.add(base + "s")
    return out


def _keep_case(src: str, repl: str) -> str:
    return repl.upper() if src.isupper() else repl


def term_key(term: str, case_sensitive: bool = False) -> str:
    """Terimin eşleştirme/tekilleştirme anahtarı: son kelime tekil, gerekirse küçük harf."""
    words = term.split()
    if words:
        words[-1] = singularize(words[-1])
    key = " ".join(words)
    return key if case_sensitive else key.casefold()


#: İngilizce işlev kelimeleri: aday tamlamayı böler (tamlamanın içinde yer alamaz).
STOPWORDS = frozenset("""
a about above according across actually after again against all almost along already also
although always am among an and another any anything are around as at away back be became
because become becomes been before being below between both but by can cannot could did do
does doing done down during each either else enough especially etc even ever every few for
from further get gets given gives go goes had has have having he her here how however i if
in including into is it its itself just keep kept known let like likely made make makes
making many may me might more most much must near need needed needs next no not now of off
often on once only or other others otherwise our out over own perhaps put rather really same
see seen several shall she should show shown shows simply since so some something sometimes
such than that the their them then there therefore these they this those though through thus
to too toward towards under until up upon us use used uses using usually various very via
was we well were what when where whether which while who whose why will with within without
would yet you your following follows called also one two three four five six seven eight
nine ten first second third fig figure figures chapter table tables page pages see
depends increases decreases provides produces requires causes allows contains consists
operates determines remains becomes occurs means includes indicates represents describes
explains illustrates refers applies results consider considered behind beyond ahead
""".split())  # noqa: SIM905

#: Genel (teknik olmayan) kelimeler: tamlama içinde kalabilir ("time delay", "set point")
#: ama tek başına aday olamaz.
GENERIC_WORDS = frozenset("""
example examples good great high low large small new old main best better important possible
similar particular useful different same certain total general common simple basic special
part parts way ways case cases order point points result results reason reasons purpose
method methods form forms side sides end ends value values level levels area areas time times
term terms type types kind kinds number numbers amount set sets unit units section sections
review question questions answer answers summary objective objectives introduction note
notes word words line lines name names fact information system systems problem problems
thing things use step steps lesson lessons student students book books text item items
left right top bottom front rear figure page chapter table equation shown required
index contents glossary appendix preface foreword acknowledgments courtesy
sample samples demonstration effect effects cost costs construction selection operation
operations percent principle principles requirement requirements defined defective open
closed close safety
""".split())  # noqa: SIM905


#: Genel fiil/zarf/sıfat/deyim kelimeleri: tek başına terim değildir (otomatik sözlüğe girmez).
#: Tamlama içinde ("state change", "wave drop") kalabilir; yalnızca tek kelime aday olarak elenir.
COMMON_WORDS = frozenset("""
obtain obtained obtaining substitute substituting substituted hand hence directly less lower
upper higher change changes changing action actions state states work works working worked
rise rises rising zero south north east west drop drops dropping wave waves datum data
apply applying applied attach attaching begin begins begun bring brings brought carry carries
choose chosen come comes consider considering continue continues create creating decrease
define defining depend depending determine determining develop develops differ divide
divided draw drawn drive drives drove enter enters equal equals establish exist exists
expect expected extend extends find finds finding follow follows found give giving go going
hold holds identify increase indicate indicating involve involves join keep leads lead
leave letting limit limits locate looking look made mean means measure measures meet move
moves moving observe obtains occur occurs offer pass place places plot plotted prevent
produce proceed provide provides reach reaches read reads reduce reduces refer relate
remain remains remove removes replace represent require requires reverse run runs running
select send sends serve set sets setting settle show shows shown simply slightly solve
start starts starting stay stop stops supply take takes taking tend tends test tests
think try trying turn turns turning understand use uses using vary varies want wants
write writes written yield yields almost already also always approximately basically
usually generally essentially exactly finally fully immediately mostly nearly normally
partly possibly quickly rapidly readily relatively roughly separately slowly suddenly
thereby therefore thus together typically virtually whenever wherever whereas
above below inside outside within beyond between toward upward downward forward backward
long short wide narrow thick thin heavy light fast slow early late extra additional
available present previous following given certain full half whole entire
""".split())  # noqa: SIM905


def is_common_word(token: str) -> bool:
    return token.casefold() in COMMON_WORDS


#: Sıfat ekleri: tek başına aday olamaz ("electric", "thermal", "programmable").
_ADJ_SUFFIXES = ("ic", "ical", "ive", "able", "ible", "ous", "ful", "less", "ed")
_AL_NOUNS = frozenset("""
terminal signal material interval potential manual neutral metal pedal journal dial spiral
arrival approval removal rival capital channel tunnel panel fuel steel wheel model level
""".split())  # noqa: SIM905


def is_adjective_like(word: str) -> bool:
    w = word.casefold()
    if len(w) < 5 or w.endswith("eed"):
        return False
    if w.endswith("al"):
        return w not in _AL_NOUNS
    return w.endswith(_ADJ_SUFFIXES)


def is_stopword(token: str) -> bool:
    return token.casefold() in STOPWORDS


def is_generic(token: str) -> bool:
    return token.casefold() in GENERIC_WORDS or token.casefold() in STOPWORDS
