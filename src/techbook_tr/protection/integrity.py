"""Çeviri bütünlük doğrulaması: yer tutucular, stil etiketleri ve sayısal değerler.

Sayısal denetim: model 'divided by 192 (<MATH_01>)'
ifadesindeki 192'yi düşürebilir. Bu yüzden yer tutucuların DIŞINDA kalan tüm sayılar kaynak ↔ hedef
arasında çoklu küme (multiset) olarak karşılaştırılır; kaybolan sayı doğrulamayı düşürür.

Sayılar ayraçsız rakam dizisine indirgenir; böylece İngilizce '0.05' ile Türkçe '0,05',
'1,200' ile '1.200' aynı sayılır.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from techbook_tr.schemas import TranslationUnit, placeholder_multiset, style_tags_balanced
from techbook_tr.schemas.translation import PLACEHOLDER_RE, STYLE_TAG_RE

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*|[½⅓⅔¼¾⅕⅙⅛⅜⅝⅞]")


_SCRIPT_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉０１２３４５６７８９",
                               "01234567890123456789" "0123456789")
_FULLWIDTH_DECIMAL = re.compile(r"(?<=\d)[．](?=\d)")


def normalize_script_digits(text: str) -> str:
    """Üst/alt simge ve tam genişlik rakamları ASCII'ye çevirir.

    'A⁻¹' ile 'A-1', 'm²' ile 'm2', '図４' ile 'Şekil 4' aynı sayıyı verir.
    """
    out = text.translate(_SCRIPT_DIGITS)
    return _FULLWIDTH_DECIMAL.sub(".", out)


def canonical_number(token: str) -> str:
    """Ayraçları yerel biçimden bağımsız normalleştirir.

    '0.05' / '0,05' → '0.05'; '1,200' / '1.200' / '1.200,5' → binlik ayraç atılır;
    '1.5' / '1,5' → '1.5' (ondalık), '15' ise farklı sayıdır. '½' aynen kalır.
    """
    if not token or not token[0].isdigit():
        return token
    seps = [m for m in re.finditer(r"[.,]", token)]
    if not seps:
        return token
    kinds = {m.group(0) for m in seps}
    if len(kinds) == 2:  # '1,234.56' / '1.234,56': sondaki ayraç ondalıktır
        dec = seps[-1].start()
        whole = re.sub(r"[.,]", "", token[:dec])
        frac = token[dec + 1:]
    elif len(seps) > 1:  # '1.234.567': binlik
        return re.sub(r"[.,]", "", token)
    else:
        i = seps[0].start()
        whole, frac = token[:i], token[i + 1:]
        if len(frac) == 3 and 1 <= len(whole) <= 3 and not whole.startswith("0"):
            return whole + frac  # '1,200' ≡ '1.200' (binlik)
    frac = frac.rstrip("0")
    return f"{whole}.{frac}" if frac else whole


def numbers_outside_placeholders(masked: str) -> Counter[str]:
    text = STYLE_TAG_RE.sub(" ", PLACEHOLDER_RE.sub(" ", normalize_script_digits(masked)))
    return Counter(canonical_number(m.group(0)) for m in _NUMBER_RE.finditer(text))


#: CJK sayaç sonekleri: "２つ" / "3個" / "两种" Türkçede sözcükle ("iki", "üç") söylenir
_COUNTER = "つ個个種种本台枚回段次件点點箇ヶケ条條"
_COUNTED_RE = re.compile(rf"(\d+)(?=[{_COUNTER}])")
_TR_NUMBER_WORDS = {"0": "sıfır", "1": "bir", "2": "iki", "3": "üç", "4": "dört", "5": "beş",
                    "6": "altı", "7": "yedi", "8": "sekiz", "9": "dokuz", "10": "on"}


def _tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


#: Türkçe sayı kelimesinin alabileceği çekim/sıra ekleri (kök olmayan ilgisiz kelimeler hariç:
#: "on" → "onaylandı" eşleşmez; "bir" → "birlikte"/"birim" eşleşmez; "altı" → "altında" eşleşmez)
_TR_NUM_SUFFIX = r"(?:['’]\w+|(?:[ıiuü]|[ae]|d[ae]|t[ae]|d[ae]n|t[ae]n|[dt][ıiuü]r|l[ae]r\w*|l[ae]|(?:[nıiuü]?[nıiuü]n)|(?:[ıiuü]?nc[ıiuü]))?)?(?!\w)"


def counted_by_word(source: str, target: str, missing: Counter[str]) -> Counter[str]:
    """Sayaçla yazılmış kaynak sayısı (`２つ`) çeviride sözcükle verilmişse kayıp sayılmaz."""
    counted = Counter(canonical_number(m.group(1))
                      for m in _COUNTED_RE.finditer(normalize_script_digits(source)))
    low = _tr_lower(target)
    out = Counter(missing)
    for n, cnt in counted.items():
        word = _TR_NUMBER_WORDS.get(n)
        if word and out.get(n):
            have = len(re.findall(rf"(?<!\w){word}{_TR_NUM_SUFFIX}", low))
            for _ in range(min(cnt, have, out[n])):
                out[n] -= 1
    return +out


#: Tek haneli sayının Türkçe sözcük karşılıkları (sayı, sıra, kat): "2" ↔ "iki", "ikinci"
_DIGIT_WORDS: dict[str, tuple[str, ...]] = {
    "1": ("bir", "birinci", "ilk", "tek"), "2": ("iki", "ikinci", "ikili", "çift"),
    "3": ("üç", "üçüncü", "üçlü"), "4": ("dört", "dördüncü", "dörtlü"),
    "5": ("beş", "beşinci", "beşli"), "6": ("altı", "altıncı", "altılı"),
    "7": ("yedi", "yedinci"), "8": ("sekiz", "sekizinci"), "9": ("dokuz", "dokuzuncu"),
    "10": ("on", "onuncu"),
}
_MONTH_WORDS = {"1": "ocak", "2": "şubat", "3": "mart", "4": "nisan", "5": "mayıs", "6": "haziran",
                "7": "temmuz", "8": "ağustos", "9": "eylül", "10": "ekim", "11": "kasım",
                "12": "aralık"}
_MONTH_CTX_RE = re.compile(r"(\d{1,2})\s*月")


def words_cover_numbers(source: str, target: str, missing: Counter[str]) -> Counter[str]:
    """Hedefte sözcükle (iki, ikinci, Mayıs…) yazılmış tek haneli sayılar kayıp sayılmaz."""
    if not missing:
        return missing
    low = _tr_lower(target)
    out = Counter(missing)
    months = Counter(canonical_number(m.group(1))
                     for m in _MONTH_CTX_RE.finditer(normalize_script_digits(source)))
    for n in list(out):
        if out[n] <= 0:
            continue
        have = 0
        for w in _DIGIT_WORDS.get(n, ()):
            have += len(re.findall(rf"(?<!\w){w}{_TR_NUM_SUFFIX}", low))
        if months.get(n) and (mw := _MONTH_WORDS.get(n)):
            have += len(re.findall(rf"(?<!\w){mw}{_TR_NUM_SUFFIX}", low))
        out[n] -= min(out[n], have)
    return +out


def _is_soft_number(n: str) -> bool:
    """Tek haneli sayı: sözcük karşılığı yoksa yalnızca uyarı (karar: kayıp ≥2 hane ve ondalık sert)."""
    return len(n) == 1 and n.isdigit()


@dataclass
class IntegrityReport:
    unit_id: str
    missing_placeholders: list[str] = field(default_factory=list)
    extra_placeholders: list[str] = field(default_factory=list)
    style_tags_ok: bool = True
    missing_numbers: list[str] = field(default_factory=list)
    extra_numbers: list[str] = field(default_factory=list)  # uyarı: doğrulamayı düşürmez
    #: Tek haneli ve sözcük karşılığı bulunamayan kayıp sayılar: uyarı, doğrulamayı düşürmez
    soft_missing_numbers: list[str] = field(default_factory=list)
    empty: bool = False
    #: Kaynakta her sayının toplam geçiş sayısı (onarım talimatı için)
    source_number_counts: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return (
            not self.missing_placeholders and not self.extra_placeholders and self.style_tags_ok
            and not self.missing_numbers and not self.empty
        )

    @property
    def errors(self) -> list[str]:
        errs = []
        if self.empty:
            errs.append("boş çeviri")
        if self.missing_placeholders:
            errs.append(f"eksik yer tutucu: {', '.join(self.missing_placeholders)}")
        if self.extra_placeholders:
            errs.append(f"fazla/bilinmeyen yer tutucu: {', '.join(self.extra_placeholders)}")
        if not self.style_tags_ok:
            errs.append("dengesiz <b>/<i> etiketi")
        if self.missing_numbers:
            errs.append(f"kaybolan sayı: {', '.join(self.missing_numbers)}")
        return errs

    @property
    def warnings(self) -> list[str]:
        out = []
        if self.extra_numbers:
            out.append(f"kaynakta olmayan sayı: {', '.join(self.extra_numbers)}")
        if self.soft_missing_numbers:
            out.append(f"tek haneli sayı çıktıda yok (sözcükle yazılmış olabilir): "
                       f"{', '.join(self.soft_missing_numbers)}")
        return out


class IntegrityValidator:
    """Maskeli kaynak birimi ile maskeli çeviriyi karşılaştırır."""

    def __init__(self, check_numbers: bool = True, check_style_tags: bool = True) -> None:
        self.check_numbers = check_numbers
        self.check_style_tags = check_style_tags

    def check(self, unit: TranslationUnit, masked_translation: str) -> IntegrityReport:
        rep = IntegrityReport(unit_id=unit.id)
        if not masked_translation.strip():
            rep.empty = True
            return rep
        src = placeholder_multiset(unit.masked_text)
        tgt = placeholder_multiset(masked_translation)
        rep.missing_placeholders = sorted((src - tgt).elements())
        rep.extra_placeholders = sorted((tgt - src).elements())
        if self.check_style_tags:
            rep.style_tags_ok = style_tags_balanced(masked_translation)
        if self.check_numbers:
            ns = numbers_outside_placeholders(unit.masked_text)
            nt = numbers_outside_placeholders(masked_translation)
            gone = counted_by_word(unit.masked_text, masked_translation, ns - nt)
            gone = words_cover_numbers(unit.masked_text, masked_translation, gone)
            elems = sorted(gone.elements())
            rep.missing_numbers = [n for n in elems if not _is_soft_number(n)]
            rep.soft_missing_numbers = [n for n in elems if _is_soft_number(n)]
            rep.source_number_counts = dict(ns)
            rep.extra_numbers = sorted((nt - ns).elements())
        return rep


__all__ = ["IntegrityReport", "IntegrityValidator", "canonical_number", "normalize_script_digits",
           "words_cover_numbers",
           "numbers_outside_placeholders"]
