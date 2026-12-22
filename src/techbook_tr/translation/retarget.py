"""Sözlük düzenlemesini LLM'siz uygulama: çeviride eski Türkçe karşılığı yenisiyle değiştir.

Ek uyumu güvenliyse (son ünlü uyumu, ünlü/ünsüz bitiş, sert ünsüz sınıfı aynı ve yumuşama
gerekmiyorsa) ek korunur: "kaymanın" → "akmanın". Güvenli değilse veya eski karşılık metinde
bulunamazsa `None` döner; o birim yeniden çevrilir.
"""

from __future__ import annotations

import re

from ..protection.masker import tr_upper
from .validator import tr_lower

_BACK, _FRONT = set("aıou"), set("eiöü")
_ROUNDED = set("oöuü")
_VOWELS = _BACK | _FRONT
_HARD = set("fstkçşhp")  # fıstıkçı şahap
_SOFTEN = {"p": "b", "ç": "c", "t": "d", "k": "ğ", "g": "ğ"}
_SOFTEN_RE = {"p": "pb", "ç": "çc", "t": "td", "k": "kğg", "g": "gğ"}
_SKIP_TAG_RE = re.compile(r"<[^<>]+>")
#: Türkçe tipik çekim ekleri (ilgisiz kök uzantılarını — ör. mil → milimetre — eler)
_TR_INFLECTION_RE = re.compile(
    r"^(?:l[ae]r)?"
    r"(?:(?:[nıiuü]n|[ıiuü]m|[ıiuü]z|[ıiuü]n[ıiuü]z|s[ıiuü]|y?[ıiuü]|y?[ae]|"
    r"[dt][ae]n?|[dt][ae]ki|y?l[ae]|l[ıiuü]k?|s[ıiuü]z|c[ae]|ç[ae]|ki|"
    r"d[ıiuü]r|t[ıiuü]r|n[ıiuü]n|n[ae]|nd[ae]n?)+)$"
)


def _last_vowel(word: str) -> str | None:
    return next((c for c in reversed(word) if c in _VOWELS), None)


def _plausible_suffix(stem: str, suffix: str) -> bool:
    if not suffix:
        return True
    # Kısa (<=3 harf) ve ünlüyle biten kök + tek harfli ek ("akı" + "m" → "akım") belirsizdir
    if len(stem) <= 3 and len(suffix) == 1 and stem[-1] in _VOWELS:
        return False
    return bool(_TR_INFLECTION_RE.match(suffix))


def suffix_compatible(old: str, new: str, suffix: str) -> bool:
    if not suffix:
        return True
    o, n = tr_lower(old), tr_lower(new)
    if not o or not n:
        return False
    vo, vn = _last_vowel(o), _last_vowel(n)
    if vo is None or vn is None:
        return False
    if (vo in _BACK) != (vn in _BACK) or (vo in _ROUNDED) != (vn in _ROUNDED):
        return False
    if (o[-1] in _VOWELS) != (n[-1] in _VOWELS) or (o[-1] in _HARD) != (n[-1] in _HARD):
        return False
    # yeni kök p/ç/t/k/g ile bitiyor ve ek ünlüyle başlıyorsa yumuşama gerekir: güvenli değil
    return not (n[-1] in _SOFTEN and suffix[0] in _VOWELS)


def _match_case(sample: str, text: str) -> str:
    cased = [c for c in sample if c.isupper() or c.islower()]
    if len(cased) > 1 and all(c.isupper() for c in cased):
        return tr_upper(text)
    if cased and sample[:1].isupper():
        return tr_upper(text[:1]) + text[1:]
    return text


def _pattern(option: str) -> re.Pattern[str] | None:
    words = tr_lower(option).split()
    if not words:
        return None
    last = words[-1]
    last_re = re.escape(last[:-1]) + f"[{_SOFTEN_RE[last[-1]]}]" \
        if last[-1] in _SOFTEN_RE and len(last) > 2 else re.escape(last)
    body = r"\s+".join([*(re.escape(w) for w in words[:-1]), last_re])
    return re.compile(rf"(?<!\w)({body})(['’]\w+|\w*)")


def retarget(text: str, old: str, new: str) -> str | None:
    """`text` içinde `old` karşılığının (ekli) tüm geçişlerini `new` ile değiştirir."""
    new_opts = [o.strip() for o in new.split("/") if o.strip()]
    if not new_opts:
        return None
    new_val = new_opts[0]
    if tr_lower(old) == tr_lower(new_val):
        return text
    low = tr_lower(text)
    if len(low) != len(text):  # nadir: küçültme uzunluğu değiştirdi, eşleme güvensiz
        return None
    skip = [(m.start(), m.end()) for m in _SKIP_TAG_RE.finditer(text)]
    spans: list[tuple[int, int, str]] = []
    for option in (o.strip() for o in old.split("/") if o.strip()):
        pat = _pattern(option)
        if pat is None:
            continue
        opt_low = tr_lower(option)
        for m in pat.finditer(low):
            if any(m.start() < y and x < m.end() for x, y in skip):
                continue
            suffix = text[m.start(2):m.end(2)]
            if suffix.startswith(("'", "’")):
                # Kesme işaretli ekler (ör. CPU'nun → işlemci): uyum/yazım değişir → yeniden çevir
                return None
            suf_low = tr_lower(suffix)
            if suf_low and not _plausible_suffix(opt_low, suf_low):
                continue  # ilgisiz uzun sözcük (ör. mil → milimetre): atla
            if not suffix_compatible(option, new_val, suf_low):
                return None
            spans.append((m.start(), m.end(), _match_case(text[m.start(1):m.end(1)], new_val) + suffix))
    if not spans:
        return None
    out, pos = [], 0
    # Örtüşen seçeneklerde en uzun eşleşme kazanır ("motor mili" > "motor")
    for a, b, repl in sorted(spans, key=lambda s: (s[0], -(s[1] - s[0]))):
        if a < pos:
            continue
        out += [text[pos:a], repl]
        pos = b
    out.append(text[pos:])
    return "".join(out)


__all__ = ["retarget", "suffix_compatible"]
