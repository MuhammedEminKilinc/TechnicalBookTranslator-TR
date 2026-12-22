"""Kaynak dil bazlı yaygın kısaltma tablosu (Almanca `z. B.`, İngilizce `e.g.` vb.).

Tek yerde tutulur ve üç işte kullanılır:
- cümle sayımı: kısaltma noktası cümle sonu sayılmaz (`sentence_count`),
- tek başına duran kısaltma birimi (formüller arası `bzw.` kutusu) LLM'e gitmeden tek kısa
  Türkçe karşılığa çevrilir (`standalone_translation`),
- metin içindeki kısaltmalar için istem rehberi olarak yumuşak terim eklenir (`abbreviation_terms`).
Yeni dil/kısaltma eklemek için yalnızca `ABBREVIATIONS` sözlüğü genişletilir.
"""

from __future__ import annotations

import re
from functools import cache

from .schemas.glossary import GlossaryEntry, TermOrigin, TermPolicy

#: kaynak dil → {kısaltma: kısa Türkçe karşılık}
ABBREVIATIONS: dict[str, dict[str, str]] = {
    "de": {
        "bzw.": "veya", "z. B.": "örneğin", "d. h.": "yani", "u. a.": "ayrıca",
        "vgl.": "bkz.", "ggf.": "gerekirse", "usw.": "vb.", "ca.": "yaklaşık",
        "evtl.": "gerekirse", "inkl.": "dahil", "bzgl.": "ile ilgili", "z. T.": "kısmen",
        "u. U.": "duruma göre", "u. ä.": "ve benzeri", "o. ä.": "veya benzeri",
        "s. o.": "bkz. yukarıda", "s. u.": "bkz. aşağıda", "sog.": "sözde",
        "Abb.": "Şek.", "Tab.": "Tablo", "Nr.": "No.", "etc.": "vb.", "ff.": "ve devamı",
        "d. i.": "yani", "Gl.": "Denk.", "Bsp.": "Örn.", "Kap.": "Böl.", "Hrsg.": "Yay. haz.", "i. d. R.": "genellikle", "z. Z.": "şu anda", "v. a.": "özellikle",
        "i. Allg.": "genel olarak", "max.": "en çok", "min.": "en az",
    },
    "en": {
        "e.g.": "örneğin", "i.e.": "yani", "etc.": "vb.", "cf.": "bkz.", "viz.": "yani",
        "approx.": "yaklaşık", "incl.": "dahil", "resp.": "sırasıyla", "et al.": "ve ark.",
        "Fig.": "Şek.", "Eq.": "Denk.", "Tab.": "Tablo", "No.": "No.", "vs.": "karşı",
        "ca.": "yaklaşık", "max.": "en çok", "min.": "en az", "w.r.t.": "göre",
    },
}


def _key(abbr: str) -> str:
    """Boşluk (NBSP dahil), nokta ve büyük/küçük harf farkından bağımsız karşılaştırma anahtarı."""
    return re.sub(r"[\s.]+", "", abbr).casefold()


@cache
def _table(lang: str) -> dict[str, str]:
    return {_key(k): v for k, v in ABBREVIATIONS.get(lang, {}).items()}


@cache
def _pattern(lang: str) -> re.Pattern[str] | None:
    """Metin içindeki kısaltmaları bulan desen ('z. B.', 'z.B.', 'z. B.' hepsi)."""
    alts = []
    for k in sorted(ABBREVIATIONS.get(lang, {}), key=len, reverse=True):
        parts = [re.escape(p) for p in re.split(r"[.\s]+", k) if p]
        alts.append(r"\.?\s*".join(parts) + r"\.")
    return re.compile(rf"(?<![\w.])(?:{'|'.join(alts)})(?!\w)", re.IGNORECASE) if alts else None


def _lang(lang: str | None) -> str:
    return (lang or "").lower().split("-")[0]


def standalone_translation(text: str, lang: str | None) -> str | None:
    """Metnin tamamı bir kısaltmaysa Türkçe karşılığı (büyük harfle başlıyorsa ilk harf büyük)."""
    t = " ".join(text.replace(" ", " ").split())
    hit = _table(_lang(lang)).get(_key(t))
    if hit is None:
        return None
    return hit[:1].upper() + hit[1:] if t[:1].isupper() and not hit[:1].isupper() else hit


#: Uluslararası kullanıldığı için çıktıda kalması hata sayılmayan kısaltmalar
_INTERNATIONAL = frozenset({"max", "min", "ca", "etc", "nr", "tab", "no"})


def leaked_abbreviations(text: str, lang: str | None) -> list[str]:
    """Çeviride çevrilmeden kalmış kaynak dil kısaltmaları ('u. a.', 'o. Ä.', 'sog.')."""
    pat = _pattern(_lang(lang))
    if pat is None:
        return []
    table = _table(_lang(lang))
    out = []
    for m in pat.finditer(text):
        key = _key(m.group(0))
        if key in _INTERNATIONAL or table.get(key, "") == m.group(0).strip():
            continue
        out.append(m.group(0).strip())
    return out


def mask_abbreviations(text: str, lang: str | None) -> str:
    """Kısaltma noktalarını kaldırır ('z. B.' → 'z B'): cümle sonu sayımı için."""
    pat = _pattern(_lang(lang))
    return pat.sub(lambda m: m.group(0).replace(".", ""), text) if pat else text


def abbreviation_terms(lang: str | None, text: str = "") -> list[GlossaryEntry]:
    """`text` içinde geçen kısaltmalar için yumuşak (zorunlu olmayan) terim rehberi."""
    pat = _pattern(_lang(lang))
    if pat is None:
        return []
    found = {_key(m.group(0)) for m in pat.finditer(text)}
    out = []
    for k, v in ABBREVIATIONS.get(_lang(lang), {}).items():
        if _key(k) in found:
            out.append(GlossaryEntry(source=k, target=v, policy=TermPolicy.FIXED,
                                     origin=TermOrigin.EXTRACTED, locked=False,
                                     note="kaynak dil kısaltması"))
    return out


__all__ = ["ABBREVIATIONS", "abbreviation_terms", "mask_abbreviations", "standalone_translation"]
