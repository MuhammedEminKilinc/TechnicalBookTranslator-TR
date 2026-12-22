"""Kaynak dil yardımcıları: dil türleri, yazı sistemi algılama ve PDF dili tespiti.

Desteklenen kaynak diller: İngilizce (`en`), Basitleştirilmiş Çince (`zh`), Japonca (`ja`),
Almanca (`de`; Latin yazılı, İngilizce gibi sözcük aralıklı).
Hedef dil her zaman Türkçedir.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:  # pragma: no cover
    from .ingestion.ocr_backend import OcrEngine

log = logging.getLogger(__name__)

SourceLang = Literal["en", "zh", "ja", "de"]
SourceLangOption = Literal["auto", "en", "zh", "ja", "de"]

SOURCE_LANGS: tuple[str, ...] = ("en", "de", "zh", "ja")
SOURCE_LANG_OPTIONS: tuple[str, ...] = ("auto", *SOURCE_LANGS)

#: Arayüzde görünen Türkçe dil adları (tek kayıt; web/app.py ve README eşleniği buradan)
SOURCE_LANG_LABELS: dict[str, str] = {
    "auto": "Otomatik", "en": "İngilizce", "de": "Almanca", "zh": "Çince", "ja": "Japonca",
}


def source_langs_banner() -> str:
    """`EN / DE / ZH / JA` (Baslat.bat başlığı; yeni dil eklenince kendiliğinden güncellenir)."""
    return " / ".join(c.upper() for c in SOURCE_LANGS)

_NAMES = {"en": "English", "zh": "Simplified Chinese", "ja": "Japanese", "de": "German"}

#: Hiragana + Katakana harfleri (・ U+30FB ve ー U+30FC gibi noktalama hariç)
KANA_RE = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")
#: Han (CJK birleşik ideogramlar)
HAN_RE = re.compile(r"[\u4e00-\u9fff]")
#: Metindeki herhangi bir CJK harfi (Han + gerçek kana harfleri)
CJK_LETTER_RE = re.compile(r"[\u4e00-\u9fff\u3041-\u3096\u30a1-\u30fa]")
_LETTER_RE = re.compile(r"[^\W\d_]")

KANA_MIN_CHARS = 5
KANA_MIN_RATIO = 0.03
HAN_MIN_RATIO = 0.15
#: Dil algılama için örneklenecek en çok sayfa
DETECT_MAX_PAGES = 10
#: Taranmış PDF'te hızlı dil taraması çözünürlüğü
DETECT_OCR_DPI = 170


def is_cjk_lang(lang: str | None) -> bool:
    return lang in ("zh", "ja")


def source_lang_name(lang: str | None) -> str:
    """Prompt şablonlarında kullanılan dil adı."""
    return _NAMES.get(lang or "en", "English")


def is_cjk_char(ch: str) -> bool:
    """Han, kana, CJK noktalama ve tam genişlik biçimleri."""
    o = ord(ch)
    return (0x2E80 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0xFF00 <= o <= 0xFFEF
            or 0x3000 <= o <= 0x303F)


def join_sep(left: str, right: str) -> str:
    """İki metin parçası arasına konacak ayırıcı: sınırın iki yanı da CJK ise boşluk yok."""
    if left and right and is_cjk_char(left[-1]) and is_cjk_char(right[0]):
        return ""
    return " "


def join_texts(parts: Sequence[str]) -> str:
    """Parçaları `join_sep` kuralıyla birleştirir (CJK sınırında boşluksuz)."""
    out = ""
    for p in parts:
        if not p:
            continue
        out = p if not out else f"{out}{join_sep(out, p)}{p}"
    return out


_PUNCT_MAP = {ord(c): chr(ord(c) - 0xFEE0) for c in map(chr, range(0xFF01, 0xFF5F))}
_PUNCT_MAP.update({
    0x3001: ",", 0x3002: ".", 0x300C: "\u201c", 0x300D: "\u201d", 0x300E: "\u201c", 0x300F: "\u201d",
    0x3010: "[", 0x3011: "]", 0x3008: "<", 0x3009: ">", 0x300A: "\u00ab", 0x300B: "\u00bb",
    0x301C: "~", 0x30FB: "\u00b7", 0x3000: " ",
})


def normalize_cjk_punct(text: str) -> str:
    """Türkçe çıktıda kalan tam genişlik / CJK noktalama ve rakamları ASCII karşılığına çevirir.

    Noto Serif'te ～ ， ： gibi glifler yoktur (tofu); '４' → '4', '～' → '~', '。' → '.'.
    """
    return text.translate(_PUNCT_MAP)


def cjk_ratio(text: str) -> float:
    """Boşluk dışı karakterlerin CJK harfi (Han + kana) oranı."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(1 for c in chars if CJK_LETTER_RE.match(c)) / len(chars)


#: Latin yazılı metinde Almanca/İngilizce ayrımı için sık işlev sözcükleri
_DE_WORDS = frozenset(
    "der die das und ist nicht mit von zu den dem des ein eine einer einem für auf im auch werden "
    "wird sich bei als oder wie aus nach über sind kann durch sie es wenn dass nur noch um zum "
    "zur beim vom eines einen werden wurde sein ihre".split())
_EN_WORDS = frozenset(
    "the and of is to in that for with are as this be by on or from which it an at can not have "
    "has was were its their these those when if into than".split())
_WORD_RE = re.compile(r"[^\W\d_]+")
DE_MIN_HITS = 8
DE_RATIO = 1.5


def detect_latin_lang(text: str) -> SourceLang:
    """Latin yazılı metinde `de` (Almanca işlev sözcükleri belirgin ağırsa) ya da `en`."""
    words = [w.lower() for w in _WORD_RE.findall(text)]
    de = sum(1 for w in words if w in _DE_WORDS)
    en = sum(1 for w in words if w in _EN_WORDS)
    return "de" if de >= DE_MIN_HITS and de >= DE_RATIO * max(en, 1) else "en"


def detect_script_lang(text: str) -> SourceLang:
    """Metnin dilini algılar: `en` | `zh` | `ja` | `de`.

    Kana ≥ 5 karakter ya da harflerin ≥ %3'ü → `ja`; değilse Han harflerin ≥ %15'i → `zh`;
    Latin yazıda Almanca işlev sözcükleri belirgin ağırsa `de`, yoksa `en`.
    """
    kana = len(KANA_RE.findall(text))
    han = len(HAN_RE.findall(text))
    letters = len(_LETTER_RE.findall(text))
    if letters == 0:
        return "en"
    if kana >= KANA_MIN_CHARS or kana / letters >= KANA_MIN_RATIO:
        return "ja"
    if han / letters >= HAN_MIN_RATIO:
        return "zh"
    return detect_latin_lang(text)


def resolve_source_lang(option: str, text: str = "") -> SourceLang:
    """`auto` dışındaki seçeneği olduğu gibi, `auto`yu metinden çözer."""
    if option in SOURCE_LANGS:
        return option  # type: ignore[return-value]
    return detect_script_lang(text)


def _sample_indices(candidates: Sequence[int], limit: int) -> list[int]:
    if len(candidates) <= limit:
        return list(candidates)
    step = len(candidates) / limit
    return [candidates[int(i * step)] for i in range(limit)]


def _scan_sample_page(candidates: Sequence[int]) -> int:
    """Taranmış PDF'te örnek sayfa: birden çok sayfa varsa kapak yerine 2. veya ortadaki."""
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) <= 3:
        return candidates[1]
    return candidates[len(candidates) // 2]


def detect_pdf_source_lang(pdf: Path | str, pages: Sequence[int] | None = None,
                           ocr_engine: OcrEngine | None = None, *,
                           allow_ocr: bool = True) -> SourceLang:
    """PDF'in kaynak dilini algılar (`pages` 0 tabanlı; None → tüm sayfalar).

    Dijital sayfalar (görünmez metin oranı ≤ 0,5): en çok ~10 örnek sayfanın metni.
    Görünür metin yoksa (taranmış PDF): tek örnek sayfa çok dilli OCR ile (PP-OCRv6, LangRec.CH)
    düşük çözünürlükte taranır ve aynı kuralla dil belirlenir.
    """
    import pymupdf

    from .ingestion.ocr_backend import RapidOcrEngine, invisible_text_ratio, page_rgb
    from .progress import Stage, activity

    with pymupdf.open(str(pdf)) as doc:  # type: ignore[no-untyped-call]
        n = doc.page_count
        candidates = [p for p in (pages if pages is not None else range(n)) if 0 <= p < n]
        if not candidates:
            return "en"
        digital = [p for p in candidates if invisible_text_ratio(doc[p]) <= 0.5]
        text = "\n".join(doc[p].get_text() for p in _sample_indices(digital, DETECT_MAX_PAGES))
        if text.strip() and any(_LETTER_RE.match(c) for c in text):
            lang = detect_script_lang(text)
            log.info("kaynak dil algılandı (metin katmanı): %s", lang)
            return lang
        if not allow_ocr and ocr_engine is None:
            return "en"
        sample = _scan_sample_page(candidates)
        activity(Stage.ANALYZE, f"Kaynak dil algılanıyor (sayfa {sample + 1} OCR taraması) …")
        own = ocr_engine is None
        engine = ocr_engine or RapidOcrEngine(source_lang="zh")
        try:
            raw = engine.recognize(page_rgb(doc[sample], DETECT_OCR_DPI), offset_px=(0, 0))
        except RuntimeError as exc:  # OCR kurulu değil: dil algılanamaz, İngilizce varsayılır
            log.warning("kaynak dil OCR ile algılanamadı (%s); en varsayıldı", exc)
            return "en"
        finally:
            if own:
                engine.release()
        lang = detect_script_lang("\n".join(r.text for r in raw))
        log.info("kaynak dil algılandı (OCR, sayfa %d): %s", sample + 1, lang)
        return lang


__all__ = [
    "SOURCE_LANGS", "SOURCE_LANG_OPTIONS", "SourceLang", "SourceLangOption", "cjk_ratio",
    "detect_latin_lang", "detect_pdf_source_lang", "detect_script_lang", "is_cjk_char", "is_cjk_lang", "join_sep", "join_texts", "normalize_cjk_punct",
    "resolve_source_lang", "source_lang_name",
]
