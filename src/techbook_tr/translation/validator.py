"""Çeviri doğrulaması (bütünlük + sözlük), onarım talimatları ve `needs_review.json`.

- Bütünlük: `IntegrityValidator` (yer tutucular, <b>/<i>, yer tutucu dışı sayılar).
- Sözlük: birimde geçen FIXED/GLOSS_FIRST terimin Türkçe karşılığı çeviride bulunmalı.
  Türkçe ekler ve sert ünsüz yumuşaması (kasnak → kasnağı) kabul edilir.
- Onarım talimatları İngilizce ve olumlu kurallardır (prompt kuralı).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ..abbreviations import mask_abbreviations
from ..fsutil import atomic_write_text
from ..languages import cjk_ratio, is_cjk_lang
from ..protection.integrity import IntegrityReport, IntegrityValidator
from ..protection.masker import is_all_caps
from ..schemas.glossary import GlossaryEntry, TermOrigin, TermPolicy
from ..schemas.review import ReviewDecision, ReviewFile, ReviewItem
from ..schemas.translation import PLACEHOLDER_RE, STYLE_TAG_RE, TranslationUnit

_SOFTEN = {"p": "pb", "ç": "çc", "t": "td", "k": "kğg", "g": "gğ"}
#: İyelikte yumuşamış son ünsüz → olası sert/yumuşak biçimler ("yükselteci" → yükselteç/-ler)
_HARDEN = {"c": "çc", "b": "pb", "d": "td", "ğ": "kğg"}
#: Kaynakta bulunmayan CJK / Kiril karakterleri (model sızıntısı: 大批, 励磁, "обмотка")
FOREIGN_SCRIPT_RE = re.compile("[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff]+")


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def fold_i(s: str) -> str:
    """ı/i ayrımını kaldırır: büyük harf çıktıda model ASCII 'I' yazabilir ('LIBRE')."""
    return s.replace("ı", "i")


def target_pattern(target: str, fold: bool = False) -> re.Pattern[str]:
    """Türkçe karşılık için ek, yumuşama ve iyelik-çoğul ("çubuğu" ↔ "çubukları") destekli desen."""
    alts = []
    vowels = "ıiuü"
    for option in (o.strip() for o in target.split("/")):
        low = tr_lower(option)
        words = (fold_i(low) if fold else low).split()
        if not words:
            continue
        last = words[-1]
        last_alts = [
            (re.escape(last[:-1]) + f"[{_SOFTEN[last[-1]]}]")
            if last[-1] in _SOFTEN and len(last) > 2
            else re.escape(last)
        ]
        # Türkçe 3. tekil iyelik eki çoğulda -lar/-ler ile yer değiştirir:
        # "rotor çubuğu" → "rotor çubukları", "servo yükselteci" → "servo yükselteçleri",
        # "ferrit mıknatısı" → "ferrit mıknatıslar", "DC motoru" → "DC motorları"
        if len(last) >= 5 and last[-1] in vowels:
            stem = last[:-1]
            if stem[-1] in _HARDEN:
                last_alts.append(re.escape(stem[:-1]) + f"[{_HARDEN[stem[-1]]}]" + r"l[ae]r")
            elif stem[-1] not in "aeıioöuü":
                last_alts.append(re.escape(stem) + r"l[ae]r")
            if last[-2] == "s" and len(last) >= 6:
                last_alts.append(re.escape(last[:-2]) + r"l[ae]r")
        # Ünlü düşmesi: ağız→ağzı, devir→devri, şekil→şekli, hacim→hacmi, kısım→kısmı
        if len(last) >= 4 and last[-2] in vowels and last[-1] not in "aeıioöuü" \
                and last[-3] not in "aeıioöuü":
            last_alts.append(re.escape(last[:-2] + last[-1]) + r"[ıiuüae]")
        tail = last_alts[0] if len(last_alts) == 1 else f"(?:{'|'.join(last_alts)})"
        alts.append(r"\s+".join([*(re.escape(w) for w in words[:-1]), tail]))
    if not alts:
        return re.compile(r"(?!)")
    return re.compile(rf"(?<!\w)(?:{'|'.join(alts)})\w*")


def _plain(masked: str) -> str:
    return tr_lower(STYLE_TAG_RE.sub("", PLACEHOLDER_RE.sub(" ", masked)))


def is_soft_term(e: GlossaryEntry) -> bool:
    """Kilitsiz otomatik (LLM çıkarımı) terim: prompt'a rehber olur, doğrulamada zorunlu değildir."""
    return e.origin is TermOrigin.EXTRACTED and not e.locked


def term_violations(masked_translation: str, terms: Iterable[GlossaryEntry], *,
                    fold: bool = False, only_locked: bool = False) -> list[GlossaryEntry]:
    """`fold`: kaynak tamamen büyük harfse I/İ ayrımı yok sayılır.

    `only_locked`: kilitsiz otomatik terimler (`is_soft_term`) zorunlu sayılmaz.
    """
    text = _plain(masked_translation)
    if fold:
        text = fold_i(text)
    out = []
    for e in terms:
        if only_locked and is_soft_term(e):
            continue
        want = e.source if e.policy is TermPolicy.KEEP else (e.target or "")
        if not want:
            continue
        if e.policy is TermPolicy.KEEP and not fold:
            # KEEP kısaltmaları (API, SPI, IGBT) Türkçe I→ı katlamasından etkilenmesin
            keep_hay = STYLE_TAG_RE.sub("", PLACEHOLDER_RE.sub(" ", masked_translation))
            flags = 0 if e.case_sensitive else re.IGNORECASE
            # Kısaltmalar Türkçe ek alabilir: IGBT'ler, IGBTler, PLC'nin, PLClerin
            acr = any(ch.isupper() or ch.isdigit() for ch in want)
            suffix = r"(?:['’]?[a-zçğıöşü]{1,6})?" if acr else ""
            if not re.search(rf"(?<!\w){re.escape(want)}{suffix}(?!\w)", keep_hay, flags):
                out.append(e)
            continue
        if not target_pattern(want, fold).search(text):
            out.append(e)
    return out


#: Uzunluk oranı kapısı (ör. 0.19: cümle yutma, 3.17: komşu blok kopyalama)
LONG_SOURCE_CHARS = 60
LONG_MIN_RATIO = 0.45
LONG_MAX_RATIO = 1.9
SHORT_MAX_RATIO = 2.5
#: Kısa kaynakta oran ancak bu kadar karakter fazlalıkla anlamlı ("A" → "bir" sayılmaz)
SHORT_MIN_EXCESS = 25
#: Bundan kısa etiket/kısaltma kaynaklar ("CEMF" → "zıt elektromotor kuvvet") oran kapısı dışı
SHORT_MIN_SOURCE = 20
#: Etiket kaynağının çevirisi bu kadar uzunsa (ve oran bunu aşıyorsa) başka bloğun metnidir
LABEL_RUNAWAY_CHARS = 60
LABEL_RUNAWAY_RATIO = 4.0


#: Cümle kaybı: oran bunun altındayken çeviride kaynaktan az cümle varsa "short"
#: (ör. 0.555 oranla ilk cümle kaybolur, tek başına 0.45 kapısı yakalamaz)
SENTENCE_LOSS_RATIO = 0.7
_SENT_END = re.compile(r"[.!?:;](?=\s+\S|\s*$)")
#: CJK cümle sonu işaretleri boşluksuz da sayılır (Çince/Japonca cümleler bitişik akar)
_CJK_SENT_END = re.compile(r"[。！？；：]")

#: Kaynak CJK ağırlıklıysa uzunluk kapısı: Türkçe karakter sayısı CJK'nın 2-6 katıdır
CJK_LONG_SOURCE_CHARS = 25
CJK_MIN_RATIO = 1.1
CJK_MAX_RATIO = 6.5
CJK_SHORT_MAX_RATIO = 8.5
CJK_SHORT_MIN_SOURCE = 10
CJK_SHORT_MIN_EXCESS = 40
#: Metnin CJK sayılması için harf oranı eşiği
CJK_SOURCE_RATIO = 0.3


def sentence_count(text: str, lang: str | None = None) -> int:
    """Cümle sonu sayısı (. ! ? : ; ve 。！？；：); "1.5" ondalıkları ve kısaltmalar sayılmaz."""
    t = mask_abbreviations(text.strip(), lang)
    return len(_SENT_END.findall(t)) + len(_CJK_SENT_END.findall(t))


def is_cjk_source(text: str, source_lang: str | None = None) -> bool:
    """Kaynak CJK ağırlıklı mı: dil zh/ja ise ya da metindeki CJK harf oranı yüksekse."""
    ratio = cjk_ratio(text)
    # zh/ja kitapta Latin harfli parça (pinyin üst bilgi, model kodu) CJK sayılmaz
    return ratio >= CJK_SOURCE_RATIO or (is_cjk_lang(source_lang) and ratio > 0)


def _visible(masked: str) -> str:
    return " ".join(STYLE_TAG_RE.sub("", masked).split())


def _visible_no_ph(masked: str) -> str:
    """Yer tutucu token uzunluklarını dışlayarak gerçek görünür metni döndürür."""
    return " ".join(PLACEHOLDER_RE.sub("", STYLE_TAG_RE.sub("", masked)).split())


ECHO_MIN_WORDS = 4  # daha kısa metin (etiket, özel ad) olduğu gibi kalabilir


def _norm_words(text: str) -> str:
    plain = re.sub(r"</?[bi]>", " ", text)
    return " ".join(re.sub(r"[^\w]+", " ", plain.casefold()).split())


def _is_echo(src: str, dst: str) -> bool:
    """Model kaynağı çevirmeden aynen (yalnız büyük/küçük harf, etiket farkıyla) geri verdi mi.

    Yalnızca ≥3 harfli en az 4 sözcüğü olan metinler sayılır (özel ad, kod, kısaltma kalıpları
    olduğu gibi kalabilir).
    """
    if len(re.findall(r"[^\W\d_]{3,}", src)) < ECHO_MIN_WORDS:
        return False
    a, b = _norm_words(src), _norm_words(dst)
    return a == b


def length_issue(masked_source: str, masked_translation: str, source_lang: str | None = None
                 ) -> str | None:
    """'short' (cümle yutma), 'long' (komşu blok kopyalama) ya da None.

    CJK kaynakta eşikler CJK→TR karakter genişlemesine göre ayarlanır; yer tutucu uzunlukları
    (<UNIT_001>, <REF_001>) oran hesabını çarpıtmaz.
    """
    src, dst = _visible_no_ph(masked_source), _visible_no_ph(masked_translation)
    if not src or not dst:
        return None
    if not is_cjk_lang(source_lang) and _is_echo(src, dst):
        return "same"
    ratio = len(dst) / len(src)
    src_cjk = cjk_ratio(src)
    if src_cjk >= CJK_SOURCE_RATIO or (is_cjk_lang(source_lang) and src_cjk >= 0.15):
        if len(src) >= CJK_LONG_SOURCE_CHARS:
            if ratio < CJK_MIN_RATIO:
                return "short"
            # Etiket/tanım listelerinde (A：B。C：D。) Türkçe daha az cümle kurar: yalnızca
            # cümlelerin yarıdan fazlası kaybolduysa "short"
            if ratio < SENTENCE_LOSS_RATIO * 2 and sentence_count(src, source_lang) >= 3 \
                    and sentence_count(dst) * 2 < sentence_count(src, source_lang):
                return "short"
            return "long" if ratio > CJK_MAX_RATIO else None
        if len(src) >= CJK_SHORT_MIN_SOURCE and ratio > CJK_SHORT_MAX_RATIO \
                and len(dst) - len(src) >= CJK_SHORT_MIN_EXCESS:
            return "long"
        return None
    if len(src) >= LONG_SOURCE_CHARS:
        if ratio < LONG_MIN_RATIO:
            return "short"
        if ratio < SENTENCE_LOSS_RATIO and sentence_count(src, source_lang) >= 2 \
                and sentence_count(dst) < sentence_count(src, source_lang):
            return "short"
        if ratio > LONG_MAX_RATIO:
            return "long"
        return None
    if len(src) >= SHORT_MIN_SOURCE and ratio > SHORT_MAX_RATIO \
            and len(dst) - len(src) >= SHORT_MIN_EXCESS:
        return "long"
    # Kısa etiket ("Hauptgruppe 2") komşu paragrafın çevirisini almış: etiket bir cümleye dönüşmez
    if len(src) < SHORT_MIN_SOURCE and len(dst) >= LABEL_RUNAWAY_CHARS and ratio > LABEL_RUNAWAY_RATIO:
        return "long"
    return None


#: Türkçe metinde her zaman geçerli Latin harfler (â î û Türkçe uzatma işaretleridir)
_TURKISH_LETTERS = frozenset("abcçdefgğhıijklmnoöprsştuüvyzwxqâîûABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZWXQÂÎÛ")


def stray_char_issues(unit: TranslationUnit, text: str) -> list[str]:
    """Çeviride asla olmaması gereken karakterler: U+FFFD, kontrol baytı ve Türkçe/kaynak/Yunan
    dışı harfler (`ə`, `ő` …). Kaynakta geçen harfler (özel adlar) kabul edilir."""
    src = set(unit.source_text)
    out: list[str] = []
    for ch in PLACEHOLDER_RE.sub(" ", text):
        bad = ch == "\ufffd" or (ord(ch) < 32 and ch not in "\t\n\r")
        if not bad and ch.isalpha() and ch not in _TURKISH_LETTERS and ch not in src:
            cp = ord(ch)
            greek = 0x370 <= cp <= 0x3FF or 0x1F00 <= cp <= 0x1FFF
            bad = not greek and unicodedata.name(ch, "").startswith("LATIN")
        if bad and ch not in out:
            out.append(ch)
    return out


def foreign_script_issues(unit: TranslationUnit, masked_translation: str,
                          terms: Iterable[GlossaryEntry] = (), source_lang: str | None = None
                          ) -> list[str]:
    """Türkçe çeviride kalan CJK/Kiril parçaları.

    İngilizce kaynakta kaynakta da geçen parçalar (alıntı) kabul edilir. CJK kaynakta (zh/ja ya da
    CJK ağırlıklı metin) çevrilmeden kalan her CJK/Kiril parça hatadır; yalnızca KEEP
    politikalı sözlük terimleri ile yer tutucular içindeki parçalar kabul edilir.
    """
    stray = stray_char_issues(unit, masked_translation)
    text = masked_translation
    for e in terms:
        if e.policy is TermPolicy.KEEP and FOREIGN_SCRIPT_RE.search(e.source):
            text = text.replace(e.source, " ")
    found = list(dict.fromkeys(FOREIGN_SCRIPT_RE.findall(PLACEHOLDER_RE.sub(" ", text))))
    if is_cjk_source(unit.source_text, source_lang):
        return [*stray, *found]
    src_foreign = set(FOREIGN_SCRIPT_RE.findall(unit.source_text))
    found = [w for w in found if w not in src_foreign]
    return [*stray, *found, *source_leak_words(unit, masked_translation, terms, source_lang)]


#: Büyük harfle başlayan her ismin özel ad olmadığı kaynak diller (Almanca isimler büyük yazılır)
_CAPITALISED_NOUN_LANGS = frozenset({"de", "lb"})
#: Kaynak İngilizce değilken Türkçe çıktıya sızan yaygın İngilizce sözcükler
EN_LEAK_WORDS = frozenset(
    "the and with from which that this are for ready iron steel forming bending tensile stress "
    "strain workpiece heat cold hot rolling drawing forging pressing shaft gear load flow curve "
    "speed rate".split())
_GERMAN_ORTHOGRAPHY = re.compile(r"ß|sch|tz|ck")
_WORD_RE = re.compile(r"[^\W\d_]{3,}")
#: Çevrilmeyen kişi/yöntem adları (kaçak sayılmaz)
EPONYMS = frozenset(
    "mannesmann pilger mohr tresca ludwik reihle hooke mises poisson young brinell vickers rockwell "
    "charpy hall petch bauschinger müller hencky prandtl reuss siebel schmid nadai swift voce "
    "hollomon johnson cook zener".split())
_PERSON_RE = re.compile(r"\b(?:[A-ZÄÖÜ]\.\s?-?)+\s*([A-ZÄÖÜ][^\W\d_]+)")
LEAK_MIN_LETTERS = 6


def _is_insertion_of(garbled: str, src: str) -> bool:
    """`garbled`, `src` içine bir parça eklenmiş hâl mi ('Zugdruckumformen' → '…formyformen')."""
    if len(src) < 8 or not 1 <= len(garbled) - len(src) <= 6:
        return False
    return any(garbled.startswith(src[:i]) and garbled.endswith(src[i:])
               for i in range(3, len(src) - 2))


def source_leak_words(unit: TranslationUnit, masked_translation: str,
                      terms: Iterable[GlossaryEntry] = (), source_lang: str | None = None
                      ) -> list[str]:
    """Türkçe çeviride kalan kaynak dil sözcükleri (çevrilmeden kalan ya da bozulmuş).

    - Kaynakta da geçen ≥6 harfli sözcük: kısa etiketlerde (≤3 sözcük) ya da çevirinin yarıdan
      fazlası kaynakla aynıysa sızıntıdır (tek kelimelik başlık, tablo hücresi, aynen kalan paragraf).
    - Kaynak sözcüğüne parça eklenerek uydurulmuş birleşik sözcük ('Zugdruckumformyformen').
    - Kaynak İngilizce değilse çıktıda kalan yaygın İngilizce sözcükler ('ready', 'Iron').
    KEEP politikalı terimler, tamamen büyük harfli kısaltmalar ve rakam içeren parçalar sızıntı sayılmaz.
    """
    lang = (source_lang or "").lower().split("-")[0]
    if lang == "tr":
        return []
    keep: set[str] = set()
    for e in terms:
        if e.policy is TermPolicy.KEEP:
            keep.update(w.casefold() for w in _WORD_RE.findall(e.source))
    # "H.-G. Müller", "A. Reiche": baş harfin ardından gelen soyadı özel addır, çevrilmez
    keep.update(m.group(1).casefold() for m in _PERSON_RE.finditer(unit.source_text))
    keep.update(EPONYMS)
    src_tokens = {w.casefold() for w in _WORD_RE.findall(_plain_keep_case(unit.masked_text))}
    dst_words = _WORD_RE.findall(_plain_keep_case(masked_translation))
    caps_ok = lang in _CAPITALISED_NOUN_LANGS or not lang
    out: list[str] = []
    n_words = sum(1 for w in dst_words if len(w) >= 4)
    cands = []
    prev_cand: str | None = None
    for w in dst_words:
        low = w.casefold()
        qualifies = (len(w) >= LEAK_MIN_LETTERS and low in src_tokens and low not in keep
                     and not w.isupper() and (caps_ok or not w[0].isupper()))
        if qualifies and prev_cand is not None and lang != "en":
            out.extend(x for x in (prev_cand, w) if x not in out)  # art arda iki kaynak sözcüğü
        prev_cand = w if qualifies else None
        if lang == "de" and len(w) >= 5 and low not in keep and _GERMAN_ORTHOGRAPHY.search(low):
            out.append(w)  # ß / sch / tz / ck: Türkçe yazımında bulunmayan Almanca örüntüler
    for w in dst_words:
        low = w.casefold()
        if low in keep or w.isupper():
            continue
        if len(w) >= LEAK_MIN_LETTERS and low in src_tokens and (caps_ok or not w[0].isupper()):
            cands.append(w)
        elif len(w) >= LEAK_MIN_LETTERS + 2 and low not in src_tokens and any(
                _is_insertion_of(low, t) for t in src_tokens if len(t) >= 8):
            out.append(w)
        elif lang and lang != "en" and low in EN_LEAK_WORDS:
            out.append(w)
    if lang == "de":
        out += german_residue(unit, masked_translation, keep)
    # İngilizce kaynakta Türkçe ile aynı yazılan sözcük çoktur (analog, transistor): kaynakla
    # aynı kalma denetimi orada mevcut `_is_echo` kapısına bırakılır, bu kural diğer dillerde çalışır
    if cands and lang != "en" and (n_words <= 3 or len(cands) >= 3 and len(cands) * 2 >= n_words):
        out = [*cands, *out]
    return list(dict.fromkeys(out))


#: Türkçede bulunmayan Almanca işlev sözcükleri: çıktıda kalmışsa çeviri yarım kalmıştır
_DE_FUNCTION_WORDS = frozenset(
    "die der das den dem des ein eine einer einem einen und oder mit von für bei zum zur nicht "
    "auch wird werden sind sich wenn dass".split())
#: Almanca türetme son ekleri → Türkçe karşılık ekleri (nahtlos → nahtsız melezi)
_DE_SUFFIXES = ("los", "frei", "bar", "ig", "lich", "haft", "förmig", "artig", "mäßig", "weise", "arm", "reich")
_TR_SUFFIXES = ("sız", "siz", "suz", "süz", "lı", "li", "lu", "lü", "lık", "lik", "luk", "lük", "sal", "sel", "ca", "ce")


def german_residue(unit: TranslationUnit, masked_translation: str, keep: set[str]) -> list[str]:
    """Almanca işlev sözcükleri ("die Fließspannungen"), Almanca kök + Türkçe ek melezleri
    ("nahtsız" = nahtlos + -sız) ve çevrilmemiş Almanca kısaltmalar ("u. a.")."""
    from ..abbreviations import leaked_abbreviations

    plain = _plain_keep_case(masked_translation)
    src_words = {w.casefold() for w in re.findall(r"[^\W\d_]{4,}", _plain_keep_case(unit.masked_text))}
    # Kesme işaretinden sonraki sözcük Türkçe ektir ("φ'den", "Mohr’a"), Almanca işlev sözcüğü değildir
    out = [m.group(0) for m in re.finditer(r"(?<![\w'’])[^\W\d_]+", plain)
           if m.group(0).casefold() in _DE_FUNCTION_WORDS and m.group(0).casefold() not in keep]
    for w in re.findall(r"[^\W\d_]{6,}", plain):
        low = w.casefold()
        if low in src_words or low in keep:
            continue
        for ts in _TR_SUFFIXES:
            stem = low[: -len(ts)] if low.endswith(ts) else ""
            if len(stem) >= 4 and any(src.startswith(stem) and any(src[len(stem):].startswith(g) and len(src) - len(stem) <= len(g) + 3
                                                                   for g in _DE_SUFFIXES)
                                      for src in src_words):
                out.append(w)
                break
    out += leaked_abbreviations(plain, "de")
    return out


def _plain_keep_case(masked: str) -> str:
    return STYLE_TAG_RE.sub(" ", PLACEHOLDER_RE.sub(" ", masked))


@dataclass
class ValidationReport:
    integrity: IntegrityReport
    term_violations: list[GlossaryEntry] = field(default_factory=list)
    length: str | None = None  # 'short' | 'long' | 'same'
    length_ratio: float = 1.0
    foreign_script: list[str] = field(default_factory=list)  # kaynakta olmayan CJK/Kiril parçaları

    @property
    def ok(self) -> bool:
        return (self.integrity.ok and not self.term_violations and self.length is None
                and not self.foreign_script)

    @property
    def errors(self) -> list[str]:
        out = [*self.integrity.errors,
               *(f"terim: {e.source} → {e.target or e.source}" for e in self.term_violations)]
        if self.foreign_script:
            out.append("yabancı yazı: " + ", ".join(self.foreign_script))
        if self.length is not None:
            what = {"short": "çeviri çok kısa", "same": "çeviri kaynakla aynı (çevrilmemiş)"
                    }.get(self.length, "çeviri çok uzun")
            out.append(f"uzunluk: {what} (oran {self.length_ratio:.2f})")
        return out

    def repair_instructions(self) -> list[str]:
        """Onarım prompt'u için olumlu, hedefli talimatlar."""
        rep, fixes = self.integrity, []
        if rep.empty:
            fixes.append("Provide a complete Turkish translation of the whole source block.")
        for tok in rep.missing_placeholders:
            fixes.append(f"Include the token {tok} exactly as written, at the place its meaning "
                         "belongs, as many times as it appears in the source block.")
        if rep.extra_placeholders:
            fixes.append("Use exactly the tokens of the source block, each as many times as in the "
                         "source.")
        if not rep.style_tags_ok:
            fixes.append("Pair every <b> with </b> and every <i> with </i>, matching the source "
                         "emphasis.")
        for n, miss in Counter(rep.missing_numbers).items():
            total = rep.source_number_counts.get(n, miss)
            if total > 1:
                fixes.append(f"Include the number {n} with the same digits so that it appears "
                             f"{total} times in total, as in the source block.")
            else:
                fixes.append(f"Include the number {n} from the source with the same digits.")
        for e in self.term_violations:
            want = e.source if e.policy is TermPolicy.KEEP else e.target
            fixes.append(f"Translate the term '{e.source}' as '{want}' (Turkish suffixes allowed).")
        if self.foreign_script:
            fixes.append("Write all words in Turkish Latin script. Replace "
                         + ", ".join(f"'{w}'" for w in self.foreign_script)
                         + " with the Turkish equivalent of each word.")
        if self.length == "same":
            fixes.append("Write the whole source block in Turkish. Every sentence of the answer "
                         "is Turkish text that carries the meaning of the source sentence.")
        elif self.length == "short":
            fixes.append("Translate every sentence of the source block completely, from its first "
                         "word to its last word, so the translation carries the full meaning of "
                         "the whole source block.")
        elif self.length == "long":
            fixes.append("Translate exactly the text of this source block, from its first word to "
                         "its last word. The translation ends where the source block ends, even "
                         "when the source block ends in the middle of a sentence.")
        return fixes


class TranslationValidator:
    def __init__(self, integrity: IntegrityValidator | None = None, *,
                 strict_only_locked: bool = False, source_lang: str | None = None) -> None:
        self.integrity = integrity or IntegrityValidator()
        self.source_lang = source_lang
        #: True: yalnızca kilitli (tohum/insan onaylı) terimler zorunlu terim hatası üretir
        self.strict_only_locked = strict_only_locked

    def check(self, unit: TranslationUnit, masked_translation: str,
              terms: Iterable[GlossaryEntry] = ()) -> ValidationReport:
        rep = ValidationReport(self.integrity.check(unit, masked_translation))
        if not rep.integrity.empty:
            rep.term_violations = term_violations(masked_translation, terms,
                                                  fold=is_all_caps(unit.masked_text),
                                                  only_locked=self.strict_only_locked)
            rep.foreign_script = foreign_script_issues(unit, masked_translation, terms,
                                                       self.source_lang)
            rep.length = length_issue(unit.masked_text, masked_translation, self.source_lang)
            rep.length_ratio = len(_visible(masked_translation)) / max(1, len(_visible(unit.masked_text)))
        return rep


# ---------------------------------------------------------------- needs_review.json


def page_of(block_id: str) -> int:
    m = re.match(r"^p(\d{4})-", block_id)
    return int(m.group(1)) if m else 0


def write_needs_review(path: Path, items: list[ReviewItem], document_sha256: str,
                       previous: ReviewFile | None = None) -> ReviewFile:
    """Yeni inceleme maddelerini yazar; önceki dosyada karar verilmiş maddeler korunur."""
    new_ids = {i.unit_id for i in items}
    kept = [i for i in (previous.items if previous else [])
            if i.decision is not ReviewDecision.PENDING and i.unit_id not in new_ids]
    rf = ReviewFile(document_sha256=document_sha256, created_at=datetime.now(UTC),
                    items=[*kept, *items])
    atomic_write_text(path, rf.model_dump_json(indent=2))
    return rf


def load_needs_review(path: Path) -> ReviewFile:
    return ReviewFile.model_validate_json(path.read_text(encoding="utf-8"))


__all__ = [
    "FOREIGN_SCRIPT_RE",
    "TranslationValidator",
    "ValidationReport",
    "fold_i",
    "foreign_script_issues",
    "source_leak_words",
    "is_cjk_source",
    "is_soft_term",
    "length_issue",
    "load_needs_review",
    "page_of",
    "target_pattern",
    "term_violations",
    "tr_lower",
    "write_needs_review",
]
