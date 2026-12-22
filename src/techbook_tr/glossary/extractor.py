"""Evrensel otomatik terim madenciliği (0 LLM maliyeti).

Herhangi bir teknik kitabın `DocumentIR`'ından aday terimleri çıkarır:
  1. `INDEX_ENTRY` blokları (dizin): en güvenilir kaynak, sayfa numaraları ayıklanır
  2. `HEADING` / `CAPTION` blokları: başlık ve şekil altı yazılarındaki tamlamalar
  3. Gövde metni: işlev kelimeleriyle bölünmüş 1–3 kelimelik sık tamlamalar
  4. Birimler: sayıdan hemen sonra gelen kısaltmalar (`10 ft`, `5 hp`, `3 lb-ft`)

Adaylar tekil anahtarda birleştirilir (pulley/pulleys → pulley) ve puanlanır.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from enum import StrEnum

from pydantic import Field

from ..domains import ALL_DOMAINS, get_ruleset
from ..languages import is_cjk_lang
from ..schemas import BlockKind, DocumentIR
from ..schemas.geometry import Strict
from .morph import WORD_RE, is_adjective_like, is_common_word, is_generic, is_stopword, singularize


class TermSource(StrEnum):
    INDEX = "index"
    HEADING = "heading"
    CAPTION = "caption"
    BODY = "body"
    UNIT = "unit"
    TABLE = "table"


SOURCE_WEIGHT = {
    TermSource.INDEX: 6.0, TermSource.HEADING: 3.0, TermSource.CAPTION: 2.0,
    TermSource.UNIT: 4.0, TermSource.BODY: 0.0, TermSource.TABLE: 2.5,
}

#: Gövde metninde terim aranan bloklar.
BODY_KINDS = frozenset({
    BlockKind.PARAGRAPH, BlockKind.LIST_ITEM, BlockKind.FOOTNOTE, BlockKind.VERBAL_EQUATION,
    BlockKind.DRAWING_CALLOUT,
})

#: Sayının ardından gelince birim sayılan sözel kısaltmalar (alan profillerindeki birimlere ek).
VERBAL_UNITS = frozenset({
    "ft", "in", "yd", "mi", "lb", "lbs", "oz", "gal", "qt", "pt", "hr", "hrs", "min", "sec",
    "mph", "fpm", "cfm", "gpm", "psi", "psig", "hp", "rpm", "lb-ft", "ft-lb", "ft-lbs", "lb-in",
    "in-lb", "oz-in", "kcmil", "MCM", "AWG", "Btu", "BTU", "cps",
})

_SEGMENT_SPLIT = re.compile(r"[.,;:!?()\[\]{}\"“”/|•·…]+|\s[-–—]\s|\s{3,}")
_PAGE_REFS = re.compile(r"(?:,\s*(?:\d+[a-z]?(?:\s*[-–]\s*\d+[a-z]?)?|[ivxlc]+)\s*)+$", re.IGNORECASE)
_CAPTION_PREFIX = re.compile(
    r"^\s*(?:fig(?:ure)?|table|listing|chart|diagram|photo)\.?\s*[\dA-Z]+(?:[-.–]\d+)*[a-z]?\s*[:.\-–]?\s*",
    re.IGNORECASE,
)
_UNIT_AFTER_NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?\s?(?:-\s?)?([A-Za-z][A-Za-z]*(?:-[A-Za-z]+)?)\b")
_COURTESY = re.compile(r"\(?\b(?:courtesy|photo(?:graph)?\s+by|source)\b.*$", re.IGNORECASE | re.DOTALL)
#: Kelime de olabilen birimler: ardından bir işlev kelimesi geliyorsa birim sayılmaz
#: ("5 in the box" edattır, "10 in wide" birimdir).
AMBIGUOUS_UNITS = frozenset({"in", "min", "pt", "mi", "sec", "A", "m", "s", "t", "g"})
_PERSON = re.compile(r"^[A-Z][a-z'’-]+,\s+[A-Z][a-z]+(?:\s+[A-Z]\.)+\s*(?:,|$)")
_SEE_ALSO = re.compile(r"\b(?:see also|see)\b.*$", re.IGNORECASE)


class TermCandidate(Strict):
    """Bir aday terim: anahtar biçim (tekil), sıklık ve kaynaklar."""

    source: str = Field(min_length=1)
    frequency: int = Field(default=0, ge=0)  # gövde metnindeki geçiş sayısı (tüm çekimler)
    sources: list[TermSource] = []
    variants: list[str] = []  # metinde görülen biçimler (pulley, pulleys)
    first_seen_block: str | None = None
    case_sensitive: bool = False
    score: float = 0.0

    @property
    def n_words(self) -> int:
        return len(self.source.split())


@dataclass
class _Acc:
    surface: Counter[str] = field(default_factory=Counter)
    body: int = 0
    sources: set[TermSource] = field(default_factory=set)
    first_block: str | None = None
    first_order: tuple[int, int] = (10**9, 0)


@dataclass
class ExtractorConfig:
    max_ngram: int = 3
    min_body_freq: int = 2  # gövdeden gelen çok kelimeli adaylar için
    min_unigram_freq: int = 3  # yalnızca gövdeden gelen tek kelimeler için
    max_candidates: int = 400
    domains: tuple[str, ...] = ALL_DOMAINS


class TermExtractor:
    def __init__(self, config: ExtractorConfig | None = None) -> None:
        self.cfg = config or ExtractorConfig()
        self.rules = get_ruleset(tuple(self.cfg.domains))
        self.units = frozenset(self.rules.units) | VERBAL_UNITS

    # --- genel akış ---------------------------------------------------------------------
    def extract(self, ir: DocumentIR) -> list[TermCandidate]:
        if is_cjk_lang(ir.source_lang):
            from .cjk_terms import CjkConfig, extract_cjk_candidates

            return extract_cjk_candidates(  # type: ignore[return-value]
                ir, ir.source_lang, CjkConfig(max_candidates=self.cfg.max_candidates))
        if ir.source_lang == "de":
            # Heuristikler (durak sözcük, çoğul/tamlama) İngilizceye göre; Almanca bileşik
            # sözcüklerde gürültü üretir. Terim tutarlılığı Almanca için elle sözlükle sağlanır.
            return []
        acc: dict[str, _Acc] = defaultdict(_Acc)
        blocks = list(ir.iter_blocks_in_reading_order())
        acronyms = self._acronyms(b.source_text for b in blocks if b.kind in BODY_KINDS)
        for order, b in enumerate(blocks):
            text = b.source_text
            if not text.strip():
                continue
            pos = (order, 0)
            if b.kind is BlockKind.INDEX_ENTRY:
                for term in self._index_terms(text):
                    self._add(acc, self._norm(term.split(), acronyms), term, TermSource.INDEX, b.id, pos)
            elif b.kind is BlockKind.HEADING:
                self._phrases(acc, text, TermSource.HEADING, b.id, pos, acronyms)
            elif b.kind is BlockKind.CAPTION:
                self._phrases(acc, _COURTESY.sub("", _CAPTION_PREFIX.sub("", text)), TermSource.CAPTION, b.id, pos, acronyms)
            elif b.kind in BODY_KINDS:
                self._phrases(acc, text, TermSource.BODY, b.id, pos, acronyms)
                for m in _UNIT_AFTER_NUM.finditer(text):
                    u = m.group(1)
                    nxt = re.match(r"\s+([A-Za-z]+)", text[m.end():])
                    if u in AMBIGUOUS_UNITS and nxt and is_stopword(nxt.group(1)):
                        continue  # "5 in the box": edat
                    if u in self.units:
                        self._add(acc, u, u, TermSource.UNIT, b.id, pos, count_body=False)
        return self._finalize(acc)

    # --- kaynaklar ----------------------------------------------------------------------
    @staticmethod
    def _index_terms(text: str) -> list[str]:
        """"Brush-riding, repulsion-start induction-run motor, 307f" → iki terim."""
        if _PERSON.match(text):
            return []  # "Cox, Richard A., 186": kişi adı
        t = _SEE_ALSO.sub("", text).strip()
        t = _PAGE_REFS.sub("", t).strip(" ,;")
        t = re.sub(r"\(s\)|\(es\)", "", t)
        out = []
        for part in re.split(r"\s*[,;]\s*", t):
            words = WORD_RE.findall(part)
            if not words or len(words) > 4 or (len(words) == 1 and len(words[0]) < 2):
                continue
            while words and (is_stopword(words[0]) or len(words[0]) == 1):
                words = words[1:]
            while words and (is_stopword(words[-1]) or len(words[-1]) == 1):
                words = words[:-1]
            if words and not all(w.isdigit() for w in words):
                out.append(" ".join(words))
        return out

    def _phrases(self, acc: dict[str, _Acc], text: str, src: TermSource, bid: str,
                 pos: tuple[int, int], acronyms: frozenset[str]) -> None:
        for seg in _SEGMENT_SPLIT.split(text):
            tokens = list(_tokens(seg))
            alpha = [t for t in tokens if t and t.isalpha()]
            all_caps = len(alpha) >= 2 and all(
                t.isupper() for t in alpha
            )
            for chunk in _chunks(tokens):
                if src is not TermSource.BODY and len(chunk) <= self.cfg.max_ngram:
                    # başlık/şekil yazısındaki tam tamlama
                    self._add_ngram(acc, chunk, src, bid, pos, acronyms, all_caps)
                for n in range(1, self.cfg.max_ngram + 1):
                    for i in range(len(chunk) - n + 1):
                        gram = chunk[i:i + n]
                        if src is TermSource.BODY or len(chunk) > self.cfg.max_ngram:
                            self._add_ngram(acc, gram, src, bid, pos, acronyms, all_caps)

    def _add_ngram(self, acc: dict[str, _Acc], gram: list[str], src: TermSource, bid: str,
                   pos: tuple[int, int], acronyms: frozenset[str], all_caps: bool) -> None:
        # Şema etiketi gibi duran büyük harfli kodlar (GND, NC) kitapta kısaltma olarak geçmiyorsa
        if any(w.isupper() and w not in acronyms and self.rules.is_label(w) for w in gram):
            return
        if all(is_generic(w) for w in gram):
            return
        if len(gram) > 1 and any(len(w) == 1 for w in gram):
            return  # "control coil M": şema harfi tamlamaya karışmış
        last = gram[-1].lower()
        if last.endswith("ed") and not last.endswith("eed"):
            return  # sıfat-fiil ile biten öbek: "measured", "connected"
        # Büyük harf korunur: kitabın karışık harfli metninde kısaltma olarak geçiyorsa ya da
        # (tamamı büyük harf bir başlıkta değilse) kısa bir kısaltma gibi duruyorsa.
        words = [
            w if w in acronyms or (not all_caps and w.isupper() and 1 < len(w) <= 4) else w.lower()
            for w in gram
        ]
        if len(words) == 1 and (len(words[0]) < 3 and words[0] not in self.units):
            return
        self._add(acc, self._key(words), " ".join(gram), src, bid, pos)

    # --- yardımcılar --------------------------------------------------------------------
    @staticmethod
    def _key(words: list[str]) -> str:
        w = list(words)
        w[-1] = singularize(w[-1])
        return " ".join(w)

    def _norm(self, words: list[str], acronyms: frozenset[str]) -> str:
        return self._key([w if w in acronyms or (w.isupper() and len(w) > 1) else w.lower() for w in words])

    @staticmethod
    def _add(acc: dict[str, _Acc], key: str, surface: str, src: TermSource, bid: str,
             pos: tuple[int, int], count_body: bool = True) -> None:
        a = acc[key]
        a.surface[surface] += 1
        a.sources.add(src)
        if src is TermSource.BODY and count_body:
            a.body += 1
        if pos < a.first_order:
            a.first_order, a.first_block = pos, bid

    @staticmethod
    def _acronyms(texts: object) -> frozenset[str]:
        """Karışık harfli metinde büyük harfle yazılan kısaltmalar (DC, CEMF, PLC)."""
        found: Counter[str] = Counter()
        for t in texts:  # type: ignore[attr-defined]
            tokens = WORD_RE.findall(t)
            if sum(1 for x in tokens if x.islower()) < 2:
                continue  # tamamı büyük harf satır: kısaltma kanıtı değil
            for x in tokens:
                base = x[:-1] if len(x) > 2 and x.endswith("s") and x[:-1].isupper() else x
                if base.isupper() and 2 <= len(base) <= 6 and base.isalpha():
                    found[base] += 1
        return frozenset(found)

    def _finalize(self, acc: dict[str, _Acc]) -> list[TermCandidate]:
        cfg = self.cfg
        kept: dict[str, _Acc] = {}
        for key, a in acc.items():
            n = len(key.split())
            strong = a.sources - {TermSource.BODY}
            unit = TermSource.UNIT in a.sources
            if n == 1 and not unit and (is_generic(key) or is_adjective_like(key)
                                         or is_common_word(key)):
                continue
            if (n == 1 and not unit and key.endswith("ing") and a.body < cfg.min_unigram_freq
                    and TermSource.INDEX not in a.sources):
                continue  # "starting", "disconnecting": isim-fiil, tek başına zayıf aday
            if n == 1 and strong_only_caption(a):
                continue  # yalnızca şekil yazısında, gövdede hiç geçmeyen tek kelime
            if strong or n == 1 and a.body >= cfg.min_unigram_freq and len(key) >= 4 or n > 1 and a.body >= cfg.min_body_freq:
                kept[key] = a
        # Yalnızca gövdeden gelen ve her geçişi daha uzun bir adayın içinde kalan tamlamayı at
        for key in list(kept):
            a = kept[key]
            if a.sources != {TermSource.BODY}:
                continue
            pad = f" {key} "
            if any(o != key and f" {o} ".find(pad) >= 0 and kept[o].body >= a.body for o in kept):
                del kept[key]
        out = []
        for key, a in kept.items():
            score = a.body + sum(SOURCE_WEIGHT[s] for s in a.sources) + 0.5 * (len(key.split()) - 1)
            out.append(TermCandidate(
                source=key,
                frequency=a.body,
                sources=sorted(a.sources),
                variants=sorted(a.surface)[:8],
                first_seen_block=a.first_block,
                case_sensitive=key != key.lower() or TermSource.UNIT in a.sources,
                score=round(score, 2),
            ))
        out.sort(key=lambda c: (-c.score, c.source.casefold(), c.source))
        return out[: cfg.max_candidates]


def strong_only_caption(a: _Acc) -> bool:
    return a.body == 0 and a.sources <= {TermSource.CAPTION, TermSource.BODY}


def _tokens(seg: str):  # type: ignore[no-untyped-def]
    """Kelimeler; sayı veya sembol tamlamayı böler (None ile işaretlenir)."""
    pos = 0
    for m in WORD_RE.finditer(seg):
        between = seg[pos:m.start()]
        if between.strip():
            yield None
        tok = re.sub(r"['’]s$", "", m.group(0))
        yield tok
        pos = m.end()


def _chunks(tokens: list[str | None]) -> list[list[str]]:
    """İşlev kelimeleri, sayılar ve semboller arasında kalan kelime dizileri."""
    out: list[list[str]] = []
    cur: list[str] = []
    for t in tokens:
        if t is None or is_stopword(t) or any(ch.isdigit() for ch in t) and not t.isalpha():
            if cur:
                out.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        out.append(cur)
    return out


def extract_candidates(ir: DocumentIR, domains: tuple[str, ...] | list[str] | None = None,
                       **kw: int) -> list[TermCandidate]:
    cfg = ExtractorConfig(domains=tuple(domains or ALL_DOMAINS), **kw)
    return TermExtractor(cfg).extract(ir)
