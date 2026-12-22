"""Akıllı eşleştirici: her `TranslationBatch` içine yalnızca o pakette geçen terimler girer.

- Kelime sınırı (`(?<!\\w)` / `(?!\\w)`) duyarlı: "shaft" terimi "shafting" içinde eşleşmez.
- Basit İngilizce çoğul: pulley/pulleys, shaft/shafts, battery/batteries, switch/switches.
- En uzun eşleşme kazanır: "field winding" varken aynı yerdeki "winding" ayrıca sayılmaz.
- Yer tutucular (<UNIT_001>) ve stil etiketleri (<b>) eşleşmeye katılmaz.
"""

from __future__ import annotations

import re

from ..languages import CJK_LETTER_RE
from ..schemas.glossary import Glossary, GlossaryEntry, TermPolicy
from ..schemas.translation import PLACEHOLDER_RE, STYLE_TAG_RE, TranslationBatch
from .morph import plural_variants


# U+30FB (・) ayraçtır, sözcük içi sayılmaz
_KATAKANA = "\u30a1-\u30fa\u30fc-\u30fe"
_PURE_KATAKANA_RE = re.compile(rf"^[{_KATAKANA}]+$")


def _term_pattern(e: GlossaryEntry) -> str:
    if CJK_LETTER_RE.search(e.source):
        # CJK terimde sözcük sınırı ve çoğul eki yoktur: metin boşluksuz akar.
        # Saf Katakana terim, daha uzun bir Katakana sözcüğün parçası olamaz (ダイ ≠ ダイレクト).
        if _PURE_KATAKANA_RE.match(e.source):
            return rf"(?<![{_KATAKANA}]){re.escape(e.source)}(?![{_KATAKANA}])"
        return re.escape(e.source)
    words = e.source.split()
    if not words:
        return r"(?!)"
    head = r"\s+".join(re.escape(w) for w in words[:-1])
    last = "|".join(re.escape(v) for v in sorted(plural_variants(words[-1]), key=len, reverse=True))
    body = f"(?:{last})" if not head else rf"{head}\s+(?:{last})"
    # \b yerine (?<!\w)/(?!\w): "back-e.m.f." gibi noktayla biten terimler boşluktan önce de eşleşir
    return rf"(?<!\w){body}(?!\w)"


class TermMatcher:
    def __init__(self, glossary: Glossary, *, include_keep: bool = True) -> None:
        self.entries = [e for e in glossary.entries if include_keep or e.policy is not TermPolicy.KEEP]
        self._compiled = [
            (e, re.compile(_term_pattern(e), 0 if e.case_sensitive else re.IGNORECASE))
            for e in self.entries
        ]

    def find(self, text: str) -> list[GlossaryEntry]:
        """Metinde geçen terimler, ilk geçiş sırasına göre (en uzun eşleşme önceliği)."""
        # Stil etiketleri boş dizgeyle kaldırılır (<b>冷挤压</b>工艺 bölünmez), yer tutucular boşlukla
        clean = PLACEHOLDER_RE.sub(lambda m: " " * len(m.group(0)), STYLE_TAG_RE.sub("", text))
        spans: list[tuple[int, int, GlossaryEntry]] = []
        for e, rx in self._compiled:
            spans.extend((m.start(), m.end(), e) for m in rx.finditer(clean))
        spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
        taken: list[tuple[int, int]] = []
        seen: dict[str, GlossaryEntry] = {}
        for a, b, e in spans:
            if any(a < y and x < b for x, y in taken):
                continue  # daha uzun bir terimin içinde
            taken.append((a, b))
            seen.setdefault(e.key(), e)
        return list(seen.values())

    def inject(self, batch: TranslationBatch) -> TranslationBatch:
        """Her birimin `active_terms` alanını doldurur (birimde geçen terim kaynakları)."""
        units = [u.model_copy(update={"active_terms": [e.source for e in self.find(u.masked_text)]})
                 for u in batch.units]
        return batch.model_copy(update={"units": units})

    def batch_terms(self, batch: TranslationBatch) -> list[GlossaryEntry]:
        """Paketin tamamında geçen terimler (her birim ayrı taranır: sınır ötesi çakışma olmaz)."""
        seen: dict[str, GlossaryEntry] = {}
        for u in batch.units:
            for e in self.find(u.masked_text):
                seen.setdefault(e.key(), e)
        return list(seen.values())


def format_terms_for_prompt(entries: list[GlossaryEntry]) -> str:
    """Prompt için olumlu, net satırlar: "armature → endüvi", "ft → ft (aynen)"."""
    lines = []
    for e in entries:
        if e.policy is TermPolicy.KEEP:
            lines.append(f"{e.source} → {e.source} (aynen)")
        elif e.policy is TermPolicy.GLOSS_FIRST:
            lines.append(f"{e.source} → {e.target} (ilk geçişte: {e.target} ({e.source}))")
        else:
            lines.append(f"{e.source} → {e.target}")
    return "\n".join(lines)
