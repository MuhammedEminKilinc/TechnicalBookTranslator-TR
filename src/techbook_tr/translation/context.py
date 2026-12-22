"""Paket bağlamı: önceki 1–2 çevrilmiş birim ve yalnızca pakette geçen sözlük satırları."""

from __future__ import annotations

from collections.abc import Iterable

from ..glossary.matcher import TermMatcher
from ..schemas.glossary import GlossaryEntry
from ..schemas.translation import STYLE_TAG_RE, TranslationBatch


class ContextTracker:
    """Belge sırasına göre çevrilmiş birimleri tutar; pakete önceki `n` çeviriyi verir.

    Yalnızca doğrulamadan geçen çeviriler kaydedilir (fail-closed birimler bağlam olmaz).
    """

    def __init__(self, unit_order: Iterable[str] = (), n: int = 2) -> None:
        self.n = n
        self._pos = {uid: i for i, uid in enumerate(unit_order)}
        self._done: dict[str, str] = {}

    def set_order(self, unit_order: Iterable[str]) -> None:
        self._pos = {uid: i for i, uid in enumerate(unit_order)}

    def record(self, unit_id: str, translation: str) -> None:
        text = " ".join(STYLE_TAG_RE.sub("", translation).split())
        if text:
            self._done[unit_id] = text

    def context_for(self, batch: TranslationBatch) -> list[str]:
        if self.n <= 0:
            return []
        start = self._pos.get(batch.units[0].id)
        if start is None:
            return []
        order = sorted(((p, u) for u, p in self._pos.items() if p < start), reverse=True)
        out: list[str] = []
        for _, uid in order:
            if uid in self._done:
                out.append(self._done[uid])
                if len(out) >= self.n:
                    break
        return list(reversed(out))


def prepare_batch(batch: TranslationBatch, tracker: ContextTracker | None,
                  matcher: TermMatcher | None) -> tuple[TranslationBatch, list[GlossaryEntry]]:
    """Birimlere `active_terms`, pakete `context_before` ekler; paketin terim kesitini döndürür."""
    terms: list[GlossaryEntry] = []
    if matcher is not None:
        batch = matcher.inject(batch)
        terms = matcher.batch_terms(batch)
    if tracker is not None:
        batch = batch.model_copy(update={"context_before": tracker.context_for(batch)})
    return batch, terms


__all__ = ["ContextTracker", "prepare_batch"]
