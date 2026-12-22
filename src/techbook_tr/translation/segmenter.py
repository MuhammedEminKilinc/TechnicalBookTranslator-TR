"""Ardışık `TranslationUnit`'leri `[bNNN]` etiketli `TranslationBatch` paketlerine böler.

Kural: paket `max_words`'ü aşmayacak şekilde doldurulur; `min_words`'e ulaşmış bir paket bölüm
(section_path) değişiminde kapanır. Tek başına `max_words`'ü aşan birim kendi paketine girer.
"""

from __future__ import annotations

from collections.abc import Iterable

from ..schemas.translation import ModelTier, TranslationBatch, TranslationUnit

MAX_UNITS_PER_BATCH = 999


def make_batches(units: Iterable[TranslationUnit], *, min_words: int = 400, max_words: int = 600,
                 max_units: int = MAX_UNITS_PER_BATCH,
                 prefix: str = "t", tier: ModelTier = ModelTier.FAST) -> list[TranslationBatch]:
    batches: list[TranslationBatch] = []
    cur: list[TranslationUnit] = []
    words = 0
    unit_cap = max(1, min(max_units, MAX_UNITS_PER_BATCH))

    def flush() -> None:
        nonlocal words
        if cur:
            batches.append(TranslationBatch(id=f"{prefix}{len(batches) + 1:04d}", units=list(cur),
                                            tier=tier))
            cur.clear()
        words = 0

    pending = list(units)
    group_words: dict[str, int] = {}
    group_counts: dict[str, int] = {}
    for u in pending:
        if u.group_id:
            group_words[u.group_id] = group_words.get(u.group_id, 0) + u.word_count
            group_counts[u.group_id] = group_counts.get(u.group_id, 0) + 1

    for u in pending:
        if cur:
            same_group = bool(u.group_id) and cur[-1].group_id == u.group_id
            group_boundary = (cur[-1].group_id != u.group_id) and (
                cur[-1].group_id is not None or u.group_id is not None
            )
            if group_boundary:
                # Tablo/şekil grupları düz paragraflarla veya başka gruplarla aynı pakete karışmaz
                flush_now = True
            elif same_group:
                # Tablo/şekil hücreleri birlikte kalır; yalnızca tavanın iki katını aşarsa bölünür
                flush_now = (words + u.word_count > 2 * max_words
                             or len(cur) >= min(MAX_UNITS_PER_BATCH, 2 * unit_cap))
            else:
                total = group_words.get(u.group_id, u.word_count) if u.group_id else u.word_count
                g_cnt = group_counts.get(u.group_id, 1) if u.group_id else 1
                over = words + total > max_words or len(cur) + g_cnt > unit_cap
                section_break = words >= min_words and u.section_path != cur[-1].section_path
                flush_now = over or section_break
            if flush_now or len(cur) >= MAX_UNITS_PER_BATCH:
                flush()
        cur.append(u)
        words += u.word_count
    flush()
    return batches


def split_batch(batch: TranslationBatch) -> tuple[TranslationBatch, TranslationBatch]:
    """Etiket bütünlüğü bozulan paketi ikiye böler (yeniden deneme için)."""
    if len(batch.units) < 2:
        raise ValueError("tek birimli paket bölünemez")
    mid = len(batch.units) // 2
    a = batch.model_copy(update={"id": f"{batch.id}a", "units": batch.units[:mid]})
    b = batch.model_copy(update={"id": f"{batch.id}b", "units": batch.units[mid:]})
    return a, b


__all__ = ["make_batches", "split_batch"]
