"""Yerleşim geri beslemeli kısa-çeviri turu.

Kutusuna sığmayıp taşan (overflow) ya da komşuyla çakışan (overlap) bloğun çevirisi için hedef
karakter bütçesi hesaplanır; model anlamı, sayıları, yer tutucuları ve terimleri koruyarak daha
özlü bir çeviri yazar. Doğrulamadan geçen ve gerçekten kısalan sonuç kabul edilir.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Mapping, Sequence

from ..schemas.translation import STYLE_TAG_RE, PLACEHOLDER_RE, TranslationResult, TranslationStatus, TranslationUnit
from ..translation.engine import extract_single, normalize_placeholders, safe_unmask
from ..translation.llm_translator import RepairRequest, Translator
from ..translation.validator import TranslationValidator

SHORT_MARK = "+short"
#: Tur başına hedef bütçe: mevcut çevirinin bu katı (ikinci turda daha sıkı)
BUDGET_FACTORS = (0.8, 0.65, 0.5)
MIN_BUDGET = 8
OFFENDER_CODES = frozenset({"overflow", "overlap", "figure_collision"})


def _visible_len(masked: str) -> int:
    return len(" ".join(PLACEHOLDER_RE.sub("X", STYLE_TAG_RE.sub("", masked)).split()))


def offending_units(page_qa: Sequence[object], units_by_block: Mapping[str, TranslationUnit]
                    ) -> dict[str, TranslationUnit]:
    """QA'da taşma/çakışma bildiren bloklara karşılık gelen birimler (birim kimliği → birim)."""
    out: dict[str, TranslationUnit] = {}
    for pq in page_qa:
        for issue in getattr(pq, "issues", []):
            code = getattr(issue.code, "value", issue.code)
            u = units_by_block.get(issue.block_id or "")
            if code in OFFENDER_CODES and u is not None:
                out[u.id] = u
    return out


def shorten_instruction(budget: int) -> str:
    return (f"Rewrite the Turkish translation as a concise version of at most {budget} characters. "
            "Keep the whole meaning, every number, every token such as <MATH_001> exactly as "
            "written, and every glossary term. Use short everyday Turkish wording.")


async def _shorten_all(items: list[tuple[TranslationUnit, TranslationResult, int]],
                       translator: Translator, validator: TranslationValidator,
                       terms_for: Callable[[TranslationUnit], list], domains: Sequence[str],
                       source_lang: str) -> dict[str, TranslationResult]:
    out: dict[str, TranslationResult] = {}
    for u, r, budget in items:
        terms = terms_for(u)
        try:
            reply = await translator.repair_unit(RepairRequest(
                u, r.masked_translation, [shorten_instruction(budget)], terms, list(domains),
                fast=True, source_lang=source_lang))
        except Exception:  # noqa: BLE001 — kısaltma isteğe bağlıdır, çeviri olduğu gibi kalır
            continue
        masked = normalize_placeholders(extract_single(reply.text), u)
        if not masked.strip() or re.search(r"\[/?b\d+\]", masked):
            continue
        if not validator.check(u, masked, terms).ok:
            continue
        if _visible_len(masked) >= 0.97 * _visible_len(r.masked_translation):
            continue
        out[u.id] = r.model_copy(update={
            "masked_translation": masked, "translation": safe_unmask(masked, u),
            "status": TranslationStatus.REPAIRED, "model": r.model + SHORT_MARK,
            "attempts": r.attempts + 1})
    return out


def shorten_pass(offenders: Mapping[str, TranslationUnit], stored: dict[str, TranslationResult], *,
                 translator: Translator, validator: TranslationValidator,
                 terms_for: Callable[[TranslationUnit], list], domains: Sequence[str],
                 source_lang: str) -> int:
    """Taşan birimleri kısaltır; `stored` yerinde güncellenir. Dönüş: kısalan birim sayısı."""
    items = []
    for uid, u in offenders.items():
        r = stored.get(uid)
        if r is None or r.status not in (TranslationStatus.OK, TranslationStatus.REPAIRED):
            continue
        n_done = r.model.count(SHORT_MARK)
        if n_done >= len(BUDGET_FACTORS):
            continue
        budget = max(MIN_BUDGET, int(_visible_len(r.masked_translation) * BUDGET_FACTORS[n_done]))
        items.append((u, r, budget))
    if not items:
        return 0
    changed = asyncio.run(_shorten_all(items, translator, validator, terms_for, domains,
                                       source_lang))
    stored.update(changed)
    return len(changed)


__all__ = ["BUDGET_FACTORS", "SHORT_MARK", "offending_units", "shorten_pass"]
