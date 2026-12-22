"""İkinci otomatik kontrol: incelemeye düşen birimler kişiye gitmeden önce hakem + DeepL'den geçer.

Sıra:
1. Yumuşak gerekçeli (uzunluk, terim, düşük güven) maddeler: hakem ≥ `judge_accept_min`
   ise otomatik kabul (ReviewDecision.AUTO_ACCEPT).
2. Hâlâ çözülmeyen maddeler (çağrı hatası hariç) ve hakemden düşük puan alan birimler: DeepL
   anahtarı varsa DeepL çevirisi denenir; aynı doğrulayıcıdan ve hakemden geçerse kabul edilir.
3. Kalanlar kişiye (needs_review.json) gider.
Yer tutucu/yabancı yazı sorunları hakemle kabul edilmez.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from ..config import QualitySettings
from ..schemas.glossary import GlossaryEntry
from ..schemas.quality import DeepLUsage
from ..schemas.review import ReviewDecision, ReviewFile, ReviewItem, ReviewReason
from ..schemas.translation import (TranslationResult, TranslationStatus, TranslationUnit,
                                   unit_fingerprint)
from ..translation.engine import drop_duplicate_ref_labels, normalize_placeholders, safe_unmask
from ..translation.llm_translator import soften_all_caps
from ..translation.validator import TranslationValidator
from .deepl import DeepLClient, DeepLError
from .judge import Judge, JudgePair
from .state import QualityState

#: Hakemin kabul edebileceği yumuşak gerekçeler. Kaybolan sayı (≥2 haneli/ondalık), yer tutucu ve
#: yabancı yazı sert hatadır: hakem kabul edemez, yalnızca DeepL çıktısı doğrulayıcıdan geçerse düşer.
SOFT_REASONS = frozenset({ReviewReason.LENGTH, ReviewReason.TERM_VIOLATION,
                          ReviewReason.LOW_CONFIDENCE})
DEEPL_BATCH = 10


@dataclass
class SecondPassResult:
    review: ReviewFile
    stored_changed: bool = False
    judge: dict[str, tuple[float, str | None]] = field(default_factory=dict)
    auto_accepted: int = 0
    deepl: DeepLUsage = field(default_factory=DeepLUsage)
    review_changed: bool = False


def _soft_only(item: ReviewItem) -> bool:
    return bool(item.reasons) and all(r in SOFT_REASONS for r in item.reasons)


def run_second_pass(*, units: Mapping[str, TranslationUnit], stored: dict[str, TranslationResult],
                    review: ReviewFile, validator: TranslationValidator,
                    terms_for: Callable[[TranslationUnit], list[GlossaryEntry]],
                    settings: QualitySettings, judge: Judge | None, deepl: DeepLClient | None,
                    state: QualityState, source_lang: str = "en",
                    showcase_units: frozenset[str] = frozenset(),
                    say: Callable[[str], None] = lambda _m: None) -> SecondPassResult:
    res = SecondPassResult(review=review)
    items = {i.unit_id: i for i in review.items}
    pending = [i for i in review.items if i.decision is ReviewDecision.PENDING]

    # ---- 1) hakem hedefleri: (unit_id, çeviri metni)
    texts: dict[str, str] = {}
    for i in pending:
        if i.current_translation and i.current_translation.strip() and i.unit_id in units:
            texts[i.unit_id] = i.current_translation
    for uid, r in stored.items():
        if uid in items or uid not in units or not r.translation.strip():
            continue
        if r.status is TranslationStatus.REPAIRED or uid in showcase_units:
            if r.status in (TranslationStatus.OK, TranslationStatus.REPAIRED):
                texts[uid] = r.translation

    scores: dict[str, tuple[float, str | None]] = {}
    todo: list[JudgePair] = []
    for uid, t in texts.items():
        hit = state.get_judge(uid, t)
        if hit is not None:
            scores[uid] = hit
        elif judge is not None and settings.judge:
            todo.append(JudgePair(uid, units[uid].source_text, t))
    if todo and judge is not None:
        say(f"hakem: {len(todo)} birim değerlendiriliyor")
        verdicts = asyncio.run(judge.score(todo, source_lang))
        for uid, v in verdicts.items():
            scores[uid] = (v.score, v.note)
            state.set_judge(uid, texts[uid], v.score, v.note)
    res.judge = dict(scores)

    # ---- 2) yumuşak gerekçeli maddeleri otomatik kabul et
    def accept(item: ReviewItem, text: str, score: float | None, note: str) -> ReviewItem:
        res.auto_accepted += 1
        res.review_changed = True
        return item.model_copy(update={"decision": ReviewDecision.AUTO_ACCEPT,
                                       "current_translation": text, "quality_score": score,
                                       "judge_note": note})

    for i in pending:
        sc = scores.get(i.unit_id)
        if sc is not None and _soft_only(i) and i.current_translation \
                and sc[0] >= settings.judge_accept_min:
            items[i.unit_id] = accept(i, i.current_translation, sc[0],
                                      f"Hakem {sc[0]:.0f}/100" + (f": {sc[1]}" if sc[1] else ""))
        elif sc is not None and (i.quality_score != sc[0] or i.judge_note != sc[1]):
            items[i.unit_id] = i.model_copy(update={"quality_score": sc[0], "judge_note": sc[1]})
            res.review_changed = True

    # ---- 3) DeepL: çözülmeyen maddeler + hakemden düşük puanlı birimler
    if deepl is not None and deepl.enabled:
        cands: list[tuple[str, ReviewItem | None]] = []
        for i in review.items:
            cur = items[i.unit_id]
            if cur.decision is not ReviewDecision.PENDING or i.unit_id not in units:
                continue
            if cur.reasons == [ReviewReason.CALL_ERROR]:
                continue  # model çağrısı yapılamadı: Devam Et ile yerel model denenir
            cands.append((i.unit_id, cur))
        for uid, sc in scores.items():
            if uid not in items and sc[0] < settings.judge_low:
                cands.append((uid, None))
        cands = [(u, it) for u, it in cands if not state.deepl_done(u, units[u].source_text)]
        for k in range(0, len(cands), DEEPL_BATCH):
            chunk = cands[k:k + DEEPL_BATCH]
            masked_src = [soften_all_caps(units[u].masked_text, terms_for(units[u]))
                          for u, _ in chunk]
            try:
                outs = deepl.translate_masked(masked_src, source_lang)
            except DeepLError as e:
                say(f"DeepL durdu: {e}")
                break
            verdict_in: list[JudgePair] = []
            accepted: list[tuple[str, ReviewItem | None, str, str]] = []
            for (uid, it), raw in zip(chunk, outs, strict=True):
                u = units[uid]
                state.mark_deepl(uid, u.source_text)
                m = drop_duplicate_ref_labels(normalize_placeholders(raw, u), u)
                rep = validator.check(u, m, terms_for(u))
                if not rep.ok:
                    continue
                plain = safe_unmask(m, u)
                accepted.append((uid, it, m, plain))
                verdict_in.append(JudgePair(uid, u.source_text, plain))
            dscore: dict[str, tuple[float, str | None]] = {}
            if verdict_in and judge is not None and settings.judge:
                for uid, v in asyncio.run(judge.score(verdict_in, source_lang)).items():
                    dscore[uid] = (v.score, v.note)
            for uid, it, m, plain in accepted:
                sc2 = dscore.get(uid)
                if judge is not None and settings.judge:
                    if sc2 is None or sc2[0] < settings.judge_accept_min:
                        continue
                    old = scores.get(uid)
                    if it is None and old is not None and sc2[0] <= old[0] + 5:
                        continue  # belirgin iyileşme yok: yerel çeviri kalır
                note = "DeepL ile çevrildi" + (f"; hakem {sc2[0]:.0f}/100" if sc2 else "")
                u = units[uid]
                stored[uid] = TranslationResult(
                    unit_id=uid, masked_translation=m, translation=plain, model="deepl",
                    attempts=1, status=TranslationStatus.REPAIRED, placeholder_ok=True,
                    length_ratio=len(plain) / max(1, len(u.source_text)),
                    src_hash=unit_fingerprint(u))
                res.stored_changed = True
                if sc2:
                    scores[uid] = sc2
                    state.set_judge(uid, plain, sc2[0], sc2[1])
                if it is not None:
                    items[uid] = accept(it, plain, sc2[0] if sc2 else None, note)
                else:
                    res.auto_accepted += 1
        res.judge = dict(scores)
    if deepl is not None:
        res.deepl = deepl.usage_report()
    if res.review_changed:
        res.review = review.model_copy(update={"items": [items[i.unit_id] for i in review.items]})
    state.save()
    return res


def showcase_unit_ids(units: Sequence[TranslationUnit], targets: Mapping[int, float]) -> frozenset[str]:
    from ..translation.validator import page_of

    return frozenset(u.id for u in units if page_of(u.block_ids[0]) in targets)
