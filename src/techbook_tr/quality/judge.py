"""Otomatik hakem: yerel LLM ile çeviri kalitesine 0-100 puan verir (ikinci kontrol)."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from ..languages import source_lang_name
from ..schemas.translation import ModelTier
from ..translation import prompts
from ..translation.router import ModelRouter

_LINE = re.compile(r"\[(b\d{3})\]:?\s*(\d{1,3})(?:\s*[|:\-–]\s*(.*))?")


@dataclass
class JudgePair:
    unit_id: str
    source: str
    translation: str


@dataclass
class JudgeVerdict:
    score: float
    note: str | None = None


class Judge(Protocol):
    async def score(self, pairs: Sequence[JudgePair], source_lang: str = "en"
                    ) -> dict[str, JudgeVerdict]: ...


_POSITIVE = re.compile(r"\b(doğru|akıcı|eksiksiz|korunmuş|korunmuştur|korunmu\w*|başarılı|iyi|uygun)\b", re.IGNORECASE)
_NEGATIVE = re.compile(
    r"(yanlış|hata|eksik\w*|bozuk|tamamlanmamış|uygun değil|anlamsız|farklı|aynıdır|kötü|zayıf"
    r"|\bancak\b|\bfakat\b|\bama\b|\bbazı\b|sorun|düzensiz|tutarsız)", re.IGNORECASE)
_SELF_REPLACE = re.compile(r"[\"“]([^\"”]+)[\"”]\s+yerine\s+[\"“]\1[\"”]", re.IGNORECASE)
#: Bu puanın altında olumlu notla gelen verdict tutarsız sayılır
LOW_SCORE = 70


def note_contradicts_score(score: float, note: str | None) -> bool:
    """Düşük puan + yalnızca olumlu not: hakem kendi notuyla çelişiyor (güvenilmez)."""
    if note is None or score >= LOW_SCORE:
        return False
    return bool(_POSITIVE.search(note)) and not _NEGATIVE.search(note)


def parse_verdicts(text: str, tags: dict[str, str]) -> dict[str, JudgeVerdict]:
    out: dict[str, JudgeVerdict] = {}
    for m in _LINE.finditer(text):
        uid = tags.get(m.group(1))
        score = int(m.group(2))
        if uid is None or uid in out or score > 100:
            continue
        note = (m.group(3) or "").strip() or None
        if note and _SELF_REPLACE.search(note):
            note = None  # "X yerine X" anlamsız öneri: notu at, puan kalır
        if note_contradicts_score(float(score), note):
            continue  # puansız kalır; kendi notuyla çelişen düşük puan skoru bozmasın
        out[uid] = JudgeVerdict(float(score), note[:200] if note else None)
    return out


class LLMJudge:
    """`ModelRouter` ile hızlı model (think=False); yanıtı ayrıştıramazsa o birim puansız kalır."""

    def __init__(self, router: ModelRouter, batch_size: int = 8) -> None:
        self.router = router
        self.batch_size = batch_size

    async def score(self, pairs: Sequence[JudgePair], source_lang: str = "en"
                    ) -> dict[str, JudgeVerdict]:
        out: dict[str, JudgeVerdict] = {}
        for i in range(0, len(pairs), self.batch_size):
            chunk = pairs[i:i + self.batch_size]
            tags = {f"b{k + 1:03d}": p.unit_id for k, p in enumerate(chunk)}
            view = [{"tag": f"b{k + 1:03d}", "source": p.source, "translation": p.translation}
                    for k, p in enumerate(chunk)]
            user = prompts.render("judge.j2", pairs=view, source_lang=source_lang_name(source_lang))
            try:
                reply = await self.router.complete([{"role": "user", "content": user}],
                                                   tier=ModelTier.FAST)
            except Exception:  # noqa: BLE001 — hakem hatası çeviriyi düşürmez: puansız kalır
                continue
            out.update(parse_verdicts(reply.text, tags))
        return out


class FakeJudge:
    """Test: `fn(pair) -> score`."""

    def __init__(self, fn: Callable[[JudgePair], float] = lambda _p: 100.0) -> None:
        self.fn = fn
        self.calls = 0

    async def score(self, pairs: Sequence[JudgePair], source_lang: str = "en"
                    ) -> dict[str, JudgeVerdict]:
        self.calls += 1
        return {p.unit_id: JudgeVerdict(self.fn(p), "sahte") for p in pairs}


__all__ = ["FakeJudge", "Judge", "JudgePair", "JudgeVerdict", "LLMJudge", "parse_verdicts"]
