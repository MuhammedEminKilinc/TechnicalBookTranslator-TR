"""Çekirdek motorun ilerleme kancası: `ProgressEvent` + `ProgressCallback`.

Motor (ingestion, sözlük, çeviri, PDF inşası, QA) her sayfa / paket / onarım adımında
`emit(...)` çağırır. Dinleyici `progress_scope(cb)` ile bağlanır (contextvar: thread ve
asyncio görevlerine doğru taşınır); dinleyici yoksa olaylar sessizce düşer, CLI etkilenmez.

İptal: dinleyici `JobCancelled` fırlatabilir; motor kaldığı yerden `--resume` ile sürer
(checkpoint'ler her paket sonrası yazılır).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol


class Stage(StrEnum):
    ANALYZE = "analyze"  # 1. Analiz / OCR
    GLOSSARY = "glossary"  # 2. Sözlük
    TRANSLATE = "translate"  # 3. Çeviri
    RENDER = "render"  # 4. PDF inşası
    QA = "qa"  # 5. QA


STAGES: tuple[Stage, ...] = tuple(Stage)


class EventKind(StrEnum):
    START = "start"  # aşama başladı
    PROGRESS = "progress"  # sayılabilir ilerleme (done/total)
    ACTIVITY = "activity"  # şu an yapılan uzun iş ("qwen3:8b yanıtı bekleniyor")
    DONE = "done"  # aşama bitti
    REUSED = "reused"  # aşama checkpoint'ten geldi (bu çalıştırmada iş yok)
    INFO = "info"
    WARNING = "warning"


@dataclass(frozen=True)
class ProgressEvent:
    stage: Stage
    kind: EventKind
    message: str = ""
    done: int | None = None
    total: int | None = None
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {"stage": self.stage.value, "kind": self.kind.value, "message": self.message,
                "done": self.done, "total": self.total, "data": self.data, "ts": self.ts}


class ProgressCallback(Protocol):
    def __call__(self, event: ProgressEvent) -> None: ...


class JobCancelled(Exception):
    """Dinleyici işi durdurmak istedi (Durdur düğmesi)."""


class AwaitingGlossary(Exception):  # bir durum, hata değil
    """`pause_after_glossary`: analiz + sözlük bitti, çeviri kullanıcı onayını bekliyor."""

    def __init__(self, glossary_path: object, entries: int) -> None:
        super().__init__(f"sözlük onay bekliyor: {glossary_path} ({entries} terim)")
        self.glossary_path = glossary_path
        self.entries = entries


_current: ContextVar[ProgressCallback | None] = ContextVar("techbook_progress", default=None)


@contextmanager
def progress_scope(cb: ProgressCallback | None) -> Iterator[None]:
    token = _current.set(cb)
    try:
        yield
    finally:
        _current.reset(token)


def current() -> ProgressCallback | None:
    return _current.get()


def emit(stage: Stage, kind: EventKind, message: str = "", *, done: int | None = None,
         total: int | None = None, **data: Any) -> None:
    cb = _current.get()
    if cb is not None:
        cb(ProgressEvent(stage, kind, message, done, total, data))


def activity(stage: Stage, message: str, **data: Any) -> None:
    emit(stage, EventKind.ACTIVITY, message, **data)


def short_model(name: str | None) -> str:
    """'ollama_chat/qwen3:8b' → 'qwen3:8b'."""
    return (name or "").rsplit("/", 1)[-1] or "model"


__all__ = ["STAGES", "AwaitingGlossary", "EventKind", "JobCancelled", "ProgressCallback", "ProgressEvent", "Stage",
           "activity", "current", "emit", "progress_scope", "short_model"]
