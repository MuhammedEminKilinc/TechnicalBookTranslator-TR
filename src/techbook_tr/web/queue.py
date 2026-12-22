"""İş kuyruğu: `JobQueue` Protocol + süreç-içi tek işçili uygulama.

Tek işçi bilinçli: 8 GB VRAM'de OCR dedektörü ve yerel LLM aynı anda iki işi kaldıramaz,
işler sırayla çalışır. İleride Redis/arq gibi bir arka uç aynı Protocol'ü uygulayabilir.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from typing import Protocol, runtime_checkable

log = logging.getLogger(__name__)


@runtime_checkable
class JobQueue(Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...

    def submit(self, job_id: str) -> None: ...

    def pending(self) -> list[str]:
        """Sırada bekleyen işler (çalışan hariç), sırayla."""
        ...

    def running(self) -> str | None: ...

    def worker_alive(self) -> bool: ...


class InProcessQueue:
    """Daemon thread'de sırayla çalışan FIFO kuyruk (harici servis yok)."""

    def __init__(self, handler: Callable[[str], None]) -> None:
        self.handler = handler
        self._q: queue.Queue[str | None] = queue.Queue()
        self._order: list[str] = []
        self._resubmit: set[str] = set()
        self._lock = threading.Lock()
        self._running: str | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name="techbook-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        if self._thread is None:
            return
        self._q.put(None)
        self._thread.join(timeout)

    def submit(self, job_id: str) -> None:
        with self._lock:
            if job_id in self._order:
                return
            if job_id == self._running:
                # İşçi bitiş temizliği yaparken gelen yeniden gönderim kaybolmasın
                self._resubmit.add(job_id)
                return
            self._order.append(job_id)
        self._q.put(job_id)

    def pending(self) -> list[str]:
        with self._lock:
            return list(self._order)

    def running(self) -> str | None:
        with self._lock:
            return self._running

    def worker_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _loop(self) -> None:
        while True:
            job_id = self._q.get()
            if job_id is None:
                return
            with self._lock:
                if job_id in self._order:
                    self._order.remove(job_id)
                self._running = job_id
            try:
                self.handler(job_id)
            except Exception:  # işçi asla ölmesin
                log.exception("iş %s işlenirken beklenmeyen hata", job_id)
            finally:
                requeue = False
                with self._lock:
                    self._running = None
                    if job_id in self._resubmit:
                        self._resubmit.discard(job_id)
                        if job_id not in self._order:
                            self._order.append(job_id)
                            requeue = True
                if requeue:
                    self._q.put(job_id)


__all__ = ["InProcessQueue", "JobQueue"]
