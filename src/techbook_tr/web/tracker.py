"""İş ilerleme izleyici: `ProgressEvent` akışından aşama durumu, ağırlıklı yüzde, hız ve ETA.

Ağırlıklar dijital ↔ taranmış PDF arasında taranmış sayfa oranıyla karıştırılır (OCR sayfa
başına 10-60 sn sürer; dijital kitapta süreyi çeviri belirler). Checkpoint'ten gelen
(`reused`) aşamalar bu çalıştırmanın ETA hesabından düşülür.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..progress import STAGES, EventKind, ProgressEvent, Stage

#: Aşama ağırlıkları (toplam 100): gözlenen süre paylarına göre.
DIGITAL_WEIGHTS: dict[Stage, float] = {Stage.ANALYZE: 6, Stage.GLOSSARY: 2, Stage.TRANSLATE: 78,
                                       Stage.RENDER: 9, Stage.QA: 5}
SCANNED_WEIGHTS: dict[Stage, float] = {Stage.ANALYZE: 40, Stage.GLOSSARY: 1, Stage.TRANSLATE: 50,
                                       Stage.RENDER: 5, Stage.QA: 4}
STAGE_LABELS: dict[Stage, str] = {Stage.ANALYZE: "Analiz/OCR", Stage.GLOSSARY: "Sözlük",
                                  Stage.TRANSLATE: "Çeviri", Stage.RENDER: "PDF İnşası",
                                  Stage.QA: "QA"}
#: Analiz içinde metin katmanı / OCR payı (OCR beklenirken)
TEXT_SHARE_WITH_OCR = 0.1


#: Görsel içi metin / tablo çevirisi açıkken PDF inşası ve QA daha uzun sürer
HEAVY_RENDER_WEIGHTS: dict[Stage, float] = {Stage.ANALYZE: 8, Stage.GLOSSARY: 2, Stage.TRANSLATE: 66,
                                            Stage.RENDER: 17, Stage.QA: 7}
#: Son ilerleme örneklerinden hız ölçülürken bakılan pencere (sn) ve en az örnek sayısı
RECENT_WINDOW_S = 600.0
RECENT_MIN_SAMPLES = 4
MAX_SAMPLES = 400


def mixed_weights(scanned_ratio: float, heavy_render: bool = False) -> dict[Stage, float]:
    r = min(1.0, max(0.0, scanned_ratio))
    base = HEAVY_RENDER_WEIGHTS if heavy_render else DIGITAL_WEIGHTS
    return {s: base[s] * (1 - r) + SCANNED_WEIGHTS[s] * r for s in STAGES}


@dataclass
class StageState:
    status: str = "pending"  # pending | running | done | reused
    started: float | None = None
    finished: float | None = None
    done: int | None = None
    total: int | None = None
    fraction: float = 0.0
    fraction0: float = 0.0  # bu çalıştırmada aşama başladığındaki kesir (checkpoint'ten gelen)
    done0: int = 0
    phase: str = ""
    message: str = ""

    def elapsed(self, now: float) -> float:
        if self.started is None:
            return 0.0
        return (self.finished or now) - self.started


@dataclass
class ProgressTracker:
    scanned_ratio: float = 0.0
    expect_ocr: bool = False
    #: Görsel/tablo çevirisi açık: PDF inşası ve QA ağırlığı artar
    heavy_render: bool = False
    clock: Callable[[], float] = time.time
    started: float = field(default=0.0)
    stages: dict[Stage, StageState] = field(default_factory=dict)
    current: Stage | None = None
    activity: str = "Sırada bekliyor"
    activity_since: float = 0.0
    last_event: float = 0.0
    last_progress: float = 0.0  # son sayılabilir ilerleme (ETA bu ana göre hesaplanır)
    counters: dict[str, Any] = field(default_factory=dict)
    preview: str = ""
    preview_unit: str | None = None
    finished: float | None = None
    _eta: float | None = None
    _eta_t: float = 0.0
    #: (zaman, tamamlanan ağırlıklı iş) örnekleri: yakın dönem hızı için
    _samples: list[tuple[float, float]] = field(default_factory=list, init=False, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        now = self.clock()
        self.started = self.started or now
        self.activity_since = self.activity_since or now
        self.last_event = self.last_event or now
        self.last_progress = self.last_progress or now
        self.stages = {s: StageState() for s in STAGES}
        self.weights = mixed_weights(self.scanned_ratio if self.expect_ocr else 0.0, self.heavy_render)

    # ------------------------------------------------------------------ olaylar

    def on_event(self, ev: ProgressEvent) -> None:
        with self._lock:
            self._on_event_locked(ev)

    def _on_event_locked(self, ev: ProgressEvent) -> None:
        now = ev.ts or self.clock()
        self.last_event = now
        st = self.stages[ev.stage]
        if ev.kind in (EventKind.START, EventKind.PROGRESS, EventKind.ACTIVITY) and \
                st.status == "pending":
            self._begin(ev.stage, now)
        if ev.kind is EventKind.REUSED:
            self._begin(ev.stage, now)
            st.status, st.fraction, st.fraction0, st.finished = "reused", 1.0, 1.0, now
        elif ev.kind is EventKind.START:
            st.total = ev.total if ev.total is not None else st.total
            if ev.done is not None and ev.total:
                st.done = st.done0 = ev.done
                st.fraction = st.fraction0 = ev.done / ev.total
        elif ev.kind is EventKind.PROGRESS:
            st.done, st.total = ev.done, ev.total
            st.phase = str(ev.data.get("phase", st.phase))
            st.fraction = max(st.fraction, self._fraction(ev))
            if ev.stage is Stage.TRANSLATE:
                self.counters.update({k: ev.data[k] for k in (
                    "batch", "batches", "page", "page_pos", "pages", "repaired", "review", "call_errors")
                    if k in ev.data})
                self.counters.update(done=ev.done, total=ev.total)
                if ev.data.get("preview"):
                    self.preview = str(ev.data["preview"])
                    self.preview_unit = ev.data.get("preview_unit")
        elif ev.kind is EventKind.DONE:
            st.status, st.fraction, st.finished = "done", 1.0, now
            if ev.done is not None:
                st.done = ev.done
            if ev.total is not None:
                st.total = ev.total
        elif ev.kind is EventKind.INFO and ev.data.get("ocr_pages"):
            if not self.expect_ocr:  # tahmin edilenden fazla OCR → ağırlıkları ve analiz kesrini güncelle
                self.expect_ocr = True
                self.weights = mixed_weights(max(self.scanned_ratio, 0.5), self.heavy_render)
                an = self.stages[Stage.ANALYZE]
                if an.status == "running" and an.phase != "ocr":
                    an.fraction = min(an.fraction * TEXT_SHARE_WITH_OCR, TEXT_SHARE_WITH_OCR)
                    self._eta = None
        if ev.kind in (EventKind.PROGRESS, EventKind.DONE, EventKind.START, EventKind.REUSED):
            self.last_progress = now
            if ev.kind is EventKind.PROGRESS:
                self._record_sample(now)
        if ev.message:
            st.message = ev.message
            if ev.kind in (EventKind.ACTIVITY, EventKind.PROGRESS, EventKind.START):
                self.activity, self.activity_since = ev.message, now

    def _work_done(self) -> float:
        """Şu ana dek yapılan ağırlıklı iş (checkpoint'ten gelen kısım dahil değil)."""
        return sum(self.weights[s] * (self.stages[s].fraction - self.stages[s].fraction0)
                   for s in STAGES if self.stages[s].status != "reused")

    def _record_sample(self, now: float) -> None:
        w = self._work_done()
        if self._samples and w <= self._samples[-1][1] + 1e-9:
            return
        self._samples.append((now, w))
        if len(self._samples) > MAX_SAMPLES:
            del self._samples[: len(self._samples) - MAX_SAMPLES]

    def _recent_spw(self, now: float) -> float | None:
        """Son penceredeki gerçek hız (ağırlık birimi başına sn); yeterli örnek yoksa None."""
        recent = [s for s in self._samples if now - s[0] <= RECENT_WINDOW_S]
        if len(recent) < RECENT_MIN_SAMPLES:
            return None
        (t0, w0), (t1, w1) = recent[0], recent[-1]
        if w1 - w0 <= 1e-6 or t1 - t0 < 5:
            return None
        return (t1 - t0) / (w1 - w0)

    def _begin(self, stage: Stage, now: float) -> None:
        for s in STAGES:  # önceki açık aşamalar kapanır (sıralı akış)
            if s is stage:
                break
            prev = self.stages[s]
            if prev.status in ("pending", "running"):
                prev.status, prev.fraction = "done", 1.0
                prev.finished = prev.finished or now
                prev.started = prev.started or now
        st = self.stages[stage]
        st.status, st.started = "running", st.started or now
        self.current = stage

    def _fraction(self, ev: ProgressEvent) -> float:
        tw = ev.data.get("total_words") if ev.stage is Stage.TRANSLATE else None
        if tw:  # çeviri: kelime ağırlıklı ilerleme (kısa etiket ile uzun paragraf eşit sayılmaz)
            return min(1.0, float(ev.data.get("done_words") or 0) / float(tw))
        if not ev.total:
            return 0.0
        f = min(1.0, (ev.done or 0) / ev.total)
        if ev.stage is Stage.ANALYZE and self.expect_ocr:
            if ev.data.get("phase") == "ocr":
                return TEXT_SHARE_WITH_OCR + (1 - TEXT_SHARE_WITH_OCR) * f
            return TEXT_SHARE_WITH_OCR * f
        return f

    def finish(self, status: str) -> None:
        with self._lock:
            now = self.clock()
            self.finished = now
            if status == "done":
                for st in self.stages.values():
                    if st.status in ("pending", "running"):
                        st.status, st.fraction, st.finished = "done", 1.0, st.finished or now
            self.activity, self.activity_since = {
                "done": "Tamamlandı", "cancelled": "Durduruldu (--resume ile devam edilebilir)",
                "failed": "Hata ile bitti",
                "awaiting_glossary": "Sözlük onayı bekleniyor — Sözlük sekmesinden inceleyip onaylayın",
            }.get(status, status), now

    # ------------------------------------------------------------------ hesap

    def percent(self) -> float:
        with self._lock:
            total = sum(self.weights.values())
            got = sum(self.weights[s] * self.stages[s].fraction for s in STAGES)
            return round(100 * got / total, 1) if total else 0.0

    def _raw_eta(self, now: float) -> float | None:
        """Bu çalıştırmanın gözlenen hızıyla kalan süre (sn); veri azsa None.

        Hız son ilerleme anına göre ölçülür; uzun tek adım (OCR sayfası, LLM paketi) sürerken
        ETA şişmez, beklenen süreden geçen kısım düşülür.
        """
        cur = self.stages[self.current] if self.current else None
        if (self.current is Stage.ANALYZE and self.expect_ocr and cur is not None
                and cur.phase != "ocr" and cur.status == "running"):
            return None  # metin katmanı hızı OCR süresini temsil etmez
        live = [s for s in STAGES if self.stages[s].status != "reused"]
        work_done = self._work_done()
        ref = max(self.last_progress, self.started)
        elapsed = ref - self.started
        if elapsed < 1.5 or work_done <= 0.2:
            return None
        spw = elapsed / work_done  # tüm çalıştırmanın ortalama hızı (ağırlık birimi başına sn)
        recent = self._recent_spw(now)
        if recent is not None:  # yakın dönem hızı ağırlıklı: iş yavaşlarsa/hızlanırsa tahmin hemen uyar
            spw = 0.65 * recent + 0.35 * spw
        rem = 0.0
        for s in live:
            left = 1.0 - self.stages[s].fraction
            if left > 0:
                rem += spw * self.weights[s] * left
        # Sürmekte olan uzun adım (LLM paketi, onarım) beklenirken tahmin düşürülmez: geçen süre
        # yalnızca ilerleme olayı gelince hıza yansır. Adım beklenenden uzun sürerse ETA artar.
        waited = now - ref
        typical_gap = (self._samples[-1][0] - self._samples[0][0]) / max(1, len(self._samples) - 1) \
            if len(self._samples) >= 2 else 0.0
        if typical_gap and waited > 3 * typical_gap:
            rem += waited - 3 * typical_gap
        return rem

    def eta(self) -> float | None:
        with self._lock:
            if self.finished is not None:
                return 0.0
            now = self.clock()
            raw = self._raw_eta(now)
            if raw is None:
                return None
            if self._eta is not None:  # yumuşatma: sıçramasın
                raw = 0.5 * max(0.0, self._eta - (now - self._eta_t)) + 0.5 * raw
            self._eta, self._eta_t = raw, now
            return raw

    def eta_confidence(self) -> str:
        """Tahmin güvenilirliği: az ilerleme/az örnek → 'low'; yeterli veri → 'medium'/'high'."""
        with self._lock:
            pct = self.percent()
            n = len(self._samples)
            if pct < 8 or n < RECENT_MIN_SAMPLES:
                return "low"
            if pct < 30 or n < 4 * RECENT_MIN_SAMPLES:
                return "medium"
            return "high"

    def rate(self) -> dict[str, Any] | None:
        with self._lock:
            if self.current is None:
                return None
            st = self.stages[self.current]
            if st.started is None or st.done is None or st.status == "reused":
                return None
            t = st.elapsed(self.clock())
            n = st.done - st.done0
            if t < 1 or n <= 0:
                return None
            if self.current is Stage.TRANSLATE:
                unit = "birim/dk"
            elif self.current is Stage.GLOSSARY:
                unit = "terim/dk"
            elif self.current is Stage.ANALYZE and st.phase == "ocr":
                unit = "OCR sayfa/dk"
            else:
                unit = "sayfa/dk"
            return {"value": round(n / t * 60, 1), "unit": unit,
                    "sec_per_item": round(t / n, 1)}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = self.clock()
            eta = self.eta()
            conf = self.eta_confidence()
            spread = {"low": 0.6, "medium": 0.3, "high": 0.15}[conf]
            return {
                "percent": self.percent(),
                "eta_s": None if eta is None else round(eta),
                "eta_low_s": None if eta is None else round(eta * (1 - spread / 2)),
                "eta_high_s": None if eta is None else round(eta * (1 + spread)),
                "eta_confidence": conf,
                "elapsed_s": round((self.finished or now) - self.started),
                "started_at": self.started,
                "current_stage": self.current.value if self.current else None,
                "activity": self.activity,
                "activity_since": self.activity_since,
                "last_event": self.last_event,
                "rate": self.rate(),
                "counters": dict(self.counters),
                "preview": self.preview,
                "preview_unit": self.preview_unit,
                "expect_ocr": self.expect_ocr,
                "scanned_ratio": round(self.scanned_ratio, 3),
                "weights": {s.value: round(w, 1) for s, w in self.weights.items()},
                "stages": [{
                    "key": s.value, "label": STAGE_LABELS[s], "status": st.status,
                    "fraction": round(st.fraction, 4), "done": st.done, "total": st.total,
                    "phase": st.phase, "message": st.message,
                    "elapsed_s": round(st.elapsed(now), 1),
                } for s, st in self.stages.items()],
            }


__all__ = ["DIGITAL_WEIGHTS", "SCANNED_WEIGHTS", "STAGE_LABELS", "ProgressTracker",
           "mixed_weights"]
