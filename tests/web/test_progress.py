"""İlerleme kancası (ProgressEvent) ve izleyici (yüzde, ETA, aşamalar) birim testleri."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from techbook_tr.cli import app
from techbook_tr.glossary import load_seeds
from techbook_tr.progress import EventKind, JobCancelled, ProgressEvent, Stage, emit, progress_scope
from techbook_tr.reconstruction import translate_pdf
from techbook_tr.translation import FakeTranslator
from techbook_tr.web.tracker import DIGITAL_WEIGHTS, ProgressTracker, mixed_weights
from tests.fixtures.sample_book import SampleManifest

DOMAINS = ["electrical", "electronics", "mechanical", "programming"]


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def ev(stage: Stage, kind: EventKind, t: float, done: int | None = None, total: int | None = None,
       msg: str = "x", **data: object) -> ProgressEvent:
    return ProgressEvent(stage, kind, msg, done, total, dict(data), ts=t)


def test_emit_without_listener_is_noop() -> None:
    emit(Stage.ANALYZE, EventKind.INFO, "kimse dinlemiyor")  # hata yok


def test_scope_nests_and_restores() -> None:
    got: list[str] = []
    with progress_scope(lambda e: got.append("a")):
        emit(Stage.QA, EventKind.INFO, "1")
        with progress_scope(lambda e: got.append("b")):
            emit(Stage.QA, EventKind.INFO, "2")
        emit(Stage.QA, EventKind.INFO, "3")
    emit(Stage.QA, EventKind.INFO, "4")
    assert got == ["a", "b", "a"]


def test_weights_mix_by_scanned_ratio() -> None:
    assert mixed_weights(0) == DIGITAL_WEIGHTS
    w = mixed_weights(1)
    assert w[Stage.ANALYZE] > w[Stage.QA] and w[Stage.ANALYZE] > DIGITAL_WEIGHTS[Stage.ANALYZE]
    assert abs(sum(mixed_weights(0.4).values()) - 100) < 1e-9


def test_tracker_percent_eta_and_stages() -> None:
    clk = Clock()
    tr = ProgressTracker(clock=clk)
    assert tr.percent() == 0 and tr.eta() is None
    tr.on_event(ev(Stage.ANALYZE, EventKind.START, clk.t))
    for i in range(1, 11):
        clk.t += 1
        tr.on_event(ev(Stage.ANALYZE, EventKind.PROGRESS, clk.t, i, 10, phase="text"))
    tr.on_event(ev(Stage.ANALYZE, EventKind.DONE, clk.t))
    tr.on_event(ev(Stage.GLOSSARY, EventKind.DONE, clk.t))
    assert tr.percent() == pytest.approx(DIGITAL_WEIGHTS[Stage.ANALYZE] + DIGITAL_WEIGHTS[Stage.GLOSSARY])
    tr.on_event(ev(Stage.TRANSLATE, EventKind.START, clk.t, 0, 100))
    for k in range(1, 51):
        clk.t += 2
        tr.on_event(ev(Stage.TRANSLATE, EventKind.PROGRESS, clk.t, k, 100, batch=k, batches=100,
                       repaired=1, review=0, preview=f"çeviri {k}"))
    snap = tr.snapshot()
    assert snap["current_stage"] == "translate"
    assert snap["counters"]["done"] == 50 and snap["preview"] == "çeviri 50"
    assert snap["rate"]["unit"] == "birim/dk" and snap["rate"]["value"] == pytest.approx(30, rel=0.05)
    # kalan 50 birim × 2 sn ≈ 100 sn + render/qa payı
    assert 100 <= snap["eta_s"] <= 140
    st = {s["key"]: s["status"] for s in snap["stages"]}
    assert st == {"analyze": "done", "glossary": "done", "translate": "running",
                  "render": "pending", "qa": "pending"}
    tr.finish("done")
    assert tr.percent() == 100 and tr.eta() == 0


def test_tracker_reused_stages_excluded_from_eta() -> None:
    clk = Clock()
    tr = ProgressTracker(clock=clk)
    for s in (Stage.ANALYZE, Stage.GLOSSARY):
        tr.on_event(ev(s, EventKind.REUSED, clk.t))
    tr.on_event(ev(Stage.TRANSLATE, EventKind.START, clk.t, 80, 100))
    assert tr.percent() > 70  # checkpoint'ten gelen 80 birim sayılır
    for k in range(81, 91):
        clk.t += 1
        tr.on_event(ev(Stage.TRANSLATE, EventKind.PROGRESS, clk.t, k, 100))
    snap = tr.snapshot()
    assert snap["rate"]["value"] == pytest.approx(60, rel=0.05)  # yalnız bu çalıştırmanın hızı
    assert snap["eta_s"] is not None and snap["eta_s"] < 60


def test_eta_does_not_inflate_while_waiting_on_long_step() -> None:
    clk = Clock()
    tr = ProgressTracker(scanned_ratio=1.0, expect_ocr=True, clock=clk)
    tr.on_event(ev(Stage.ANALYZE, EventKind.PROGRESS, clk.t, 4, 4, phase="text"))
    clk.t += 5
    assert tr.eta() is None  # yalnızca metin katmanı hızı: OCR için tahmin yok
    for k in range(1, 3):
        clk.t += 30
        tr.on_event(ev(Stage.ANALYZE, EventKind.PROGRESS, clk.t, k, 4, phase="ocr"))
    first = tr.eta()
    assert first is not None
    etas = []
    for _ in range(5):  # 3. OCR sayfası 25 sn sürüyor: ETA büyümemeli
        clk.t += 5
        etas.append(tr.eta())
    assert all(b <= a for a, b in zip([first, *etas], etas, strict=False))


def test_tracker_ocr_phase_weights() -> None:
    clk = Clock()
    tr = ProgressTracker(scanned_ratio=1.0, expect_ocr=True, clock=clk)
    tr.on_event(ev(Stage.ANALYZE, EventKind.PROGRESS, clk.t, 10, 10, phase="text"))
    assert tr.stages[Stage.ANALYZE].fraction == pytest.approx(0.1)
    tr.on_event(ev(Stage.ANALYZE, EventKind.PROGRESS, clk.t, 5, 10, phase="ocr"))
    assert tr.stages[Stage.ANALYZE].fraction == pytest.approx(0.55)
    assert tr.snapshot()["stages"][0]["phase"] == "ocr"


def test_pipeline_emits_every_stage_per_page_and_batch(sample_book: SampleManifest,
                                                       tmp_path: Path) -> None:
    events: list[ProgressEvent] = []
    translate_pdf(sample_book.path, None, translator=FakeTranslator(), domains=DOMAINS,
                  glossary=load_seeds(DOMAINS), work_dir=tmp_path / "w", progress=events.append)
    by = {(e.stage, e.kind) for e in events}
    for s in Stage:
        assert (s, EventKind.START) in by and (s, EventKind.DONE) in by, s
    n_pages = sum(1 for e in events if e.stage is Stage.ANALYZE and e.kind is EventKind.PROGRESS)
    assert n_pages == len([e for e in events if e.stage is Stage.RENDER
                           and e.kind is EventKind.PROGRESS])
    tp = [e for e in events if e.stage is Stage.TRANSLATE and e.kind is EventKind.PROGRESS]
    assert tp and tp[-1].done == tp[-1].total
    assert [e.data["batch"] for e in tp] == list(range(1, len(tp) + 1))
    assert all(e.data["preview"] for e in tp)
    acts = [e for e in events if e.kind is EventKind.ACTIVITY and e.stage is Stage.TRANSLATE]
    assert len(acts) >= len(tp) and "translator yanıtı bekleniyor" in acts[0].message
    # ikinci çalıştırma (--resume): aşamalar checkpoint'ten
    again: list[ProgressEvent] = []
    translate_pdf(sample_book.path, None, translator=FakeTranslator(), domains=DOMAINS,
                  glossary=load_seeds(DOMAINS), work_dir=tmp_path / "w", resume=True,
                  progress=again.append)
    assert {e.stage for e in again if e.kind is EventKind.REUSED} == set(Stage)


def test_listener_can_cancel(sample_book: SampleManifest, tmp_path: Path) -> None:
    def stop_at_translate(e: ProgressEvent) -> None:
        if e.stage is Stage.TRANSLATE and e.kind is EventKind.ACTIVITY:
            raise JobCancelled

    with pytest.raises(JobCancelled):
        translate_pdf(sample_book.path, None, translator=FakeTranslator(), domains=DOMAINS,
                      work_dir=tmp_path / "w", progress=stop_at_translate)
    assert (tmp_path / "w" / "ingested.json").exists()
    assert not (tmp_path / "w" / "output.pdf").exists()


def test_cli_web_refuses_public_host_without_flag() -> None:
    r = CliRunner().invoke(app, ["web", "--host", "0.0.0.0", "--no-open"])
    assert r.exit_code == 2 and "--allow-remote" in r.output
