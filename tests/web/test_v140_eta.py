"""v1.4.0: ETA düzensiz birim sürelerinde ve uzun adım beklerken gerçeğe yakın kalmalı."""

from __future__ import annotations

from techbook_tr.progress import EventKind, ProgressEvent, Stage
from techbook_tr.web.tracker import ProgressTracker
from tests.web.test_progress import Clock, ev


def _drive(tr: ProgressTracker, clk: Clock, events: list[ProgressEvent]) -> None:
    for e in events:
        clk.t = e.ts
        tr.on_event(e)


def test_eta_tracks_word_weighted_progress_not_unit_count() -> None:
    """İlk 20 paket kısa (10 kelime), son 20 uzun (100 kelime): birim sayısı yanıltırdı."""
    clk = Clock()
    t0 = clk.t
    tr = ProgressTracker(clock=clk)
    evs = [ev(Stage.ANALYZE, EventKind.START, t0 + 1, 0, 10),
           ev(Stage.ANALYZE, EventKind.DONE, t0 + 10, 10, 10),
           ev(Stage.GLOSSARY, EventKind.DONE, t0 + 12),
           ev(Stage.TRANSLATE, EventKind.START, t0 + 13, 0, 400, units_todo=400)]
    _drive(tr, clk, evs)
    t, words = t0 + 13, 0
    total_words = 20 * 10 + 20 * 100
    per_word = 0.5
    errs = []
    n_units = 0
    for i in range(40):
        w = 10 if i < 20 else 100
        t += w * per_word
        words += w
        n_units += 10
        clk.t = t
        tr.on_event(ev(Stage.TRANSLATE, EventKind.PROGRESS, t, n_units, 400, batch=i + 1, batches=40,
                       done_words=words, total_words=total_words))
        if i in (24, 30, 35):
            remaining_translate = (total_words - words) * per_word
            post = 0.18 * (t - t0)  # PDF inşası + QA süresi kabaca
            eta = tr.eta()
            assert eta is not None
            truth = remaining_translate + post
            errs.append(abs(eta - truth) / truth)
    assert max(errs) < 0.35, errs


def test_eta_does_not_shrink_while_a_long_step_is_pending() -> None:
    clk = Clock()
    t0 = clk.t
    tr = ProgressTracker(clock=clk)
    _drive(tr, clk, [ev(Stage.ANALYZE, EventKind.DONE, t0 + 5, 5, 5),
                     ev(Stage.GLOSSARY, EventKind.DONE, t0 + 6),
                     ev(Stage.TRANSLATE, EventKind.START, t0 + 7, 0, 100)])
    t = t0 + 7
    for i in range(1, 11):
        t += 10
        clk.t = t
        tr.on_event(ev(Stage.TRANSLATE, EventKind.PROGRESS, t, i * 5, 100, done_words=i * 50,
                       total_words=1000))
    base = tr.eta()
    assert base is not None
    clk.t = t + 300  # beş dakikadır yeni paket yok (uzun onarım/OCR)
    waiting = tr.eta()
    assert waiting is not None and waiting >= base * 0.9  # geçen süre yüzünden küçülmez
    snap = tr.snapshot()
    assert snap["eta_low_s"] <= snap["eta_s"] <= snap["eta_high_s"]
    assert snap["eta_confidence"] in ("low", "medium", "high")
