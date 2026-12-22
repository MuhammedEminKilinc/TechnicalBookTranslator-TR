"""Web API: yükleme → kuyruk → canlı SSE ilerleme → durdur/devam → sözlük/inceleme editörü.

LLM yok: `DemoTranslator` / `FakeTranslator`. Her test kendi veri dizini ve uygulamasıyla.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from techbook_tr.config import Settings
from techbook_tr.schemas import TranslationUnit
from techbook_tr.translation import FakeTranslator, Translator
from techbook_tr.web import JobManager, create_app
from techbook_tr.web.jobs import (
    DemoTranslator,
    JobParams,
    default_settings_factory,
    demo_translator_factory,
)
from tests.fixtures.sample_book import SampleManifest

DOMAINS = "electrical,electronics,mechanical,programming"
_DIGIT = re.compile(r"\d")
Factory = Callable[[JobParams, Settings], Translator]


def small_batches(params: JobParams) -> Settings:
    """Küçük paketler: örnek kitap birçok pakete bölünür (durdurma/ilerleme testleri için)."""
    s = default_settings_factory(params)
    s.profiles[params.profile] = s.profiles[params.profile].model_copy(
        update={"batch_min_words": 50, "batch_max_words": 60, "max_concurrency": 1})
    return s


def make_client(tmp_path: Path, factory: Factory, **kw: Any) -> TestClient:
    mgr = JobManager(tmp_path / "data", translator_factory=factory, snapshot_interval=0.05,
                     settings_factory=small_batches)
    app = create_app(manager=mgr, poll_interval=0.05, heartbeat_interval=0.1, **kw)
    return TestClient(app)


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with make_client(tmp_path, demo_translator_factory(0.0)) as c:
        yield c


def upload(c: TestClient, pdf: Path, **form: str) -> dict[str, Any]:
    data = {"domains": DOMAINS, "pages": "", "ocr": "off", "profile": "local", **form}
    with pdf.open("rb") as f:
        r = c.post("/api/jobs", files={"file": ("Kitabım (deneme).pdf", f, "application/pdf")},
                   data=data)
    assert r.status_code == 201, r.text
    return r.json()  # type: ignore[no-any-return]


def wait(c: TestClient, job_id: str, *statuses: str, timeout: float = 90) -> dict[str, Any]:
    end = time.time() + timeout
    while time.time() < end:
        j = c.get(f"/api/jobs/{job_id}").json()
        if j["status"] in statuses:
            return j  # type: ignore[no-any-return]
        time.sleep(0.05)
    raise AssertionError(f"iş {statuses} durumuna gelmedi: {j['status']}")


def read_sse(c: TestClient, job_id: str, limit: float = 90) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    end = time.time() + limit
    with c.stream("GET", f"/api/jobs/{job_id}/stream") as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        event = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: ") and event:
                out.append((event, json.loads(line[6:])))
                if event == "end":
                    break
            assert time.time() < end, "SSE akışı bitmedi"
    return out


# ---------------------------------------------------------------------- temel


def test_index_and_meta(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200 and "TechnicalBookTranslator" in r.text
    assert client.get("/static/app.js").status_code == 200
    m = client.get("/api/meta").json()
    assert {"electrical", "electronics", "mechanical", "mechatronics", "programming"} <= set(m["domains"])
    assert m["ocr_modes"] == ["auto", "always", "off"] and m["profiles"] == ["local", "api"]


def test_full_job_runs_and_outputs(client: TestClient, sample_book: SampleManifest) -> None:
    job = upload(client, sample_book.path, bilingual="true")
    assert job["status"] in ("queued", "running")
    assert job["filename"] == "Kitabım (deneme).pdf"
    done = wait(client, job["id"], "done", "failed")
    assert done["status"] == "done", done["error"]
    s = done["summary"]
    assert s["units"] > 0 and s["translated"] == s["units"] and s["llm_units"] == s["units"]
    snap = done["snapshot"]
    assert snap["percent"] == 100
    assert [st["status"] for st in snap["stages"]] == ["done"] * 5
    assert snap["counters"]["done"] == snap["counters"]["total"] == s["units"]
    assert snap["preview"].startswith("TR:")
    msgs = [e["message"] for e in done["events"]]
    assert any(m.startswith("Sayfa 1 — metin katmanı") for m in msgs)
    assert any("aday terim bulundu" in m and "tohum terim" in m for m in msgs)
    assert any(re.match(r"Paket \d+/\d+ · Sayfa \d+/\d+ · \d+/\d+ birim · \d+ onarıldı · "
                        r"\d+ incelemede", m) for m in msgs)
    assert any("yanıtı bekleniyor" in m for m in msgs)
    assert any(m.startswith("Sayfa") and "basıldı" in m for m in msgs)
    assert any(m.startswith("QA ") for m in msgs)

    o = client.get(f"/api/jobs/{job['id']}/outputs").json()
    assert o["output_pdf"] and o["qa_report"] and o["glossary"] and o["review"]
    assert o["output_pages"] == s["pages"]  # yan yana: tek geniş sayfa
    pdf = client.get(f"/api/jobs/{job['id']}/download")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
    assert "Kitab" in pdf.headers["content-disposition"]
    png = client.get(f"/api/jobs/{job['id']}/pages/1.png")
    assert png.status_code == 200 and png.content[:4] == b"\x89PNG"
    assert client.get(f"/api/jobs/{job['id']}/pages/999.png").status_code == 404
    html = client.get(f"/api/jobs/{job['id']}/files/qa_report.html")
    assert html.status_code == 200 and "text/html" in html.headers["content-type"]
    for img in o["qa_images"]:
        assert client.get(f"/api/jobs/{job['id']}/files/{img}").status_code == 200
    hist = client.get("/api/jobs").json()
    assert [j["id"] for j in hist] == [job["id"]]


def test_sse_stream_live_progress(tmp_path: Path, sample_book: SampleManifest) -> None:
    with make_client(tmp_path, demo_translator_factory(0.15)) as c:
        job = upload(c, sample_book.path)
        events = read_sse(c, job["id"])
    kinds = [k for k, _ in events]
    assert kinds[0] == "snapshot" and kinds[-1] == "end"
    assert "heartbeat" in kinds and "state" in kinds and "log" in kinds
    hbs = [d for k, d in events if k == "heartbeat" and d.get("activity")]
    assert hbs, "çalışırken aktif işlem içeren kalp atışı yok"
    assert all(d["worker_alive"] for d in hbs)
    assert any("yanıtı bekleniyor" in d["activity"] for d in hbs)
    assert all({"activity_age_s", "last_event_age_s", "elapsed_s"} <= d.keys() for d in hbs)
    # yüzde hiçbir zaman geri gitmez; aşamalar sırayla ilerler
    pcts = [d["snapshot"]["percent"] for k, d in events if k == "state" and d["snapshot"]]
    assert pcts == sorted(pcts) and pcts[-1] == 100
    logs = [d for k, d in events if k == "log"]
    assert [e["seq"] for e in logs] == sorted({e["seq"] for e in logs})
    stages = [e["stage"] for e in logs if e["stage"]]
    order = ["analyze", "glossary", "translate", "render", "qa"]
    firsts = [stages.index(s) for s in order]
    assert firsts == sorted(firsts)
    assert events[-1][1]["status"] == "done"
    # canlı ETA en az bir kez hesaplandı
    assert any(d["snapshot"]["eta_s"] is not None for k, d in events
               if k == "state" and d["snapshot"] and d["status"] == "running")


def test_reconnect_restores_state_and_last_event_id(client: TestClient,
                                                    sample_book: SampleManifest) -> None:
    job = upload(client, sample_book.path)
    wait(client, job["id"], "done")
    full = read_sse(client, job["id"])
    snap = full[0][1]
    assert snap["status"] == "done" and snap["snapshot"]["percent"] == 100
    assert len(snap["events"]) > 10
    last = snap["events"][-1]["seq"]
    with client.stream("GET", f"/api/jobs/{job['id']}/stream",
                       headers={"Last-Event-ID": str(last - 3)}) as r:
        body = "".join(r.iter_text())
    first = json.loads(body.split("data: ", 1)[1].split("\n", 1)[0])
    assert [e["seq"] for e in first["events"]] == [last - 2, last - 1, last]


# ---------------------------------------------------------------------- durdur / devam


def test_cancel_then_resume_continues_from_checkpoint(tmp_path: Path,
                                                      sample_book: SampleManifest) -> None:
    calls: list[int] = []

    def factory(params: JobParams, settings: Settings) -> Translator:
        t = DemoTranslator(0.25)
        calls.append(0)
        return t

    with make_client(tmp_path, factory) as c:
        job = upload(c, sample_book.path)
        jid = job["id"]
        end = time.time() + 60
        while time.time() < end:  # ilk paket bitene kadar bekle
            ev = c.get(f"/api/jobs/{jid}/events").json()
            if any(e["kind"] == "progress" and e["stage"] == "translate" for e in ev):
                break
            time.sleep(0.02)
        r = c.post(f"/api/jobs/{jid}/cancel").json()
        assert r["status"] in ("cancelling", "cancelled")
        j = wait(c, jid, "cancelled", "done")
        assert j["status"] == "cancelled", "iş durdurulamadı"
        snap = j["snapshot"]
        assert 0 < snap["counters"]["done"] < snap["counters"]["total"]
        assert "Durduruldu" in snap["activity"]
        wd = tmp_path / "data" / "jobs" / jid / "work"
        partial = len(json.loads((wd / "translated.json").read_text("utf-8"))["results"])
        assert partial == snap["counters"]["done"]
        assert c.post(f"/api/jobs/{jid}/cancel").json()["status"] == "cancelled"

        r2 = c.post(f"/api/jobs/{jid}/resume", json={})
        assert r2.status_code == 200
        assert c.post(f"/api/jobs/{jid}/resume", json={}).status_code in (200, 409)
        done = wait(c, jid, "done", "failed")
        assert done["status"] == "done", done["error"]
        s = done["summary"]
        assert s["llm_units"] == s["units"] - partial  # yalnızca kalanlar çevrildi
        assert "ingest" in s["reused"]
        assert done["run"] == 2
        assert len(calls) == 2
        msgs = [e["message"] for e in done["events"]]
        assert any("Analiz checkpoint'ten" in m for m in msgs)
        assert any("Kaldığı yerden devam" in m for m in msgs)


def test_cancel_queued_job(tmp_path: Path, sample_book: SampleManifest) -> None:
    with make_client(tmp_path, demo_translator_factory(0.3)) as c:
        a = upload(c, sample_book.path)
        b = upload(c, sample_book.path)
        jb = c.get(f"/api/jobs/{b['id']}").json()
        if jb["status"] == "queued":  # tek işçi: ikinci iş sırada beklemeli
            assert jb["queue_position"] == 1
            assert c.post(f"/api/jobs/{b['id']}/cancel").json()["status"] == "cancelled"
        c.post(f"/api/jobs/{a['id']}/cancel")
        wait(c, a["id"], "cancelled", "done")
        assert c.get(f"/api/jobs/{b['id']}").json()["status"] in ("cancelled", "done")


# ---------------------------------------------------------------------- editörler


def test_glossary_edit_and_rerender_without_llm(tmp_path: Path,
                                                sample_book: SampleManifest) -> None:
    with make_client(tmp_path, demo_translator_factory(0.0)) as c:
        jid = upload(c, sample_book.path)["id"]
        wait(c, jid, "done")
        g = c.get(f"/api/jobs/{jid}/glossary").json()
        entries = g["entries"]
        hit = next(e for e in entries if e["frequency"] > 0 and e["policy"] == "fixed")
        old = hit["target"]
        hit["target"] = old + "x"
        r = c.put(f"/api/jobs/{jid}/glossary", json={"entries": entries})
        assert r.status_code == 200 and r.json()["changed"] == 1
        g2 = c.get(f"/api/jobs/{jid}/glossary").json()
        e2 = next(e for e in g2["entries"] if e["source"] == hit["source"])
        assert e2["target"] == old + "x" and e2["locked"] and e2["origin"] == "human"
        bad = [*entries, {"source": "yeni", "policy": "fixed", "target": None}]
        assert c.put(f"/api/jobs/{jid}/glossary", json={"entries": bad}).status_code == 422

        assert c.post(f"/api/jobs/{jid}/resume", json={"rerender": True}).status_code == 200
        done = wait(c, jid, "done", "failed")
        assert done["status"] == "done", done["error"]
        assert done["summary"]["llm_units"] == 0
        assert done["summary"]["retargeted"] >= 1
        stages = {st["key"]: st["status"] for st in done["snapshot"]["stages"]}
        assert stages["analyze"] == "reused" and stages["glossary"] == "reused"
        assert any("Değişikliklerle" in e["message"] for e in done["events"])


def test_review_edit_and_rerender(tmp_path: Path, sample_book: SampleManifest) -> None:
    victims: set[str] = set()

    def factory(params: JobParams, settings: Settings) -> Translator:
        def fn(u: TranslationUnit) -> str:
            if not victims and _DIGIT.search(u.masked_text):
                victims.add(u.id)
            text = f"TR: {u.masked_text}"
            return _DIGIT.sub("", text) if u.id in victims else text

        return FakeTranslator(fn=fn, repair_fn=lambda u, prev, fixes: fn(u))

    with make_client(tmp_path, factory) as c:
        jid = upload(c, sample_book.path)["id"]
        j = wait(c, jid, "done")
        assert j["summary"]["pending_review"] >= 1
        rf = c.get(f"/api/jobs/{jid}/review").json()
        item = next(i for i in rf["items"] if i["unit_id"] in victims)
        body = {"items": [{"unit_id": item["unit_id"], "decision": "edited",
                           "edited_translation": "Elle düzeltilmiş çeviri 1 2 3"}]}
        bad = {"items": [{"unit_id": item["unit_id"], "decision": "edited"}]}
        assert c.put(f"/api/jobs/{jid}/review", json=bad).status_code == 422
        unknown = {"items": [{"unit_id": "p9999-b0001", "decision": "keep_source"}]}
        assert c.put(f"/api/jobs/{jid}/review", json=unknown).status_code == 422
        r = c.put(f"/api/jobs/{jid}/review", json=body)
        assert r.status_code == 200 and r.json()["changed"] == 1
        c.post(f"/api/jobs/{jid}/resume", json={"rerender": True})
        done = wait(c, jid, "done", "failed")
        assert done["status"] == "done", done["error"]
        assert done["summary"]["llm_units"] == 0
        assert done["summary"]["pending_review"] == j["summary"]["pending_review"] - 1
        rf2 = c.get(f"/api/jobs/{jid}/review").json()
        assert next(i for i in rf2["items"] if i["unit_id"] == item["unit_id"])["decision"] == "edited"


def test_editors_locked_while_running(tmp_path: Path, sample_book: SampleManifest) -> None:
    with make_client(tmp_path, demo_translator_factory(0.3)) as c:
        jid = upload(c, sample_book.path)["id"]
        end = time.time() + 30
        while not (tmp_path / "data" / "jobs" / jid / "work" / "glossary.json").exists():
            assert time.time() < end
            time.sleep(0.02)
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] == "running":
            assert c.put(f"/api/jobs/{jid}/glossary", json={"entries": []}).status_code == 409
            assert c.post(f"/api/jobs/{jid}/resume", json={}).status_code == 409
            assert c.delete(f"/api/jobs/{jid}").status_code == 409
        c.post(f"/api/jobs/{jid}/cancel")
        wait(c, jid, "cancelled", "done")
        assert c.delete(f"/api/jobs/{jid}").status_code == 200
        assert c.get(f"/api/jobs/{jid}").status_code == 404
        assert not (tmp_path / "data" / "jobs" / jid).exists()


# ---------------------------------------------------------------------- doğrulama/güvenlik


def test_upload_validation(client: TestClient, sample_book: SampleManifest,
                           tmp_path: Path) -> None:
    txt = tmp_path / "x.pdf"
    txt.write_text("merhaba")
    with txt.open("rb") as f:
        r = client.post("/api/jobs", files={"file": ("x.pdf", f)}, data={"domains": "electrical"})
    assert r.status_code == 422 and "PDF" in r.text
    for form in ({"pages": "5-1"}, {"pages": "999"}, {"domains": "astrology"}, {"ocr": "maybe"},
                 {"profile": "cloud"}):
        with sample_book.path.open("rb") as f:
            r = client.post("/api/jobs", files={"file": ("a.pdf", f)},
                            data={"domains": "electrical", **form})
        assert r.status_code == 422, form
    assert client.get("/api/jobs").json() == []
    jobs_dir = tmp_path / "data" / "jobs"
    assert not jobs_dir.exists() or not list(jobs_dir.iterdir())  # reddedilen yüklemeler silinir


def test_path_traversal_blocked(client: TestClient, sample_book: SampleManifest,
                                tmp_path: Path) -> None:
    jid = upload(client, sample_book.path)["id"]
    wait(client, jid, "done")
    (tmp_path / "data" / "secret.png").write_bytes(b"\x89PNG gizli")
    base = f"/api/jobs/{jid}/files"
    for rel in ("../source.pdf", "../../jobs.sqlite3", "..%2F..%2Fjobs.sqlite3", "%2e%2e/source.pdf",
                "../../../secret.png", "/etc/passwd", "..\\..\\jobs.sqlite3", "C:/Windows/win.ini",
                "state.json/../../source.pdf", ".hidden.png", "qa/../../source.pdf"):
        r = client.get(f"{base}/{rel}")
        assert r.status_code == 404, rel
        assert b"gizli" not in r.content
    assert client.get(f"{base}/state.json").status_code == 200  # içerideki json servis edilir
    assert client.get(f"{base}/ingested.json").status_code == 200
    for bad_id in ("..", "abc", "../../etc", "0123456789ab0"):
        assert client.get(f"/api/jobs/{bad_id}").status_code == 404
    assert client.get("/api/jobs/0123456789ab").status_code == 404


def test_restart_marks_running_jobs_interrupted(tmp_path: Path, sample_book: SampleManifest) -> None:
    mgr = JobManager(tmp_path / "data", translator_factory=demo_translator_factory(0))
    mgr.store.create("aaaaaaaaaaaa", "a.pdf", JobParams().model_dump())
    mgr.store.update("aaaaaaaaaaaa", status="running", run=1)
    mgr.store.close()
    with make_client(tmp_path, demo_translator_factory(0)) as c:
        j = c.get("/api/jobs/aaaaaaaaaaaa").json()
        assert j["status"] == "interrupted" and "--resume" in j["error"]
        assert any("yarım kaldı" in e["message"] for e in j["events"])
