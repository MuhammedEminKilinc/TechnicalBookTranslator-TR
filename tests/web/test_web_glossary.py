"""Web: otomatik sözlük ilerlemesi, awaiting_glossary → düzenle → onayla → çeviri, kalıcı sözlük.

LLM yok: `DemoTranslator` + `DemoTermTranslator`. Kalıcı kullanıcı tohum dizini `tmp_path`'tedir.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from techbook_tr.glossary import load_glossary
from techbook_tr.web import JobManager, create_app
from techbook_tr.web.jobs import demo_term_translator_factory, demo_translator_factory
from tests.fixtures.sample_book import SampleManifest
from tests.web.test_web_api import small_batches, upload, wait


def make_client(tmp_path: Path, term_delay: float = 0.0) -> TestClient:
    mgr = JobManager(tmp_path / "data", translator_factory=demo_translator_factory(0.0),
                     term_translator_factory=demo_term_translator_factory(term_delay),
                     snapshot_interval=0.05, settings_factory=small_batches)
    return TestClient(create_app(manager=mgr, poll_interval=0.05, heartbeat_interval=0.1))


def work(tmp_path: Path, jid: str) -> Path:
    return tmp_path / "data" / "jobs" / jid / "work"


def test_meta_exposes_glossary_defaults(tmp_path: Path, isolated_user_seeds: Path) -> None:
    with make_client(tmp_path) as c:
        m = c.get("/api/meta").json()
        d = m["defaults"]
        assert d["auto_glossary"] is False and d["max_glossary_terms"] == 150
        assert d["pause_after_glossary"] is False and "glossary_approved" not in d
        assert m["user_seed_dir"] == str(isolated_user_seeds)
        page = c.get("/").text
        assert "Çeviriden önce sözlüğü incele" in page and "Onayla ve Çeviriye Başla" in page
        assert "Onaylıları kalıcı sözlüğe kaydet" in page


def test_auto_glossary_progress_events(tmp_path: Path, sample_book: SampleManifest) -> None:
    with make_client(tmp_path) as c:
        jid = upload(c, sample_book.path, auto_glossary="true", max_glossary_terms="10")["id"]
        done = wait(c, jid, "done", "failed")
        assert done["status"] == "done", done["error"]
        assert done["params"]["auto_glossary"] and done["params"]["max_glossary_terms"] == 10
        msgs = [e["message"] for e in c.get(f"/api/jobs/{jid}/events").json()]
        assert any(m.startswith("Sözlük: 10 yeni terim otomatik çevrilecek") for m in msgs)
        assert "Sözlük: 10 / 10 yeni terim çevrildi" in msgs
        assert any("otomatik sözlük ≤10 terim" in m for m in msgs)
        g = c.get(f"/api/jobs/{jid}/glossary").json()
        auto = [e for e in g["entries"] if e["origin"] == "extracted"]
        assert len(auto) == 10 and all(e["target"].startswith("tr-") for e in auto
                                       if e["policy"] != "keep")
        stages = {st["key"]: st for st in done["snapshot"]["stages"]}
        assert stages["glossary"]["status"] == "done" and stages["glossary"]["total"] == 10
        assert not (work(tmp_path, jid) / "glossary.partial.json").exists()


def test_pause_edit_approve_then_translate(tmp_path: Path, sample_book: SampleManifest) -> None:
    with make_client(tmp_path) as c:
        jid = upload(c, sample_book.path, auto_glossary="true", max_glossary_terms="8",
                     pause_after_glossary="true")["id"]
        j = wait(c, jid, "awaiting_glossary", "done", "failed")
        assert j["status"] == "awaiting_glossary", j["error"]
        wd = work(tmp_path, jid)
        assert (wd / "glossary.json").exists() and not (wd / "translated.json").exists()
        assert "onay" in j["snapshot"]["activity"]
        assert any("onayınızı bekliyor" in e["message"] for e in j["events"])
        stages = {st["key"]: st["status"] for st in j["snapshot"]["stages"]}
        assert stages["glossary"] == "done" and stages["translate"] == "pending"
        # bekleyen işte düzenleme serbest, iptal/rerender gerekmez
        g = c.get(f"/api/jobs/{jid}/glossary").json()
        entries = g["entries"]
        hit = next(e for e in entries if e["origin"] == "extracted" and e["frequency"] > 0
                   and e["policy"] == "fixed")
        hit["target"] = "onaylı terim"
        assert c.put(f"/api/jobs/{jid}/glossary", json={"entries": entries}).status_code == 200
        assert c.post(f"/api/jobs/{jid}/resume", json={}).status_code in (200, 409)
        if c.get(f"/api/jobs/{jid}").json()["status"] != "awaiting_glossary":
            j = wait(c, jid, "awaiting_glossary")  # onaysız devam → yine sözlükte durur
        r = c.post(f"/api/jobs/{jid}/glossary/approve")
        assert r.status_code == 200, r.text
        assert c.post(f"/api/jobs/{jid}/glossary/approve").status_code == 409
        done = wait(c, jid, "done", "failed")
        assert done["status"] == "done", done["error"]
        assert "glossary" in done["summary"]["reused"]
        assert done["summary"]["llm_units"] == done["summary"]["units"]
        assert load_glossary(wd / "glossary.json").lookup(hit["source"]).target == "onaylı terim"  # type: ignore[union-attr]
        tr = json.loads((wd / "translated.json").read_text("utf-8"))
        assert any("onaylı terim" in r["translation"] for r in tr["results"]
                   if r.get("translation"))
        msgs = [e["message"] for e in done["events"]]
        assert any("Sözlük onaylandı" in m for m in msgs)


def test_approve_requires_awaiting(tmp_path: Path, sample_book: SampleManifest) -> None:
    with make_client(tmp_path) as c:
        jid = upload(c, sample_book.path)["id"]
        wait(c, jid, "done")
        assert c.post(f"/api/jobs/{jid}/glossary/approve").status_code == 409
        assert c.post("/api/jobs/000000000000/glossary/approve").status_code == 404


def test_cancel_during_auto_glossary_then_resume(tmp_path: Path,
                                                 sample_book: SampleManifest) -> None:
    with make_client(tmp_path, term_delay=0.15) as c:
        jid = upload(c, sample_book.path, auto_glossary="true", max_glossary_terms="40")["id"]
        end = time.time() + 60
        while time.time() < end:  # ilk terim partisi bitene kadar bekle
            ev = c.get(f"/api/jobs/{jid}/events").json()
            if any(e["stage"] == "glossary" and "yeni terim çevrildi" in e["message"] for e in ev):
                break
            time.sleep(0.02)
        c.post(f"/api/jobs/{jid}/cancel")
        j = wait(c, jid, "cancelled", "done")
        assert j["status"] == "cancelled"
        wd = work(tmp_path, jid)
        assert (wd / "glossary.partial.json").exists() and not (wd / "glossary.json").exists()
        part = len(load_glossary(wd / "glossary.partial.json").entries)
        assert c.post(f"/api/jobs/{jid}/resume", json={}).status_code == 200
        done = wait(c, jid, "done", "failed")
        assert done["status"] == "done", done["error"]
        g = load_glossary(wd / "glossary.json")
        assert len(g.entries) >= part and not (wd / "glossary.partial.json").exists()
        msgs = [e["message"] for e in done["events"] if e["run"] == 2]
        assert any("yarım kalan otomatik çeviri sürdürülüyor" in m for m in msgs)


def test_save_to_persistent_seed_and_inherit(tmp_path: Path, sample_book: SampleManifest,
                                             isolated_user_seeds: Path) -> None:
    with make_client(tmp_path) as c:
        jid = upload(c, sample_book.path, auto_glossary="true", max_glossary_terms="5")["id"]
        wait(c, jid, "done")
        # toplu: henüz onaylı (insan) terim yok
        r0 = c.post(f"/api/jobs/{jid}/glossary/seed", json={}).json()
        assert r0["saved"] == 0
        g = c.get(f"/api/jobs/{jid}/glossary").json()
        entries = g["entries"]
        auto = [e for e in entries if e["origin"] == "extracted" and e["policy"] == "fixed"]
        auto[0]["target"] = "kalıcı karşılık"  # düzenleme → kilitli (insan onayı)
        assert c.put(f"/api/jobs/{jid}/glossary", json={"entries": entries}).status_code == 200
        r1 = c.post(f"/api/jobs/{jid}/glossary/seed", json={}).json()
        assert r1["saved"] == 1 and r1["domain"] == "electrical"
        assert r1["path"] == str(isolated_user_seeds / "electrical.json")
        # satır bazında: kilitsiz otomatik terim de eklenir ve kitapta kilitlenir
        row = auto[1]["source"]
        r2 = c.post(f"/api/jobs/{jid}/glossary/seed", json={"keys": [row],
                                                             "domain": "mechanical"}).json()
        assert r2["saved"] == 1 and r2["domain"] == "mechanical"
        g2 = load_glossary(work(tmp_path, jid) / "glossary.json")
        assert g2.lookup(row).locked  # type: ignore[union-attr]
        bad = c.post(f"/api/jobs/{jid}/glossary/seed", json={"keys": ["yok böyle terim"]})
        assert bad.status_code == 422
        assert c.post(f"/api/jobs/{jid}/glossary/seed",
                      json={"domain": "../x"}).status_code == 422
        assert any("Kalıcı sözlüğe kaydedildi" in e["message"]
                   for e in c.get(f"/api/jobs/{jid}/events").json())

        # sonraki kitap (otomatik sözlük kapalı): kalıcı terimler miras alınır
        jid2 = upload(c, sample_book.path)["id"]
        done = wait(c, jid2, "done", "failed")
        assert done["status"] == "done", done["error"]
        g3 = load_glossary(work(tmp_path, jid2) / "glossary.json")
        e1, e2 = g3.lookup(auto[0]["source"]), g3.lookup(row)
        assert e1 is not None and e1.target == "kalıcı karşılık" and e1.origin.value == "seed"
        assert e2 is not None and e2.origin.value == "seed"
        assert any("kalıcı kullanıcı sözlüğü" in e["message"] for e in done["events"])


def test_seed_blocked_while_running(tmp_path: Path, sample_book: SampleManifest) -> None:
    with make_client(tmp_path, term_delay=0.3) as c:
        jid = upload(c, sample_book.path, auto_glossary="true")["id"]
        wait(c, jid, "running")
        st: Any = c.post(f"/api/jobs/{jid}/glossary/seed", json={}).status_code
        assert st in (404, 409)
        c.post(f"/api/jobs/{jid}/cancel")
        wait(c, jid, "cancelled", "done")
