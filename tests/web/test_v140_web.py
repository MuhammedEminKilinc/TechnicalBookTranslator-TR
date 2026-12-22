"""v1.4.0 web: Host doğrulama, güvenlik başlıkları, temizlik ve düzenleme koruması."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from techbook_tr.web.jobs import demo_translator_factory
from tests.fixtures.sample_book import SampleManifest
from tests.web.test_web_api import make_client, upload, wait


def test_foreign_host_header_is_rejected(tmp_path: Path) -> None:
    """DNS rebinding: saldırgan alan adı loopback'e çözülse de Host başlığı reddedilir."""
    with make_client(tmp_path, demo_translator_factory(0.0)) as c:
        assert c.get("/api/meta").status_code == 200
        r = c.get("/api/meta", headers={"host": "evil.example:8000"})
        assert r.status_code == 400
        assert c.get("/api/meta", headers={"host": "localhost:8000"}).status_code == 200


def test_security_headers_and_files_csp(tmp_path: Path, sample_book: SampleManifest) -> None:
    with make_client(tmp_path, demo_translator_factory(0.0)) as c:
        job = upload(c, sample_book.path)
        wait(c, job["id"], "done", "failed")
        r = c.get(f"/api/jobs/{job['id']}/files/qa_report.html")
        assert r.status_code == 200
        assert r.headers["x-content-type-options"] == "nosniff"
        assert "sandbox" in r.headers["content-security-policy"]
        assert "content-security-policy" not in c.get("/api/meta").headers


def test_cleanup_keeps_resumable_jobs_and_cache(tmp_path: Path, sample_book: SampleManifest) -> None:
    with make_client(tmp_path, demo_translator_factory(0.0)) as c:
        job = upload(c, sample_book.path)
        done = wait(c, job["id"], "done", "failed")
        assert done["status"] == "done"
        mgr = c.app.state.manager
        # Bitmiş iş "cancelled" gibi devam edilebilir hâle getirilir
        mgr.store.update(job["id"], status="cancelled")
        res = c.post("/api/storage/clean", json={"mode": "artifacts"}).json()
        assert res["pruned_jobs"] == 0
        assert mgr.source_pdf(job["id"]).exists()
        mgr.store.update(job["id"], status="done")
        res = c.post("/api/storage/clean", json={"mode": "artifacts"}).json()
        assert res["pruned_jobs"] == 1 and not mgr.source_pdf(job["id"]).exists()


def test_edits_are_refused_after_cleanup(tmp_path: Path, sample_book: SampleManifest) -> None:
    with make_client(tmp_path, demo_translator_factory(0.0)) as c:
        job = upload(c, sample_book.path)
        wait(c, job["id"], "done", "failed")
        assert c.post(f"/api/jobs/{job['id']}/prune").status_code == 200
        r = c.put(f"/api/jobs/{job['id']}/glossary", json={"entries": []})
        assert r.status_code == 409 and "temizlendi" in r.json()["detail"]
        r = c.put(f"/api/jobs/{job['id']}/review", json={"items": []})
        assert r.status_code == 409


def test_cleanup_preview_matches_cleanup(tmp_path: Path, sample_book: SampleManifest) -> None:
    with make_client(tmp_path, demo_translator_factory(0.0)) as c:
        job = upload(c, sample_book.path)
        wait(c, job["id"], "done", "failed")
        pv = c.get("/api/storage/preview", params={"mode": "artifacts"}).json()
        assert pv["jobs"] and pv["jobs"][0]["id"] == job["id"] and pv["resume_lost"] == 0
        before = c.get(f"/api/jobs/{job['id']}").json()["artifacts_bytes"]
        assert pv["total_bytes"] == before > 0
        pv_all = c.get("/api/storage/preview", params={"mode": "all_finished"}).json()
        assert pv_all["jobs"][0]["loses_resume"] is False  # done iş: sorun yok
        assert c.get(f"/api/jobs/{job['id']}").json()["status"] == "done"  # önizleme silmedi


def test_job_summary_carries_quality_and_min_quality_param(tmp_path: Path,
                                                           sample_book: SampleManifest) -> None:
    with make_client(tmp_path, demo_translator_factory(0.0)) as c:
        job = upload(c, sample_book.path)
        done = wait(c, job["id"], "done", "failed")
        q = done["summary"]["quality"]
        assert 0 <= q["score"] <= 100 and q["band"] in ("Mükemmel", "İyi", "Orta", "Yetersiz")
        assert q["threshold"] == 95 and isinstance(q["warnings"], list)
        assert "deepl" in q and "api_key" not in str(q)


def test_quality_warned_job_is_not_auto_cleaned(tmp_path: Path, sample_book: SampleManifest) -> None:
    """Kalite uyarılı iş, auto_cleanup açık olsa bile revize için ara dosyalarını korur."""
    from techbook_tr.config import Settings

    with make_client(tmp_path, demo_translator_factory(0.0)) as c:
        mgr = c.app.state.manager
        mgr.settings_factory = lambda p: Settings(layout={"domains": p.domains},
                                                  quality={"min_score": 100})
        job = upload(c, sample_book.path, auto_cleanup="true")
        done = wait(c, job["id"], "done", "failed")
        assert done["summary"]["quality"]["passed"] is False  # eşik 100: demo çeviri 100 olmaz
        assert mgr.source_pdf(job["id"]).exists()  # temizlenmedi
