"""Web depolama/önbellek temizliği, otomatik temizleme ve CLI `clean` testleri."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from techbook_tr.cli import app as cli_app
from techbook_tr.translation.cache import TranslationCache
from techbook_tr.web import JobManager, create_app
from techbook_tr.web.jobs import demo_translator_factory
from tests.fixtures.sample_book import SampleManifest
from tests.web.test_web_api import make_client, upload, wait


def test_storage_stats_and_job_prune_keeps_output_pdf(
    tmp_path: Path, sample_book: SampleManifest,
) -> None:
    with make_client(tmp_path, demo_translator_factory(0.0)) as c:
        job = upload(c, sample_book.path)
        done = wait(c, job["id"], "done", "failed")
        assert done["status"] == "done"
        assert done["size_bytes"] > 0
        assert done["artifacts_bytes"] > 0
        assert done["has_source"] is True
        assert done["has_output"] is True

        st_before = c.get("/api/storage").json()
        assert st_before["jobs_count"] == 1
        assert st_before["finished_jobs"] == 1
        assert st_before["artifacts_bytes"] > 0

        res = c.post(f"/api/jobs/{job['id']}/prune")
        assert res.status_code == 200
        body = res.json()
        assert body["freed_bytes"] > 0
        assert body["remaining_bytes"] > 0

        # Çıktı PDF ve sözlük korunmalı, kaynak PDF 404 dönmeli
        dl = c.get(f"/api/jobs/{job['id']}/download")
        assert dl.status_code == 200 and dl.content[:4] == b"%PDF"
        assert c.get(f"/api/jobs/{job['id']}/glossary").status_code == 200
        assert c.get(f"/api/jobs/{job['id']}/source").status_code == 404

        outs = c.get(f"/api/jobs/{job['id']}/outputs").json()
        assert outs["output_pdf"] is True
        assert outs["source_pdf"] is False
        assert outs["artifacts_bytes"] == 0

        after_job = c.get(f"/api/jobs/{job['id']}").json()
        assert after_job["has_source"] is False
        assert after_job["has_output"] is True
        assert after_job["artifacts_bytes"] == 0


def test_auto_cleanup_prunes_intermediates_on_completion(
    tmp_path: Path, sample_book: SampleManifest,
) -> None:
    with make_client(tmp_path, demo_translator_factory(0.0)) as c:
        job = upload(c, sample_book.path, auto_cleanup="true")
        done = wait(c, job["id"], "done", "failed")
        assert done["status"] == "done"
        assert done["has_output"] is True
        assert done["has_source"] is False
        assert done["artifacts_bytes"] == 0
        dl = c.get(f"/api/jobs/{job['id']}/download")
        assert dl.status_code == 200 and dl.content[:4] == b"%PDF"


def test_storage_clean_modes_and_seed_safety(
    tmp_path: Path, sample_book: SampleManifest, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from techbook_tr.glossary.io import save_glossary
    from techbook_tr.schemas.glossary import DomainProfile, Glossary

    seed_dir = tmp_path / "user_seeds"
    seed_dir.mkdir()
    seed_file = seed_dir / "electrical.json"
    save_glossary(Glossary(domain=DomainProfile(domain="electrical", rule_profiles=["electrical"])),
                  seed_file)
    seed_before = seed_file.read_text(encoding="utf-8")
    monkeypatch.setenv("TECHBOOK_GLOSSARY__USER_SEED_DIR", str(seed_dir))

    with make_client(tmp_path, demo_translator_factory(0.0)) as c:
        # Sahte LLM önbelleği oluştur
        cache_path = tmp_path / "cache.sqlite"
        cache = TranslationCache(cache_path)
        for i in range(50):
            cache.put(f"k{i}", "qwen3:8b", "X" * 2000)
        cache.close()
        assert cache_path.exists() and cache_path.stat().st_size > 10_000

        job = upload(c, sample_book.path)
        done = wait(c, job["id"], "done", "failed")
        assert done["status"] == "done", done.get("error")

        # 1) Yalnızca LLM önbelleği
        r1 = c.post("/api/storage/clean", json={"mode": "cache"})
        assert r1.status_code == 200
        assert r1.json()["freed_bytes"] > 0
        assert r1.json()["storage"]["cache_bytes"] == 0
        assert c.get(f"/api/jobs/{job['id']}").status_code == 200

        # 2) Ara dosyalar (iş ve çıktı PDF korunur)
        r2 = c.post("/api/storage/clean", json={"mode": "artifacts"})
        assert r2.status_code == 200
        assert r2.json()["pruned_jobs"] == 1
        assert c.get(f"/api/jobs/{job['id']}/download").status_code == 200

        # 3) Tüm bitmiş işler
        r3 = c.post("/api/storage/clean", json={"mode": "all_finished"})
        assert r3.status_code == 200
        assert r3.json()["deleted_jobs"] == 1
        assert c.get("/api/jobs").json() == []

    # Kalıcı kullanıcı tohum sözlüğü ASLA silinmemeli
    assert seed_file.exists() and seed_file.read_text(encoding="utf-8") == seed_before


def test_translation_cache_clear(tmp_path: Path) -> None:
    p = tmp_path / "c.sqlite"
    c = TranslationCache(p)
    c.put("a", "m", "hello")
    c.put("b", "m", "world")
    assert len(c) == 2
    assert c.clear() == 2
    assert len(c) == 0
    c.close()


def test_cli_clean_command(tmp_path: Path, sample_book: SampleManifest) -> None:
    data_dir = tmp_path / "web"
    mgr = JobManager(data_dir, translator_factory=demo_translator_factory(0.0),
                     cache_path=tmp_path / "cache.sqlite")
    app = create_app(manager=mgr)
    from fastapi.testclient import TestClient

    with TestClient(app) as c:
        job = upload(c, sample_book.path)
        wait(c, job["id"], "done", "failed")

    runner = CliRunner()
    res = runner.invoke(cli_app, ["clean", "--mode", "artifacts", "--data-dir", str(data_dir)])
    assert res.exit_code == 0, res.output
    assert "Temizlik tamamlandı" in res.output
    assert (data_dir / "jobs" / job["id"] / "work" / "output.pdf").exists()
    assert not (data_dir / "jobs" / job["id"] / "source.pdf").exists()


def test_ui_html_has_storage_and_multilang_copy(tmp_path: Path) -> None:
    with make_client(tmp_path, demo_translator_factory(0.0)) as c:
        html = c.get("/").text
        assert "ver-badge" in html
        assert "storage-pill" in html
        assert "btn-theme" in html
        assert "auto-cleanup" in html
        assert "st-clean-artifacts" in html
        assert "İngilizce açıklamalar" not in html
        u = c.get("/api/meta").json()["ui_defaults"]
        assert u["translate_tables"] is True
        assert u["translate_images"] is True
        assert u["auto_glossary"] is True
        assert u["pause_after_glossary"] is False
        assert u["auto_cleanup"] is False  # kullanıcı söyleyene kadar temizlik yok
