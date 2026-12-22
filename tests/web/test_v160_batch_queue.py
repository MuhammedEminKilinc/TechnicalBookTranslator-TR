"""v1.6.0: çoklu PDF yükleme sırası, kuyruk numaraları, toplu iptal ve CLI `batch`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from techbook_tr.web import JobManager, create_app


class HoldQueue:
    """Hiçbir işi çalıştırmayan FIFO kuyruk: sıra numaralarını ve iptali sınar."""

    def __init__(self, handler: Any) -> None:
        self.order: list[str] = []

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def submit(self, job_id: str) -> None:
        if job_id not in self.order:
            self.order.append(job_id)

    def pending(self) -> list[str]:
        return list(self.order)

    def running(self) -> str | None:
        return None

    def worker_alive(self) -> bool:
        return True


def make_pdf(path: Path, text: str = "Hello world") -> Path:
    with pymupdf.open() as d:
        d.new_page().insert_text((72, 72), text)
        d.save(path)
    return path


@pytest.fixture
def client(tmp_path: Path):
    mgr = JobManager(tmp_path / "data", queue_factory=HoldQueue)
    with TestClient(create_app(manager=mgr)) as c:
        yield c


def post(c: TestClient, pdf: Path, name: str | None = None, data: bytes | None = None):
    body = data if data is not None else pdf.read_bytes()
    return c.post("/api/jobs", files={"file": (name or pdf.name, body, "application/pdf")},
                  data={"domains": "electrical", "ocr": "off", "profile": "local"})


def test_sequential_uploads_get_fifo_queue_positions(client: TestClient, tmp_path: Path) -> None:
    views = [post(client, make_pdf(tmp_path / f"k{i}.pdf")).json() for i in range(3)]
    assert [v["status"] for v in views] == ["queued"] * 3
    listed = {j["id"]: j for j in client.get("/api/jobs").json()}
    assert [listed[v["id"]]["queue_position"] for v in views] == [1, 2, 3]


def test_bad_file_does_not_block_valid_ones(client: TestClient, tmp_path: Path) -> None:
    good1 = post(client, make_pdf(tmp_path / "a.pdf"))
    bad = post(client, tmp_path / "x.pdf", data=b"not a pdf at all")
    good2 = post(client, make_pdf(tmp_path / "b.pdf"))
    assert (good1.status_code, bad.status_code, good2.status_code) == (201, 422, 201)
    assert len(client.get("/api/jobs").json()) == 2


def test_cancel_queued_cancels_waiting_jobs(client: TestClient, tmp_path: Path) -> None:
    ids = [post(client, make_pdf(tmp_path / f"k{i}.pdf")).json()["id"] for i in range(2)]
    r = client.post("/api/jobs/cancel-queued")
    assert r.status_code == 200 and r.json()["count"] == 2 and set(r.json()["cancelled"]) == set(ids)
    assert {j["status"] for j in client.get("/api/jobs").json()} == {"cancelled"}
    assert client.post("/api/jobs/cancel-queued").json()["count"] == 0


def test_single_endpoint_still_backward_compatible(client: TestClient, tmp_path: Path) -> None:
    r = post(client, make_pdf(tmp_path / "tek.pdf"))
    assert r.status_code == 201 and r.json()["filename"] == "tek.pdf"


def test_static_ui_has_multi_upload() -> None:
    root = Path(__file__).resolve().parents[2] / "src/techbook_tr/web/static"
    html = (root / "index.html").read_text(encoding="utf-8")
    js = (root / "app.js").read_text(encoding="utf-8")
    assert 'id="file"' in html and "multiple" in html and 'id="view-queue"' in html
    assert "kuyruğa ekle ve başlat" in js and "kitap sıraya alındı" in js


# ---- CLI batch -----------------------------------------------------------------------------


def test_collect_batch_pdfs_sorted_and_deduped(tmp_path: Path) -> None:
    from techbook_tr.cli import collect_batch_pdfs

    d = tmp_path / "kitaplar"
    d.mkdir()
    for n in ("b.pdf", "A.pdf", "c.txt", "C.PDF"):
        (d / n).write_bytes(b"%PDF")
    single = d / "b.pdf"
    got = collect_batch_pdfs([single, d])
    assert [p.name for p in got] == ["b.pdf", "A.pdf", "C.PDF"]


def test_batch_continues_after_failure_and_prints_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from techbook_tr import cli

    pdfs = [make_pdf(tmp_path / n) for n in ("a.pdf", "b.pdf", "c.pdf")]
    calls: list[list[str]] = []

    def fake_run(argv: list[str]) -> int:
        calls.append(argv)
        return 1 if argv[0].endswith("b.pdf") else 0

    monkeypatch.setattr(cli, "_run_translate", fake_run)
    monkeypatch.setenv("TECHBOOK_WORK_DIR", str(tmp_path / "work"))
    r = CliRunner().invoke(cli.app, ["batch", str(tmp_path), "--fake", "--domain", "mechanical",
                                     "--out-dir", str(tmp_path / "out")])
    assert r.exit_code == 1, r.output
    assert [Path(c[0]).name for c in calls] == ["a.pdf", "b.pdf", "c.pdf"]
    assert "--fake" in calls[0] and calls[0][calls[0].index("--domain") + 1] == "mechanical"
    assert calls[0][-2:] == ["-o", str(tmp_path / "out" / "a_tr.pdf")]
    assert "Toplam 3 kitap: 2 tamam, 1 hata" in r.output
    assert pdfs  # dosyalar oluştu


def test_batch_bad_pdf_is_one_line_error_without_spawning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from techbook_tr import cli

    good = make_pdf(tmp_path / "a.pdf")
    bad = tmp_path / "b.pdf"
    bad.write_bytes(b"not a pdf")
    calls: list[str] = []
    monkeypatch.setattr(cli, "_run_translate", lambda argv: calls.append(argv[0]) or 0)
    monkeypatch.setenv("TECHBOOK_WORK_DIR", str(tmp_path / "work"))
    r = CliRunner().invoke(cli.app, ["batch", str(good), str(bad), "--fake"])
    assert r.exit_code == 1
    assert calls == [str(good)]
    assert "Traceback" not in r.output and "PDF açılamadı (b.pdf)" in r.output
    assert "2 kitap: 1 tamam, 1 hata" in r.output
