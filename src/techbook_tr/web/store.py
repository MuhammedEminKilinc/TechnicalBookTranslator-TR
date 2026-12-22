"""İş kayıtları ve olay günlüğü: tek dosyalık SQLite (WAL), harici servis yok."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

ACTIVE = ("queued", "running", "cancelling")
TERMINAL = ("done", "failed", "cancelled", "interrupted")
#: Kullanıcı kararı bekleyen (çalışmayan, kuyrukta olmayan) durumlar
WAITING = ("awaiting_glossary",)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    status TEXT NOT NULL,
    filename TEXT NOT NULL,
    params TEXT NOT NULL,
    run INTEGER NOT NULL DEFAULT 0,
    snapshot TEXT,
    summary TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    run INTEGER NOT NULL,
    ts REAL NOT NULL,
    stage TEXT,
    kind TEXT NOT NULL,
    message TEXT NOT NULL,
    data TEXT
);
CREATE INDEX IF NOT EXISTS events_job ON events(job_id, seq);
"""


class JobStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=10.0)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA busy_timeout=10000")
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ------------------------------------------------------------------ işler

    def create(self, job_id: str, filename: str, params: dict[str, Any]) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            self._db.execute(
                "INSERT INTO jobs(id, created_at, updated_at, status, filename, params) "
                "VALUES (?, ?, ?, 'queued', ?, ?)", (job_id, now, now, filename, json.dumps(params)))
        job = self.get(job_id)
        assert job is not None
        return job

    def update(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        cols, vals = [], []
        for k, v in fields.items():
            if k not in ("status", "run", "snapshot", "summary", "error", "params"):
                raise KeyError(k)
            cols.append(f"{k} = ?")
            vals.append(json.dumps(v, ensure_ascii=False) if k in ("snapshot", "summary", "params")
                        and v is not None else v)
        with self._lock:
            self._db.execute(f"UPDATE jobs SET {', '.join(cols)}, updated_at = ? WHERE id = ?",
                             (*vals, time.time(), job_id))

    def transition(self, job_id: str, expected_statuses: tuple[str, ...], **fields: Any) -> bool:
        """Atomik durum geçişi: yalnızca mevcut durum `expected_statuses` içindeyse günceller."""
        if not fields or not expected_statuses:
            return False
        cols, vals = [], []
        for k, v in fields.items():
            if k not in ("status", "run", "snapshot", "summary", "error", "params"):
                raise KeyError(k)
            cols.append(f"{k} = ?")
            vals.append(json.dumps(v, ensure_ascii=False) if k in ("snapshot", "summary", "params")
                        and v is not None else v)
        q = ",".join("?" * len(expected_statuses))
        with self._lock:
            cur = self._db.execute(
                f"UPDATE jobs SET {', '.join(cols)}, updated_at = ? "
                f"WHERE id = ? AND status IN ({q})",
                (*vals, time.time(), job_id, *expected_statuses),
            )
            return cur.rowcount > 0

    def all_ids(self) -> set[str]:
        """Limit olmadan tüm kayıtlı iş kimlikleri (yetim dizin temizliği için)."""
        with self._lock:
            rows = self._db.execute("SELECT id FROM jobs").fetchall()
        return {str(r["id"]) for r in rows}

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row(row) if row else None

    def list(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                                    (limit,)).fetchall()
        return [self._row(r) for r in rows]

    def by_status(self, *statuses: str) -> list[dict[str, Any]]:
        q = ",".join("?" * len(statuses))
        with self._lock:
            rows = self._db.execute(f"SELECT * FROM jobs WHERE status IN ({q}) ORDER BY created_at",
                                    statuses).fetchall()
        return [self._row(r) for r in rows]

    def delete(self, job_id: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM events WHERE job_id = ?", (job_id,))
            self._db.execute("DELETE FROM jobs WHERE id = ?", (job_id,))

    def vacuum(self) -> None:
        """Silinen işlerden kalan SQLite boş sayfalarını diske geri verir."""
        with self._lock:
            self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._db.execute("VACUUM")

    @staticmethod
    def _row(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        for k in ("params", "snapshot", "summary"):
            d[k] = json.loads(d[k]) if d.get(k) else None
        return d

    # ------------------------------------------------------------------ olaylar

    def add_event(self, job_id: str, run: int, ts: float, stage: str | None, kind: str,
                  message: str, data: dict[str, Any] | None = None) -> int:
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO events(job_id, run, ts, stage, kind, message, data) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (job_id, run, ts, stage, kind, message,
                 json.dumps(data, ensure_ascii=False, default=str) if data else None))
            return int(cur.lastrowid or 0)

    def events(self, job_id: str, after: int = 0, limit: int = 500) -> list[dict[str, Any]]:
        """`after`'dan sonraki olaylar (artan); `after=0` → son `limit` olay."""
        with self._lock:
            if after <= 0:
                rows = self._db.execute(
                    "SELECT * FROM (SELECT * FROM events WHERE job_id = ? ORDER BY seq DESC "
                    "LIMIT ?) ORDER BY seq", (job_id, limit)).fetchall()
            else:
                rows = self._db.execute(
                    "SELECT * FROM events WHERE job_id = ? AND seq > ? ORDER BY seq LIMIT ?",
                    (job_id, after, limit)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["data"] = json.loads(d["data"]) if d["data"] else {}
            out.append(d)
        return out


__all__ = ["ACTIVE", "TERMINAL", "WAITING", "JobStore"]
