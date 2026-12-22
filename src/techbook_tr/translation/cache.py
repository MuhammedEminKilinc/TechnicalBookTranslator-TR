"""SQLite içerik-hash önbelleği: aynı model + mesajlar + parametreler → aynı yanıt.

`--resume` veya yeniden çalıştırmada LLM'e tekrar gitmeden önceki yanıtlar kullanılır.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class TranslationCache:
    def __init__(self, path: Path | str) -> None:
        is_mem = str(path) == ":memory:"
        if not is_mem:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False, timeout=10.0)
        self._closed = False
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA busy_timeout=10000")
            if not is_mem:
                self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, model TEXT NOT NULL,"
                " response TEXT NOT NULL, created REAL NOT NULL)"
            )
            self._db.commit()

    def __enter__(self) -> TranslationCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def key(payload: dict[str, Any]) -> str:
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT response FROM llm_cache WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    def put(self, key: str, model: str, response: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, ?)",
                             (key, model, response, time.time()))
            self._db.commit()

    def delete(self, key: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM llm_cache WHERE key = ?", (key,))
            self._db.commit()

    def clear(self) -> int:
        """Tüm önbellek kayıtlarını siler ve SQLite dosyasını küçültür (VACUUM)."""
        with self._lock:
            n = int(self._db.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0])
            self._db.execute("DELETE FROM llm_cache")
            self._db.commit()
            self._db.execute("VACUUM")
            return n

    def __len__(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._db.close()


__all__ = ["TranslationCache"]
