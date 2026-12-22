"""Güvenli dosya yazımı: geçici dosya + fsync + atomik yer değiştirme (çökmede yarım dosya kalmaz)."""

from __future__ import annotations

import os
from pathlib import Path


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """`path`'e atomik yazar; elektrik/çökme sonrası dosya ya eski ya yeni içeriktedir.

    NTFS'te `write_text` + `replace` kesintide sıfır uzunluklu dosya bırakabildiğinden veri
    önce diske `fsync` ile zorlanır.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding=encoding, newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def quarantine(path: Path, reason: str = "bozuk") -> Path | None:
    """Okunamayan dosyayı silmeden `.bozuk-<zaman>.bak` olarak kenara alır (insan kararları kaybolmasın)."""
    import time

    if not path.exists():
        return None
    dest = path.with_name(f"{path.name}.{reason}-{time.strftime('%Y%m%d-%H%M%S')}.bak")
    try:
        path.replace(dest)
    except OSError:
        return None
    return dest


__all__ = ["atomic_write_text", "quarantine"]
