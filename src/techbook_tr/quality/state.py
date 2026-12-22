"""İkinci kontrol durumu (`quality_state.json`): hakem puanları ve DeepL denemeleri.

Aynı çeviri için hakem/DeepL yeniden çağrılmaz (kota ve süre korunur). Kayıtlar çeviri metninin
parmak iziyle eşleşir; çeviri değişirse eski puan geçersizdir.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..fsutil import atomic_write_text


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


class QualityState:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.judge: dict[str, dict[str, object]] = {}
        self.deepl_tried: dict[str, str] = {}
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self.judge = dict(data.get("judge", {}))
                self.deepl_tried = dict(data.get("deepl_tried", {}))
            except (ValueError, OSError):
                pass  # bozuk durum: puanlar yeniden üretilir

    def get_judge(self, unit_id: str, translation: str) -> tuple[float, str | None] | None:
        e = self.judge.get(unit_id)
        if e and e.get("h") == text_hash(translation):
            note = e.get("note")
            return float(e["score"]), (str(note) if note else None)  # type: ignore[arg-type]
        return None

    def set_judge(self, unit_id: str, translation: str, score: float, note: str | None) -> None:
        self.judge[unit_id] = {"score": score, "note": note, "h": text_hash(translation)}

    def deepl_done(self, unit_id: str, source: str) -> bool:
        return self.deepl_tried.get(unit_id) == text_hash(source)

    def mark_deepl(self, unit_id: str, source: str) -> None:
        self.deepl_tried[unit_id] = text_hash(source)

    def save(self) -> None:
        atomic_write_text(self.path, json.dumps(
            {"judge": self.judge, "deepl_tried": self.deepl_tried}, ensure_ascii=False, indent=1))
