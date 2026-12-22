"""Çalışma dizini ve checkpoint'ler: `--resume` yalnızca eksik/bayat adımları çalıştırır.

    <work_dir>/
      ingested.json      DocumentIR (çeviri öncesi)
      glossary.json      kitap sözlüğü (kullanıcı düzenleyebilir → LLM'siz yeniden hedefleme)
      glossary.partial.json  yarım kalan otomatik sözlük çevirisi (--resume kaldığı yerden)
      translated.json    birim çevirileri + çeviri anındaki sözlük karşılıkları
      needs_review.json  insan incelemesi (kararlar LLM'siz uygulanır)
      output.pdf         (varsayılan çıktı yolu)
      render_qa.json     yerleşim sorunları (taşma, çakışma, glif …)
      qa_report.json / qa_report.html / qa/*.png
      state.json         her adımın girdi anahtarı (bayatlık denetimi)
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from ..fsutil import atomic_write_text
from ..schemas.glossary import Glossary
from ..schemas.translation import TranslationResult


def file_sha(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def key_of(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def glossary_targets(g: Glossary | None) -> dict[str, str | None]:
    return {e.source: e.target for e in g.entries} if g is not None else {}


class TranslatedFile(BaseModel):
    """translated.json: ham birim çevirileri (insan kararları burada değil, needs_review'da)."""

    schema_version: str = "1.0"
    document_sha256: str
    translator: str = ""
    glossary_targets: dict[str, str | None] = {}
    results: list[TranslationResult] = []


class WorkDir:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.state: dict[str, Any] = {}
        if self.state_path.exists():
            try:
                loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                self.state = loaded if isinstance(loaded, dict) else {}
            except (json.JSONDecodeError, UnicodeDecodeError, OSError):
                self.state = {}

    # yollar
    @property
    def state_path(self) -> Path:
        return self.root / "state.json"

    @property
    def ingested(self) -> Path:
        return self.root / "ingested.json"

    @property
    def glossary(self) -> Path:
        return self.root / "glossary.json"

    @property
    def glossary_partial(self) -> Path:
        return self.root / "glossary.partial.json"

    @property
    def translated(self) -> Path:
        return self.root / "translated.json"

    @property
    def review(self) -> Path:
        return self.root / "needs_review.json"

    @property
    def output(self) -> Path:
        return self.root / "output.pdf"

    @property
    def render_qa(self) -> Path:
        return self.root / "render_qa.json"

    @property
    def quality_json(self) -> Path:
        return self.root / "quality.json"

    @property
    def quality_state(self) -> Path:
        return self.root / "quality_state.json"

    @property
    def qa_json(self) -> Path:
        return self.root / "qa_report.json"

    @property
    def qa_html(self) -> Path:
        return self.root / "qa_report.html"

    # durum
    def fresh(self, stage: str, key: str, *outputs: Path) -> bool:
        st = self.state.get(stage) or {}
        return st.get("key") == key and all(p.exists() for p in outputs)

    def mark(self, stage: str, key: str, **extra: Any) -> None:
        self.state[stage] = {"key": key, "at": datetime.now(UTC).isoformat(timespec="seconds"),
                             **extra}
        self.save_state()

    def save_state(self) -> None:
        atomic_write_text(self.state_path, json.dumps(self.state, indent=2, ensure_ascii=False))

    def write_json(self, path: Path, model: BaseModel) -> None:
        """Atomik yazım: kesinti yarım dosya bırakmaz."""
        atomic_write_text(path, model.model_dump_json(indent=2))

    def load_translated(self, document_sha256: str) -> TranslatedFile | None:
        if not self.translated.exists():
            return None
        try:
            tf = TranslatedFile.model_validate_json(self.translated.read_text(encoding="utf-8"))
        except (ValidationError, UnicodeDecodeError, OSError):
            return None
        return tf if tf.document_sha256 == document_sha256 else None


__all__ = ["TranslatedFile", "WorkDir", "file_sha", "glossary_targets", "key_of"]
