"""Ingestion katmanının arayüzleri."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from techbook_tr.schemas import BBox, DocumentIR


@runtime_checkable
class LayoutBackend(Protocol):
    """PDF → DocumentIR. Somut uygulamalar: PyMuPDFBackend (varsayılan)."""

    name: str

    def analyze(self, pdf_path: Path, pages: Sequence[int] | None = None) -> DocumentIR: ...


@dataclass(frozen=True)
class DetectedRegion:
    label: str  # "figure" | "table" | "formula" | "text" | "title" ...
    bbox: BBox
    score: float


@runtime_checkable
class RegionDetector(Protocol):
    """Görsel bölge tespiti (DocLayout-YOLO gibi). Sezgisel sınıflamaya ikinci görüş verir.

    GPU belleği sınırlı (8 GB) olduğundan pipeline tüm sayfaların analizi bittiğinde
    `release()` çağırır; LLM aşaması ancak bundan sonra başlar.
    """

    def detect(self, page_png: bytes, page_size: tuple[float, float]) -> list[DetectedRegion]: ...

    def release(self) -> None: ...
