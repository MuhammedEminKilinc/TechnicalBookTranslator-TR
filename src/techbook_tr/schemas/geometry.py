"""Geometri temel tipleri. Koordinatlar PDF noktası (pt), PyMuPDF'in sol-üst orijinli sistemi."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, model_validator


class Strict(BaseModel):
    """Tüm şemaların tabanı: beklenmeyen alanı reddeder, atamada doğrular."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class BBox(Strict):
    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def _ordered(self) -> BBox:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(f"bbox köşeleri ters: {self.x0, self.y0, self.x1, self.y1}")
        return self

    @classmethod
    def from_tuple(cls, t: tuple[float, float, float, float] | list[float]) -> BBox:
        x0, y0, x1, y1 = t
        return cls(x0=x0, y0=y0, x1=x1, y1=y1)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)

    def intersection(self, other: BBox) -> BBox | None:
        x0, y0 = max(self.x0, other.x0), max(self.y0, other.y0)
        x1, y1 = min(self.x1, other.x1), min(self.y1, other.y1)
        if x1 <= x0 or y1 <= y0:
            return None
        return BBox(x0=x0, y0=y0, x1=x1, y1=y1)

    def intersects(self, other: BBox, tol: float = 0.5) -> bool:
        """`tol` pt'den büyük örtüşme varsa True (kenar teması çakışma sayılmaz)."""
        inter = self.intersection(other)
        return inter is not None and inter.width > tol and inter.height > tol

    def iou(self, other: BBox) -> float:
        inter = self.intersection(other)
        if inter is None:
            return 0.0
        union = self.area + other.area - inter.area
        return inter.area / union if union > 0 else 0.0

    def union(self, other: BBox) -> BBox:
        return BBox(
            x0=min(self.x0, other.x0),
            y0=min(self.y0, other.y0),
            x1=max(self.x1, other.x1),
            y1=max(self.y1, other.y1),
        )

    def expand(self, d: float) -> BBox:
        return BBox(x0=self.x0 - d, y0=self.y0 - d, x1=self.x1 + d, y1=self.y1 + d)

    def contains(self, other: BBox, tol: float = 0.5) -> bool:
        return (
            other.x0 >= self.x0 - tol
            and other.y0 >= self.y0 - tol
            and other.x1 <= self.x1 + tol
            and other.y1 <= self.y1 + tol
        )
