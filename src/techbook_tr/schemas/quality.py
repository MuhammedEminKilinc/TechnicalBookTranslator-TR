"""Kalite kapısı çıktıları: birim/sayfa/belge skoru, vitrin hedefleri, uyarılar (`quality.json`)."""

from __future__ import annotations

from pydantic import Field

from .geometry import Strict

#: (alt sınır, ad) — ≥95 mükemmel, 90-95 iyi, 80-90 orta, <80 yetersiz
BANDS: tuple[tuple[float, str], ...] = ((95.0, "Mükemmel"), (90.0, "İyi"), (80.0, "Orta"))


def quality_band(score: float) -> str:
    for low, name in BANDS:
        if score >= low:
            return name
    return "Yetersiz"


class UnitScore(Strict):
    unit_id: str
    page_index: int = Field(ge=0)
    words: int = Field(ge=1)
    total: float = Field(ge=0, le=100)
    integrity: float = Field(ge=0, le=100)
    terms: float = Field(ge=0, le=100)
    completeness: float = Field(ge=0, le=100)
    foreign: float = Field(ge=0, le=100)
    judge: float | None = Field(default=None, ge=0, le=100)
    note: str | None = None


class PageScore(Strict):
    page_index: int = Field(ge=0)
    score: float = Field(ge=0, le=100)
    #: Yerleşim cezası öncesi metin skoru
    text_score: float = Field(default=100, ge=0, le=100)
    units: int = Field(ge=0)
    layout_penalty: float = Field(default=0, ge=0)
    #: İlk izlenim sayfası mı (kapak/ilk N sayfa/bölüm başı) ve hedef skoru
    showcase: bool = False
    target: float | None = None
    met: bool = True


class DeepLUsage(Strict):
    enabled: bool = False
    chars_used_run: int = Field(default=0, ge=0)
    character_count: int | None = None
    character_limit: int | None = None
    units_translated: int = Field(default=0, ge=0)
    disabled_reason: str | None = None


class QualityReport(Strict):
    score: float = Field(ge=0, le=100)
    band: str
    threshold: float
    #: Yerleşim cezası öncesi metin kalitesi (belge geneli)
    text_score: float = Field(default=100, ge=0, le=100)
    passed: bool
    units: int = Field(ge=0)
    unresolved: int = Field(ge=0)
    unresolved_ratio: float = Field(ge=0)
    judged_units: int = Field(default=0, ge=0)
    auto_accepted: int = Field(default=0, ge=0)
    deepl: DeepLUsage = DeepLUsage()
    pages: list[PageScore] = []
    #: İnsan okuyabilir uyarı noktaları (revize için); boşsa tüm kriterler sağlandı
    warnings: list[str] = []
    notes: list[str] = []
    #: En düşük skorlu birimler (revize listesi)
    worst_units: list[UnitScore] = []

    def page(self, index: int) -> PageScore | None:
        return next((p for p in self.pages if p.page_index == index), None)
