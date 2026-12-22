"""Otomatik kalite kapılarının raporu."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, model_validator

from .geometry import BBox, Strict
from .quality import QualityReport


class Severity(StrEnum):
    INFO = "info"
    WARN = "warn"
    ERROR = "error"


class IssueCode(StrEnum):
    PLACEHOLDER_MISSING = "placeholder_missing"
    PLACEHOLDER_EXTRA = "placeholder_extra"
    STYLE_TAG_BROKEN = "style_tag_broken"
    BATCH_TAG_BROKEN = "batch_tag_broken"
    TERM_VIOLATION = "term_violation"
    OVERFLOW = "overflow"
    OVERLAP = "overlap"
    FIGURE_COLLISION = "figure_collision"
    MIN_FONT_REACHED = "min_font_reached"
    TOFU_GLYPH = "tofu_glyph"
    UNTRANSLATED = "untranslated"
    RESIDUAL_SOURCE = "residual_source"
    GRAPHICS_CHANGED = "graphics_changed"
    LOW_CONFIDENCE = "low_confidence"


class QAIssue(Strict):
    code: IssueCode
    severity: Severity
    page_index: int = Field(ge=0)
    block_id: str | None = None
    message: str
    bbox: BBox | None = None


class PageQA(Strict):
    page_index: int = Field(ge=0)
    preview_png: str | None = None
    diff_png: str | None = None
    issues: list[QAIssue] = []


class QAReport(Strict):
    document_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pages: list[PageQA]
    cost_usd: float = Field(default=0.0, ge=0)
    duration_s: float = Field(default=0.0, ge=0)
    source_pdf: str | None = None
    output_pdf: str | None = None
    units: int = Field(default=0, ge=0)
    translated: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    pending_review: int = Field(default=0, ge=0)
    #: Kalite kapısı skoru (v1.4.0); QA kapılarından bağımsız, çeviri kalitesini özetler
    quality: QualityReport | None = None

    def page(self, index: int) -> PageQA | None:
        return next((p for p in self.pages if p.page_index == index), None)

    def count(self, severity: Severity) -> int:
        return sum(1 for i in self.issues if i.severity is severity)

    @property
    def issues(self) -> list[QAIssue]:
        return [i for p in self.pages for i in p.issues]

    @property
    def totals(self) -> dict[IssueCode, int]:
        out: dict[IssueCode, int] = {}
        for i in self.issues:
            out[i.code] = out.get(i.code, 0) + 1
        return out

    @property
    def passed(self) -> bool:
        return not any(i.severity is Severity.ERROR for i in self.issues)

    @model_validator(mode="after")
    def _page_issue_consistency(self) -> QAReport:
        for p in self.pages:
            for i in p.issues:
                if i.page_index != p.page_index:
                    raise ValueError(f"sayfa {p.page_index} altında başka sayfanın sorunu var")
        return self
