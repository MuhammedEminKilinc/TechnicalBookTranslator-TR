"""Katmanlar arası veri sözleşmeleri (Pydantic v2)."""

from .document import (
    NON_TRANSLATABLE_KINDS,
    BlockKind,
    DocumentIR,
    FontInfo,
    ImageLabelInfo,
    LayoutBlock,
    PageKind,
    PageLayout,
    RegionTag,
    RenderPlan,
    SkipReason,
    SpanRole,
    TableCellInfo,
    TextLine,
    TextSpan,
)
from .geometry import BBox, Strict
from .glossary import DomainProfile, Glossary, GlossaryEntry, TermOrigin, TermPolicy
from .qa import IssueCode, PageQA, QAIssue, QAReport, Severity
from .review import ReviewDecision, ReviewFile, ReviewItem, ReviewReason
from .translation import (
    BatchIntegrityError,
    ModelTier,
    Placeholder,
    PlaceholderKind,
    TranslationBatch,
    TranslationResult,
    TranslationStatus,
    TranslationUnit,
    placeholder_multiset,
    style_tags_balanced,
)

__all__ = [
    "NON_TRANSLATABLE_KINDS", "BBox", "BatchIntegrityError", "BlockKind", "DocumentIR",
    "DomainProfile", "FontInfo", "Glossary", "GlossaryEntry", "ImageLabelInfo", "IssueCode", "LayoutBlock",
    "ModelTier", "PageKind", "PageLayout", "PageQA", "Placeholder", "PlaceholderKind",
    "QAIssue", "QAReport", "RegionTag", "RenderPlan", "ReviewDecision", "ReviewFile", "ReviewItem",
    "ReviewReason", "Severity", "SkipReason", "SpanRole", "Strict", "TableCellInfo", "TermOrigin", "TermPolicy", "TextLine",
    "TextSpan", "TranslationBatch", "TranslationResult", "TranslationStatus", "TranslationUnit",
    "placeholder_multiset", "style_tags_balanced",
]
