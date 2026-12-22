"""Koruma katmanı: maskeleme (yer tutucular) ve çeviri bütünlük doğrulaması."""

from .integrity import (
    IntegrityReport,
    IntegrityValidator,
    canonical_number,
    numbers_outside_placeholders,
)
from .masker import REF_LABELS_TR, mask_block, mask_document, mask_text, translate_ref, unmask
from .patterns import Match, find_all

__all__ = [
    "REF_LABELS_TR", "IntegrityReport", "IntegrityValidator", "Match", "canonical_number", "find_all",
    "mask_block", "mask_document", "mask_text", "numbers_outside_placeholders", "translate_ref", "unmask",
]
