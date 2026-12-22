"""Adım 6: PDF yeniden oluşturma (fontlar, redaction, sığdırma, tek/çift dilli çıktı)."""

from .bilingual import side_by_side
from .collision import block_obstacles, check_collisions, expansion_area, figure_obstacles
from .fit import FitResult, Fitter, parse_styled, split_words
from .fonts import TURKISH_CHARS, FontFace, FontRegistry, color_hex, color_rgb
from .monolingual import plan_page, reconstruct, render_page, render_previews, save_pdf
from .pipeline import TranslateSummary, apply_translations, parse_pages, translate_pdf
from .redact import is_redactable, kept_span_boxes, redact_blocks, redact_spans

__all__ = [
    "TURKISH_CHARS", "FitResult", "Fitter", "FontFace", "FontRegistry", "TranslateSummary",
    "apply_translations", "block_obstacles", "check_collisions", "color_hex", "color_rgb",
    "expansion_area", "figure_obstacles", "is_redactable", "kept_span_boxes", "parse_pages",
    "parse_styled", "plan_page", "reconstruct", "redact_blocks", "redact_spans", "render_page",
    "render_previews", "save_pdf", "side_by_side", "split_words", "translate_pdf",
]
