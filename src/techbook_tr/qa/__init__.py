"""Adım 7: kalite kapıları, görsel fark ve QA raporu (JSON + HTML)."""

from .gates import (
    PageMapping,
    collect,
    output_gates,
    page_mappings,
    run_gates,
    text_regions,
    translation_gates,
)
from .report import build_html, pick_visual_pages, render_visuals, write_reports
from .visual import changed_outside, save_diff, save_preview

__all__ = [
    "PageMapping", "build_html", "changed_outside", "collect", "output_gates", "page_mappings",
    "pick_visual_pages", "render_visuals", "run_gates", "save_diff", "save_preview",
    "text_regions", "translation_gates", "write_reports",
]
