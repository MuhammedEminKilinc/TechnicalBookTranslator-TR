"""PDF analiz katmanı: span/font/bbox çıkarımı, blok tipleme, okuma sırası, taranmış sayfa OCR'ı."""

from .base import DetectedRegion, LayoutBackend, RegionDetector
from .block_typing import code_text
from .ocr_backend import OcrBackend, OcrPageAnalyzer, RapidOcrEngine, build_backend
from .pymupdf_backend import PyMuPDFBackend

__all__ = ["DetectedRegion", "LayoutBackend", "OcrBackend", "OcrPageAnalyzer", "PyMuPDFBackend",
           "RapidOcrEngine", "RegionDetector", "build_backend", "code_text"]
