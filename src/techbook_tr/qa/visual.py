"""Görsel QA: sayfa önizleme PNG'si (sorun kutuları işaretli) ve orijinal ↔ çıktı piksel farkı."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw

from ..schemas.geometry import BBox
from ..schemas.qa import QAIssue, Severity

SEVERITY_RGB = {Severity.ERROR: (220, 38, 38), Severity.WARN: (234, 140, 0),
                Severity.INFO: (37, 99, 235)}


def page_clip(page: pymupdf.Page, x_offset: float, width: float | None = None) -> pymupdf.Rect:
    """Çıktı sayfasında kaynak sayfaya karşılık gelen bölge (çift dilli: sağ yarı)."""
    r = page.rect
    w = width if width is not None else r.width - x_offset
    return pymupdf.Rect(r.x0 + x_offset, r.y0, r.x0 + x_offset + w, r.y1)


def render_gray(page: pymupdf.Page, clip: pymupdf.Rect, dpi: int) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, clip=clip, colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[:, :pix.width]


def render_rgb(page: pymupdf.Page, clip: pymupdf.Rect, dpi: int) -> Image.Image:
    pix = page.get_pixmap(dpi=dpi, clip=clip, colorspace=pymupdf.csRGB, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def _same_shape(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    return a[:h, :w], b[:h, :w]


def changed_outside(src: np.ndarray, out: np.ndarray, masks: Sequence[BBox], *, dpi: int,
                    tol: int) -> tuple[int, BBox | None]:
    """Maske (metin alanları) dışında değişen piksel sayısı ve değişimin pt cinsinden kutusu."""
    src, out = _same_shape(src, out)
    diff = np.abs(src.astype(np.int16) - out.astype(np.int16)) > tol
    k = dpi / 72.0
    h, w = diff.shape
    for m in masks:
        x0, y0 = max(0, int(m.x0 * k) - 1), max(0, int(m.y0 * k) - 1)
        x1, y1 = min(w, int(np.ceil(m.x1 * k)) + 1), min(h, int(np.ceil(m.y1 * k)) + 1)
        if x1 > x0 and y1 > y0:
            diff[y0:y1, x0:x1] = False
    n = int(diff.sum())
    if n == 0:
        return 0, None
    ys, xs = np.nonzero(diff)
    return n, BBox(x0=xs.min() / k, y0=ys.min() / k, x1=(xs.max() + 1) / k, y1=(ys.max() + 1) / k)


def save_preview(page: pymupdf.Page, clip: pymupdf.Rect, path: Path, *, dpi: int,
                 issues: Sequence[QAIssue] = ()) -> Path:
    """Çıktı sayfasının PNG'si; bbox'lı sorunlar önem rengine göre çerçevelenir."""
    img = render_rgb(page, clip, dpi)
    k = dpi / 72.0
    draw = ImageDraw.Draw(img)
    for i in issues:
        if i.bbox is None:
            continue
        b = i.bbox
        draw.rectangle([b.x0 * k - 2, b.y0 * k - 2, b.x1 * k + 2, b.y1 * k + 2],
                       outline=SEVERITY_RGB[i.severity], width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path


def save_diff(src_page: pymupdf.Page, src_clip: pymupdf.Rect, out_page: pymupdf.Page,
              out_clip: pymupdf.Rect, path: Path, *, dpi: int, tol: int) -> Path:
    """Fark görseli: soluk çıktı üstünde kırmızı = eklenen mürekkep, mavi = silinen mürekkep."""
    a, b = _same_shape(render_gray(src_page, src_clip, dpi), render_gray(out_page, out_clip, dpi))
    a16, b16 = a.astype(np.int16), b.astype(np.int16)
    base = (255 - (255 - b16) * 0.3).astype(np.uint8)
    rgb = np.stack([base, base, base], axis=-1)
    added = (a16 - b16) > tol  # çıktı daha koyu: yeni metin/çizgi
    removed = (b16 - a16) > tol  # orijinal daha koyu: silinen içerik
    rgb[added] = (220, 38, 38)
    rgb[removed] = (37, 99, 235)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, "RGB").save(path, optimize=True)
    return path


__all__ = ["SEVERITY_RGB", "changed_outside", "page_clip", "render_gray", "render_rgb",
           "save_diff", "save_preview"]
