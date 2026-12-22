"""Yan yana çift dilli çıktı: sol sayfa orijinal, sağ sayfa Türkçe."""

from __future__ import annotations

from collections.abc import Sequence

import pymupdf


def _show_page(dst: pymupdf.Page, rect: pymupdf.Rect, src_doc: pymupdf.Document, pno: int) -> None:
    """`/Rotate != 0` kaynak sayfalarda PyMuPDF kırpma hatasını önleyerek sayfayı yerleştirir."""
    sp = src_doc[pno]
    rot = sp.rotation
    if not rot:
        dst.show_pdf_page(rect, src_doc, pno)
        return
    sp.set_rotation(0)
    try:
        dst.show_pdf_page(rect, src_doc, pno, rotate=-rot)
    finally:
        sp.set_rotation(rot)


def side_by_side(original: pymupdf.Document, translated: pymupdf.Document,
                 pages: Sequence[int] | None = None, *, gutter: float = 0.0) -> pymupdf.Document:
    """`pages`: orijinaldeki 0 tabanlı indeksler; `translated` aynı sırada bu sayfaları içerir.

    `translated` tüm belgeyse (`pages` None) sayfa sayıları eşit olmalıdır.
    """
    idx = list(pages) if pages is not None else list(range(original.page_count))
    if translated.page_count != len(idx):
        raise ValueError(f"çevrilmiş sayfa sayısı {translated.page_count} ≠ {len(idx)}")
    out = pymupdf.open()
    try:
        for k, i in enumerate(idx):
            r = original[i].rect
            page = out.new_page(width=r.width * 2 + gutter, height=r.height)
            _show_page(page, pymupdf.Rect(0, 0, r.width, r.height), original, i)
            _show_page(page, pymupdf.Rect(r.width + gutter, 0, r.width * 2 + gutter, r.height),
                       translated, k)
    except BaseException:
        out.close()
        raise
    return out


__all__ = ["side_by_side"]
