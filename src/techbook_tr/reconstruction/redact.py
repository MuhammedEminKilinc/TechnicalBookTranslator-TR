"""Vektör koruyucu redaction: yalnızca çevrilen span'lerin glifleri silinir.

Not: PyMuPDF'te `add_redact_annot(fill=None)` beyaz (1, 1, 1) kutu boyar ve camgöbeği başlık
şeridini / açık mavi formül kutusunu bozar. Saydam (boyasız) silme için `fill=False` kullanılır.
Çizimler (`PDF_REDACT_LINE_ART_NONE`) ve görüntüler (`PDF_REDACT_IMAGE_NONE`) asla değişmez.
"""

from __future__ import annotations

from collections.abc import Iterable

import pymupdf

from ..schemas.document import BlockKind, LayoutBlock, SpanRole, TextSpan
from ..schemas.geometry import BBox

#: Çevrilebilir blokta, kaynak metne yer tutucu olarak girip çeviriyle yeniden basılan roller
RERENDERED_ROLES: frozenset[SpanRole] = frozenset({SpanRole.MATH_SYMBOL, SpanRole.INLINE_CODE})
#: Hiçbir koşulda silinmeyecek roller
PROTECTED_ROLES: frozenset[SpanRole] = frozenset(
    {SpanRole.PAGE_NUMBER, SpanRole.COPYRIGHT, SpanRole.DIAGRAM_LABEL})
#: Bu türdeki bloklara hiç dokunulmaz
PROTECTED_KINDS: frozenset[BlockKind] = frozenset(
    {BlockKind.CODE, BlockKind.FORMULA, BlockKind.DIAGRAM_LABEL, BlockKind.PAGE_NUMBER,
     BlockKind.COPYRIGHT, BlockKind.TABLE, BlockKind.FIGURE})
MIN_SIZE_PT = 5.0


def is_redactable(span: TextSpan, horizontal: bool = True, *, allow_small: bool = False) -> bool:
    if span.role in PROTECTED_ROLES or not horizontal:
        return False
    if span.font.size < MIN_SIZE_PT and not (allow_small and span.translatable):
        return False
    return span.translatable or span.role in RERENDERED_ROLES


def _allow_small_spans(block: LayoutBlock) -> bool:
    dom = block.dominant_font
    return dom is not None and dom.size >= MIN_SIZE_PT


def redact_spans(block: LayoutBlock) -> list[TextSpan]:
    if block.kind in PROTECTED_KINDS or not block.translatable:
        return []
    allow_small = _allow_small_spans(block)
    return [s for ln in block.lines for s in ln.spans
            if s.text.strip() and is_redactable(s, ln.is_horizontal, allow_small=allow_small)]


def kept_span_boxes(block: LayoutBlock) -> list[BBox]:
    """Blok içinde yerinde kalan (silinmeyen) span'ler: yeni metin bunlara binmemeli."""
    allow_small = _allow_small_spans(block)
    keep = []
    for ln in block.lines:
        for s in ln.spans:
            if s.text.strip() and not is_redactable(s, ln.is_horizontal, allow_small=allow_small):
                keep.append(s.bbox)
    return keep


def redact_rect(span: TextSpan) -> pymupdf.Rect:
    """Glif kutusunun iç şeridi: komşu (korunan) span'lerin gliflerine değmemek için daraltılır."""
    b = span.bbox
    if b.width < 0.25 * span.font.size and span.text.strip():
        # Genişliği sıfıra yakın glif kutusu (bazı MathType '=' işaretleri): kutu glifin gerçek
        # genişliğine açılır, yoksa redaction boş kalır ve özgün glif yeni metnin altında durur
        w = 0.5 * span.font.size
        return pymupdf.Rect(b.x0 - 0.1, b.y0 + b.height * 0.25, b.x0 + w, b.y1 - b.height * 0.25)
    dx = min(0.4, b.width * 0.1)
    dy = b.height * 0.25
    return pymupdf.Rect(b.x0 + dx, b.y0 + dy, b.x1 - dx, b.y1 - dy)


def drawings_signature(page: pymupdf.Page, ignore: Iterable[BBox] = ()
                       ) -> list[tuple[str, tuple[float, ...], object, object]]:
    """Vektör çizimlerin değişmezlik imzası (tür, kutu, dolgu, çizgi rengi).

    `ignore`: bilinçli silinen çizimler (satır içi çubuklar) imzaya girmez.
    """
    skip = [pymupdf.Rect(*b.as_tuple()) + (-0.6, -0.6, 0.6, 0.6) for b in ignore]
    sig = []
    for d in page.get_drawings():
        r = d.get("rect")
        if r is not None and any(k.contains(r) for k in skip):
            continue
        box = tuple(round(v, 1) for v in r) if r is not None else ()
        sig.append((str(d.get("type")), box, d.get("fill"), d.get("color")))
    return sorted(sig, key=repr)


def remove_inline_bars(page: pymupdf.Page, bars: Iterable[BBox], blocks: Iterable[LayoutBlock]) -> int:
    """Çevrilen bloğun içindeki satır içi dikey çubukları siler (metne "|" olarak eklenmişlerdir)."""
    boxes = [b.bbox for b in blocks if redact_spans(b)]
    n = 0
    for bar in bars:
        if any(bb.contains(bar, tol=1.0) for bb in boxes):
            page.add_redact_annot(pymupdf.Rect(*bar.as_tuple()) + (-0.4, -0.2, 0.4, 0.2),
                                  fill=False, cross_out=False)
            n += 1
    if n:
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                              graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
                              text=pymupdf.PDF_REDACT_TEXT_NONE)
    return n


def redact_blocks(page: pymupdf.Page, blocks: Iterable[LayoutBlock]) -> int:
    """Verilen blokların çevrilen span'lerini siler; silinen span sayısını döndürür."""
    n = 0
    for b in blocks:
        for s in redact_spans(b):
            page.add_redact_annot(redact_rect(s), fill=False, cross_out=False)
            n += 1
    if n:
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                              graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                              text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    return n


__all__ = ["remove_inline_bars", "PROTECTED_KINDS", "PROTECTED_ROLES", "RERENDERED_ROLES", "drawings_signature",
           "is_redactable", "kept_span_boxes", "redact_blocks", "redact_rect", "redact_spans"]
