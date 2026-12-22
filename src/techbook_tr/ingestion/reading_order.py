"""Sütun tespiti, okuma sırası ve sarmalamalı paragraflar için satır bantları."""

from __future__ import annotations

from collections.abc import Sequence

from techbook_tr.schemas import BBox, BlockKind

from .block_typing import BlockDraft, LineInfo

#: Sütun tespitine katılan satır türleri (gövde akışı)
FLOW_KINDS = {
    BlockKind.PARAGRAPH, BlockKind.HEADING, BlockKind.LIST_ITEM, BlockKind.CODE,
    BlockKind.VERBAL_EQUATION, BlockKind.FORMULA, BlockKind.CAPTION,
}
#: Bant hesaplanan (yeniden dizilecek) blok türleri
BANDED_KINDS = {
    BlockKind.PARAGRAPH, BlockKind.HEADING, BlockKind.LIST_ITEM, BlockKind.CAPTION,
    BlockKind.VERBAL_EQUATION, BlockKind.FOOTNOTE, BlockKind.INDEX_ENTRY,
}


def detect_columns(
    lines: Sequence[LineInfo], min_gutter: float = 8.0, max_occupancy: float = 0.12
) -> list[tuple[float, float]]:
    """Gövde satırlarının x-doluluk histogramındaki boş oluklardan sütunları çıkarır."""
    flow = [li for li in lines if li.kind in FLOW_KINDS and li.figure is None]
    if not flow:
        return []
    x_min = min(li.bbox.x0 for li in flow)
    x_max = max(li.bbox.x1 for li in flow)
    if len(flow) < 4:
        return [(x_min, x_max)]

    n_bins = int(x_max - x_min) + 1
    occ = [0] * n_bins
    for li in flow:
        for x in range(int(li.bbox.x0 - x_min), min(int(li.bbox.x1 - x_min) + 1, n_bins)):
            occ[x] += 1
    limit = max(1, int(max_occupancy * len(flow))) if len(flow) >= 8 else 0

    gutters: list[tuple[float, float]] = []
    start: int | None = None
    for i, v in enumerate(occ + [limit + 1]):
        if v <= limit and start is None:
            start = i
        elif v > limit and start is not None:
            if i - start >= min_gutter and start > 0 and i < n_bins:
                g0, g1 = x_min + start, x_min + i
                left = sum(li.bbox.x1 <= g0 + 1 for li in flow)
                right = sum(li.bbox.x0 >= g1 - 1 for li in flow)
                if left >= 2 and right >= 2:
                    gutters.append((g0, g1))
            start = None

    edges = [x_min] + [v for g in gutters for v in g] + [x_max]
    cols = [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]
    # Sütun sınırlarını o sütundaki gerçek satır kenarlarına daralt
    out = []
    for c0, c1 in cols:
        members = [li for li in flow if li.bbox.x0 >= c0 - 1 and li.bbox.x1 <= c1 + 1]
        if members:
            out.append((min(m.bbox.x0 for m in members), max(m.bbox.x1 for m in members)))
        else:
            out.append((c0, c1))
    return out


def assign_column(box: BBox, columns: Sequence[tuple[float, float]], tol: float = 4.0) -> int | None:
    """Kutunun tamamen içine sığdığı sütun; birden çok sütuna yayılıyorsa None."""
    for i, (c0, c1) in enumerate(columns):
        if box.x0 >= c0 - tol and box.x1 <= c1 + tol:
            return i
    cx = box.center[0]
    if len(columns) == 1:
        return 0
    hits = [i for i, (c0, c1) in enumerate(columns) if box.x0 < c1 and box.x1 > c0]
    if len(hits) == 1:
        return hits[0]
    if len(hits) == 0:
        return min(range(len(columns)), key=lambda i: abs((columns[i][0] + columns[i][1]) / 2 - cx))
    return None


def compute_line_bands(
    block: BlockDraft,
    columns: Sequence[tuple[float, float]],
    figures: Sequence[BBox],
    body_right: float,
    gap: float = 4.0,
) -> list[BBox]:
    """Her satır için yeniden yazımda kullanılabilecek yatay bant.

    Bant, satırın sütun genişliği kadar uzar ama dikeyde örtüştüğü şekil bölgelerine
    girmez (sarmalamalı paragraflar). Bant asla orijinal satırdan dar olmaz.
    """
    if block.kind not in BANDED_KINDS or not block.translatable:
        return []
    left = min(li.bbox.x0 for li in block.lines)
    if block.column is not None and block.column < len(columns):
        right_limit = columns[block.column][1]
    else:
        right_limit = body_right
    if block.kind is BlockKind.VERBAL_EQUATION or block.linear_text:
        # Ortalanmış denklem: yalnızca kendi kutusu (sütun kenarına uzatılmaz)
        return [li.bbox for li in block.lines]
    bands = []
    for li in block.lines:
        y0, y1 = li.bbox.y0, li.bbox.y1
        x0, x1 = left, max(right_limit, li.bbox.x1)
        for f in figures:
            if f.y1 <= y0 or f.y0 >= y1:
                continue  # dikeyde örtüşmüyor
            if f.x0 >= li.bbox.x1 - 0.5:  # şekil sağda
                x1 = min(x1, f.x0 - gap)
            elif f.x1 <= li.bbox.x0 + 0.5:  # şekil solda
                x0 = max(x0, f.x1 + gap)
            elif f.x0 > li.bbox.x0 + 0.5:  # şekil satırın kuyruğuna biniyor: bant şekle girmez
                x1 = min(x1, f.x0 - gap)
        x0 = min(x0, li.bbox.x0)
        x1 = max(x1, li.bbox.x1)
        bands.append(BBox(x0=x0, y0=y0, x1=x1, y1=y1))
    return bands


_HEAD = {BlockKind.RUNNING_HEADER}
_TAIL = {BlockKind.COPYRIGHT}


def order_blocks(
    blocks: Sequence[BlockDraft], page_height: float, footer_zone: float = 0.93
) -> list[BlockDraft]:
    """Okuma sırası: üst bilgi → gövde (sütun kesitleri) → alt bilgi.

    Birden fazla sütuna yayılan bloklar (column=None) yatay ayraç görevi görür; iki ayraç
    arasındaki bloklar önce sütun, sonra y sırasıyla okunur (XY-cut'ın sade hâli).
    """
    def is_head(b: BlockDraft) -> bool:
        return b.kind in _HEAD or (b.kind is BlockKind.PAGE_NUMBER and b.bbox.y1 < page_height / 2)

    def is_tail(b: BlockDraft) -> bool:
        return b.kind in _TAIL or (
            b.kind in (BlockKind.PAGE_NUMBER, BlockKind.RUNNING_HEADER)
            and b.bbox.y0 >= page_height * footer_zone
        )

    head = sorted([b for b in blocks if is_head(b) and not is_tail(b)],
                  key=lambda b: (round(b.bbox.center[1] / 12), b.bbox.x0))
    tail = sorted([b for b in blocks if is_tail(b)], key=lambda b: (b.bbox.y0, b.bbox.x0))
    body = [b for b in blocks if b not in head and b not in tail]

    # Tüm sütun içeriğinin üstünde duran başlık (ör. sağ üstteki "INDEX") ayraç sayılır
    content_top = min((b.bbox.y0 for b in body if b.kind is not BlockKind.HEADING), default=0.0)

    def spans_all(b: BlockDraft) -> bool:
        return b.column is None or (b.kind is BlockKind.HEADING and b.bbox.y1 <= content_top)

    spanning = sorted([b for b in body if spans_all(b)], key=lambda b: b.bbox.y0)

    def key(b: BlockDraft) -> tuple[float, ...]:
        if spans_all(b):
            return (2 * spanning.index(b) + 1, 0, b.bbox.y0, b.bbox.x0)
        seg = sum(1 for s in spanning if s.bbox.y0 < b.bbox.y0)
        return (2 * seg, b.column, b.bbox.y0, b.bbox.x0)

    return head + sorted(body, key=key) + tail
