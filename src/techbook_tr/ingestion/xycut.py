"""XY-cut okuma sırası: taranmış sayfanın bölge kutularını sütun/bant düzeninde sıralar.

Klasik XY-cut önce dikey (sütun) boşluğunu, yoksa yatay boşluğu keser. İki sütunlu kitap
sayfasında iki sütunun paragraf aralıkları aynı y'ye denk gelirse saf y-kesimi sayfayı
"sol-üst, sağ-üst, sol-alt, sağ-alt" diye yanlış okur. Bunu önlemek için y-kesiminden çıkan
ardışık bantlar, birleşimleri hâlâ bir sütun boşluğuyla bölünebiliyorsa tek grupta tutulur;
yalnızca tam genişlikteki öğeler (bölüm başlığı, geniş şekil) akışı gerçekten böler.
"""

from __future__ import annotations

from collections.abc import Sequence

from techbook_tr.schemas import BBox


def _gaps(spans: Sequence[tuple[float, float]], min_gap: float) -> list[float]:
    """Aralıkların izdüşümündeki ≥ min_gap boşlukların orta noktaları."""
    if not spans:
        return []
    ordered = sorted(spans)
    cuts: list[float] = []
    end = ordered[0][1]
    for s, e in ordered[1:]:
        if s - end >= min_gap:
            cuts.append((end + s) / 2)
        end = max(end, e)
    return cuts


def _split(idx: list[int], key: Sequence[float], cuts: Sequence[float]) -> list[list[int]]:
    groups: list[list[int]] = [[] for _ in range(len(cuts) + 1)]
    for i in idx:
        g = sum(1 for c in cuts if key[i] > c)
        groups[g].append(i)
    return [g for g in groups if g]


def xy_cut(boxes: Sequence[BBox], min_gap_x: float = 8.0, min_gap_y: float = 1.0
           ) -> tuple[list[int], list[int]]:
    """Kutuların okuma sırası (indeks listesi) ve her kutunun sütun numarası (0 tabanlı)."""
    n = len(boxes)
    column = [0] * n
    if n == 0:
        return [], column
    cx = [b.center[0] for b in boxes]
    cy = [b.center[1] for b in boxes]

    def x_cuts(idx: list[int]) -> list[float]:
        return _gaps([(boxes[i].x0, boxes[i].x1) for i in idx], min_gap_x)

    def rec(idx: list[int], col: int) -> list[int]:
        if len(idx) <= 1:
            for i in idx:
                column[i] = col
            return list(idx)
        xc = x_cuts(idx)
        if xc:
            out: list[int] = []
            for k, g in enumerate(_split(idx, cx, xc)):
                out += rec(g, col + k)
            return out
        yc = _gaps([(boxes[i].y0, boxes[i].y1) for i in idx], min_gap_y)
        if not yc:
            ordered = sorted(idx, key=lambda i: (boxes[i].y0, boxes[i].x0))
            for i in ordered:
                column[i] = col
            return ordered
        bands = _split(idx, cy, yc)
        # Üst üste iki bant aynı sütundayken (ör. sol üstte korunan şekil) erken bölünmesin:
        # ileriye bakarak sütunlara ayrılabilen en geniş ardışık bant koşusunu birleştir
        groups: list[list[int]] = []
        bi = 0
        while bi < len(bands):
            best = bi
            merged = list(bands[bi])
            for bj in range(bi + 1, len(bands)):
                merged = merged + bands[bj]
                if x_cuts(merged):
                    best = bj
            if best > bi:
                run: list[int] = []
                for k_ in range(bi, best + 1):
                    run += bands[k_]
                groups.append(run)
                bi = best + 1
            else:
                groups.append(bands[bi])
                bi += 1
        if len(groups) == 1 and len(groups[0]) == len(idx):  # pragma: no cover - savunma
            ordered = sorted(idx, key=lambda i: (boxes[i].y0, boxes[i].x0))
            for i in ordered:
                column[i] = col
            return ordered
        out = []
        for g in groups:
            out += rec(g, col)
        return out

    order = rec(list(range(n)), 0)
    return order, column


__all__ = ["xy_cut"]
