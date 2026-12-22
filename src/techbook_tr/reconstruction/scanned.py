"""Taranmış sayfa yeniden basımı: metin pikselleri kâğıt rengiyle kapatılır, şekle dokunulmaz.

Vektör sayfadaki saydam redaction taranmış pikseli silmez. Bunun yerine yalnızca çevrilen
satırların kutuları, o bloğun çevresinden örneklenen kâğıt rengiyle (beyaz/krem/gri bant)
boyanır. Kapatma kutuları korunan bölgelerden (şekil, tablo, formül) en az `margin` pt uzakta
kalacak şekilde kırpılır: devre şeması ve denklem pikselleri değişmez.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..schemas.document import LayoutBlock
from ..schemas.geometry import BBox

#: Kapatma kutusu ↔ korunan bölge arasındaki en az boşluk (pt): kenar yumuşatması da taşmasın
MARGIN_PT = 1.0


def clip_away(rect: BBox, protected: Sequence[BBox], margin: float = MARGIN_PT) -> BBox | None:
    """`rect`'i korunan kutulardan uzaklaştırır: her çakışmada en büyük kalan parçayı seçer."""
    r: BBox | None = rect
    for p in protected:
        if r is None:
            return None
        g = p.expand(margin)
        if not r.intersects(g, tol=0.0):
            continue
        cands = []
        if g.y0 > r.y0:
            cands.append((r.x0, r.y0, r.x1, min(r.y1, g.y0)))
        if g.y1 < r.y1:
            cands.append((r.x0, max(r.y0, g.y1), r.x1, r.y1))
        if g.x0 > r.x0:
            cands.append((r.x0, r.y0, min(r.x1, g.x0), r.y1))
        if g.x1 < r.x1:
            cands.append((max(r.x0, g.x1), r.y0, r.x1, r.y1))
        cands = [c for c in cands if c[2] - c[0] > 0.5 and c[3] - c[1] > 0.5]
        if not cands:
            return None
        best = max(cands, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))
        r = BBox.from_tuple(best)
    return r


def cover_rects(block: LayoutBlock, protected: Sequence[BBox], page_w: float, page_h: float
                ) -> list[BBox]:
    """Bloğun çevrilen satırlarını örten kutular (satır kutusu + küçük pay, korunanlardan kırpık)."""
    out = []
    for ln in block.lines:
        if not any(s.translatable and s.text.strip() for s in ln.spans):
            continue
        b = ln.bbox
        # pay: taranmış harflerin çevresindeki gri hale ve kırıntılar da örtülsün
        pad_y, pad_x = 0.2 * b.height, 2.0
        r = BBox(x0=max(0.0, b.x0 - pad_x), y0=max(0.0, b.y0 - pad_y),
                 x1=min(page_w, b.x1 + pad_x), y1=min(page_h, b.y1 + pad_y))
        c = clip_away(r, protected)
        if c is not None:
            out.append(c)
    return out


def paper_color(img: np.ndarray, box: BBox, k: float, protected: Sequence[BBox] = (),
                ring_pt: float = 4.0) -> tuple[float, float, float]:
    """Kutunun çevresindeki halkadan kâğıt rengi (0-1 RGB).

    Halkadaki mürekkep pikselleri atılıp kalan kâğıdın medyanı alınır: komşu satırların
    mürekkebi sonucu bozmaz, kapatma çevresindeki gerçek kâğıt tonuyla aynı kalır. Korunan bölgelerin pikselleri örneğe girmez.
    """
    h, w = img.shape[:2]
    outer = box.expand(ring_pt)
    x0, y0 = max(0, int(outer.x0 * k)), max(0, int(outer.y0 * k))
    x1, y1 = min(w, int(np.ceil(outer.x1 * k))), min(h, int(np.ceil(outer.y1 * k)))
    if x1 <= x0 or y1 <= y0:
        return (1.0, 1.0, 1.0)
    mask = np.ones((y1 - y0, x1 - x0), dtype=bool)
    ix0, iy0 = int(box.x0 * k) - x0, int(box.y0 * k) - y0
    ix1, iy1 = int(np.ceil(box.x1 * k)) - x0, int(np.ceil(box.y1 * k)) - y0
    mask[max(0, iy0):max(0, iy1), max(0, ix0):max(0, ix1)] = False
    for p in protected:
        px0, py0 = int(p.x0 * k) - x0, int(p.y0 * k) - y0
        px1, py1 = int(np.ceil(p.x1 * k)) - x0, int(np.ceil(p.y1 * k)) - y0
        mask[max(0, py0):max(0, py1), max(0, px0):max(0, px1)] = False
    px = img[y0:y1, x0:x1][mask]
    if len(px) < 8:  # halka yok (sayfa kenarı, korunan bölgeler): kutunun kendisi
        px = img[y0:y1, x0:x1].reshape(-1, 3)
    px = px.astype(np.float64)
    lum = px @ np.array([0.299, 0.587, 0.114])
    # Mürekkep (kâğıdın belirgin altı) atılır, kalan kâğıt piksellerinin medyanı alınır. En parlak
    # yarıyı almak kapatmayı çevresinden açık yapıyor, kutu kenarında soluk çerçeve bırakıyordu.
    paper = px[lum >= np.percentile(lum, 75) - 40]
    r, g, b = np.median(paper, axis=0) / 255.0
    return (float(r), float(g), float(b))


__all__ = ["MARGIN_PT", "clip_away", "cover_rects", "paper_color"]
