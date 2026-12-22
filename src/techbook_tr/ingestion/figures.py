"""Şekil (vektör çizim + raster görsel) ve tablo bölgelerinin tespiti.

Kural: şekil bölgeleri asla silinmez; içindeki kısa metinler etiket olarak sınıflanır ve
gövde metni bu bölgelerin üstüne taşamaz (line_bands).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from techbook_tr.schemas import BBox


@dataclass(frozen=True)
class GraphicItem:
    bbox: BBox
    kind: str  # "stroke" | "fill" | "fillstroke" | "image"
    full_page_fill: bool = False
    curves: int = 0  # Bezier eğri sayısı (daire ≈ 4)


def cluster_boxes(boxes: Sequence[BBox], gap: float) -> list[list[int]]:
    """Birbirine `gap` pt'den yakın kutuları birleşim-bul ile kümeler (indeks listeleri)."""
    parent = list(range(len(boxes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    expanded = [b.expand(gap / 2) for b in boxes]
    order = sorted(range(len(boxes)), key=lambda i: expanded[i].x0)
    for a_pos, i in enumerate(order):
        for j in order[a_pos + 1:]:
            if expanded[j].x0 > expanded[i].x1:
                break
            if expanded[i].intersection(expanded[j]) is not None:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(boxes)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def union_all(boxes: Iterable[BBox]) -> BBox:
    it = iter(boxes)
    out = next(it)
    for b in it:
        out = out.union(b)
    return out


def detect_figure_regions(
    items: Sequence[GraphicItem],
    page_bbox: BBox,
    exclude: Sequence[BBox] = (),
    text_boxes: Sequence[BBox] = (),
    gap: float = 10.0,
    min_items: int = 3,
    min_area: float = 1500.0,
) -> list[BBox]:
    """Vektör çizimleri ve görselleri şekil bölgelerine kümeler.

    - Arka plan dolguları (başlık şeridi, kod/metin kutusu gölgesi) şekil sayılmaz:
      sayfa genişliğinin yarısından geniş alçak şeritler ve içinde ≥2 metin satırı olan dolgular.
    - İnce yatay çizgiler (kesir çizgisi, ayraç) tek başlarına şekil oluşturmaz.
    - Tablo bölgeleri (`exclude`) içindeki çizgiler atlanır.
    - En az `min_items` öğe veya bir raster görsel içeren kümeler şekildir.
    """
    page_area = page_bbox.area
    kept: list[GraphicItem] = []
    for it in items:
        bb = it.bbox
        if it.full_page_fill or bb.area >= 0.7 * page_area:  # arka plan/filigran
            continue
        if any(ex.expand(2).contains(bb) for ex in exclude):
            continue
        if it.kind in ("fill", "fillstroke"):
            band = bb.width >= 0.5 * page_bbox.width and bb.height <= 70
            covered = sum(1 for t in text_boxes if bb.expand(1).contains(t)) >= 2
            if band or covered or bb.area >= 0.25 * page_area:
                continue
        if it.kind != "image" and bb.width < 0.5 and bb.height < 0.5:
            continue
        kept.append(it)
    if not kept:
        return []

    regions: list[BBox] = []
    for group in cluster_boxes([k.bbox for k in kept], gap):
        members = [kept[i] for i in group]
        box = union_all(m.bbox for m in members)
        has_image = any(m.kind == "image" for m in members)
        if box.area < min_area and not (has_image and box.area >= 400):
            continue
        if not has_image and len(members) < min_items:
            continue  # tek çizgi/çerçeve: alt çizgi, ayraç, kutu çerçevesi
        if not has_image and box.height <= 3:
            continue  # yalnızca yatay çizgilerden oluşan grup (kesir/ayraç)
        regions.append(box)
    return _merge_overlapping(regions)


def absorb_labels(
    regions: list[BBox],
    candidates: Sequence[BBox],
    reach: float = 14.0,
    max_rounds: int = 4,
) -> list[BBox]:
    """Şeklin hemen kenarındaki kısa etiket satırlarını bölgeye katar (+, −, DC, L1, START).

    Böylece şemanın çerçeve dışına taşan üst hattı ve yan etiketleri de şekil sayılır.
    """
    out = list(regions)
    for _ in range(max_rounds):
        changed = False
        for i, r in enumerate(out):
            grown = r
            for c in candidates:
                if grown.contains(c, tol=0.5):
                    continue
                if grown.expand(reach).intersection(c) is not None:
                    grown = grown.union(c)
            if grown != r:
                out[i] = grown
                changed = True
        out = _merge_overlapping(out, gap=reach / 2)
        if not changed:
            break
    return out


def _merge_overlapping(regions: list[BBox], gap: float = 0.0) -> list[BBox]:
    changed = True
    while changed:
        changed = False
        out: list[BBox] = []
        for r in regions:
            for i, o in enumerate(out):
                if r.expand(gap).intersection(o) is not None:
                    out[i] = o.union(r)
                    changed = True
                    break
            else:
                out.append(r)
        regions = out
    return sorted(regions, key=lambda b: (b.y0, b.x0))


def horizontal_rules(items: Sequence[GraphicItem], max_height: float = 2.0) -> list[BBox]:
    """İnce yatay çizgiler: kesir çizgisi adayları."""
    return [it.bbox for it in items if it.kind != "image" and it.bbox.height <= max_height
            and it.bbox.width >= 8]


def region_containing(box: BBox, regions: Sequence[BBox], pad: float = 3.0) -> BBox | None:
    cx, cy = box.center
    for r in regions:
        e = r.expand(pad)
        if e.x0 <= cx <= e.x1 and e.y0 <= cy <= e.y1 and e.intersection(box) is not None:
            inter = e.intersection(box)
            if inter is not None and inter.area >= 0.6 * max(box.area, 1e-6):
                return r
    return None
