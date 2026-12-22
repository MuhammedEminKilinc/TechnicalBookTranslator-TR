"""Engeller, genişleme alanı ve yerleşim sonrası çakışma denetimi."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..schemas.document import BlockKind, LayoutBlock, PageLayout
from ..schemas.geometry import BBox
from ..schemas.qa import IssueCode, QAIssue, Severity
from .redact import kept_span_boxes

INK_PAD = 1.5  # çerçeve/ok çizgisine bırakılan en az boşluk (pt)
GAP = 2.0  # komşuya bırakılan en az boşluk (pt)
#: Sayfa kenarı blokları aşağı büyümez: çalışan başlık alttaki alt başlık çizgisine taşmasın
NO_GROW_DOWN_KINDS = frozenset({BlockKind.RUNNING_HEADER, BlockKind.PAGE_NUMBER})


def _shrink(box: BBox, margin: float) -> BBox | None:
    """Kutuyu güvenle `margin` pt daraltır; kutu daraltılamayacak kadar inceyse None."""
    if box.width <= 2 * margin or box.height <= 2 * margin:
        return None
    return box.expand(-margin)


def figure_obstacles(page: PageLayout, block: LayoutBlock) -> list[BBox]:
    """Bloğun girmemesi gereken şekil alanları.

    Blok tamamen şekil içindeyse (şekil etiketi) veya özgün satırları zaten şekle değiyorsa
    (rozet içindeki başlık) o şekil engel sayılmaz.
    """
    out = []
    for f in page.figure_regions:
        if f.contains(block.bbox, tol=1.0):
            continue
        inner = _shrink(f, 2.0)
        if inner is not None and any(ln.bbox.intersects(inner) for ln in block.lines):
            continue
        out.append(f)
    return out


def kept_neighbor_boxes(page: PageLayout, block: LayoutBlock) -> list[BBox]:
    """Bloğun kutusuna giren, çevrilmeyen ve yerinde kalan komşu bloklar (denklem numarası `[5-19]`,
    formül): yeni metin bunların üstüne akmaz, çevresinden dolanır."""
    out = []
    for o in page.blocks:
        if o.id == block.id or o.translatable or o.kind in (BlockKind.IMAGE_LABEL, BlockKind.PAGE_NUMBER):
            continue
        if any(ln.bbox.intersects(o.bbox, tol=0.0) for ln in block.lines):
            continue  # kaynakta zaten iç içe
        if block.bbox.intersects(o.bbox, tol=0.5):
            out.append(o.bbox)
    return out


def block_obstacles(page: PageLayout, block: LayoutBlock) -> list[BBox]:
    return figure_obstacles(page, block) + kept_span_boxes(block) + kept_neighbor_boxes(page, block)


def ink_obstacles(page: PageLayout, block: LayoutBlock, pad: float = 0.0) -> list[BBox]:
    """Bloğun girmemesi gereken vektör çizgiler (çerçeve kenarı, ok, eksen).

    Özgün satırların zaten kesiştiği çizgiler (altı çizili metin, üstü çizili ifade) engel sayılmaz.
    """
    zones = [ln.bbox for ln in block.lines] or [block.bbox]
    zones = [z.expand(-0.4) if z.width > 1 and z.height > 1 else z for z in zones]
    return [BBox(x0=k.x0 - pad, y0=k.y0 - pad, x1=k.x1 + pad, y1=k.y1 + pad)  # çizgiyle metin arasında pay
            for k in page.ink_lines if not any(_ink_hits(k, z) for z in zones)]


def _ink_hits(ink: BBox, box: BBox) -> bool:
    """Çizgi kutusu metin kutusuyla kesişiyor mu (sıfır kalınlıklı çizgiler dahil)."""
    return ink.x0 < box.x1 and ink.x1 > box.x0 and ink.y0 < box.y1 and ink.y1 > box.y0


def content_box(page: PageLayout) -> BBox:
    boxes = [b.bbox for b in page.blocks] + list(page.figure_regions)
    if not boxes:
        return BBox(x0=0, y0=0, x1=page.width, y1=page.height)
    u = boxes[0]
    for b in boxes[1:]:
        u = u.union(b)
    return u


def expansion_area(page: PageLayout, block: LayoutBlock,
                   occupied: Mapping[str, BBox] | None = None) -> BBox | None:
    """Bloğun aşağı (ve tek satırlıysa sağa) büyüyebileceği en geniş boş alan.

    Engeller: diğer blokların (yerleşmişse yeni) kutuları, şekiller, içerik kutusu kenarı.
    """
    occupied = occupied or {}
    others = [occupied.get(b.id, b.bbox) for b in page.blocks if b.id != block.id]
    others += figure_obstacles(page, block)
    if block.kind not in NO_GROW_DOWN_KINDS:
        others += ink_obstacles(page, block)
    cb = content_box(page)
    bb = block.bbox
    # aşağı (çalışan başlık/sayfa no: kendi satırında kalır, gerekirse küçülür)
    y1 = bb.y1 if block.kind in NO_GROW_DOWN_KINDS else cb.y1
    # Kutusu komşuyla üst üste binen (gevşek birleşmiş) bloklarda da komşu ilk satırın altındaysa sınırdır
    first_bottom = block.lines[0].bbox.y1 - 0.5 if block.lines else (bb.y0 + bb.y1) / 2
    for o in others:
        # Altta kalan blok (üst kenarı bu bloğun orta çizgisinin altında): genişleme onun
        # üst sınırını aşmaz; OCR'da hafifçe örtüşen komşular da kapsanır
        if o.x0 < bb.x1 - 0.5 and o.x1 > bb.x0 + 0.5 and o.y0 >= min((bb.y0 + bb.y1) / 2, first_bottom):
            y1 = min(y1, o.y0 - GAP)
    y1 = max(y1, bb.y1)
    # sağa: yalnızca tek satırlı bloklar (başlık, etiket); paragraf sütununu aşmaz
    x1 = cb.x1 if len(block.lines) <= 1 else bb.x1
    for o in others:
        if o.y0 < y1 and o.y1 > bb.y0 and o.x0 >= bb.x1 - 1.0:
            x1 = min(x1, o.x0 - GAP)
    x1 = max(x1, bb.x1)
    if y1 - bb.y1 < 0.5 and x1 - bb.x1 < 0.5:
        return None
    return BBox(x0=bb.x0, y0=bb.y0, x1=x1, y1=y1)


def _inner(box: BBox) -> BBox:
    """Satır kutusunun çizgi çarpışması için iç bölgesi (iniş/çıkış payı dışarıda kalır)."""
    dy = min(1.2, box.height * 0.2)
    dx = min(0.5, box.width * 0.05)
    return BBox(x0=box.x0 + dx, y0=box.y0 + dy, x1=box.x1 - dx, y1=box.y1 - dy)


def side_limits(page: PageLayout, block: LayoutBlock,
                occupied: Mapping[str, BBox] | None = None) -> tuple[float, float]:
    """Tek satırlı bloğun yatayda büyüyebileceği sınırlar (sol, sağ): komşu blok, şekil, çizgi/ok."""
    occupied = occupied or {}
    bb = block.bbox
    others = [occupied.get(b.id, b.bbox) for b in page.blocks if b.id != block.id]
    others += figure_obstacles(page, block) + ink_obstacles(page, block, INK_PAD)
    cb = content_box(page)
    left, right = cb.x0, cb.x1
    # Yatay bantta (satırın orta %60'ı) bulunan engeller
    y0, y1 = bb.y0 + 0.2 * bb.height, bb.y1 - 0.2 * bb.height
    for o in others:
        if o.y0 < y1 and o.y1 > y0:
            if o.x1 <= bb.x0 + 1.0:
                left = max(left, o.x1 + GAP)
            elif o.x0 >= bb.x1 - 1.0:
                right = min(right, o.x0 - GAP)
    return min(left, bb.x0), max(right, bb.x1)


def _hit(boxes: Sequence[BBox], other: BBox) -> BBox | None:
    """Satır kutularının `other` ile en büyük kesişimi (4 pt² altı yok sayılır)."""
    best = None
    for b in boxes:
        inter = b.intersection(other)
        if inter is not None and inter.area > 4.0 and (best is None or inter.area > best.area):
            best = inter
    return best


def _source_overlap(a: LayoutBlock, b: LayoutBlock) -> bool:
    """Kaynakta iki bloğun satırları gerçekten iç içe mi? (Yalnızca kutuların değmesi yetmez:
    gevşek birleştirilmiş altyazı/açıklama kutuları kaynakta üst üste binse de satırları ayrıdır.)"""
    if not a.bbox.intersects(b.bbox, tol=0.0):
        return False
    la = [ln.bbox for ln in a.lines] or [a.bbox]
    lb = [ln.bbox for ln in b.lines] or [b.bbox]
    return any((i := x.intersection(y)) is not None and i.area > 1.0 for x in la for y in lb)


def check_collisions(page: PageLayout, rendered: Mapping[str, Sequence[BBox]]) -> list[QAIssue]:
    """Yerleşen satır kutularını diğer bloklarla ve şekillerle karşılaştırır.

    `rendered`: blok id → yerleşen satırların kutuları (sarmalamalı paragrafın dış kutusu şekli
    kapsayabilir; çakışma satır düzeyinde aranır).
    """
    issues: list[QAIssue] = []
    blocks = {b.id: b for b in page.blocks}
    rank = {bid: n for n, bid in enumerate(rendered)}
    for bid, boxes in rendered.items():
        b = blocks[bid]
        for f in figure_obstacles(page, b):
            inner = _shrink(f, 1.0)
            if inner is None:
                continue
            inter = _hit(boxes, inner)
            if inter is not None:
                issues.append(QAIssue(code=IssueCode.FIGURE_COLLISION, severity=Severity.WARN,
                                      page_index=page.index, block_id=bid, bbox=inter,
                                      message=f"metin şekle biniyor ({inter.area:.0f} pt²)"))
        for k in ink_obstacles(page, b):
            hit = next((bx for bx in boxes if _ink_hits(k, _inner(bx))), None)
            if hit is not None:
                issues.append(QAIssue(code=IssueCode.FIGURE_COLLISION, severity=Severity.WARN,
                                      page_index=page.index, block_id=bid, bbox=hit,
                                      message="metin çerçeve/ok çizgisine biniyor"))
                break
        for other in page.blocks:
            if other.id == bid or (other.id in rendered and rank[other.id] < rank[bid]):
                continue
            if _source_overlap(b, other):
                continue  # kaynakta satırları zaten iç içe olan bloklar (ör. şekil etiketi)
            oboxes = rendered.get(other.id) or [ln.bbox for ln in other.lines] or [other.bbox]
            inter = next((i for ob in oboxes if (i := _hit(boxes, ob)) is not None), None)
            if inter is not None:
                issues.append(QAIssue(code=IssueCode.OVERLAP, severity=Severity.WARN,
                                      page_index=page.index, block_id=bid, bbox=inter,
                                      message=f"{other.id} ile çakışma ({inter.area:.0f} pt²)"))
    return issues


def bands_avoiding(bands: Sequence[BBox], obstacles: Sequence[BBox]) -> bool:
    """Test yardımcısı: hiçbir bant engelle anlamlı biçimde kesişmiyor mu?"""
    return all((i := b.intersection(o)) is None or i.area < 1.0 for b in bands for o in obstacles)


__all__ = ["side_limits", "ink_obstacles", "block_obstacles", "check_collisions", "content_box", "expansion_area",
           "figure_obstacles"]
