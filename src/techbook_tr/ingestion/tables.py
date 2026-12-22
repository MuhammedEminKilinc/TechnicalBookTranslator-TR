"""Vektörel tablolarda hücre ayrıştırma ve seçici çeviri kararı (Faz 2 Adım 5).

`page.find_tables()` hücre geometrisini verir. Her hücrenin metin satırları hücreye atanır;
doğal dil içeren başlık/açıklama hücreleri `BlockKind.TABLE_CELL` (çevrilebilir) olur, sayı,
aralık, birim, kesir, parça kodu veya boş hücreler korunan `TABLE` bloğunda kalır. Tablo
çizgileri ve dolgu renkleri hiç değişmez; yalnızca çevrilebilir hücrenin metni kendi hücre
kutusunda yeniden basılır.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pymupdf

from ..languages import CJK_LETTER_RE
from ..schemas.document import BlockKind, TableCellInfo
from ..schemas.geometry import BBox
from .block_typing import BlockDraft, LineInfo

log = logging.getLogger(__name__)

#: Hücre içi metin payı (pt): kenar çizgisine değmesin
PAD_X = 1.2
PAD_Y = 0.6

#: Doğal dil sözcüğü: baş harf + en az 2 küçük harf ("Resistor", "of", "rated")
_WORD_RE = re.compile(r"^[(\"“‘']*[A-Za-z][a-z'’-]{1,}[.,;:)\"”’]*$")
_CAPS_WORD_RE = re.compile(r"^[(\"“]*[A-Z]{4,}[.,;:)\"”]*$")
#: Sözcük sayılmayacak kısa birim/kısaltma sözcükleri
_NOT_WORDS = frozenset({"min", "max", "sec", "rpm", "deg", "ohm", "hz", "khz", "mhz", "vac",
                        "vdc", "amp", "amps", "typ", "nom"})


#: CJK hücrenin çevrilmesi için gereken en az CJK harf sayısı (başlık hücresinde 1)
MIN_CJK_LETTERS = 2


@dataclass
class CellGeom:
    row: int
    col: int
    bbox: BBox
    is_header: bool = False


@dataclass
class TableGeom:
    bbox: BBox
    cells: list[CellGeom] = field(default_factory=list)


def is_natural_language(text: str, *, is_header: bool = False) -> bool:
    """Hücre metni çevrilecek doğal dil içeriyor mu?

    Çevrilmez: boş, yalnızca sayı/aralık/birim/kesir ('2½', '±0.05', '5 kΩ'), parça kodu
    ('1N4002', 'A1', '1pA@20V'). Çevrilir: en az bir sözcük (baş harf + küçük harfler); başlık
    hücresinde BÜYÜK HARFLİ sözcük (≥4 harf) da sayılır. CJK harf (Han/kana) içeren hücre
    (≥2 harf; başlıkta ≥1) kaynak dilden bağımsız doğal dil sayılır.
    """
    t = " ".join(text.split())
    if not t:
        return False
    n_cjk = len(CJK_LETTER_RE.findall(t))
    if n_cjk >= (1 if is_header else MIN_CJK_LETTERS):
        # Çince/Japonca doğal dil başlık ve açıklama: parça/çelik kodu, ölçü ve aralık
        # ('45#', 'Cr12MoV', 'HRC58~62', 'Ø12', 'M8') CJK harf içermediği için korunur
        return True
    if re.search(r"[=＝]", t) and re.search(r"\d", t):
        return False  # formül hücresi ("D1=45.2", "tg α/2=0.35") özgün kalır
    tokens = t.split(" ")
    words = [w for w in tokens
             if (_WORD_RE.match(w) and w.strip("().,;:\"“”‘’'").lower() not in _NOT_WORDS)
             or (is_header and _CAPS_WORD_RE.match(w))]
    if not words:
        return False
    if len(tokens) == 1:  # tek sözcük: en az 4 harf (kısa birim/kısaltmalar çevrilmez)
        return len(re.sub(r"[^A-Za-z]", "", words[0])) >= 4
    return True


def _extract_table_geoms(found: Any) -> list[TableGeom]:
    out: list[TableGeom] = []
    for t in found.tables:
        try:
            cells = t.extract()
        except Exception:  # noqa: BLE001
            continue
        n_rows = len(cells)
        n_cols = max((len(r) for r in cells), default=0)
        flat = [c for r in cells for c in r]
        filled = sum(1 for c in flat if c and str(c).strip())
        if not (n_rows >= 2 and n_cols >= 2 and flat and filled / len(flat) >= 0.5):
            continue
        geom = TableGeom(bbox=_box(t.bbox))
        try:
            for ri, row in enumerate(t.rows):
                for ci, c in enumerate(row.cells):
                    if c is None:
                        continue
                    try:
                        geom.cells.append(CellGeom(ri, ci, _box(c), is_header=ri == 0))
                    except ValueError:
                        continue
        except Exception as e:  # noqa: BLE001
            log.debug("tablo hücreleri okunamadı: %s", e)
            geom.cells = []
        out.append(geom)
    return out


def find_table_geoms(page: pymupdf.Page) -> list[TableGeom]:
    """`find_tables()` sonuçlarından kabul edilenler (≥2×2, hücrelerin ≥%50'si dolu).

    İki aşamalı hız koruması: PyMuPDF 2.x'te `find_tables()` varsayılan `use_layout=True`
    ile her sayfada ağır CPU ONNX (`BoxRFDGNN`, ~1,7 sn/sayfa) çalıştırır. Önce hızlı
    vektör taraması (`use_layout=False`, ~40 ms/sayfa) yapılır; aday tablo çıkmayan
    sayfalarda ONNX hiç açılmaz. Yalnızca aday çıkan sayfalarda `use_layout=True` ile
    şema/çerçeve yanlış pozitifleri elenir.
    """
    used_fast = False
    try:
        found = page.find_tables(use_layout=False)
        used_fast = True
    except TypeError:
        try:
            found = page.find_tables()
        except Exception as e:  # noqa: BLE001 - tablo tespiti en iyi çaba
            log.debug("find_tables başarısız: %s", e)
            return []
    except Exception as e:  # noqa: BLE001 - tablo tespiti en iyi çaba
        log.debug("find_tables başarısız: %s", e)
        return []

    fast_out = _extract_table_geoms(found)
    if not fast_out or not used_fast:
        return fast_out

    # Aday tablo bulundu: varsa layout filtresiyle (şema çerçevelerini ayıklamak için) doğrula
    try:
        verified = page.find_tables(use_layout=True)
    except Exception as e:  # noqa: BLE001
        log.debug("find_tables(use_layout=True) başarısız, hızlı sonuç kullanılıyor: %s", e)
        return fast_out
    return _extract_table_geoms(verified)


def _box(t: Sequence[float]) -> BBox:
    return BBox(x0=t[0], y0=t[1], x1=t[2], y1=t[3])


def detect_align(lines: Sequence[LineInfo], cell: BBox) -> str:
    """Özgün satırların hücre içindeki hizası: sol / orta / sağ."""
    left = [li.bbox.x0 - cell.x0 for li in lines]
    right = [cell.x1 - li.bbox.x1 for li in lines]
    ml, mr = min(left), min(right)
    if abs(ml - mr) <= max(1.0, 0.03 * cell.width) and ml > 2.5:
        return "center"
    if mr < 0.5 * ml and ml > 4.0:
        return "right"
    return "left"


def cell_box(cell: BBox, lines: Sequence[LineInfo] = (), align: str = "left") -> BBox:
    """Metnin basılabileceği iç kutu: özgün iç boşluk korunur (sol hizada sol boşluk, sağ hizada
    sağ boşluk; karşı kenar simetrik), en az `PAD_X`; dikeyde küçük iç boşluk."""
    py = min(PAD_Y, cell.height / 4)
    px = min(PAD_X, cell.width / 4)
    left = right = px
    if lines:
        ml = min(li.bbox.x0 for li in lines) - cell.x0
        mr = cell.x1 - max(li.bbox.x1 for li in lines)
        cap = cell.width / 3
        m = max(px, min(ml, mr, cap))
        if align == "left":
            left, right = max(px, min(ml, cap)), m
        elif align == "right":
            left, right = m, max(px, min(mr, cap))
        else:
            left = right = m
    return BBox(x0=cell.x0 + left, y0=cell.y0 + py, x1=cell.x1 - right, y1=cell.y1 - py)


def split_table_cells(drafts: list[BlockDraft], geoms: Sequence[TableGeom],
                      page_index: int) -> list[BlockDraft]:
    """TABLE taslaklarını böler: çevrilebilir hücreler `TABLE_CELL` taslağı olur.

    Korunan satırlar (sayı/kod hücreleri, hücreye atanamayanlar) TABLE taslağında kalır.
    Döndürülen liste yeni taslakları (okuma sırasına eklenmek üzere) içerir; `drafts` yerinde
    güncellenir (boşalan TABLE taslağı silinir).
    """
    by_key = {g.bbox.as_tuple(): (n, g) for n, g in enumerate(geoms, 1)}
    new_cells: list[BlockDraft] = []
    for d in list(drafts):
        if d.kind is not BlockKind.TABLE or not d.lines or d.lines[0].table is None:
            continue
        hit = by_key.get(d.lines[0].table.as_tuple())
        if hit is None or not hit[1].cells:
            continue
        n, geom = hit
        table_id = f"p{page_index:04d}-t{n:02d}"
        assigned: dict[int, list[LineInfo]] = {}
        rest: list[LineInfo] = []
        for li in d.lines:
            cx, cy = li.bbox.center
            k = next((i for i, c in enumerate(geom.cells)
                      if c.bbox.x0 - 0.5 <= cx <= c.bbox.x1 + 0.5
                      and c.bbox.y0 - 0.5 <= cy <= c.bbox.y1 + 0.5), None)
            if k is None:
                rest.append(li)
            else:
                assigned.setdefault(k, []).append(li)
        for k, lines in sorted(assigned.items()):
            cell = geom.cells[k]
            lines.sort(key=lambda x: (round(x.bbox.y0, 1), x.bbox.x0))
            text = " ".join(li.text.strip() for li in lines)
            if not all(li.line.is_horizontal for li in lines) or not is_natural_language(
                    text, is_header=cell.is_header):
                rest.extend(lines)
                continue
            align = detect_align(lines, cell.bbox)
            box = cell_box(cell.bbox, lines, align)
            info = TableCellInfo(table_id=table_id, row=cell.row, col=cell.col,
                                 is_header=cell.is_header, cell_bbox=cell.bbox,
                                 align=align)  # type: ignore[arg-type]
            new_cells.append(BlockDraft(BlockKind.TABLE_CELL, lines, True, None, d.column,
                                        line_bands=[box], box=box, table_cell=info))
        d.lines = sorted(rest, key=lambda x: (round(x.bbox.y0, 1), x.bbox.x0))
        if not d.lines:
            drafts.remove(d)
    new_cells.sort(key=lambda b: (b.table_cell.table_id, b.table_cell.row, b.table_cell.col))  # type: ignore[union-attr]
    drafts.extend(new_cells)
    return new_cells


def group_cells_in_order(ordered: list[BlockDraft]) -> list[BlockDraft]:
    """Okuma sırasında bir tablonun hücrelerini ardışık ve satır-sütun sıralı yapar.

    Hücreler ilk hücrenin yerine toplanır; böylece aynı tablonun hücreleri aynı pakete girer.
    """
    out: list[BlockDraft] = []
    seen: set[str] = set()
    for b in ordered:
        if b.table_cell is None:
            out.append(b)
            continue
        tid = b.table_cell.table_id
        if tid in seen:
            continue
        seen.add(tid)
        out.extend(sorted((c for c in ordered if c.table_cell and c.table_cell.table_id == tid),
                          key=lambda c: (c.table_cell.row, c.table_cell.col)))  # type: ignore[union-attr]
    return out


__all__ = ["CellGeom", "TableGeom", "cell_box", "detect_align",
           "find_table_geoms", "group_cells_in_order", "is_natural_language", "split_table_cells"]
