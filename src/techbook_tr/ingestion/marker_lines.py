"""Açıklama satırının önündeki kısa simge satırlarını kendi bloğuna geri bağlar.

Şekil altı açıklamalarda ("σ  Zugspannung", "kf  Fließspannung") simge ile açıklama ayrı sütunlarda
durur; satır gruplayıcı simge satırlarını üstteki altyazı bloğuna katabilir. Bu da altyazı uzayınca
açıklama satırlarının üstüne binmesine yol açar. Kural: ≤4 karakterlik, bir başka bloğun satırıyla
aynı hizada ve hemen solunda duran satır o bloğa taşınır.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..schemas import BlockKind
from .block_typing import BlockDraft

_KINDS = (BlockKind.PARAGRAPH, BlockKind.LIST_ITEM)
MAX_MARKER_CHARS = 4
MAX_GAP_PT = 24.0


def reattach_marker_lines(drafts: Sequence[BlockDraft]) -> int:
    moved = 0
    for a in drafts:
        if a.kind not in _KINDS or a.table_cell is not None or len(a.lines) < 2:
            continue
        for li in list(a.lines[1:]):
            if len(li.text.strip()) > MAX_MARKER_CHARS or not li.text.strip():
                continue
            lb = li.bbox
            for b in drafts:
                if b is a or b.kind not in _KINDS or b.table_cell is not None:
                    continue
                for k, m in enumerate(b.lines):
                    mb = m.bbox
                    overlap = min(lb.y1, mb.y1) - max(lb.y0, mb.y0)
                    if overlap > 0.5 * min(lb.height, mb.height) and 0 <= mb.x0 - lb.x1 <= MAX_GAP_PT \
                            and len(m.text.strip()) > MAX_MARKER_CHARS:
                        a.lines.remove(li)
                        b.lines.insert(k, li)
                        moved += 1
                        break
                else:
                    continue
                break
    return moved


_SENTENCE_END = ".:;!?"


def merge_list_continuations(drafts: list[BlockDraft]) -> int:
    """Liste maddesinin birinci satırı ile asılı girintili devam satırlarını tek blok yapar.

    "– Bei der bezogenen Formänderung wird die" (madde) + "absolute Formänderung zu …" (küçük harfle
    başlayan devam) iki ayrı birim olarak çevrilince cümle ikiye bölünür ve model tüm cümleyi ilk
    birime yazıp ikincisini yarım bırakır. İkisi tek birim olmalıdır.
    """
    merged = 0
    i = 0
    while i + 1 < len(drafts):
        a, b = drafts[i], drafts[i + 1]
        if (a.kind is BlockKind.LIST_ITEM and b.kind is BlockKind.PARAGRAPH and a.table_cell is None
                and b.table_cell is None and a.lines and b.lines):
            ta, tb = a.text.strip(), b.text.strip()
            gap = b.bbox.y0 - a.bbox.y1
            line_h = a.lines[-1].bbox.height
            if (ta and tb and ta[-1] not in _SENTENCE_END and tb[0].islower() and 0 <= gap <= 0.8 * line_h
                    and b.bbox.x0 >= a.bbox.x0 - 1.0 and b.bbox.x0 - a.bbox.x0 <= 30.0
                    and a.column == b.column):
                a.lines.extend(b.lines)
                a.line_bands = []
                del drafts[i + 1]
                merged += 1
                continue
        i += 1
    return merged
