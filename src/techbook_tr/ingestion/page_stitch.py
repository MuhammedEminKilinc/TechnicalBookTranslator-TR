"""Sayfa sınırında tireyle bölünen kelimelerin tamamlanması.

Sayfa sonundaki paragraf tireyle bitiyor ve sonraki sayfanın ilk paragrafı küçük harfle
başlıyorsa kelime iki sayfaya bölünmüştür ("Ton-" / "nenform"). Kelimenin devam parçası
sonraki sayfanın başından alınıp önceki sayfadaki parçaya eklenir; böylece her iki sayfada da
çevrilebilir tam kelimeler kalır. Kural dilden bağımsızdır (Latin yazılı diller).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from ..schemas import BlockKind, LayoutBlock, PageLayout, TextLine, TextSpan

_HYPHENS = ("-", "‐", "‑", "­")
_FRAGMENT = re.compile(r"^\s*([^\W\d_]+[.,;:!?)»”]*)")
#: Tireyle biten ve ardından bu sözcük gelen dizilimler bileşik ifadedir ("Zug- und Druck")
_CONNECTORS = frozenset({"und", "oder", "bzw", "sowie", "bis", "and", "or", "to", "et", "ou",
                         "y", "o", "e", "ve", "veya"})
_BODY_KINDS = (BlockKind.PARAGRAPH, BlockKind.LIST_ITEM)


def _last_text_span(line: TextLine) -> int | None:
    for i in range(len(line.spans) - 1, -1, -1):
        if line.spans[i].text.strip() and line.spans[i].translatable:
            return i
    return None


def _first_text_span(line: TextLine) -> int | None:
    for i, s in enumerate(line.spans):
        if s.text.strip() and s.translatable:
            return i
    return None


def _tail_block(page: PageLayout) -> tuple[int, LayoutBlock] | None:
    """Sayfanın okuma sırasındaki son gövde paragrafı (başlık/altyazı/şekil etiketi değil)."""
    body = [(i, b) for i, b in enumerate(page.blocks) if b.kind in _BODY_KINDS and b.translatable
            and b.lines and b.table_cell is None]
    return max(body, key=lambda ib: ib[1].reading_order) if body else None


def _head_block(page: PageLayout) -> tuple[int, LayoutBlock] | None:
    body = [(i, b) for i, b in enumerate(page.blocks) if b.kind in _BODY_KINDS and b.translatable
            and b.lines and b.table_cell is None]
    return min(body, key=lambda ib: ib[1].reading_order) if body else None


def _with_span(block: LayoutBlock, line_idx: int, span_idx: int, text: str) -> LayoutBlock:
    line = block.lines[line_idx]
    span: TextSpan = line.spans[span_idx]
    new_span = span.model_copy(update={"text": text, "raw_text": None})
    spans = [*line.spans[:span_idx], new_span, *line.spans[span_idx + 1:]]
    lines = [*block.lines[:line_idx], line.model_copy(update={"spans": spans}),
             *block.lines[line_idx + 1:]]
    return block.model_copy(update={"lines": lines})


def _join(pa: PageLayout, ia: int, pb: PageLayout, ib: int) -> bool:
    """`pa.blocks[ia]` tireyle bitiyor, `pb.blocks[ib]` küçük harf parçasıyla başlıyorsa birleştirir."""
    blk_a, blk_b = pa.blocks[ia], pb.blocks[ib]
    la = blk_a.lines[-1]
    sa = _last_text_span(la)
    fb = blk_b.lines[0]
    sb = _first_text_span(fb)
    if sa is None or sb is None:
        return False
    ta = la.spans[sa].text.rstrip()
    tb = fb.spans[sb].text
    if len(ta) < 2 or not ta.endswith(_HYPHENS) or not ta[-2].isalpha():
        return False
    m = _FRAGMENT.match(tb)
    if m is None or not m.group(1)[0].islower():
        return False
    frag = m.group(1)
    if re.sub(r"[^\w]", "", frag).lower() in _CONNECTORS:
        return False
    pa.blocks[ia] = _with_span(blk_a, len(blk_a.lines) - 1, sa, ta[:-1] + frag)
    rest = tb[m.end():]
    pb.blocks[ib] = _with_span(blk_b, 0, sb, rest.lstrip() if not rest[:1].isspace() else rest)
    return True


def stitch_page_hyphens(pages: Sequence[PageLayout]) -> int:
    """Ardışık sayfalar arasında bölünmüş kelimeleri birleştirir (yerinde); birleştirilen sayısı."""
    done = 0
    for a, b in zip(pages, pages[1:], strict=False):
        if b.index != a.index + 1:
            continue
        tail, head = _tail_block(a), _head_block(b)
        if tail is None or head is None:
            continue
        done += _join(a, tail[0], b, head[0])
    return done


def stitch_column_hyphens(pages: Sequence[PageLayout]) -> int:
    """Sütun sonunda tireyle bölünen kelimenin sonraki sütun başındaki devamını birleştirir.

    Okuma sırasında ardışık iki gövde paragrafı ayrı sütunlardaysa (ikincisi birincinin sağında ve
    yukarısında başlıyorsa) ve ikincisi küçük harf parçasıyla başlıyorsa kelime tamamlanır.
    """
    done = 0
    for pg in pages:
        body = sorted((i for i, b in enumerate(pg.blocks) if b.kind in _BODY_KINDS and b.translatable
                       and b.lines and b.table_cell is None),
                      key=lambda i: pg.blocks[i].reading_order)
        for ia, ib in zip(body, body[1:], strict=False):
            a, b = pg.blocks[ia].bbox, pg.blocks[ib].bbox
            if b.x0 >= a.x1 - 2 and b.y0 < a.y0:
                done += _join(pg, ia, pg, ib)
    return done


__all__ = ["stitch_column_hyphens", "stitch_page_hyphens"]
