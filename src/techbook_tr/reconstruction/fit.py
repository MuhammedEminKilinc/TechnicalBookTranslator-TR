"""Çevrilmiş metni blok bantlarına (line_bands) sarmalayarak yerleştirir ve sığdırır.

Sıra: satır kaydırma → satır aralığı → ölçek (min 0.75, min 6.5 pt)
→ komşu boş alana kontrollü genişleme → (zorunluysa) sıkı satır aralığı → karakterden kırma.
Satır aralığı tabanı: serif gövde bloklarda 1.15 (Noto Serif ğ/ş/ç kuyrukları alt satıra
değmesin), diğerlerinde 1.0; serif bloklar 1.0'a yalnızca diğer her şey başarısızsa iner.
`<b>`/`<i>` etiketleri parça stiline dönüşür.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field

from ..config import FitSettings
from ..schemas.document import BlockKind, FontInfo, LayoutBlock, RenderPlan, TextSpan
from ..schemas.geometry import BBox
from .fonts import FontFace, FontRegistry

_TAG_RE = re.compile(r"</?[bi]>")
ASC = 0.8  # baseline'ın üstü (font boyutunun katı)
DESC = 0.22  # baseline'ın altı


@dataclass(frozen=True)
class Piece:
    text: str
    bold: bool
    italic: bool


def parse_styled(text: str) -> list[Piece]:
    """'a <b>b</b> <i>c</i>' → stil parçaları; dengesiz etiket sessizce tolere edilir."""
    out: list[Piece] = []
    b = i = 0
    pos = 0
    for m in _TAG_RE.finditer(text):
        if m.start() > pos:
            out.append(Piece(text[pos:m.start()], b > 0, i > 0))
        tag = m.group(0)
        delta = -1 if tag.startswith("</") else 1
        if "b" in tag:
            b = max(0, b + delta)
        else:
            i = max(0, i + delta)
        pos = m.end()
    if pos < len(text):
        out.append(Piece(text[pos:], b > 0, i > 0))
    return [p for p in out if p.text]


class Word(list[Piece]):
    """Kelime = stil parçaları. `glue`: ardından boşluk gelmez (tireden bölünmüş kelimenin başı)."""

    glue: bool = False


_HYPHEN_SPLIT = re.compile(r"(?<=[^\W\d_]{2}-)(?=[^\W\d_]{2})")


def _split_hyphens(word: Word) -> list[Word]:
    """'AYAK-POUNDLUK' → 'AYAK-' (glue) + 'POUNDLUK': satır tireden kırılabilir."""
    out: list[Word] = []
    cur = Word()
    for p in word:
        parts = _HYPHEN_SPLIT.split(p.text)
        for n, part in enumerate(parts):
            if n > 0:
                cur.glue = True
                out.append(cur)
                cur = Word()
            if part:
                cur.append(Piece(part, p.bold, p.italic))
    if cur:
        out.append(cur)
    return out


def split_words(pieces: Sequence[Piece]) -> list[Word]:
    """Boşlukta kırılan kelimeler; bir kelime birden çok stil parçası içerebilir ('<b>Tork</b>,')."""
    words: list[Word] = []
    cur = Word()
    for p in pieces:
        for k, chunk in enumerate(re.split(r"(\s+)", p.text)):
            if k % 2 == 1:  # boşluk
                if cur:
                    words += _split_hyphens(cur)
                    cur = Word()
            elif chunk:
                cur.append(Piece(chunk, p.bold, p.italic))
    if cur:
        words += _split_hyphens(cur)
    return words


@dataclass
class PlacedPiece:
    x: float
    text: str
    face: FontFace


@dataclass
class PlacedLine:
    baseline: float
    x0: float
    x1: float  # slotun sağ sınırı
    pieces: list[PlacedPiece] = field(default_factory=list)
    width: float = 0.0


@dataclass
class TextLayout:
    lines: list[PlacedLine]
    size: float
    line_height: float
    bottom: float
    hscale: float = 1.0  # yatay ölçek (1.0 = normal; <1 dar basım)

    def line_boxes(self) -> list[BBox]:
        return [BBox(x0=ln.x0, y0=ln.baseline - ASC * self.size,
                     x1=ln.x0 + max(ln.width, 0.1), y1=ln.baseline + DESC * self.size)
                for ln in self.lines]

    def used_bbox(self) -> BBox | None:
        if not self.lines:
            return None
        x0 = min(ln.x0 for ln in self.lines)
        x1 = max(ln.x0 + ln.width for ln in self.lines)
        y0 = min(ln.baseline for ln in self.lines) - ASC * self.size
        return BBox(x0=x0, y0=y0, x1=max(x1, x0 + 0.1), y1=max(self.bottom, y0 + 0.1))


@dataclass
class FitResult:
    block_id: str
    plan: RenderPlan
    layout: TextLayout
    color: int
    steps: list[str]
    fitted: bool
    min_font_reached: bool = False


# ---------------------------------------------------------------------- blok ölçüleri


def base_font(block: LayoutBlock) -> FontInfo | None:
    """Çevrilebilir span'lerin baskın fontu (beyaz ünite başlığı + siyah sayfa no karışımında beyaz)."""
    weights: dict[str, tuple[float, FontInfo]] = {}
    for ln in block.lines:
        for s in ln.spans:
            if s.translatable:
                key = f"{s.font.name}@{s.font.size:.1f}@{s.font.color}"
                weights[key] = (weights.get(key, (0.0, s.font))[0] + len(s.text), s.font)
    if not weights:
        return block.dominant_font
    return max(weights.values(), key=lambda w: w[0])[1]


def first_baseline(block: LayoutBlock) -> float | None:
    for ln in block.lines:
        for s in ln.spans:
            if s.translatable:
                return float(s.origin[1])
    return None


def original_line_height(block: LayoutBlock, size: float) -> float:
    ys = sorted({round(ln.spans[0].origin[1], 1) for ln in block.lines if ln.spans and ln.is_horizontal})
    gaps = [b - a for a, b in itertools.pairwise(ys) if b - a > size * 0.5]
    if not gaps:
        return 1.2
    # En küçük aralık: paragraf arası boşluk satır aralığı sayılmaz
    return max(1.0, min(1.6, min(gaps) / size))


def first_line_indent(block: LayoutBlock) -> float:
    """Paragrafın ilk satır girintisi (pt); yoksa 0."""
    xs = [ln.bbox.x0 for ln in block.lines if ln.is_horizontal]
    if len(xs) < 2:
        return 0.0
    d = xs[0] - min(xs[1:])
    return d if 2.0 < d < 40.0 else 0.0


#: Serif satır aralığı tabanının uygulandığı gövde blok türleri
SERIF_FLOOR_KINDS = frozenset({BlockKind.PARAGRAPH, BlockKind.LIST_ITEM, BlockKind.CAPTION,
                               BlockKind.FOOTNOTE, BlockKind.HEADING})


def _descending(start: float, stop: float, step: float = 0.05) -> list[float]:
    """start'tan stop'a (dahil) adım adım inen değerler; start < stop ise [start]."""
    out = [start]
    v = start
    while v - step >= stop - 1e-6:
        v = round(v - step, 3)
        out.append(v)
    if out[-1] > stop + 1e-6:
        out.append(stop)
    return out


def line_height_floor(block: LayoutBlock, face: FontFace, s: FitSettings) -> float:
    """Normal adımlarda inilecek en küçük satır aralığı (serif gövde: ~1.15)."""
    if face.family == "serif" and block.kind in SERIF_FLOOR_KINDS:
        return max(s.min_line_height, s.serif_min_line_height)
    return s.min_line_height


JUSTIFY_MIN_WIDTH = 260.0  # daha dar sütunda iki yana yaslama blok düzeyinde kapalı


def looks_justified(block: LayoutBlock) -> bool:
    """Kaynak iki yana yaslı ve sütun yeterince geniş mi (dar sütunda temiz sola yaslı)."""
    horiz = [ln for ln in block.lines if ln.is_horizontal]
    rights = [ln.bbox.x1 for ln in horiz[:-1]]
    if len(rights) < 2 or max(rights) - min(rights) >= 2.5:
        return False
    return max(ln.bbox.width for ln in horiz) >= JUSTIFY_MIN_WIDTH


# ---------------------------------------------------------------------- slotlar


def _subtract(x0: float, x1: float, cuts: list[tuple[float, float]]) -> tuple[float, float]:
    """[x0, x1] aralığından engelleri çıkarır, en geniş kalan parçayı döndürür."""
    parts = [(x0, x1)]
    for c0, c1 in cuts:
        nxt = []
        for a, b in parts:
            if c1 <= a or c0 >= b:
                nxt.append((a, b))
                continue
            if c0 > a:
                nxt.append((a, c0 - 1.0))
            if c1 < b:
                nxt.append((c1 + 1.0, b))
        parts = nxt
    return max(parts, key=lambda p: p[1] - p[0], default=(x0, x0))


def slot_extent(bands: Sequence[BBox], top: float, bottom: float, default: BBox,
                obstacles: Sequence[BBox], right_limit: float | None = None) -> tuple[float, float]:
    """Bir satır kutusunun [top, bottom] kullanılabilir yatay aralığı."""
    over = [b for b in bands if b.y0 < bottom - 0.5 and b.y1 > top + 0.5]
    if over:
        x0, x1 = max(b.x0 for b in over), min(b.x1 for b in over)
    else:
        below = [b for b in bands if b.y0 >= bottom - 0.5]
        ref = min(below, key=lambda b: b.y0) if below else (bands[-1] if bands else default)
        x0, x1 = ref.x0, ref.x1
    if right_limit is not None and right_limit > x1:
        x1 = right_limit
    cuts = [(o.x0, o.x1) for o in obstacles if o.y0 < bottom and o.y1 > top]
    return _subtract(x0, x1, cuts)


# ---------------------------------------------------------------------- yerleşim


class Fitter:
    def __init__(self, registry: FontRegistry, settings: FitSettings | None = None) -> None:
        self.reg = registry
        self.s = settings or FitSettings()

    def _faces(self, font: FontInfo) -> dict[tuple[bool, bool], FontFace]:
        return {(b, i): self.reg.for_font(font, bold=font.is_bold or b, italic=font.is_italic or i)
                for b in (False, True) for i in (False, True)}

    def layout(self, words: list[Word], faces: dict[tuple[bool, bool], FontFace], *,
               bands: Sequence[BBox], default: BBox, b0: float, size: float, lh: float,
               y_limit: float, obstacles: Sequence[BBox], right_limit: float | None = None,
               justify: bool = False, indent: float = 0.0,
               hard_break: bool = False, min_avail_mult: float = 3.0,
               hscale: float = 1.0) -> TextLayout | None:
        """`hard_break`: kelimeyi karakterden kırmaya izin ver (yalnızca son çare).

        `min_avail_mult`: genişliği `min_avail_mult * size`'dan dar şeritler atlanır (şekil yanı).
        """
        lh_pt = lh * size
        space = faces[(False, False)].width(" ", size) * hscale

        def pwidth(p: Piece) -> float:
            return hscale * sum(f.width(t, size) for t, f in self.reg.segments(p.text, faces[(p.bold, p.italic)]))

        def wwidth(w: Word) -> float:
            return sum(pwidth(p) for p in w)

        def slots() -> Iterator[PlacedLine]:
            base = b0
            for _ in range(400):
                x0, x1 = slot_extent(bands, base - ASC * size, base + DESC * size, default,
                                     obstacles, right_limit)
                yield PlacedLine(baseline=base, x0=x0, x1=x1)
                base += lh_pt

        lines: list[PlacedLine] = []
        queue = list(words)
        widths = [wwidth(w) for w in queue]
        k = 0
        gen = slots()
        while k < len(queue):
            ln = next(gen, None)
            if ln is None or ln.baseline + DESC * size > y_limit + 1.0:
                return None
            avail = ln.x1 - ln.x0 - (indent if not lines else 0.0)
            if avail < min_avail_mult * size:  # şekil yanında kullanılamayacak kadar dar şerit: atla
                continue
            cur = 0.0
            start = k
            while k < len(queue):
                w = widths[k]
                need = w if k == start else cur + (0.0 if queue[k - 1].glue else space) + w
                if need <= avail + 0.01:
                    cur = need
                    k += 1
                    continue
                if k == start:  # tek kelime satıra sığmıyor
                    if not hard_break:
                        break  # sonraki (daha geniş) şeridi dene; karakterden kırma son çare
                    head, tail = _hard_break(queue[k], faces, size, avail, self.reg, hscale)
                    if not head or not tail:
                        break
                    queue[k:k + 1] = [head, tail]
                    widths[k:k + 1] = [wwidth(head), wwidth(tail)]
                    continue
                break
            if k == start:
                continue
            gap = space
            n_gaps = sum(1 for idx in range(start, k - 1) if not queue[idx].glue)
            if justify and k < len(queue) and n_gaps > 0:
                gap = space + (avail - cur) / n_gaps
            x = ln.x0 + (indent if not lines else 0.0)
            ln.x0 = x
            for idx in range(start, k):
                for p in queue[idx]:
                    for t, face in self.reg.segments(p.text, faces[(p.bold, p.italic)]):
                        ln.pieces.append(PlacedPiece(x, t, face))
                        x += face.width(t, size) * hscale
                if idx < k - 1 and not queue[idx].glue:
                    x += gap
            ln.width = x - ln.x0
            lines.append(ln)
        bottom = lines[-1].baseline + DESC * size if lines else b0
        return TextLayout(lines, size, lh, bottom, hscale)

    def fit_fraction(self, block: LayoutBlock, text: str) -> FitResult | None:
        """Kesirli sözel denklem: pay kesir çizgisinin üstüne, payda altına ortalanır.

        Kaynak `linear_text` biçimi "Sol = (Pay) / (Payda) × 100"; kesir çizgisi vektör olarak
        sayfada kalır, metin onu ezmez. Pay/payda birden fazla span'den oluşabilir
        (ör. "Synchronous speed", "−", "Rotor speed").
        """
        if block.linear_text is None:
            return None
        src, dst = split_fraction(block.linear_text), split_fraction(_TAG_RE.sub("", text))
        spans = [s for ln in block.lines for s in ln.spans]
        if src is None or dst is None or not spans:
            return None
        num_rng = _find_span_range(spans, src[1])
        den_rng = _find_span_range(spans, src[2], exclude=num_rng)
        if num_rng is None or den_rng is None or min(num_rng.start, den_rng.start) == 0:
            return None
        num_spans = spans[num_rng.start:num_rng.stop]
        den_spans = spans[den_rng.start:den_rng.stop]
        num_box = _union_boxes(s.bbox for s in num_spans)
        den_box = _union_boxes(s.bbox for s in den_spans)
        if num_box.y0 > den_box.y0:
            return None
        num_base = sum(s.origin[1] for s in num_spans) / len(num_spans)
        den_base = sum(s.origin[1] for s in den_spans) / len(den_spans)
        lhs_spans = spans[:min(num_rng.start, den_rng.start)]
        tail_spans = spans[max(num_rng.stop, den_rng.stop):]
        font = base_font(block)
        if font is None:
            return None
        face = self.reg.for_font(font)
        size0 = font.size
        def seg_width(text_: str, sz: float) -> float:
            return sum(f.width(t, sz) for t, f in self.reg.segments(text_, face))

        bar_w = max(num_box.width, den_box.width) * 1.15
        widest = max(seg_width(dst[1], size0), seg_width(dst[2], size0))
        min_scale = max(self.s.min_scale, min(1.0, self.s.min_font_size_pt / size0))
        scale = max(min_scale, min(1.0, bar_w / widest if widest else 1.0))
        size = size0 * scale
        lines: list[PlacedLine] = []

        def put(text_: str, x: float, base: float) -> None:
            pieces: list[PlacedPiece] = []
            cur_x = x
            for seg_t, seg_f in self.reg.segments(text_, face):
                pieces.append(PlacedPiece(cur_x, seg_t, seg_f))
                cur_x += seg_f.width(seg_t, size)
            w = cur_x - x
            lines.append(PlacedLine(baseline=base, x0=x, x1=x + w, pieces=pieces, width=w))

        lhs_txt = dst[0].strip()
        lhs_right = max(sp.bbox.x1 for sp in lhs_spans)
        put(lhs_txt, lhs_right - seg_width(lhs_txt, size), lhs_spans[0].origin[1])
        for part, box, base in ((dst[1], num_box, num_base), (dst[2], den_box, den_base)):
            cx = (box.x0 + box.x1) / 2
            put(part.strip(), cx - seg_width(part.strip(), size) / 2, base)
        if dst[3].strip():
            x = tail_spans[0].bbox.x0 if tail_spans else max(num_box.x1, den_box.x1) + 4
            base = tail_spans[0].origin[1] if tail_spans else lhs_spans[0].origin[1]
            put(dst[3].strip(), x, base)
        lay = TextLayout(lines, size, 1.0, max(ln.baseline for ln in lines) + DESC * size)
        plan = RenderPlan(font_file=str(face.path), font_size=round(size, 3), line_height=1.0,
                          scale_applied=round(scale, 3))
        return FitResult(block.id, plan, lay, font.color, ["fraction"], True,
                         scale <= min_scale + 1e-6 and min_scale < 1.0)

    def fit(self, block: LayoutBlock, text: str, *, obstacles: Sequence[BBox] = (),
            expansion: BBox | None = None, max_size: float | None = None,
            min_size: float | None = None) -> FitResult:
        """`max_size`: punto bu değeri aşmaz (sayfada ortak gövde puntosu).

        `min_size`: ölçek tabanı bu punto olur (başlık gövdeden küçük basılmasın).
        """
        font = base_font(block) or _fallback_font(block)
        if block.kind is BlockKind.TABLE_CELL and font.is_serif:
            font = font.model_copy(update={"is_serif": False})  # tablo metni sans: komşu hücrelerle uyumlu
        faces = self._faces(font)
        words = split_words(parse_styled(text))
        size0 = font.size
        lh0 = original_line_height(block, size0)
        fb = first_baseline(block)
        top_off = (fb - block.bbox.y0) / size0 if fb is not None else ASC
        bands = block.bands
        if block.kind in (BlockKind.DRAWING_CALLOUT, BlockKind.DIAGRAM_LABEL) and len(block.lines) <= 3:
            # Kısa şekil etiketinde satır bantları kaynağın tireli/kısa satırlarıdır, engel değildir:
            # kutu tek bant sayılır (yoksa dar ilk bant yüzünden metin bir satır aşağı kayar)
            bands = [block.bbox]
        justify = looks_justified(block)
        indent = first_line_indent(block) if block.kind is BlockKind.PARAGRAPH else 0.0
        s = self.s
        min_scale = max(s.min_scale, min(1.0, s.min_font_size_pt / size0))
        if min_size is not None:
            min_scale = max(min_scale, min(1.0, min_size / size0))
        top_scale = 1.0 if max_size is None else min(1.0, max_size / size0)
        min_scale = min(min_scale, top_scale)

        floor = line_height_floor(block, faces[(False, False)], s)
        lhs = _descending(max(lh0, floor), floor)
        # Sıkı satır aralığı (tabanın altı): yalnızca her şey başarısız olursa
        tight = _descending(floor, s.min_line_height)[1:]
        scales = _descending(top_scale, min_scale)

        def attempt(scale: float, lh: float, area: BBox | None,
                    hard: bool = False, hs: float = 1.0) -> TextLayout | None:
            size = size0 * scale
            y_limit = (area or block.bbox).y1
            right = area.x1 if area is not None and area.x1 > block.bbox.x1 + 1 else None
            return self.layout(words, faces, bands=bands, default=block.bbox,
                               b0=block.bbox.y0 + top_off * size, size=size, lh=lh,
                               y_limit=y_limit, obstacles=obstacles, right_limit=right,
                               justify=justify, indent=indent, hard_break=hard, hscale=hs)

        if block.kind in SINGLE_LINE_KINDS:  # OCR "BAŞLIK / 10 Chapter 1" iki satır okusa da
            # Çalışan başlık/sayfa no tek satırda kalır (alt satıra kırılmaz, alt başlığa binmez)
            area = expansion or block.bbox
            lay = self._single_line_layout(words, faces, block, size0, lhs[0], top_off, area)
            sc = lay.size / size0
            return self._result(block, lay, font, faces, sc, ["single_line"],
                                bool(lay.lines) and lay.lines[0].x0 >= block.bbox.x0 - 1.0,
                                expansion, sc <= min_scale + 1e-6 and min_scale < 1.0)

        # (ad, ölçek, satır aralığı, alan, yatay ölçek)
        hs_all = [h for h in s.hscale_steps if s.hscale_min <= h < 1.0] if s.hscale_min < 1.0 else []
        hs_min = min(hs_all) if hs_all else 1.0
        plan_steps: list[tuple[str, float, float, BBox | None, float]] = []
        plan_steps.append(("wrap", top_scale, lhs[0], None, 1.0))
        plan_steps += [("line_height", top_scale, lh, None, 1.0) for lh in lhs[1:]]
        # Punto tabanına inmeden önce yatay ölçek: punto (bloklar arası tutarlılık) korunur
        plan_steps += [("hscale", top_scale, lhs[-1], None, h) for h in sorted(hs_all, reverse=True)]
        plan_steps += [("scale", sc, lhs[-1], None, hs_min) for sc in scales[1:]]
        if expansion is not None:
            plan_steps += [("expand", sc, lh, expansion, hs_min) for sc in scales
                           for lh in dict.fromkeys((lhs[0], lhs[-1]))]
        plan_steps += [("tight", sc, lh, expansion, hs_min) for sc in scales for lh in tight]
        min_lh = tight[-1] if tight else lhs[-1]
        # Dar etiket: kelime kırılmadan önce en uzun kelime kutuya sığana dek (mutlak punto
        # tabanına kadar) küçülür; kelime ortadan bölünmez
        wf = self._word_fit_scale(words, faces, block, size0, scales[-1], hs_min, expansion)
        if wf is not None:
            plan_steps.append(("word_fit", wf, min_lh, expansion, hs_min))
        # Son çare: en küçük ölçekte kelimeyi karakterden kırmak
        plan_steps.append(("hard_break", scales[-1], min_lh, expansion, hs_min))
        steps: list[str] = []
        for name, sc, lh, area, hs in plan_steps:
            if not steps or steps[-1] != name:
                steps.append(name)
            lay = attempt(sc, lh, area, hard=name == "hard_break", hs=hs)
            if lay is not None:
                return self._result(block, lay, font, faces, sc, steps, True, area,
                                    sc <= min_scale + 1e-6 and min_scale < 1.0)
        # Sığmadı: en küçük ayarlarla, mümkün olan en geniş alanda taşarak basılır (QA: overflow)
        area = expansion or block.bbox
        if len(block.lines) == 1 and block.kind in SHRINK_ONE_LINE_KINDS:
            # Kaynakta tek satır olan blok altındaki komşuya (ör. tablo altı iki
            # paragraf) binmesin: tek satırda kalacak kadar küçülür (taban: özgün puntonun %65'i)
            lay1 = self._single_line_layout(words, faces, block, size0 * top_scale, lhs[0],
                                            top_off, area)
            if len(lay1.lines) == 1 and lay1.size >= ONE_LINE_MIN_FRACTION * size0 \
                    and lay1.lines[0].x0 >= block.bbox.x0 - 1.0:
                if fb is not None:  # özgün taban çizgisi korunur (küçülünce yukarı kaymasın)
                    dy = fb - lay1.lines[0].baseline
                    for ln in lay1.lines:
                        ln.baseline += dy
                    lay1.bottom += dy
                steps.append("shrink_one_line")
                return self._result(block, lay1, font, faces, lay1.size / size0, steps, True,
                                    expansion, True)
        sc, lh = scales[-1], min_lh
        if block.kind in SINGLE_LINE_KINDS:
            # Çalışan başlık alt satıra kırılmaz (alt başlığa biner): tek satır, gerekirse sola taşar
            lay = self._single_line_layout(words, faces, block, size0 * sc, lh, top_off, area)
            steps.append("single_line")
            return self._result(block, lay, font, faces, lay.size / size0, steps,
                                lay.lines[0].x0 >= block.bbox.x0 - 1.0 if lay.lines else False,
                                expansion, True)
        anchored = False
        lay = self.layout(words, faces, bands=bands, default=block.bbox,
                          b0=block.bbox.y0 + top_off * size0 * sc, size=size0 * sc, lh=lh,
                          y_limit=1e9, obstacles=obstacles,
                          right_limit=area.x1 if area.x1 > block.bbox.x1 + 1 else None,
                          justify=justify, indent=indent, hard_break=True, hscale=hs_min)
        if lay is None:
            # Dar/engelle kaplı kutu (ör. OCR etiketi, < 3*size): engelsiz son çare yerleşim
            lay = self._emergency_layout(words, faces, block, size0 * sc, lh, top_off)
            steps.append("emergency")
        elif obstacles and lay.bottom - area.y1 > FLOW_PAST_OBSTACLE * lay.size:
            # Satırlar engelin (tablo/şekil) altına atlayarak yüzlerce pt taşıdı (ör.
            # tablo altyazısı tablonun altına sürüldü). Engelsiz yerleşim, altı bloğun
            # alt kenarına (alan sınırına) hizalanarak yukarıdaki boşluğa doğru büyür.
            lay = self._emergency_layout(words, faces, block, size0 * sc, lh, top_off)
            lay = _anchor_bottom(lay, area.y1, max_up=ANCHOR_MAX_UP * lay.size)
            steps.append("anchor_bottom")
            anchored = lay.bottom <= area.y1 + 0.5 and not any(
                bx.intersection(o) is not None and bx.intersection(o).area > 1.0  # type: ignore[union-attr]
                for bx in lay.line_boxes() for o in obstacles)
        steps.append("overflow")
        return self._result(block, lay, font, faces, sc, steps, anchored, expansion,
                            min_scale < 1.0, overflow=max(0.0, lay.bottom - area.y1))

    def _word_fit_scale(self, words: list[Word], faces: dict[tuple[bool, bool], FontFace],
                        block: LayoutBlock, size0: float, scale: float, hs: float,
                        expansion: BBox | None = None) -> float | None:
        """En uzun kelimeyi kutu genişliğine sığdıran ölçek (`WORD_FIT_MIN_PT` tabanlı) ya da None."""
        size = size0 * scale
        widest = max((hs * sum(f.width(t, size) for p in w
                               for t, f in self.reg.segments(p.text, faces[(p.bold, p.italic)]))
                      for w in words), default=0.0)
        room = max(block.bbox.x1, expansion.x1 if expansion else 0.0) - block.bbox.x0
        if widest <= room or widest <= 0:
            return None
        sc = scale * room / widest * 0.98
        floor = WORD_FIT_MIN_PT / size0
        return sc if sc >= floor else None

    def _single_line_layout(self, words: list[Word], faces: dict[tuple[bool, bool], FontFace],
                            block: LayoutBlock, size: float, lh: float, top_off: float,
                            area: BBox) -> TextLayout:
        """Tek satır: alana sığacak kadar küçülür (en az `min_font_size_pt`); yine sığmazsa
        satır sağ kenara hizalanıp sola uzar (sayfa kenarından taşmaz)."""
        def width(sz: float) -> float:
            sp = faces[(False, False)].width(" ", sz)
            return sum(sum(f.width(t, sz) for p in w
                           for t, f in self.reg.segments(p.text, faces[(p.bold, p.italic)]))
                       for w in words) + sp * max(0, len(words) - 1)

        room = max(area.x1, block.bbox.x1) - block.bbox.x0
        w = width(size)
        hs = 1.0
        if w > room and w > 0 and self.s.hscale_min < 1.0:
            # Önce yatay ölçek (punto korunur: komşu etiketlerle aynı boyut), sonra punto
            hs = max(self.s.hscale_min, room / w)
            w *= hs
        if w > room and w > 0:
            size = max(min(self.s.min_font_size_pt, size), size * room / w)
            w = width(size) * hs
        x0 = block.bbox.x0 if w <= room + 0.5 else max(0.0, max(area.x1, block.bbox.x1) - w)
        box = BBox(x0=x0, y0=block.bbox.y0, x1=max(x0 + w + 1.0, block.bbox.x1), y1=block.bbox.y1)
        lay = self.layout(words, faces, bands=[box], default=box, b0=block.bbox.y0 + top_off * size,
                          size=size, lh=lh, y_limit=1e9, obstacles=(), right_limit=None,
                          justify=False, indent=0.0, hard_break=False, min_avail_mult=0.0, hscale=hs)
        if lay is None or len(lay.lines) > 1:
            return self._emergency_layout(words, faces, block, size, lh, top_off)
        return lay

    def _emergency_layout(self, words: list[Word], faces: dict[tuple[bool, bool], FontFace],
                          block: LayoutBlock, size: float, lh: float, top_off: float) -> TextLayout:
        """Hiç başarısız olmayan yerleşim: engel yok, dar şerit eşiği yok, kutu en az en uzun
        kelime kadar genişletilir. Metin asla kaybolmaz; taşma QA'da raporlanır."""
        size = min(size, max(min(size, max(self.s.min_font_size_pt, block.bbox.width * 0.8)), 1.0))
        widest = max((
            sum(f.width(t, size) for p in w for t, f in self.reg.segments(p.text, faces[(p.bold, p.italic)]))
            for w in words
        ), default=0.0)
        bb = block.bbox
        box = BBox(x0=bb.x0, y0=bb.y0, x1=max(bb.x1, bb.x0 + widest + 1.0), y1=bb.y1)
        lay = self.layout(words, faces, bands=[box], default=box, b0=bb.y0 + top_off * size,
                          size=size, lh=lh, y_limit=1e9, obstacles=(), right_limit=None,
                          justify=False, indent=0.0, hard_break=True, min_avail_mult=0.0)
        return lay if lay is not None else TextLayout([], size, lh, bb.y0)

    def _result(self, block: LayoutBlock, lay: TextLayout, font: FontInfo,
                faces: dict[tuple[bool, bool], FontFace], scale: float, steps: list[str],
                fitted: bool, area: BBox | None, min_reached: bool, overflow: float = 0.0
                ) -> FitResult:
        used = lay.used_bbox()
        expanded = None
        if area is not None and used is not None and not block.bbox.contains(used, tol=1.0):
            expanded = block.bbox.union(used)
        plan = RenderPlan(font_file=str(faces[(False, False)].path), font_size=max(round(lay.size, 3), lay.size),
                          line_height=round(lay.line_height, 3),
                          scale_applied=min(1.0, max(round(scale, 3), 1e-3)),
                          overflow_pt=round(overflow, 2), expanded_bbox=expanded,
                          h_scale=lay.hscale)
        return FitResult(block.id, plan, lay, font.color, steps, fitted, min_reached)


#: Kaynakta tek satır olup sığmayınca tek satırda küçültülebilen bloklar
SHRINK_ONE_LINE_KINDS = frozenset({BlockKind.PARAGRAPH, BlockKind.LIST_ITEM, BlockKind.CAPTION,
                                   BlockKind.FOOTNOTE})
ONE_LINE_MIN_FRACTION = 0.65
#: Taşan yerleşim alan sınırının bu kadar (punto katı) altına inmişse "engelin altına atlama" sayılır
FLOW_PAST_OBSTACLE = 4.0
#: Altına hizalanan yerleşim en fazla bu kadar (punto katı) yukarı kayar
ANCHOR_MAX_UP = 2.5


def _anchor_bottom(lay: TextLayout, limit: float, max_up: float) -> TextLayout:
    """Yerleşimi alt kenarı `limit`e gelecek biçimde (en fazla `max_up`) yukarı kaydırır."""
    dy = min(max(0.0, lay.bottom - limit), max_up)
    if dy <= 0:
        return lay
    for ln in lay.lines:
        ln.baseline -= dy
    lay.bottom -= dy
    return lay


#: Sayfa kenarı blokları: alt satıra kırılmaz (collision.NO_GROW_DOWN_KINDS ile aynı)
SINGLE_LINE_KINDS = frozenset({BlockKind.RUNNING_HEADER, BlockKind.PAGE_NUMBER})


def _fallback_font(block: LayoutBlock) -> FontInfo:
    """Span'i olmayan blok için makul varsayılan font (fit() asla assert ile düşmesin)."""
    size = min(max(block.bbox.height * 0.7, 6.0), 12.0)
    return FontInfo(name="Helvetica", size=size)


def _union_boxes(boxes: Iterable[BBox]) -> BBox:
    it = iter(boxes)
    out = next(it)
    for b in it:
        out = out.union(b)
    return out


def _find_span_range(spans: Sequence[TextSpan], target: str,
                     exclude: range | None = None) -> range | None:
    """Hedef metni tek span'de veya bitişik span aralığında (ör. '1200 ', '−', ' 1140') bulur."""
    want = " ".join(target.split())
    if not want:
        return None
    excl = set(exclude) if exclude is not None else set()
    n = len(spans)
    for span_len in range(1, min(n, 8) + 1):
        for i in range(n - span_len + 1):
            if any(k in excl for k in range(i, i + span_len)):
                continue
            joined = " ".join("".join(spans[k].text for k in range(i, i + span_len)).split())
            if joined == want:
                return range(i, i + span_len)
    return None


def split_fraction(text: str) -> tuple[str, str, str, str] | None:
    """"Sol = (Pay) / (Payda) kuyruk" → (sol=, pay, payda, kuyruk)."""
    eq = text.find("=")
    if eq < 0:
        return None
    m = re.search(r"\)\s*/\s*\(", text[eq + 1:])
    if m is None:
        return None
    mid = eq + 1 + m.start()
    den_open = eq + 1 + m.end() - 1  # '(' karakterinin konumu
    open_ = text.find("(", eq)
    if open_ < 0 or open_ > mid or text[eq + 1:open_].strip():
        return None
    depth, close = 0, -1
    for k in range(den_open, len(text)):
        if text[k] == "(":
            depth += 1
        elif text[k] == ")":
            depth -= 1
            if depth == 0:
                close = k
                break
    if close < 0:
        return None
    return text[:eq + 1], text[open_ + 1:mid], text[den_open + 1:close], text[close + 1:]


#: Karakterden kırmada her iki parça en az bu kadar harf içerir ("cismini / n" olmaz)
HARD_BREAK_MIN_PART = 3
#: Dar etiketlerde kelimeyi kırmadan önce inilen mutlak en küçük punto (okunabilirlik sınırı)
WORD_FIT_MIN_PT = 5.0


def _hard_break(word: Word, faces: dict[tuple[bool, bool], FontFace], size: float,
                avail: float, reg: FontRegistry | None = None, hscale: float = 1.0
                ) -> tuple[Word, Word]:
    """Kelimeyi tireli iki parçaya böler; her parça en az `HARD_BREAK_MIN_PART` harf taşır.

    Uygun kesim yoksa (kısa kelime ya da çok dar şerit) boş parça döner: çağıran kelimeyi
    kırmaz, kutuyu genişleten yerleşime geçer.
    """
    def measure(text: str, face: FontFace) -> float:
        if reg is None:
            return hscale * face.width(text, size)
        return hscale * sum(f.width(t, size) for t, f in reg.segments(text, face))

    total = sum(len(p.text) for p in word)
    if total < 2 * HARD_BREAK_MIN_PART:
        return Word(), Word()

    def split_at(cut: int) -> tuple[Word, Word]:
        head, tail, seen = Word(), Word(), 0
        for p in word:
            a = min(max(cut - seen, 0), len(p.text))
            if a:
                head.append(Piece(p.text[:a], p.bold, p.italic))
            if a < len(p.text):
                tail.append(Piece(p.text[a:], p.bold, p.italic))
            seen += len(p.text)
        tail.glue = word.glue
        return head, tail

    for cut in range(total - HARD_BREAK_MIN_PART, HARD_BREAK_MIN_PART - 1, -1):
        head, tail = split_at(cut)
        last = head[-1]
        hyphen = Piece("-", last.bold, last.italic)
        w = sum(measure(p.text, faces[(p.bold, p.italic)]) for p in head) \
            + measure("-", faces[(hyphen.bold, hyphen.italic)])
        if w <= avail:
            head.append(hyphen)
            return head, tail
    return Word(), Word()


__all__ = ["FitResult", "Fitter", "Piece", "PlacedLine", "TextLayout", "base_font",
           "parse_styled", "slot_extent", "split_fraction", "split_words"]
