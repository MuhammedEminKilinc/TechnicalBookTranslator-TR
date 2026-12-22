"""Satır sınıflama, blok gruplama ve blok tipleme.

Akış (backend'den bağımsız, yalnızca şema nesneleriyle çalışır):
    TextLine'lar → classify_line() → group_lines() → type_block() → LayoutBlock taslakları

PyMuPDF'in kendi blok sınırlarına güvenilmez (ör. sayfa numarası başlıkla, "45 HRC" etiketi
bir denklemle aynı bloğa düşebilir); bloklar satırlardan yeniden kurulur.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field

from techbook_tr.domains import GREEK, MATH_OPERATORS, RuleSet
from techbook_tr.schemas import BBox, BlockKind, SkipReason, SpanRole, TableCellInfo, TextLine, TextSpan

from techbook_tr.languages import cjk_ratio

from ..languages import CJK_LETTER_RE
from .figures import region_containing
from .text_utils import has_lowercase_word, has_word

CAPTION_RE = re.compile(
    r"^(?:(?:FIGURE|Figure|FIG\.?|Fig\.?|TABLE|Table|LISTING|Listing|EXAMPLE|Example|ŞEKİL|Şekil|"
    r"TABLO|Tablo)\s+[0-9A-Z]+(?:[-.–—:][0-9]+)*"
    # Çince/Japonca: 图 2-3, 图2.1, 表 1-2, 図４, 表１, 式1 (tam genişlik rakamlar dahil)
    r"|[图圖表図式]\s*[0-9０-９]+(?:[-.–—:．－][0-9０-９]+)*)"
)
BULLET_RE = re.compile(
    r"^(?:[•●○◦▪▫■□–—-]|\(?\d{1,2}[.)]|\(?[a-z][.)])\s+"
    # CJK madde işaretleri boşluksuz da eşleşir: ・材料表面, ■３．, ①工序, （1）, 1、
    r"|^(?:[・■●□○◆◇▪•]|[\u2460-\u2473]|[（(]\s*[0-9０-９]{1,2}\s*[）)]|[0-9０-９]{1,2}[、．])"
)
DIGITS_ONLY_RE = re.compile(r"^[\divxlcIVXLC]{1,6}$")
EQUATION_OPS = set("=≈≠≤≥<>")
COPYRIGHT_RE = re.compile(r"(?:©|\(c\)\s|copyright\b|all rights reserved)", re.IGNORECASE)


@dataclass
class PageContext:
    width: float
    height: float
    body_size: float
    figures: Sequence[BBox]
    tables: Sequence[BBox]
    rules: RuleSet
    min_font_pt: float = 5.0
    short_label_max_len: int = 4
    figure_label_max_len: int = 12
    header_zone: float = 0.075  # sayfa yüksekliğinin oranı
    footer_zone: float = 0.93
    hrules: Sequence[BBox] = ()  # ince yatay çizgiler (kesir çizgisi adayları)
    is_index: bool = False


@dataclass
class LineInfo:
    line: TextLine
    kind: BlockKind
    translatable: bool = True
    skip_reason: SkipReason | None = None
    figure: BBox | None = None  # içinde bulunduğu şekil
    column: int | None = None
    linear: str | None = None  # birleştirilmiş kesirli denklemin doğrusal metni
    table: BBox | None = None

    @property
    def bbox(self) -> BBox:
        return self.line.bbox

    @property
    def text(self) -> str:
        return self.line.text

    @property
    def size(self) -> float:
        return line_size(self.line)


@dataclass
class BlockDraft:
    kind: BlockKind
    lines: list[LineInfo] = field(default_factory=list)
    translatable: bool = True
    skip_reason: SkipReason | None = None
    column: int | None = None
    line_bands: list[BBox] = field(default_factory=list)
    linear_text: str | None = None
    #: Tablo hücresi: bloğun kutusu hücrenin iç kutusudur (Faz 2 Adım 5)
    box: BBox | None = None
    table_cell: TableCellInfo | None = None

    @property
    def bbox(self) -> BBox:
        if self.box is not None:
            return self.box
        box = self.lines[0].bbox
        for li in self.lines[1:]:
            box = box.union(li.bbox)
        for b in self.line_bands:
            box = box.union(b)
        return box

    @property
    def text(self) -> str:
        return " ".join(li.text.strip() for li in self.lines)


# --- Satır özellikleri ----------------------------------------------------------------------


def line_size(line: TextLine) -> float:
    weighted = [(s.font.size, len(s.text.strip())) for s in line.spans if s.text.strip()]
    if not weighted:
        return line.spans[0].font.size if line.spans else 0.0
    return max(weighted, key=lambda w: w[1])[0]


def is_mono_line(line: TextLine) -> bool:
    spans = [s for s in line.spans if s.text.strip()]
    return bool(spans) and all(s.font.is_monospace for s in spans)


def math_spans(line: TextLine) -> list[TextSpan]:
    return [s for s in line.spans if s.font.is_math and s.text.strip()]


def body_font_size(lines: Sequence[TextLine]) -> float:
    """Karakter ağırlıklı medyan (mono ve dikey satırlar hariç)."""
    sizes: list[float] = []
    for ln in lines:
        if not ln.is_horizontal or is_mono_line(ln):
            continue
        for s in ln.spans:
            sizes.extend([round(s.font.size, 1)] * len(s.text.strip()))
    return statistics.median(sizes) if sizes else 10.0


def _should_split(prev: TextSpan, cur: TextSpan, factor: float) -> bool:
    """İki span ayrı satır parçası mı? Büyük boşluk, farklı stil + orta boşluk veya farklı taban çizgisi."""
    gap = cur.bbox.x0 - prev.bbox.x1
    size = max(prev.font.size, cur.font.size)
    if gap > factor * size:
        return True
    similar_size = max(prev.font.size, cur.font.size) <= 1.2 * min(prev.font.size, cur.font.size)
    # Aynı punto ama farklı taban çizgisi: şemada üst üste kaymış etiketler ('L3' / 'STOP'),
    # kesir payının soldaki metinle tek satıra düşmesi ('Percent slip =' + '1200 − 1140').
    # Üst/alt simgeler küçük puntolu olduğundan bölünmez.
    if similar_size and abs(cur.origin[1] - prev.origin[1]) > 0.4 * size:
        return True
    # Farklı stilde (font ailesi/punto/renk) metin, kelime boşluğundan belirgin aralıkla:
    # gövde satırı ile yanındaki şekil altyazısı
    style_diff = (
        _family(prev.font.name) != _family(cur.font.name)
        or not similar_size or prev.font.color != cur.font.color
    )
    return style_diff and gap > 0.9 * size


def caption_lines(lines: Sequence[TextLine]) -> set[int]:
    """'FIGURE 1–7 …' ile başlayan altyazı satırları ve aynı stildeki devam satırlarının indeksleri.

    Altyazılar şekil etiketi sanılıp şekil bölgesine katılmasın diye kullanılır.
    """
    out: set[int] = set()
    order = sorted(range(len(lines)), key=lambda i: (lines[i].bbox.y0, lines[i].bbox.x0))
    for i in order:
        ln = lines[i]
        if i in out or not ln.is_horizontal or not CAPTION_RE.match(ln.text.strip()):
            continue
        out.add(i)
        style = _dominant_span(ln)
        last = ln
        for j in order:
            cand = lines[j]
            if j in out or cand.bbox.y0 <= last.bbox.y0 or not cand.is_horizontal:
                continue
            gap = cand.bbox.y0 - last.bbox.y1
            if gap > 0.8 * style.font.size:
                continue
            sp = _dominant_span(cand) if cand.text.strip() else None
            if (
                sp is not None and abs(cand.bbox.x0 - ln.bbox.x0) <= 3
                and abs(sp.font.size - style.font.size) <= 0.3
                and sp.font.color == style.font.color and _family(sp.font.name)[:5] == _family(style.font.name)[:5]
            ):
                out.add(j)
                last = cand
    return out


def split_line_on_gaps(line: TextLine, factor: float = 2.5) -> list[TextLine]:  # noqa: C901
    """Aynı satıra düşmüş ama aralarında büyük boşluk olan span gruplarını ayırır.

    Ör. üst şeritte "UNIT 1 .................... 12" veya şemada yan yana iki etiket.
    """
    if len(line.spans) < 2:
        return [line]
    groups: list[list[TextSpan]] = [[line.spans[0]]]
    # Boşluktan ibaret span'ler bölme kararına katılmaz; önceki gerçek span'e göre bakılır
    prev = line.spans[0]
    for cur in line.spans[1:]:
        if not cur.text.strip():
            groups[-1].append(cur)
            continue
        if _should_split(prev, cur, factor):
            groups.append([cur])
        else:
            groups[-1].append(cur)
        prev = cur
    groups = [g for g in groups if any(s.text.strip() for s in g)] or groups
    if len(groups) == 1:
        return [line]
    out = []
    for g in groups:
        box = g[0].bbox
        for s in g[1:]:
            box = box.union(s.bbox)
        out.append(TextLine(bbox=box, spans=g, direction=line.direction))
    return out


_LEADER_RE = re.compile(r"[\s.·…_]*[.·…_]{4,}[\s.·…_]*(?P<page>\d{1,4}|[ivxlc]{1,6})?\s*$", re.IGNORECASE)
TOC_MIN_ROWS = 4


def _trim_leader(line: TextLine) -> tuple[TextLine | None, TextLine | None]:
    """Satır sonundaki nokta dizisini (leader) ve varsa sayfa numarasını ayırır.

    Dönüş: (başlık satırı | None, sayfa numarası satırı | None).
    """
    spans = list(line.spans)
    page_line: TextLine | None = None
    while spans:
        sp = spans[-1]
        m = _LEADER_RE.search(sp.text)
        if m is None:
            if sp.text.strip():
                break
            spans.pop()
            continue
        keep = sp.text[:m.start()]
        page = m.group("page")
        if page and page_line is None:
            size = sp.font.size
            w = min(len(page) * 0.55 * size, sp.bbox.x1 - sp.bbox.x0)
            pbox = sp.bbox.model_copy(update={"x0": sp.bbox.x1 - w})
            page_line = TextLine(bbox=pbox, direction=line.direction, spans=[
                sp.model_copy(update={"text": page, "raw_text": None, "bbox": pbox})])
        if not keep.strip():
            spans.pop()
            continue
        frac = len(keep) / max(1, len(sp.text))
        box = sp.bbox.model_copy(update={"x1": sp.bbox.x0 + (sp.bbox.x1 - sp.bbox.x0) * frac})
        spans[-1] = sp.model_copy(update={"text": keep, "raw_text": None, "bbox": box})
        break
    if not spans:
        return None, page_line
    box = spans[0].bbox
    for sp in spans[1:]:
        box = box.union(sp.bbox)
    return TextLine(bbox=box, spans=spans, direction=line.direction), page_line


def rebuild_toc_rows(lines: Sequence[TextLine]) -> tuple[list[TextLine], bool]:
    """İçindekiler satırlarını tek satıra toplar: "10.1" + "Definition ......" → "10.1 Definition".

    Nokta dizisi atılır; sayfa numarası kendi satırı olarak kalır. En az TOC_MIN_ROWS
    nokta dizili satır yoksa sayfa değişmez (False).
    """
    leaders = [i for i, ln in enumerate(lines)
               if ln.is_horizontal and _LEADER_RE.search(ln.text) and len(ln.text.strip()) > 6]
    if len(leaders) < TOC_MIN_ROWS:
        return list(lines), False
    leader_set = set(leaders)
    used: set[int] = set()
    rebuilt: dict[int, list[TextLine]] = {}
    for i in leaders:
        ln = lines[i]
        mid = (ln.bbox.y0 + ln.bbox.y1) / 2
        trimmed, page_line = _trim_leader(ln)
        if trimmed is None:
            continue
        parts = sorted(
            (j for j, o in enumerate(lines)
             if j != i and j not in leader_set and o.is_horizontal and o.text.strip()
             and o.bbox.x1 <= ln.bbox.x0 + 1.0
             and o.bbox.y0 - 1.0 <= mid <= o.bbox.y1 + 1.0),
            key=lambda j: lines[j].bbox.x0)
        spans: list[TextSpan] = []
        for j in parts:
            spans.extend(lines[j].spans)
        if parts and not spans[-1].text.endswith(" "):
            spans[-1] = spans[-1].model_copy(update={"text": spans[-1].text + " ", "raw_text": None})
        spans.extend(trimmed.spans)
        box = spans[0].bbox
        for sp in spans[1:]:
            box = box.union(sp.bbox)
        rebuilt[i] = [TextLine(bbox=box, spans=spans, direction=ln.direction)]
        if page_line is not None:
            rebuilt[i].append(page_line)
        used.update(parts)
    out: list[TextLine] = []
    for i, ln in enumerate(lines):
        if i in used:
            continue
        out.extend(rebuilt.get(i, [ln]))
    return out, True


def merge_drop_caps(lines: Sequence[TextLine], body_size: float) -> list[TextLine]:
    """Süslü ilk harfi (drop cap) sağındaki satırın başına ekler: 'O' + 'BJECTIVES' → 'OBJECTIVES'.

    Büyük boyutlu span korunur; yeniden basımda ilk harf yine büyük çizilir.
    """
    caps = [
        i for i, ln in enumerate(lines)
        if len(ln.text.strip()) == 1 and ln.text.strip().isalpha()
        and line_size(ln) >= 1.8 * body_size and ln.is_horizontal
    ]
    if not caps:
        return list(lines)
    out = list(lines)
    drop: set[int] = set()
    for i in caps:
        cap = lines[i]
        size = line_size(cap)
        cands = []
        for j, ln in enumerate(lines):
            if j == i or j in caps or not ln.is_horizontal:
                continue
            dx = ln.bbox.x0 - cap.bbox.x1
            v_ov = min(cap.bbox.y1, ln.bbox.y1) - max(cap.bbox.y0, ln.bbox.y0)
            if -0.5 <= dx < 2.0 * size and v_ov > 0.3 * min(ln.bbox.height, cap.bbox.height):
                cands.append(j)
        best = min(cands, key=lambda j: lines[j].bbox.y0) if cands else None
        if best is not None:
            tgt = out[best]
            out[best] = TextLine(bbox=tgt.bbox.union(cap.bbox), spans=[*cap.spans, *tgt.spans],
                                 direction=tgt.direction)
            drop.add(i)
    return [ln for k, ln in enumerate(out) if k not in drop]


# --- Satır sınıflama ------------------------------------------------------------------------


_EXTRA_UNITS = {
    "lb", "lbs", "ft", "in", "ft-lb", "ft-lbs", "lb-ft", "lb-in", "oz", "rpm", "RPM", "hp", "Hp",
    "mph", "sec", "min", "kg", "cm", "mm", "km", "Hz", "kHz", "MHz", "rad", "deg",
}


def _strip_units(text: str, rules: RuleSet) -> str:
    units = rules.units | _EXTRA_UNITS
    toks = re.split(r"(\s+|[()=×÷/*+−-])", text)
    return "".join(" " if t.strip() in units else t for t in toks)


def _is_formula_text(text: str, line: TextLine, rules: RuleSet | None = None) -> bool:
    t = _strip_units(text.strip(), rules) if rules is not None else text.strip()
    if not t or len(t) > 120:
        return False
    has_op = any(c in EQUATION_OPS for c in t)
    mspans = math_spans(line)
    if not has_op and not mspans:
        return False
    if not has_op and not any(c in GREEK for c in t):
        return False
    # Yalnızca tek harfli değişkenler, rakamlar, Yunan harfleri ve operatörler
    stripped = re.sub(rf"[\s\d.,()\[\]{{}}|{re.escape(MATH_OPERATORS)}{GREEK}^_*'′″]", " ", t)
    return not has_word(stripped, 2) and has_op


HYPHEN_END = ("-", "\u2010", "\u2011", "\u00ad", "\u2013")
PROSE_WORDS_WITH_MATH = 6


def _is_verbal_equation(text: str, line: TextLine, rules: RuleSet | None = None) -> bool:
    t = text.strip()
    if rules is not None and not has_word(_strip_units(t, rules), 3):
        return False
    if not t or len(t) > 100 or (t.endswith((".", ":", ";", "。", "：", "；")) and not math_spans(line)):
        return False
    if not any(c in EQUATION_OPS for c in t):
        return False
    words = re.findall(r"[^\W\d_]{3,}", t)
    if len(words) < 2:
        return False
    if math_spans(line):
        # Heceleme tiresiyle biten ("…Am Höchstlast-") ya da ≥6 sözcüklü satır düzyazının
        # ortasıdır (içinde "σ = F/S0" geçen paragraf satırı); denklem sayılıp parçalanmaz
        return not (t.endswith(HYPHEN_END) or (len(words) >= PROSE_WORDS_WITH_MATH
                                               and cjk_ratio(t) < 0.3)
                    or (t[0].islower() and len(words) >= 3 and cjk_ratio(t) < 0.3))
    # CJK düzyazı cümlelerinde ("当ε=0.5时，材料…") boşluk yoktur; virgül/uzunluk ile ayırt et
    if cjk_ratio(t) >= 0.3:
        if any(c in "，、。；：！？" for c in t):
            return False
        lhs, sep, rhs = t.partition("=")
        return bool(sep) and 1 <= len(lhs.strip()) <= 15 and 1 <= len(rhs.strip()) <= 18
    # Matematik fontu yoksa: "Power = Voltage x Current" kalıbı, cümle değil
    lhs, _, rhs = t.partition("=")
    return 1 <= len(lhs.split()) <= 6 and 1 <= len(rhs.split()) <= 10


# Sayfanın büyük kısmını kaplayan arka plan/filigran grafiği teknik şekil sayılmaz
BACKGROUND_FIGURE_RATIO = 0.5
CJK_PROSE_MIN_CHARS = 8
_SENTENCE_END = "。！？．.!?）』】」”"
_INDENT_CHARS = " \u3000\u00a0"
_RANGE_REF_RE = re.compile(r"[（(]\d+[）)]\s*[～~〜、,]")


def is_prose_text(text: str) -> bool:
    """Düzyazı satırı mı: Latin (≥4 küçük harfli kelime) ya da CJK (≥8 CJK harfi) metin."""
    if len(re.findall(r"\b[a-z]{3,}\b", text)) >= 4:
        return True
    return sum(1 for c in text if "\u3040" <= c <= "\u30ff" or "\u3400" <= c <= "\u9fff") \
        >= CJK_PROSE_MIN_CHARS


def _is_background_figure(fig: BBox, ctx: PageContext) -> bool:
    return fig.area >= BACKGROUND_FIGURE_RATIO * ctx.width * ctx.height


def classify_line(line: TextLine, ctx: PageContext) -> LineInfo:
    text = line.text.strip()
    size = line_size(line)

    fig = region_containing(line.bbox, ctx.figures)
    if fig is not None and line.is_horizontal and (
        is_prose_text(text) and (not fig.contains(line.bbox, tol=1.0) or _is_background_figure(fig, ctx))
        # Arka plan grafiğinin üstündeki paragrafın cümle noktasıyla biten kısa son satırı ("たものである。")
        or (_is_background_figure(fig, ctx) and len(text) >= 3 and text.endswith(tuple("。．"))
            and cjk_ratio(text) >= 0.5)
    ):
        fig = None  # Kenara değen ya da tam sayfa arka plan şeklinin üstündeki düzyazı şekle ait değildir
    if not line.is_horizontal:
        kind = BlockKind.DIAGRAM_LABEL if fig is not None else BlockKind.COPYRIGHT
        return LineInfo(line, kind, False, SkipReason.VERTICAL_TEXT, figure=fig)
    if size <= ctx.min_font_pt + 0.05:
        return LineInfo(line, BlockKind.COPYRIGHT, False, SkipReason.TINY_FONT)
    if COPYRIGHT_RE.search(text) and len(text) <= 160:
        return LineInfo(line, BlockKind.COPYRIGHT, False, SkipReason.COPYRIGHT_NOTICE, figure=fig)
    tbl = region_containing(line.bbox, ctx.tables, pad=1.0)
    if tbl is not None:
        return LineInfo(line, BlockKind.TABLE, False, SkipReason.KIND, table=tbl)

    if fig is not None:
        return _classify_figure_text(line, text, ctx, fig)

    y_top, y_bot = line.bbox.y0, line.bbox.y1
    if DIGITS_ONLY_RE.match(text) and size < max(ctx.body_size * 1.5, 14) and (
        y_bot <= ctx.height * 0.12 or y_top >= ctx.height * 0.88
    ):
        return LineInfo(line, BlockKind.PAGE_NUMBER, False, SkipReason.KIND)
    if y_bot <= ctx.height * ctx.header_zone or y_top >= ctx.height * ctx.footer_zone:
        # Gövdenin son satırı alt bölgeye taşabilir: uzun, gövde boyutlu satır başlık değildir
        looks_like_body = len(text) > 70 and abs(size - ctx.body_size) < 0.1 * ctx.body_size
        if not looks_like_body and (size <= ctx.body_size * 1.6 or y_top < ctx.height * 0.05):
            return LineInfo(line, BlockKind.RUNNING_HEADER)

    if is_mono_line(line):
        return LineInfo(line, BlockKind.CODE, False, SkipReason.KIND)

    if (
        len(text) <= ctx.figure_label_max_len
        and size < ctx.body_size * 1.5  # dev ünite numarası "1" etiket değil, başlıktır
        and not has_lowercase_word(text, 2)
        and (ctx.rules.is_label(text) or ctx.rules.is_value(text))
    ):
        return LineInfo(line, BlockKind.DIAGRAM_LABEL, False, SkipReason.DIAGRAM_LABEL)

    if _is_formula_text(text, line, ctx.rules):
        return LineInfo(line, BlockKind.FORMULA, False, SkipReason.KIND)
    if _is_verbal_equation(text, line, ctx.rules):
        return LineInfo(line, BlockKind.VERBAL_EQUATION)
    return LineInfo(line, BlockKind.PARAGRAPH)


def _classify_figure_text(line: TextLine, text: str, ctx: PageContext, fig: BBox) -> LineInfo:
    r = ctx.rules
    # Bölüm açılışındaki dev başlık ('UNIT', 'THE DC SHUNT MOTOR') şekil etiketi değildir
    if line_size(line) >= 1.6 * ctx.body_size and has_word(text, 2):
        return LineInfo(line, BlockKind.HEADING, figure=fig)
    # Gövde puntosunda, vurgulu (kalın/renkli) tek büyük harfli kelime: bölüm başlığı ('OBJECTIVES')
    dom = _dominant_span(line)
    if (
        re.fullmatch(r"[A-Z]{6,}", text) and line_size(line) >= 0.95 * ctx.body_size
        and (dom.font.is_bold or dom.font.is_italic or dom.font.color not in (0, 0x231F20))
        and not r.is_label(text) and not r.is_callout(text)
    ):
        return LineInfo(line, BlockKind.HEADING, figure=fig)
    if CAPTION_RE.match(text):
        return LineInfo(line, BlockKind.CAPTION, figure=fig)
    if r.is_callout(text):
        return LineInfo(line, BlockKind.DRAWING_CALLOUT, figure=fig)
    compact = text.replace(" ", "")
    if len(CJK_LETTER_RE.findall(text)) >= 2 and not r.is_value(text):
        # CJK şekil/tablo içi açıklama ("温間鍛造", "耐熱性"): Latin 'küçük harfli sözcük' ölçütü
        # CJK'da yoktur; ≥ 2 CJK harfli metin çevrilen açıklamadır
        return LineInfo(line, BlockKind.DRAWING_CALLOUT, figure=fig)
    if (
        r.is_label(text)
        or r.is_value(text)
        or (len(compact) <= ctx.short_label_max_len and not has_lowercase_word(text, 2))
        or not has_word(text, 2)
    ):
        return LineInfo(line, BlockKind.DIAGRAM_LABEL, False, SkipReason.DIAGRAM_LABEL, figure=fig)
    if is_mono_line(line):
        return LineInfo(line, BlockKind.CODE, False, SkipReason.KIND, figure=fig)
    # Şekil içi açıklama metni ("Armature", "Field coil"): kısa, çevrilir
    return LineInfo(line, BlockKind.DRAWING_CALLOUT, figure=fig)


# --- Satırları bloklara gruplama -----------------------------------------------------------

_MERGEABLE = {
    BlockKind.PARAGRAPH, BlockKind.CODE, BlockKind.RUNNING_HEADER, BlockKind.COPYRIGHT,
    BlockKind.TABLE, BlockKind.FORMULA,
    BlockKind.HEADING,  # yalnızca şekil içindeki dev başlıklar bu türle gelir (çok satırlı)
    BlockKind.DRAWING_CALLOUT,  # yalnızca aynı şekilde, hizalı ve bitişik satırlar
}


def _can_join(block: BlockDraft, li: LineInfo, ctx: PageContext) -> bool:
    prev = block.lines[-1]
    if li.kind != block.kind or li.kind not in _MERGEABLE or li.linear or block.linear_text:
        return False
    if li.column != block.column:
        return False
    if li.figure is not None or prev.figure is not None:
        # Şekil içinde yalnızca aynı bölgedeki başlık satırları birleşir
        # (başlık ve iki satıra bölünmüş çağrı: '25 POUNDS' / 'OF FORCE')
        if li.figure != prev.figure or li.kind not in (BlockKind.HEADING, BlockKind.DRAWING_CALLOUT):
            return False
        if li.kind is BlockKind.DRAWING_CALLOUT and (
            abs(li.bbox.x0 - prev.bbox.x0) > 1.5 or li.bbox.y0 - prev.bbox.y1 > 0.5 * li.size
        ):
            return False
    if li.translatable != block.translatable:
        return False
    size = max(prev.size, li.size)
    gap = li.bbox.y0 - prev.bbox.y1
    if li.kind is BlockKind.CODE:
        # Kod: dar satır aralığı, sola en fazla birkaç karakter taşma
        return -0.5 * size <= gap <= 0.9 * size and li.bbox.x0 >= block.bbox.x0 - 2 * size
    if li.kind is BlockKind.COPYRIGHT and li.skip_reason is SkipReason.VERTICAL_TEXT:
        return False
    if abs(prev.size - li.size) > 0.15 * size:
        return False
    cjk_flow = _is_cjk_flow(prev.line, li.line)
    # Geniş satır aralıklı CJK dizgi (önsöz / bölüm girişi ~1.3× aralık): hizalı ardışık satırlar
    # tek paragraftır; sınır 1.5× punto (girinti / U+3000 aşağıda yine yeni paragraf başlatır)
    max_gap = 1.5 * size if cjk_flow and abs(li.bbox.x0 - prev.bbox.x0) <= 0.5 * size else 0.6 * size
    if gap > max_gap or gap < -0.6 * size:
        return False
    # Yatay örtüşme: aynı metin akışı
    ov = min(prev.bbox.x1, li.bbox.x1) - max(prev.bbox.x0, li.bbox.x0)
    if ov < 0.3 * min(prev.bbox.width, li.bbox.width):
        return False
    # Önceki satır heceleme tiresiyle bitip bu satır küçük harfle başlıyorsa kelime devam eder:
    # madde işaretli ya da girintili ilk satırın devamı da olsa aynı paragraftır
    if _is_hyphen_continuation(prev.text, li.text):
        return True
    # Madde işareti yeni blok başlatır; madde bloğu yalnızca asılı girintili satırları alır
    if BULLET_RE.match(li.text.strip()) and not (
            cjk_flow and _RANGE_REF_RE.match(li.text.strip())
            and not prev.text.rstrip().endswith(tuple(_SENTENCE_END))):
        return False  # "（1）～（3）にて…": cümle ortasındaki parantezli aralık madde işareti değildir
    first = block.lines[0]
    if BULLET_RE.match(first.text.strip()) and li.bbox.x0 <= first.bbox.x0 + 1.5:
        return False
    # Başlık satırı ("ROTATION") ile gövde ayrı: font ailesi / kalınlık / büyük harf değişimi
    if _style_break(prev.line, li.line):
        return False
    # Yeni paragraf: girintili satır + önceki satır kısa kaldı
    indented = li.bbox.x0 > block.bbox.x0 + 1.2 * size
    prev_short = prev.bbox.x1 < block.bbox.x1 - 3 * size
    if indented and prev_short:
        return False
    if cjk_flow and (_has_leading_indent(li.line) or indented):
        # CJK: satır başındaki tam genişlik boşluk (U+3000) yeni paragrafı başlatır; önceki satır
        # cümle sonu noktalamasıyla bitmişse ya da bloğun sağından kısa kalmışsa
        if prev.text.rstrip().endswith(tuple(_SENTENCE_END)) or prev.bbox.x1 < block.bbox.x1 - 1.5 * size:
            return False
    return True


def _is_hyphen_continuation(prev_text: str, text: str) -> bool:
    """Önceki satır tireyle bitiyor ve bu satır küçük harfle başlıyor (kelime satır sonunda bölündü)."""
    p, c = prev_text.rstrip(), text.lstrip()
    return bool(p) and bool(c) and p.endswith(HYPHEN_END) and len(p) >= 2 and p[-2].isalpha() \
        and c[0].isalpha() and c[0].islower()


def _is_cjk_flow(prev: TextLine, cur: TextLine) -> bool:
    return cjk_ratio(prev.text) >= 0.3 and cjk_ratio(cur.text) >= 0.3


def _has_leading_indent(line: TextLine) -> bool:
    """Satır, tam genişlik/normal boşlukla girintili başlıyor mu (metin normalizasyonu sonrası)."""
    for sp in line.spans:
        for t in (sp.raw_text, sp.text):
            if t:
                return t[0] in _INDENT_CHARS
    return False


def _family(font_name: str) -> str:
    base = font_name.split("+", 1)[-1]
    return re.split(r"[-,]", base)[0].lower()


def _dominant_span(line: TextLine) -> TextSpan:
    non_empty = [s for s in line.spans if s.text.strip()]
    if not non_empty:
        return line.spans[0]
    return max(non_empty, key=lambda s: len(s.text.strip()))


def _style_break(prev: TextLine, cur: TextLine) -> bool:
    """Önceki satır başlık gibi (kısa, kalın/büyük harf/farklı aile) ve mevcut satır gövde ise."""
    p, c = _dominant_span(prev), _dominant_span(cur)
    ptext = prev.text.strip()
    if len(ptext) > 70:
        return False
    heading_like = (
        (p.font.is_bold and not c.font.is_bold)
        or (ptext.isupper() and len(ptext) >= 3 and not cur.text.strip().isupper())
        or (_family(p.font.name) != _family(c.font.name) and not p.font.is_italic and not c.font.is_italic
            and not p.font.is_math and not c.font.is_math)
    )
    return heading_like


def group_lines(lines: Sequence[LineInfo], ctx: PageContext) -> list[BlockDraft]:
    """Satırları (sütun, y, x) sırasında gezip birleşebilenleri bloklar."""
    blocks: list[BlockDraft] = []
    # Tablo: her tablo bölgesi tek blok (Faz 1'de dokunulmaz)
    tables: dict[tuple[float, ...], BlockDraft] = {}
    rest: list[LineInfo] = []
    for li in lines:
        if li.kind is BlockKind.TABLE and li.table is not None:
            key = li.table.as_tuple()
            if key not in tables:
                tables[key] = BlockDraft(BlockKind.TABLE, [], False, SkipReason.KIND, li.column)
                blocks.append(tables[key])
            tables[key].lines.append(li)
        else:
            rest.append(li)
    for t in tables.values():
        t.lines.sort(key=lambda x: (round(x.bbox.y0, 1), x.bbox.x0))
    if ctx.is_index:
        blocks.extend(_group_index(rest, ctx))
        return blocks
    ordered = sorted(
        rest,
        key=lambda li: (li.column if li.column is not None else -1, round(li.bbox.y0, 1), li.bbox.x0),
    )
    open_blocks: list[BlockDraft] = []  # aynı sütunda açık bloklar
    for li in ordered:
        target = None
        for b in reversed(open_blocks):
            if b.column == li.column and _can_join(b, li, ctx):
                target = b
                break
        if target is None:
            target = BlockDraft(li.kind, [], li.translatable, li.skip_reason, li.column,
                                linear_text=li.linear)
            blocks.append(target)
            open_blocks.append(target)
            open_blocks = open_blocks[-6:]
        target.lines.append(li)
    for b in blocks:
        if b.kind is not BlockKind.TABLE:
            b.lines.sort(key=lambda x: (round(x.bbox.y0, 1), x.bbox.x0))
            _type_block(b, ctx)
    return blocks


# --- Dizin sayfaları -------------------------------------------------------------------------

INDEX_REF_RE = re.compile(r"(?:\d+[a-z]?(?:\s?[–-]\s?\d+)?[a-z]?|[ivxlc]+)\s*$")


def is_index_page(lines: Sequence[TextLine], body_size: float) -> bool:
    """Başlıkta INDEX/DİZİN geçiyor ya da gövde satırlarının çoğu sayfa referansıyla bitiyor."""
    texts = [ln.text.strip() for ln in lines if ln.is_horizontal and ln.text.strip()]
    if any(t.upper() in ("INDEX", "DİZİN", "SUBJECT INDEX") for t in texts):
        return True
    body = [t for t, ln in zip(texts, lines, strict=False) if len(t) > 3]
    if len(body) < 15:
        return False
    refs = sum(1 for t in body if "," in t and INDEX_REF_RE.search(t))
    return refs >= 0.5 * len(body)


def _group_index(lines: Sequence[LineInfo], ctx: PageContext) -> list[BlockDraft]:
    """Dizin: her satır ayrı girdi; yalnızca sayı içeren taşmış satır önceki girdiye eklenir."""
    small = [li.bbox.y0 for li in lines if li.size < 1.2 * ctx.body_size]
    top = min(small) if small else 0.0
    # Girdilerin üstündeki başlık ("INDEX") sütundan bağımsız olarak önce gelir
    ordered = sorted(lines, key=lambda li: (0 if li.bbox.y1 <= top else 1,
                                            li.column if li.column is not None else -1,
                                            round(li.bbox.y0, 1), li.bbox.x0))
    out: list[BlockDraft] = []
    last: BlockDraft | None = None
    for li in ordered:
        text = li.text.strip()
        if li.kind not in (BlockKind.PARAGRAPH, BlockKind.DIAGRAM_LABEL, BlockKind.HEADING,
                           BlockKind.LIST_ITEM):
            out.append(BlockDraft(li.kind, [li], li.translatable, li.skip_reason, li.column))
            last = None
            continue
        if len(text) == 1 and text.isalpha():
            out.append(BlockDraft(BlockKind.HEADING, [li], False, SkipReason.SECTION_LETTER, li.column))
            last = None
            continue
        if (
            last is not None and li.column == last.column
            and -0.6 * li.size <= li.bbox.y0 - last.bbox.y1 <= li.size
            and (
                re.fullmatch(r"[\d,\s–-]+[a-z]?", text)  # "333" gibi alt satıra kayan numara
                # Asılı girinti: girdinin ilk satırından alt girdi adımından daha derin
                or li.bbox.x0 >= last.lines[0].bbox.x0 + 1.4 * li.size
            )
        ):
            last.lines.append(li)
            continue
        if li.size >= 1.2 * ctx.body_size or li.kind is BlockKind.HEADING:
            out.append(BlockDraft(BlockKind.HEADING, [li], True, None, li.column))
            last = None
            continue
        li.kind, li.translatable, li.skip_reason = BlockKind.INDEX_ENTRY, True, None
        last = BlockDraft(BlockKind.INDEX_ENTRY, [li], True, None, li.column)
        out.append(last)
    for b in out:
        _assign_span_roles(b)
    return out


# --- Kesirli denklemler -----------------------------------------------------------------------


def _fraction_shape(rule: BBox, above: list[LineInfo], below: list[LineInfo]) -> bool:
    """Kesir mi, yoksa bölüm harfi/başlık altı çizgisi mi? Pay ve payda benzer puntoda olmalı
    ve en geniş taraf çizginin büyük kısmını kaplamalı."""
    sizes = [li.size for li in above + below]
    if max(sizes) > 1.25 * min(sizes):
        return False
    widest = max(li.bbox.x1 for li in above + below) - min(li.bbox.x0 for li in above + below)
    num_w = max(li.bbox.x1 for li in above) - min(li.bbox.x0 for li in above)
    den_w = max(li.bbox.x1 for li in below) - min(li.bbox.x0 for li in below)
    return widest >= 0.6 * rule.width and min(num_w, den_w) >= 0.15 * rule.width


def merge_fraction_rows(infos: list[LineInfo], ctx: PageContext) -> list[LineInfo]:
    """Kesir çizgisi etrafındaki pay/payda ve aynı satırdaki parçaları tek denkleme birleştirir.

    'Percent slip =' + [pay / çizgi / payda] + '× 100' → tek LineInfo, doğrusal metin:
    'Percent slip = (Synchronous speed − Rotor speed) / (Synchronous speed) × 100'
    """
    if not ctx.hrules or ctx.is_index:
        return infos
    used: set[int] = set()
    fractions: list[tuple[BBox, list[int], list[int]]] = []
    for r in ctx.hrules:
        if not 8 <= r.width <= 360:
            continue
        # Tablo ızgara çizgileri kesir çizgisi değildir
        if any(t.expand(2.0).contains(r) for t in ctx.tables):
            continue
        def within(li: LineInfo, r: BBox = r) -> bool:
            return (li.bbox.x0 >= r.x0 - 12 and li.bbox.x1 <= r.x1 + 12
                    and li.figure is None and li.table is None)
        above = [i for i, li in enumerate(infos) if i not in used and within(li)
                 and r.y0 - 1.6 * li.size <= li.bbox.y1 <= r.y0 + 2]
        below = [i for i, li in enumerate(infos) if i not in used and within(li)
                 and r.y1 - 2 <= li.bbox.y0 <= r.y1 + 1.2 * li.size]
        if above and below and _fraction_shape(r, [infos[i] for i in above], [infos[i] for i in below]):
            fractions.append((r, above, below))
            used.update(above)
            used.update(below)
    if not fractions:
        return infos

    # Aynı yatay satırdaki kesirleri grupla
    fractions.sort(key=lambda f: (f[0].y0, f[0].x0))
    rows: list[list[tuple[BBox, list[int], list[int]]]] = []
    for f in fractions:
        if rows and abs(rows[-1][0][0].center[1] - f[0].center[1]) < 6:
            rows[-1].append(f)
        else:
            rows.append([f])

    new_infos: list[LineInfo] = []
    consumed: set[int] = set(used)
    for row in rows:
        y_mid = row[0][0].center[1]
        y0 = min(infos[i].bbox.y0 for f in row for i in f[1])
        y1 = max(infos[i].bbox.y1 for f in row for i in f[2])
        cands = [
            i for i, li in enumerate(infos)
            if i not in consumed and li.figure is None and li.table is None
            and len(li.text.strip()) <= 60
            and y0 - 2 <= li.bbox.center[1] <= y1 + 2 and abs(li.bbox.center[1] - y_mid) <= 1.2 * li.size
        ]
        # Yalnızca kesire yatayda zincirleme bitişik parçalar ('Percent slip =', '× 100');
        # komşu sütundaki satırlar boşlukla ayrıldığından katılmaz
        lo = min(f[0].x0 for f in row)
        hi = max(f[0].x1 for f in row)
        loose: list[int] = []
        grew = True
        while grew:
            grew = False
            for i in cands:
                li = infos[i]
                if i in loose:
                    continue
                gap = max(lo - li.bbox.x1, li.bbox.x0 - hi, 0.0)
                if gap <= 3.0 * li.size:
                    loose.append(i)
                    lo, hi = min(lo, li.bbox.x0), max(hi, li.bbox.x1)
                    grew = True
        elems: list[tuple[float, str, list[int]]] = []
        for r, a, b in row:
            num = " ".join(infos[i].text.strip() for i in sorted(a, key=lambda i: infos[i].bbox.x0))
            den = " ".join(infos[i].text.strip() for i in sorted(b, key=lambda i: infos[i].bbox.x0))
            elems.append((r.x0, f"({num}) / ({den})", a + b))
        for i in loose:
            elems.append((infos[i].bbox.x0, infos[i].text.strip(), [i]))
        elems.sort(key=lambda e: e[0])
        members = [i for e in elems for i in e[2]]
        consumed.update(members)
        linear = re.sub(r"\s+", " ", " ".join(e[1] for e in elems)).strip()
        spans = [s for i in sorted(members, key=lambda i: (infos[i].bbox.x0, infos[i].bbox.y0))
                 for s in infos[i].line.spans]
        box = infos[members[0]].bbox
        for i in members[1:]:
            box = box.union(infos[i].bbox)
        line = TextLine(bbox=box, spans=spans)
        verbal = _is_verbal_equation(linear.replace("(", " ").replace(")", " "), line, ctx.rules) or (
            len(re.findall(r"[^\W\d_]{3,}", _strip_units(linear, ctx.rules))) >= 2
        )
        kind = BlockKind.VERBAL_EQUATION if verbal else BlockKind.FORMULA
        new_infos.append(LineInfo(
            line, kind, verbal, None if verbal else SkipReason.KIND,
            column=infos[members[0]].column, linear=linear,
        ))
    kept = [li for i, li in enumerate(infos) if i not in consumed]
    return kept + new_infos


def _type_block(b: BlockDraft, ctx: PageContext) -> None:
    """Paragraf taslağını başlık / altyazı / liste / denklem olarak inceltir, span rolleri atar."""
    text = b.text.strip()
    if b.kind is BlockKind.PARAGRAPH:
        first = b.lines[0].line
        dom_size = max(li.size for li in b.lines)
        bold = all(
            s.font.is_bold for li in b.lines for s in li.line.spans if s.text.strip()
        )
        if CAPTION_RE.match(text) and _caption_like(b, ctx):
            b.kind = BlockKind.CAPTION
        elif dom_size >= ctx.body_size * 1.2 and len(b.lines) <= 3:
            b.kind = BlockKind.HEADING
        elif bold and len(b.lines) <= 2 and len(text) <= 90 and not text.endswith("."):
            b.kind = BlockKind.HEADING
        elif BULLET_RE.match(first.text.strip()):
            b.kind = BlockKind.LIST_ITEM
    _assign_span_roles(b)


def _caption_like(b: BlockDraft, ctx: PageContext) -> bool:
    """'FIGURE 1–7 ...' alt yazısı mı, yoksa 'Figure 12–15 shows ...' gövde cümlesi mi?"""
    first = next(s for s in b.lines[0].line.spans if s.text.strip())
    m = CAPTION_RE.match(b.text.strip())
    label = m.group(0) if m else ""
    if first.font.is_bold or label.split()[0].isupper():
        return True
    if first.font.size < ctx.body_size * 0.95 or first.font.name != _body_font_guess(b):
        return True
    box = b.bbox
    for r in [*ctx.figures, *ctx.tables]:
        v_gap = max(r.y0 - box.y1, box.y0 - r.y1, 0)
        h_ov = min(r.x1, box.x1) - max(r.x0, box.x0)
        if v_gap <= 18 and h_ov > 0:
            return True
    return False


def _body_font_guess(b: BlockDraft) -> str:
    spans = [s for li in b.lines for s in li.line.spans if s.text.strip()]
    return max(spans, key=lambda s: len(s.text)).font.name if spans else ""


def _assign_span_roles(b: BlockDraft) -> None:
    for li in b.lines:
        spans = li.line.spans
        new: list[TextSpan] = []
        for i, s in enumerate(spans):
            role, tr, reason = s.role, s.translatable, s.skip_reason
            if b.kind is BlockKind.PAGE_NUMBER:
                role, tr, reason = SpanRole.PAGE_NUMBER, False, SkipReason.KIND
            elif b.kind is BlockKind.RUNNING_HEADER:
                role = SpanRole.RUNNING_HEADER
            elif b.kind is BlockKind.CAPTION and i == 0 and s.font.is_bold and CAPTION_RE.match(s.text.strip()):
                role = SpanRole.CAPTION_LABEL
            elif b.kind is BlockKind.VERBAL_EQUATION and s.font.is_math:
                role = SpanRole.MATH_SYMBOL
            elif b.kind is BlockKind.DIAGRAM_LABEL:
                role, tr, reason = SpanRole.DIAGRAM_LABEL, False, SkipReason.DIAGRAM_LABEL
            elif b.kind is BlockKind.COPYRIGHT:
                role, tr, reason = SpanRole.COPYRIGHT, False, b.skip_reason
            elif (
                b.kind in (BlockKind.PARAGRAPH, BlockKind.LIST_ITEM, BlockKind.CAPTION, BlockKind.HEADING)
                and s.font.is_monospace and s.text.strip()
            ):
                role = SpanRole.INLINE_CODE
            new.append(s.model_copy(update={"role": role, "translatable": tr, "skip_reason": reason}))
        li.line = li.line.model_copy(update={"spans": new})


# --- Kod bloğu metni (girinti x ofsetinden) -------------------------------------------------


def code_text(lines: Sequence[TextLine]) -> list[str]:
    """Kod satırlarını, girintiyi boşluk karakteri yerine x ofsetinden geri kurarak döndürür."""
    if not lines:
        return []
    left = min(ln.bbox.x0 for ln in lines)
    out = []
    for ln in lines:
        spans = [s for s in ln.spans if s.text]
        if not spans:
            out.append("")
            continue
        char_w = _mono_char_width(spans)
        indent = round((spans[0].bbox.x0 - left) / char_w) if char_w > 0 else 0
        text = ""
        cursor = spans[0].bbox.x0
        for s in spans:
            pad = round((s.bbox.x0 - cursor) / char_w) if char_w > 0 else 0
            text += " " * max(pad, 0) + s.text
            cursor = s.bbox.x1
        out.append(" " * indent + text)
    return out


def _mono_char_width(spans: Sequence[TextSpan]) -> float:
    widths = [s.bbox.width / len(s.text) for s in spans if len(s.text) >= 2]
    return statistics.median(widths) if widths else spans[0].font.size * 0.6
