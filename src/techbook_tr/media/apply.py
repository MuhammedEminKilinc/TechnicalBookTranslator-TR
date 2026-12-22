"""Çevrilmiş `IMAGE_LABEL` bloklarını görsele işler ve PDF'te görseli değiştirir.

Fail-closed: çevirisi olmayan, çeviri = kaynak olan ya da kutuya sığmayan etiketin özgün
pikselleri aynen kalır; sığmayanlar QA'ya uyarı olarak bildirilir.
"""

from __future__ import annotations

import io
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pymupdf
from PIL import Image

from ..config import MediaSettings
from ..languages import cjk_ratio
from ..reconstruction.fonts import FontFace, FontRegistry
from ..schemas import BBox, IssueCode, QAIssue, Severity
from ..schemas.document import BlockKind, LayoutBlock, PageKind, PageLayout, RenderPlan
from .detector import load_rgb
from .inpaint import (
    Background,
    TextPlan,
    analyse_background,
    draw_text,
    erase,
    ink_height,
    pad_for,
    plan_text,
    region_free,
    sample_ink,
    side_busy,
)
from .scanned import RegionFrame, render_region, rotate_frame, unrotate_frame

log = logging.getLogger(__name__)

#: Görsele basılacak çeviri yalnızca Türkçe/ASCII harf, rakam ve yaygın noktalama içerebilir
#: Bu boyutu aşan PNG kırpık JPEG olarak gömülür (gürültülü tarama)
REGION_PNG_MAX = 600_000
#: Tablo hücresinde çeviri satırı özgün kutudan en fazla bu oranda geniş olabilir
TABLE_MAX_GROW = 1.0
#: Tablo punto tabanı: harf yüksekliği (px) × bu oran; satır aralığı × oran ile sınırlanır
TABLE_INK_TO_PX = 0.92
TABLE_PITCH_RATIO = 0.72
#: Tablo hücresinde komşu sütun mürekkebine yatay tampon (satır yüksekliği katı)
TABLE_SIDE_MARGIN = 0.65
#: Taranmış kırpıkta yeni metnin alanındaki yabancı piksel oranı üst sınırı (ok, çizgi, komşu hücre)
SCAN_FREE_TOL = 0.01
#: Yazı tipinde glifi olmayan işaretlerin düz karşılığı
_GLYPH_FALLBACK = str.maketrans({"⇒": "=>", "→": "->", "←": "<-", "↔": "<->", "≤": "<=", "≥": ">=",
                                 "≈": "~", "・": "·", "～": "~", "：": ":", "；": ";", "（": "(",
                                 "）": ")", "，": ",", "。": ".", "、": ","})
_CMAPS: dict[str, frozenset[int]] = {}


def _cmap(font: FontFace) -> frozenset[int]:
    key = str(font.path)
    if key not in _CMAPS:
        from fontTools.ttLib import TTFont  # yalnızca gerektiğinde

        with TTFont(font.path, lazy=True) as tt:
            _CMAPS[key] = frozenset(tt.getBestCmap() or ())
    return _CMAPS[key]


_TR_LETTERS = set("ÇĞİıÖŞÜçğöşüÂâÎîÛû")


def _strip_foreign_accents(text: str) -> str:
    """Türkçede olmayan aksanlı Latin harfi ('Transfér') ayrıştırılabiliyorsa düz harfe indirir."""
    import unicodedata

    out = []
    for ch in text:
        if ord(ch) > 127 and ch not in _TR_LETTERS and unicodedata.category(ch).startswith("L"):
            base = unicodedata.normalize("NFD", ch)[0]
            out.append(base if base.isascii() and base != ch else ch)
        else:
            out.append(ch)
    return "".join(out)


def drawable_text(text: str, font: FontFace) -> str | None:
    """Etiket çevirisi yazı tipiyle basılabiliyorsa (CJK/Kiril yok, her işaretin glifi var) döndürür."""
    t = _strip_foreign_accents(text.strip().translate(_GLYPH_FALLBACK))
    if not t or FOREIGN_RE.search(t) or not TR_TEXT_EXT.fullmatch(t):
        return None  # Türkçe dışı harf (ör. Lehçe Ł) ve kapsam dışı işaretler özgün etiketi korur
    cmap = _cmap(font)
    return t if all(ch.isspace() or ord(ch) in cmap for ch in t) else None


FOREIGN_RE = re.compile("[\u3000-\u9fff\uac00-\ud7af\uff00-\uffef\u0400-\u04ff]")
TR_TEXT_EXT = re.compile(r"[A-Za-zÇĞİıÖŞÜçğöşüÂâÎîÛûͰ-Ͽ0-9 .,;:'’\"()\-–—/&+%°×=#*!?·•℃~±<>\[\]{}|_@$…\u00b2\u00b3\u00b5Ω]+")
TR_TEXT = re.compile(r"[A-Za-zÇĞİıÖŞÜçğöşüÂâÎîÛûͰ-Ͽ0-9 .,;:'’\"()\-–/&+%°×=#*!?]+")


#: CJK → Türkçe: Türkçe satır CJK kutusundan ~2–4× geniş; yatay büyüme payı ve punto tabanı
CJK_MAX_GROW = 1.5
CJK_MIN_SCALE = 0.45
#: CJK tablo kırpığında ortak punto tabanı çarpanı (tam genişlikli harf yüksekliği → Türkçe punto)
CJK_TABLE_BASE = 0.8


def is_cjk_block(b: LayoutBlock) -> bool:
    return cjk_ratio(b.source_text) >= 0.3


def _cjk_settings(s: MediaSettings) -> MediaSettings:
    return s.model_copy(update={"max_grow": max(s.max_grow, CJK_MAX_GROW),
                                "min_scale": min(s.min_scale, CJK_MIN_SCALE)})


@dataclass
class MediaResult:
    replaced_images: int = 0
    drawn: int = 0
    issues: list[QAIssue] = field(default_factory=list)


def image_blocks(layout: PageLayout) -> list[LayoutBlock]:
    return [b for b in layout.blocks if b.kind is BlockKind.IMAGE_LABEL and b.image_label]


def _wanted(b: LayoutBlock) -> bool:
    t = (b.translated_text or "").strip()
    return bool(t) and t != b.source_text


def _encode(arr: np.ndarray, original_ext: str, original_len: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    png = buf.getvalue()
    if original_ext in ("jpg", "jpeg") and len(png) > 3 * max(original_len, 1):
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=92, subsampling=0)
        return buf.getvalue()
    return png


def _grown(s: MediaSettings) -> MediaSettings:
    """Tablo hücresi: Türkçe metin hücrenin boş kısmına kadar genişleyebilir (çizgiye binmez)."""
    return s.model_copy(update={"max_grow": max(s.max_grow, TABLE_MAX_GROW)})


def _table_metrics(arr: np.ndarray, blocks: list[LayoutBlock], s: MediaSettings
                   ) -> tuple[float | None, float | None]:
    """Tablo kırpığı: (medyan harf yüksekliği px, medyan satır aralığı px).

    Satır aralığı, aynı sütundaki (sol kenarı hizalı) ardışık etiketlerin dikey uzaklığıdır.
    """
    hs: list[float] = []
    boxes: list[tuple[float, float, float, float]] = []
    for b in blocks:
        info = b.image_label
        if info is None or info.region is None or tuple(info.image_size) != arr.shape[1::-1][:2]:
            continue
        for bx in info.line_boxes:
            bg = analyse_background(arr, bx, s)
            hs.append(ink_height(arr, bx, sample_ink(arr, bx, bg.color), bg.color))
            boxes.append(bx)
    if not hs:
        return None, None
    gaps = []
    for bx in boxes:
        lh = bx[3] - bx[1]
        below = [o[1] + o[3] - bx[1] - bx[3] for o in boxes
                 if abs(o[0] - bx[0]) <= 0.6 * lh and (o[1] + o[3]) / 2 > (bx[1] + bx[3]) / 2 + 0.5 * lh]
        if below:
            gaps.append(min(below) / 2)
    return float(np.median(hs)), (float(np.median(gaps)) if gaps else None)


def boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _free_check(arr: np.ndarray, union: tuple[float, float, float, float], align: str,
                holes: list[tuple[float, float, float, float]], bg: tuple[int, int, int],
                tol: float, scale: float,
                placed: list[tuple[float, float, float, float]] | None = None
                ) -> Callable[[tuple[float, float, float, float]], bool]:
    """Yeni metin alanı boş mu: pay yalnızca büyüme yönünde; dikey alan özgün satıra yakın tutulur."""
    lh = union[3] - union[1]
    m = scale * lh
    ml = m if align in ("right", "center") else 0.0
    mr = m if align in ("left", "center") else 0.0
    vy = 0.1 * lh

    def free(bx: tuple[float, float, float, float]) -> bool:
        if placed and any(boxes_overlap(bx, pb) for pb in placed):
            return False  # komşu etiketin yerleşmiş kutusuna binen aday elenir (ölçek küçülür)
        if bx[1] < 0 or bx[3] > arr.shape[0]:
            return False  # görsel üst/alt sınırından taşan metin elenir
        if m and (bx[0] - ml < 0 or bx[2] + mr > arr.shape[1]):
            return False  # kırpık kenarına dayanan metin kesilmiş görünür
        y0, y1 = max(0.0, bx[1]), min(float(arr.shape[0]), bx[3])
        return region_free(arr, (bx[0] - ml, y0, bx[2] + mr, y1), holes, bg, tol)

    return free


def _plan_jobs(arr: np.ndarray, blocks: list[LayoutBlock], layout: PageLayout, font: FontFace,
               s: MediaSettings, res: MediaResult
               ) -> list[tuple[LayoutBlock, TextPlan, tuple[int, int, int], Background]]:
    """Etiketlerin yeni metnini görsel dizisine sığdırır; sığmayan/geçersiz etiket özgün kalır."""
    h, w = arr.shape[:2]
    jobs: list[tuple[LayoutBlock, TextPlan, tuple[int, int, int], Background]] = []
    table_ink, row_pitch = _table_metrics(arr, blocks, s)
    table_base = None
    if table_ink:
        table_base = table_ink * TABLE_INK_TO_PX  # taranmış kırpıkta (şekil/tablo) ortak taban
        if any(is_cjk_block(b) for b in blocks):
            table_base *= CJK_TABLE_BASE
        if row_pitch and any(b.image_label and b.image_label.source == "table" for b in blocks):
            table_base = min(table_base, row_pitch * TABLE_PITCH_RATIO)
    planners: dict[str, Callable[[float | None], TextPlan | None]] = {}
    placed: list[tuple[float, float, float, float]] = []
    for b in blocks:
        info = b.image_label
        assert info is not None and b.translated_text is not None
        if tuple(info.image_size) != (w, h):
            continue  # görsel değişmiş: koordinatlar geçersiz
        boxes = info.line_boxes
        union = (min(x[0] for x in boxes), min(x[1] for x in boxes),
                 max(x[2] for x in boxes), max(x[3] for x in boxes))
        text = drawable_text(b.translated_text, font)
        if text is None:
            res.issues.append(QAIssue(
                code=IssueCode.OVERFLOW, severity=Severity.WARN, page_index=layout.index,
                block_id=b.id, bbox=b.bbox,
                message="görsel içi etiket çevirisinde Türkçe dışı karakter var; özgün bırakıldı"))
            continue
        is_table = info.source == "table"
        cjk = is_cjk_block(b)
        sb = _cjk_settings(s) if cjk else s
        bg = analyse_background(arr, union, s)
        ink = sample_ink(arr, union, bg.color)
        aligns = [info.align]  # tablo hücresi kendi hizasını korur
        if not is_table:
            if len(boxes) == 1:  # tek satır: ok/çizginin olduğu tarafa yasla, olmazsa diğer yönler
                left_busy, right_busy = side_busy(arr, union, bg.color)
                first = "center" if left_busy and right_busy else "right" if right_busy else "left"
                aligns = [first, *(a for a in ("left", "right", "center") if a != first)]
        ink_h = table_ink if (table_ink and info.region is not None) else sum(
            ink_height(arr, bx, ink, bg.color) for bx in boxes) / len(boxes)
        tol = SCAN_FREE_TOL if info.region is not None else 0.03
        # taranmış kırpıkta yeni metin komşu içeriğe bitişmesin; tabloda komşu sütuna geniş pay
        scale = (TABLE_SIDE_MARGIN if is_table else 0.2) if info.region is not None else 0.0
        pad = max(pad_for(bx) for bx in boxes) + 1
        holes = [(bx[0] - pad, bx[1] - pad, bx[2] + pad, bx[3] + pad) for bx in boxes]

        def plan_at(base: float | None, b=b, boxes=boxes, aligns=aligns, info=info, ink_h=ink_h,
                    holes=holes, bgc=bg.color, tol=tol, scale=scale, union=union, sb=sb,
                    cjk=cjk, is_table=is_table, text=text) -> TextPlan | None:
            for al in aligns:
                plan = plan_text(
                    text, boxes, al, font.path, (w, h),
                    _grown(sb) if info.source == "table" else sb, ink_h=ink_h, base_px=base,
                    free=_free_check(arr, union, al, holes, bgc, tol, scale, None if is_table else placed),
                    cjk=cjk)
                if plan is not None:
                    return plan
            return None

        plan = plan_at(table_base if info.region is not None else None)
        if is_table:
            planners[b.id] = plan_at
        if plan is None:
            res.issues.append(QAIssue(
                code=IssueCode.OVERFLOW, severity=Severity.WARN, page_index=layout.index,
                block_id=b.id, bbox=b.bbox,
                message="görsel içi etiket kutuya sığmadı; özgün haliyle bırakıldı"))
            continue
        jobs.append((b, plan, ink, bg))
        placed.append(tuple(plan.box))  # type: ignore[arg-type]
    # Tablo: tüm hücreler sığabilen en küçük ortak puntoda basılır (karışık punto görünmesin)
    tsizes = [p.size_px for bb, p, *_ in jobs if bb.id in planners]
    if len(tsizes) > 1:
        common = min(tsizes)
        for i, (bb, p, ink_, bg_) in enumerate(jobs):
            if bb.id in planners and p.size_px > common + 0.05:
                again = planners[bb.id](common)
                if again is not None:
                    jobs[i] = (bb, again, ink_, bg_)
    return jobs


def _paint(arr: np.ndarray, jobs: list[tuple[LayoutBlock, TextPlan, tuple[int, int, int], Background]],
           font: FontFace, s: MediaSettings, res: MediaResult) -> Image.Image:
    """Özgün metin piksellerini siler, Türkçe metni basar; blokların `render_plan`'ını yazar."""
    for b, _plan, ink, _bg in jobs:
        for lb in b.image_label.line_boxes:  # type: ignore[union-attr]
            erase(arr, lb, analyse_background(arr, lb, s), ink,
                  satellites=b.image_label.region is not None)  # type: ignore[union-attr]
    pil = Image.fromarray(arr)
    for b, plan, ink, bg in jobs:
        draw_text(pil, plan, ink, bg.color)
        rect = _page_rect(b, plan)
        b.render_plan = RenderPlan(font_file=font.path.name, font_size=max(plan.size_px, 1.0),
                                   line_height=1.05, used_bbox=rect)
        res.drawn += 1
    return pil


def _revert(jobs: list[tuple[LayoutBlock, TextPlan, tuple[int, int, int], Background]],
            layout: PageLayout, res: MediaResult, why: object) -> None:
    res.drawn -= len(jobs)
    for b, *_ in jobs:
        b.render_plan = None
        res.issues.append(QAIssue(
            code=IssueCode.OVERFLOW, severity=Severity.WARN, page_index=layout.index,
            block_id=b.id, bbox=b.bbox, message=f"görsel değiştirilemedi: {why}"))


def apply_image_labels(doc: pymupdf.Document, page: pymupdf.Page, layout: PageLayout,
                       registry: FontRegistry, settings: MediaSettings | None = None
                       ) -> MediaResult:
    s = settings or MediaSettings()
    res = MediaResult()
    todo = [b for b in image_blocks(layout) if _wanted(b)]
    if not todo:
        return res
    font = registry.face("sans")
    by_xref: dict[int, list[LayoutBlock]] = {}
    by_region: dict[str, list[LayoutBlock]] = {}
    for b in todo:
        assert b.image_label is not None
        if b.image_label.region is not None:
            by_region.setdefault(b.image_label.region_key, []).append(b)
        else:
            by_xref.setdefault(b.image_label.xref, []).append(b)
    for xref, blocks in by_xref.items():
        arr = load_rgb(doc, xref)
        if arr is None:
            continue
        jobs = _plan_jobs(arr, blocks, layout, font, s, res)
        if not jobs:
            continue
        pil = _paint(arr, jobs, font, s, res)
        try:
            info_img = doc.extract_image(xref)
            data = _encode(np.asarray(pil), str(info_img.get("ext", "png")).lower(),
                           len(info_img.get("image", b"")))
            page.replace_image(xref, stream=data)
            res.replaced_images += 1
        except Exception as exc:  # noqa: BLE001 — görsel değiştirilemezse özgün kalır
            log.warning("görsel %s değiştirilemedi: %s", xref, exc)
            _revert(jobs, layout, res, exc)
    serif = registry.face("serif")  # taranmış kitap serif basılmıştır: etiketler de kitabın fontuyla
    for blocks in by_region.values():
        _apply_region(page, layout, blocks, serif, s, res)
    return res


#: Vektör sayfada değişen etiket yaması için kutu payı (px)
DIRTY_PAD = 3


def _region_insert_rect(page: pymupdf.Page, rect_pt: BBox) -> pymupdf.Rect:
    """Görüntülenen (display) sayfa koordinatındaki rect_pt'yi `insert_image` uzayına çevirir."""
    mb = page.mediabox
    cb_vis = page.cropbox & pymupdf.Rect(mb.x0, 0.0, mb.x1, mb.height)
    if cb_vis.is_empty:
        cb_vis = page.cropbox
    vw, vh = cb_vis.width, cb_vis.height
    x0, y0, x1, y1 = rect_pt.as_tuple()
    rot = page.rotation % 360
    if rot == 0:
        ux0, uy0, ux1, uy1 = x0, y0, x1, y1
    elif rot == 90:
        ux0, uy0, ux1, uy1 = y0, vh - x1, y1, vh - x0
    elif rot == 180:
        ux0, uy0, ux1, uy1 = vw - x1, vh - y1, vw - x0, vh - y0
    else:  # 270
        ux0, uy0, ux1, uy1 = vw - y1, x0, vw - y0, x1
    u_mb = pymupdf.Rect(ux0 + cb_vis.x0, uy0 + cb_vis.y0, ux1 + cb_vis.x0, uy1 + cb_vis.y0)
    pdf_rect = pymupdf.Rect(u_mb.x0, mb.y1 - u_mb.y1, u_mb.x1, mb.y1 - u_mb.y0)
    return (pdf_rect * page.transformation_matrix).normalize()


def _apply_region(page: pymupdf.Page, layout: PageLayout, blocks: list[LayoutBlock],
                  font: FontFace, s: MediaSettings, res: MediaResult) -> None:
    """Taranmış sayfa kırpığı: yalnızca bu dikdörtgeni yeniden çizip sayfaya basar.

    Kırpık sayfadan aynı çözünürlük/ızgarayla yeniden alınır, değişen etiketler işlenir, sonuç
    yalnızca kırpığın dikdörtgenine yerleştirilir; sayfanın geri kalanı değişmez.
    """
    info = blocks[0].image_label
    assert info is not None and info.region is not None
    crop = render_region(page, info.region, info.region_dpi)
    arr = rotate_frame(crop, info.rotate)
    jobs = _plan_jobs(arr, blocks, layout, font, s, res)
    if not jobs:
        return
    pil = _paint(arr, jobs, font, s, res)
    try:
        out = unrotate_frame(np.asarray(pil), info.rotate)
        rot = page.rotation

        def put(rect_pt: BBox, data: bytes) -> None:
            rect = _region_insert_rect(page, rect_pt)
            page.insert_image(rect, stream=data, overlay=True, keep_proportion=False, rotate=rot)

        if layout.kind is PageKind.SCANNED:
            put(info.region, _encode_region(out))
            res.replaced_images += 1
        else:
            # Vektör sayfa: yalnızca değişen etiket kutuları yama olur; yanındaki temiz vektör
            # metin ve çizimler dokunulmadan kalır
            for _b, plan, *_ in jobs:
                lb = [*(_b.image_label.line_boxes), plan.box]  # type: ignore[union-attr]
                x0, y0 = max(0, int(min(b[0] for b in lb)) - DIRTY_PAD), max(0, int(min(b[1] for b in lb)) - DIRTY_PAD)
                x1 = min(arr.shape[1], int(max(b[2] for b in lb)) + DIRTY_PAD + 1)
                y1 = min(arr.shape[0], int(max(b[3] for b in lb)) + DIRTY_PAD + 1)
                mask = np.zeros_like(arr)
                mask[y0:y1, x0:x1] = 255
                ys, xs = np.where(unrotate_frame(mask, info.rotate)[..., 0] > 0)
                if not len(xs):
                    continue
                px0, py0, px1, py1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                kx = info.region.width / out.shape[1]
                ky = info.region.height / out.shape[0]
                put(BBox(x0=info.region.x0 + px0 * kx, y0=info.region.y0 + py0 * ky,
                         x1=info.region.x0 + px1 * kx, y1=info.region.y0 + py1 * ky),
                    _encode_region(out[py0:py1, px0:px1]))
                res.replaced_images += 1
    except Exception as exc:  # noqa: BLE001 — basılamazsa sayfa özgün kalır
        log.warning("taranmış sayfa bölgesi basılamadı: %s", exc)
        _revert(jobs, layout, res, exc)


def _encode_region(arr: np.ndarray) -> bytes:
    """PNG; büyük (gürültülü tarama) kırpıkta JPEG daha küçük dosya verir."""
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    png = buf.getvalue()
    if len(png) > REGION_PNG_MAX:
        jbuf = io.BytesIO()
        Image.fromarray(arr).save(jbuf, format="JPEG", quality=92, subsampling=0)
        return jbuf.getvalue()
    return png


def _page_rect(b: LayoutBlock, plan: TextPlan) -> BBox:
    """Basılan metnin sayfa koordinatındaki kutusu (özgün blok kutusu ile aynı ölçek)."""
    info = b.image_label
    assert info is not None
    union = b.bbox
    if info.region is not None:  # taranmış sayfa kırpığı: döndürülmüş çerçeveden sayfaya
        iw, ih = info.image_size
        cw, ch = (ih, iw) if info.rotate else (iw, ih)
        frame = RegionFrame(info.region, info.region_dpi, info.rotate, cw, ch)
        r = frame.to_page(plan.box)
        return BBox(x0=min(r.x0, union.x0), y0=min(r.y0, union.y0),
                    x1=max(r.x1, union.x1), y1=max(r.y1, union.y1))
    first = b.lines[0].bbox
    # blok kutusundan piksel→pt ölçeği: ilk satır kutusu ↔ line_boxes[0]
    lb = info.line_boxes[0]
    sx = first.width / max(lb[2] - lb[0], 1e-6)
    sy = first.height / max(lb[3] - lb[1], 1e-6)
    x0 = first.x0 + (plan.box[0] - lb[0]) * sx
    y0 = first.y0 + (plan.box[1] - lb[1]) * sy
    x1 = first.x0 + (plan.box[2] - lb[0]) * sx
    y1 = first.y0 + (plan.box[3] - lb[1]) * sy
    return BBox(x0=min(x0, union.x0), y0=min(y0, union.y0), x1=max(x1, union.x1), y1=max(y1, union.y1))
