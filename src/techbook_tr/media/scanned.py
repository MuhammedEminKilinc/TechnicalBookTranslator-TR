"""Taranmış sayfalarda şekil ve tablo kırpıklarındaki metinlerin tespiti.

Taranmış sayfa tek bir tam sayfa rasterdir; gömülü şekil nesnesi yoktur. Bölge dedektörünün
(`PageLayout.region_tags`) bulduğu `figure` ve `table` kutuları yüksek çözünürlükte kırpılır,
kırpıktaki satırlar RapidOCR ile okunur ve yalnızca doğal dil içeren açıklamalar `IMAGE_LABEL`
bloğu olur (aynı seçici kurallar: şema kodları, değerler, birimler, dikey yazı ve telif özgün
kalır). Dönük tablolar (90°) kırpık döndürülerek yatay okunur; kutular sayfa koordinatına geri
çevrilir.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf

from ..config import MediaSettings
from ..domains.rules import RuleSet
from ..ingestion.ocr_backend import OcrEngine, RawOcrLine
from ..ingestion.tables import is_natural_language
from ..languages import CJK_LETTER_RE, is_cjk_lang
from ..progress import Stage, activity
from ..schemas import BBox, DocumentIR
from ..schemas.document import (
    BlockKind,
    FontInfo,
    ImageLabelInfo,
    LayoutBlock,
    PageKind,
    PageLayout,
    RegionTag,
    TextLine,
    TextSpan,
)
from .detector import (
    DETECTOR_NAME,
    VERTICAL_ASPECT,
    _align,
    _norm,
    group_lines,
    is_translatable_label,
    run_ocr,
)
from .inpaint import analyse_background, sample_ink

log = logging.getLogger(__name__)

#: Kırpık çözünürlüğü (dpi): küçük punto açıklamalar için yeterli, bellek makul
SCAN_DPI = 300
#: Tablo başlığındaki "Table 2.1" numarası: çevrilebilir ön ek, rakamı koruma kapsamında
_CAPTION_NO = re.compile(
    r"^(?:(?:Table|TABLE)\s+\d+(?:[.\-]\d+)*[.:]?"
    r"|(?:表|表格|图|圖|図)\s*[\d０-９]+(?:[.\-－．][\d０-９]+)*[.:：]?)\s*")
#: Bu sayıdan az okunabilir satır veren tablo kırpığı dönük olabilir; döndürülerek yeniden denenir
_MIN_READABLE = 4
#: Bir tablo kırpığının dönük kabul edilmesi için dönük okumanın en az bu kadar fazla satır vermesi
_ROTATION_GAIN = 2


@dataclass(frozen=True)
class RegionFrame:
    """Sayfa bölgesi ↔ (döndürülmüş) kırpık piksel çerçevesi eşlemesi."""

    rect: BBox  # sayfa koordinatı (pt), piksel hizalı
    dpi: int
    rot: int  # np.rot90 sayısı: 0, 1 (90° sola), 3 (90° sağa)
    crop_w: int  # döndürmeden önceki piksel boyutu
    crop_h: int

    def to_page(self, box: tuple[float, float, float, float]) -> BBox:
        """Döndürülmüş çerçevedeki piksel kutusunu sayfa koordinatına (pt) çevirir."""
        x0, y0, x1, y1 = box
        pts = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
        if self.rot == 1:  # np.rot90(m, 1): (xr, yr) → kırpık (W − yr, xr)
            pts = [(self.crop_w - y, x) for x, y in pts]
        elif self.rot == 3:  # np.rot90(m, 3): (xr, yr) → kırpık (yr, H − xr)
            pts = [(y, self.crop_h - x) for x, y in pts]
        sx, sy = self.rect.width / self.crop_w, self.rect.height / self.crop_h
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return BBox(x0=self.rect.x0 + min(xs) * sx, y0=self.rect.y0 + min(ys) * sy,
                    x1=self.rect.x0 + max(xs) * sx, y1=self.rect.y0 + max(ys) * sy)

    @property
    def pt_per_px(self) -> float:
        return 72.0 / self.dpi


def aligned_rect(rect: BBox, dpi: int, page: pymupdf.Rect) -> BBox | None:
    """Kutuyu `dpi` piksel ızgarasına oturtur (kırpık ↔ sayfa eşlemesi tam olsun)."""
    k = dpi / 72.0
    x0 = max(page.x0, math.floor(rect.x0 * k) / k)
    y0 = max(page.y0, math.floor(rect.y0 * k) / k)
    x1 = min(page.x1, math.ceil(rect.x1 * k) / k)
    y1 = min(page.y1, math.ceil(rect.y1 * k) / k)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1)


def render_region(page: pymupdf.Page, rect: BBox, dpi: int) -> np.ndarray:
    """Sayfanın `rect` bölgesini `dpi` çözünürlükte RGB dizisi olarak çizer."""
    pix = page.get_pixmap(dpi=dpi, clip=pymupdf.Rect(*rect.as_tuple()), colorspace=pymupdf.csRGB,
                          alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)
    return arr[:, : pix.width * 3].reshape(pix.height, pix.width, 3).copy()


def rotate_frame(arr: np.ndarray, rot: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(arr, rot)) if rot else arr


def unrotate_frame(arr: np.ndarray, rot: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(arr, -rot)) if rot else arr


# --------------------------------------------------------------------------- seçici kurallar


#: Firma adı kalıpları: özel adlar (Yasukawa Electric Mfg. Co., Ltd.) çevrilmez
_COMPANY = re.compile(r"\b(?:Co|Ltd|Inc|Corp|Mfg|GmbH|Corporation|Company|Limited|AG|S\.A)\b\.?",
                      re.IGNORECASE)


def is_translatable_figure_label(text: str, box: tuple[float, float, float, float], score: float,
                                 rules: RuleSet, settings: MediaSettings, source_lang: str = "en"
                                 ) -> bool:
    return not _COMPANY.search(text) and is_translatable_label(
        text, box, score, rules, settings, source_lang=source_lang)


#: Yalnızca sayıdan oluşan belirteç ("180", "<5", "±2,5", "40%", "(20)"): doğal dil cümlesinde kalabilir
_PLAIN_NUMBER = re.compile(r"^\(?[±<>≥≤~]?\d+(?:[.,]\d+)?\)?[%°]?[.,;:]?$")
_ALPHA_WORD = re.compile(r"^[A-Za-z]{4,}$")


def is_translatable_cell(text: str, box: tuple[float, float, float, float], score: float,
                         rules: RuleSet, settings: MediaSettings, source_lang: str = "en") -> bool:
    """Tablo metni: yalnızca doğal dil başlık/açıklama; sayı, aralık, birim ve kod hücresi korunur.

    Rakam yalnızca en az iki doğal dil sözcüğüyle birlikte ("Higher than 180") ve düz sayı olarak
    kabul edilir; "10^-6 kg m^2", "UGJMED-10M", "0.098 07", "4500" özgün kalır. Tek sözcüklü başlıklar
    ("Item") şema etiketi kuralından muaftır.
    """
    t = _norm(text)
    if _COMPANY.search(t):
        return False
    if is_cjk_lang(source_lang) and len(CJK_LETTER_RE.findall(t)) >= 2:
        # CJK başlık/açıklama hücresi ("序号", "尺寸计算", "表2.5-1 模具材料"); formül, sayı,
        # parça/çelik kodu ve ölçü hücreleri CJK harf içermediği için aşağıdaki kurallara düşer
        return is_translatable_label(t, box, score, rules, settings, check_rules=False,
                                     source_lang=source_lang)
    single = bool(_ALPHA_WORD.match(t))
    if not is_translatable_label(t, box, score, rules, settings, check_rules=not single,
                                 source_lang=source_lang):
        return False
    body = _CAPTION_NO.sub("", t)
    if any(ch.isdigit() for ch in body):
        tokens = body.split()
        words = [w for w in tokens if re.fullmatch(r"[A-Za-z][A-Za-z'’-]{2,}[.,;:]?", w)]
        digit_tokens = [w for w in tokens if any(ch.isdigit() for ch in w)]
        if len(words) < 2 or not all(_PLAIN_NUMBER.match(w) for w in digit_tokens):
            return False  # "10^-6 kg m^2", "0.098 07", "UGJMED-10M", "4500": özgün kalır
        body = " ".join(w for w in tokens if w not in digit_tokens)
    return is_natural_language(body or t)


def _readable(lines: list[RawOcrLine], s: MediaSettings, cjk: bool = False) -> int:
    """Güvenle okunan yatay, sözcük içeren satır sayısı (yön seçimi ölçütü).

    `cjk`: ≥ 2 CJK harfli satırlar da sayılır (90° dönük Çince/Japonca tablo ve CAD çizimi).
    """
    n = 0
    for ln in lines:
        w, h = ln.box[2] - ln.box[0], ln.box[3] - ln.box[1]
        if ln.score >= s.min_score and w > 0 and h <= w * VERTICAL_ASPECT and (
                re.search(r"[A-Za-z]{3,}", ln.text)
                or (cjk and len(CJK_LETTER_RE.findall(ln.text)) >= 2)):
            n += 1
    return n


#: Şekil bölgesinde dikey kutu sayısı bu eşiği aşar ve yatay okunabilir satırdan çoksa dönük kabul edilir
_MIN_VERTICAL = 3


def _vertical_dominant(lines: list[RawOcrLine], s: MediaSettings, cjk: bool) -> bool:
    """Bölgedeki metin ağırlıklı olarak dikey/90° dönük mü (dönük CAD çizimi)?"""
    vert = sum(1 for ln in lines if ln.score >= s.min_score and ln.box[2] > ln.box[0]
               and (ln.box[3] - ln.box[1]) > (ln.box[2] - ln.box[0]) * VERTICAL_ASPECT
               and len(ln.text.strip()) >= 2)
    return vert >= _MIN_VERTICAL and vert > _readable(lines, s, cjk)


def read_region(engine: OcrEngine, crop: np.ndarray, s: MediaSettings, *, try_rotations: bool,
                cjk: bool = False) -> tuple[int, np.ndarray, list[RawOcrLine]]:
    """Kırpığı okur; gerekirse 90° döndürüp en çok satır veren yönü seçer → (rot, kırpık, satırlar).

    `try_rotations` kapalı olsa bile (şekil bölgesi) bölgedeki metin ağırlıklı olarak dikeyse
    döndürülmüş yönler de denenir.
    """
    best_rot, best_img = 0, crop
    best = run_ocr(engine, crop, s.ocr_target_px)
    weak = _readable(best, s, cjk) < _MIN_READABLE
    # CJK şekil: antet/parça açıklaması 90° dönük olabilir, yatay okumada yalnızca balon numaraları
    # (rakam) kalır; okunabilir CJK satır azsa yönler denenir
    if (try_rotations and weak) or (not try_rotations and (
            _vertical_dominant(best, s, cjk) or (cjk and weak))):
        base = _readable(best, s, cjk)
        for rot in (1, 3):
            img = rotate_frame(crop, rot)
            lines = run_ocr(engine, img, s.ocr_target_px)
            got = _readable(lines, s, cjk)
            if got >= max(base, 0) + _ROTATION_GAIN and got > _readable(best, s, cjk):
                best_rot, best_img, best = rot, img, lines
    return best_rot, best_img, best


# --------------------------------------------------------------------------- blok kurma


def _region_block(page: PageLayout, n: int, order: int, frame: RegionFrame, rgb: np.ndarray,
                  group: list[RawOcrLine], source: str, font_name: str) -> LayoutBlock | None:
    ih, iw = rgb.shape[:2]
    lines: list[TextLine] = []
    boxes: list[tuple[float, float, float, float]] = []
    colors: list[tuple[int, int, int]] = []
    kept: list[RawOcrLine] = []
    for ln in group:
        x0 = min(max(0.0, ln.box[0]), float(iw))
        y0 = min(max(0.0, ln.box[1]), float(ih))
        x1 = min(max(0.0, ln.box[2]), float(iw))
        y1 = min(max(0.0, ln.box[3]), float(ih))
        if x1 <= x0 or y1 <= y0:
            continue
        box = (x0, y0, x1, y1)
        kept.append(ln)
        boxes.append(box)
        bg = analyse_background(rgb, box)
        colors.append(sample_ink(rgb, box, bg.color))
    if not kept:
        return None
    ink = tuple(int(np.median([c[i] for c in colors])) for i in range(3))
    ink_int = (ink[0] << 16) | (ink[1] << 8) | ink[2]
    for ln, box in zip(kept, boxes, strict=True):
        bb = frame.to_page(box)
        size = max((box[3] - box[1]) * frame.pt_per_px / 1.3, 1.0)
        font = FontInfo(name=font_name, size=size, color=ink_int)
        lines.append(TextLine(bbox=bb, spans=[TextSpan(text=_norm(ln.text), bbox=bb, font=font,
                                                       origin=(bb.x0, bb.y1 - 0.2 * bb.height))]))
    bbox = lines[0].bbox
    for ln_ in lines[1:]:
        bbox = bbox.union(ln_.bbox)
    info = ImageLabelInfo(image_size=(iw, ih), line_boxes=boxes, ink=ink_int,
                          align=_align(kept),  # type: ignore[arg-type]
                          region=frame.rect, region_dpi=frame.dpi, rotate=frame.rot,  # type: ignore[arg-type]
                          source=source)  # type: ignore[arg-type]
    return LayoutBlock(id=f"p{page.index:04d}-b{n:04d}", page_index=page.index,
                       kind=BlockKind.IMAGE_LABEL, bbox=bbox, lines=lines, reading_order=order,
                       detector=DETECTOR_NAME, confidence=min(g.score for g in kept),
                       image_label=info)


def _overlap(a: BBox, b: BBox) -> float:
    inter = a.intersection(b)
    return 0.0 if inter is None else inter.area / max(min(a.area, b.area), 1e-6)


VECTOR_OVERLAP = 0.3


def _on_garbled(layout: PageLayout, tag: RegionTag, box: BBox) -> bool:
    """Vektör sayfada OCR satırı yalnızca bozuk kodlamalı metnin üstündeyse alınır ve temiz
    vektör bloğun (çevrilebilir) üstüne basmaz; yanındaki temiz vektör metin korunur."""
    def share(o: BBox) -> float:  # OCR satırının ne kadarı `o` içinde
        inter = box.intersection(o)
        return 0.0 if inter is None else inter.area / max(box.area, 1e-6)

    if not any(share(g) >= VECTOR_OVERLAP for g in tag.garbled):
        return False
    return not any(b.kind is not BlockKind.IMAGE_LABEL and b.translatable
                   and share(b.bbox) >= VECTOR_OVERLAP for b in layout.blocks)


def _cover_garbled(ln: RawOcrLine, tag: RegionTag, frame: RegionFrame,
                   shape: tuple[int, ...]) -> RawOcrLine:
    """OCR kutusu bozuk metin satırının tamamını örtsün: OCR'ın kaçırdığı uç harf silinmeden kalmasın."""
    if frame.rot != 0:
        return ln
    page_box = frame.to_page(ln.box)
    best = max(tag.garbled, key=lambda g: (page_box.intersection(g).area if page_box.intersection(g) else 0.0))
    inter = page_box.intersection(best)
    if inter is None or inter.area < 0.5 * page_box.area or inter.area < 0.5 * best.area:
        return ln  # OCR satırı bozuk satırın büyük kısmı değilse (bölünmüş satır) olduğu gibi kalır
    k = frame.dpi / 72.0
    h, w = shape[:2]
    gx0, gy0 = (best.x0 - frame.rect.x0) * k, (best.y0 - frame.rect.y0) * k
    gx1, gy1 = (best.x1 - frame.rect.x0) * k, (best.y1 - frame.rect.y0) * k
    box = (max(0.0, min(ln.box[0], gx0)), ln.box[1], min(float(w), max(ln.box[2], gx1)), ln.box[3])
    return RawOcrLine(box, ln.text, ln.score)


def media_regions(layout: PageLayout, *, figures: bool, tables: bool) -> list[RegionTag]:
    """İşlenecek şekil/tablo kutuları (formülle ve birbiriyle çakışanlar elenir)."""
    tags = layout.region_tags
    out: list[RegionTag] = []
    for t in tags:
        if t.label == "formula" or (t.label == "figure" and not figures) \
                or (t.label == "table" and not tables):
            continue
        if t.label == "figure" and any(
                o.label in ("table", "formula") and _overlap(t.bbox, o.bbox) > 0.5 for o in tags):
            continue  # tabloyla/formülle örtüşen "şekil" gerçekte tablo ya da denklemdir
        if any(o.label == t.label and _overlap(t.bbox, o.bbox) > 0.5 for o in out):
            continue  # aynı etiketli çakışan ikinci bölge çift OCR/boyama yapmasın
        out.append(t)
    return out


def attach_scanned_labels(ir: DocumentIR, pdf: Path, rules: RuleSet, engine: OcrEngine,
                          settings: MediaSettings, *, figures: bool, tables: bool,
                          source_lang: str = "en") -> int:
    """Taranmış sayfaların şekil/tablo kırpıklarındaki açıklamaları IR'a `IMAGE_LABEL` olarak ekler."""
    total = 0
    cjk = is_cjk_lang(source_lang)
    with pymupdf.open(pdf) as doc:
        for layout in sorted(ir.pages, key=lambda p: p.index):
            vector = layout.kind is not PageKind.SCANNED
            if vector and not any(t.garbled for t in layout.region_tags):
                continue  # temiz dijital sayfa: ek OCR yükü yok
            regions = media_regions(layout, figures=figures, tables=tables)
            if vector:
                regions = [t for t in regions if t.garbled]
            if not regions:
                continue
            page = doc[layout.index]
            activity(Stage.ANALYZE, f"Taranmış sayfada görsel/tablo metni aranıyor: sayfa "
                                    f"{layout.index + 1} ({len(regions)} bölge)")
            n = max((int(b.id.rsplit("b", 1)[1]) for b in layout.blocks), default=-1) + 1
            order = max((b.reading_order for b in layout.blocks), default=-1) + 1
            for tag in regions:
                rect = aligned_rect(tag.bbox, SCAN_DPI, page.rect)
                if rect is None:
                    continue
                crop = render_region(page, rect, SCAN_DPI)
                is_table = tag.label == "table"
                rot, rgb, raw = read_region(engine, crop, settings, try_rotations=is_table, cjk=cjk)
                frame = RegionFrame(rect, SCAN_DPI, rot, crop.shape[1], crop.shape[0])
                pick = is_translatable_cell if is_table else is_translatable_figure_label
                kept = [ln for ln in raw
                        if pick(ln.text, ln.box, ln.score, rules, settings, source_lang)]
                if vector:
                    kept = [ln for ln in kept if _on_garbled(layout, tag, frame.to_page(ln.box))]
                    kept = [_cover_garbled(ln, tag, frame, rgb.shape) for ln in kept]
                # Tablo satırları sıkı dizilir: alt alta hücreler tek açıklama sayılmaz, her satır ayrı kalır
                groups = [[ln] for ln in kept] if is_table else group_lines(kept, loose=True)
                for group in groups[: settings.max_labels_per_image]:
                    blk = _region_block(
                        layout, n, order, frame, rgb, group, "table" if is_table else "figure",
                        "NotoSans-Regular")
                    if blk is None:
                        continue
                    layout.blocks.append(blk)
                    n += 1
                    order += 1
                    total += 1
    return total


__all__ = ["SCAN_DPI", "RegionFrame", "aligned_rect", "attach_scanned_labels",
           "is_translatable_cell", "media_regions", "read_region", "render_region",
           "rotate_frame", "unrotate_frame"]
