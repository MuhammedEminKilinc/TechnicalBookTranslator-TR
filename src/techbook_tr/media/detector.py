"""Gömülü raster görsellerdeki çevrilebilir açıklamaların tespiti (RapidOCR).

Kapsam: dijital/karma sayfalardaki gömülü şekil görselleri (bu modül) ve taranmış sayfalardaki
şekil/tablo kırpıkları (`scanned.py`). OCR hattından geçen sayfalar gömülü-görsel yolunda ikinci
kez işlenmez; sayfaya yakın boyutlu arka plan taramaları atlanır.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from ..config import MediaSettings
from ..domains.rules import ALL_DOMAINS, RuleSet, get_ruleset
from ..ingestion.ocr_backend import OcrEngine, RawOcrLine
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
    TextLine,
    TextSpan,
)
from .inpaint import analyse_background, sample_ink

log = logging.getLogger(__name__)

DETECTOR_NAME = "media"
#: Dikey yazı: kutu yüksekliği genişliğinin bu katından fazla
VERTICAL_ASPECT = 2.0
_WORD = re.compile(r"[^\W\d_]+")
_CJK = re.compile(r"[⺀-鿿가-힯豈-﫿＀-￯]")
_NO_TRANSLATE = ("©", "®", "™")


@dataclass
class PlacedImage:
    xref: int
    rect: BBox  # sayfa koordinatı (pt)
    rgb: np.ndarray  # (H, W, 3) uint8


def _smask_map(doc: pymupdf.Document, page: pymupdf.Page) -> dict[int, int]:
    return {int(it[0]): int(it[1]) for it in doc.get_page_images(page.number, full=True)}


def load_rgb(doc: pymupdf.Document, xref: int) -> np.ndarray | None:
    """Görsel nesnesini RGB dizisi olarak okur; maske/alfa kanallı/CMYK dışı biçimler None."""
    try:
        pix = pymupdf.Pixmap(doc, xref)
        if pix.colorspace is None or pix.alpha:
            return None
        if pix.colorspace.n != 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)
        return arr[:, : pix.width * 3].reshape(pix.height, pix.width, 3).copy()
    except Exception as exc:  # noqa: BLE001 — bozuk görsel çeviriyi durdurmaz
        log.info("görsel %s okunamadı: %s", xref, exc)
        return None


def page_images(doc: pymupdf.Document, page: pymupdf.Page, layout: PageLayout,
                settings: MediaSettings, seen: set[int]) -> list[PlacedImage]:
    """Sayfadaki işlenebilir gömülü görseller (her görsel nesnesi belgede yalnızca bir kez)."""
    if page.rotation != 0:
        return []
    smask = _smask_map(doc, page)
    page_area = page.rect.width * page.rect.height
    out: list[PlacedImage] = []
    for info in page.get_image_info(xrefs=True):
        xref = int(info.get("xref") or 0)
        if xref <= 0 or xref in seen or smask.get(xref, 0):
            continue
        a, b, c, d = info["transform"][:4]
        if abs(b) > 1e-3 * max(abs(a), 1) or abs(c) > 1e-3 * max(abs(d), 1) or a <= 0 or d <= 0:
            continue  # döndürülmüş / aynalı yerleşim
        w, h = int(info["width"]), int(info["height"])
        if min(w, h) < settings.min_image_px:
            continue
        r = pymupdf.Rect(info["bbox"])
        if r.width * r.height >= settings.max_page_cover * page_area:
            continue  # tam sayfa tarama / arka plan
        rgb = load_rgb(doc, xref)
        if rgb is None:
            continue
        seen.add(xref)
        out.append(PlacedImage(xref, BBox(x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1), rgb))
    return out


# --------------------------------------------------------------------------- metin tespiti


def run_ocr(engine: OcrEngine, rgb: np.ndarray, target_px: int) -> list[RawOcrLine]:
    """Küçük görseli büyüterek OCR'lar; kutular özgün piksele geri ölçeklenir."""
    h, w = rgb.shape[:2]
    scale = min(3.0, target_px / max(h, w))
    if scale <= 1.2:
        return engine.recognize(rgb)
    big = np.asarray(Image.fromarray(rgb).resize((round(w * scale), round(h * scale)),
                                                  Image.Resampling.LANCZOS))
    out = []
    for ln in engine.recognize(big):
        x0, y0, x1, y1 = (v / scale for v in ln.box)
        out.append(RawOcrLine((x0, y0, x1, y1), ln.text, ln.score))
    return out


def _norm(text: str) -> str:
    return " ".join(text.replace(" ", " ").split())


#: CJK açıklamanın çevrilmesi için gereken en az CJK harf sayısı
MIN_CJK_LABEL = 2


def is_translatable_label(text: str, box: tuple[float, float, float, float], score: float,
                          rules: RuleSet, settings: MediaSettings, *, check_rules: bool = True,
                          source_lang: str = "en") -> bool:
    """Yalnızca anlamlı doğal dil içeren yatay açıklamalar çeviriye gider.

    CJK harf içeren metin yalnızca `source_lang == "en"` iken reddedilir (OCR çöpü); `zh`/`ja`
    kaynakta ≥ 2 CJK harfli yatay açıklama çevrilir (ölçü, balon numarası ve kodlar CJK harf
    içermediğinden korunur).
    """
    text = _norm(text)
    if score < settings.min_score or not text:
        return False
    w, h = box[2] - box[0], box[3] - box[1]
    if w <= 0 or h <= 0 or h > w * VERTICAL_ASPECT:
        return False  # dikey yazı
    if any(m in text for m in _NO_TRANSLATE) or "(c)" in text.lower():
        return False
    if _CJK.search(text):
        if source_lang == "en" or not is_cjk_lang(source_lang):
            return False
        return len(CJK_LETTER_RE.findall(text)) >= MIN_CJK_LABEL
    words = _WORD.findall(text)
    if not any(len(wd) >= 3 for wd in words):
        return False  # tek/iki harfli etiketler, yalnızca sayı/sembol
    if len(words) == 1 and len(words[0]) >= 10 and words[0].isupper():
        return False  # OCR boşluk yutmuş olabilir (BAKELITECAM): güvenilmez, özgün kalır
    letters = sum(len(wd) for wd in words)
    if letters < 0.5 * len(text.replace(" ", "")):
        return False
    # Şema kodları alan seçiminden bağımsız korunur (elektrik kitabındaki diyagramda da VCC, GND)
    every = get_ruleset(ALL_DOMAINS)
    tokens = text.split()
    if len(tokens) == 1 and len(words) == 1 and text.isupper() and len(text) <= 5 \
            and not re.search(r"[AEIOUY]", text):
        return False  # VCC, GND, PWM, VDD: ünlüsüz kısa büyük harf kodu
    for rs in (rules, every):
        if check_rules and (rs.is_protected_token(text) or rs.is_label(text)):
            return False
    return not check_rules or not all(rules.is_protected_token(t) or every.is_protected_token(t) for t in tokens)


def group_lines(lines: list[RawOcrLine], *, loose: bool = False) -> list[list[RawOcrLine]]:
    """Alt alta, aynı boyda ve hizalı satırlar aynı açıklamanın satırlarıdır.

    `loose`: taranmış kırpık; OCR kutuları düzensizdir (θ gibi uzun harfli satır daha yüksek çıkar).
    """
    gap_lo, gap_hi, h_lo, h_hi = (-0.35, 0.4, 0.65, 1.6) if loose else (-0.1, 0.25, 0.8, 1.25)
    pending = sorted(lines, key=lambda ln: (ln.box[1], ln.box[0]))
    groups: list[list[RawOcrLine]] = []
    for ln in pending:
        placed = False
        for g in groups:
            last = g[-1]
            lh = last.box[3] - last.box[1]
            h = ln.box[3] - ln.box[1]
            gap = ln.box[1] - last.box[3]
            if not (gap_lo * lh <= gap <= gap_hi * lh and h_lo <= h / lh <= h_hi):
                continue
            left = abs(ln.box[0] - last.box[0]) <= 0.2 * lh
            center = abs((ln.box[0] + ln.box[2]) / 2 - (last.box[0] + last.box[2]) / 2) <= 0.2 * lh
            if left or center:
                g.append(ln)
                placed = True
                break
        if not placed:
            groups.append([ln])
    return groups


def _align(group: list[RawOcrLine]) -> str:
    if len(group) < 2:
        return "left"
    lefts = [g.box[0] for g in group]
    centers = [(g.box[0] + g.box[2]) / 2 for g in group]
    return "center" if np.ptp(centers) < np.ptp(lefts) else "left"


def _block(page: PageLayout, n: int, order: int, img: PlacedImage, group: list[RawOcrLine],
           font_name: str) -> LayoutBlock | None:
    ih, iw = img.rgb.shape[:2]
    sx, sy = img.rect.width / iw, img.rect.height / ih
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
        kept.append(ln)
        boxes.append((x0, y0, x1, y1))
        bg = analyse_background(img.rgb, (x0, y0, x1, y1))
        colors.append(sample_ink(img.rgb, (x0, y0, x1, y1), bg.color))
    if not kept:
        return None
    ink = tuple(int(np.median([c[i] for c in colors])) for i in range(3))
    ink_int = (ink[0] << 16) | (ink[1] << 8) | ink[2]
    for ln, (x0, y0, x1, y1) in zip(kept, boxes, strict=True):
        bb = BBox(x0=img.rect.x0 + x0 * sx, y0=img.rect.y0 + y0 * sy,
                  x1=img.rect.x0 + x1 * sx, y1=img.rect.y0 + y1 * sy)
        font = FontInfo(name=font_name, size=max(bb.height / 1.3, 1.0), color=ink_int)
        lines.append(TextLine(bbox=bb, spans=[TextSpan(text=_norm(ln.text), bbox=bb, font=font,
                                                       origin=(bb.x0, bb.y1 - 0.2 * bb.height))]))
    bbox = lines[0].bbox
    for ln_ in lines[1:]:
        bbox = bbox.union(ln_.bbox)
    info = ImageLabelInfo(xref=img.xref, image_size=(iw, ih), line_boxes=boxes, ink=ink_int,
                          align=_align(kept))  # type: ignore[arg-type]
    return LayoutBlock(id=f"p{page.index:04d}-b{n:04d}", page_index=page.index,
                       kind=BlockKind.IMAGE_LABEL, bbox=bbox, lines=lines, reading_order=order,
                       detector=DETECTOR_NAME, confidence=min(g.score for g in kept),
                       image_label=info)


def attach_image_labels(ir: DocumentIR, pdf: Path, rules: RuleSet, engine: OcrEngine,
                        settings: MediaSettings | None = None, *, images: bool = True,
                        scanned_tables: bool = False, source_lang: str | None = None) -> int:
    """IR'a `IMAGE_LABEL` blokları ekler; eklenen blok sayısını döndürür.

    `images`: şekil içi metin (gömülü görseller + taranmış sayfa şekilleri).
    `scanned_tables`: taranmış sayfalardaki tablo kırpıklarının doğal dil hücreleri.
    `source_lang`: verilmezse `ir.source_lang`; CJK kaynakta CJK harfli açıklamalar çevrilir.
    """
    from .scanned import attach_scanned_labels  # döngüsel içe aktarmayı önler

    s = settings or MediaSettings()
    lang = source_lang or ir.source_lang or "en"
    total = attach_scanned_labels(ir, pdf, rules, engine, s, figures=images,
                                  tables=scanned_tables, source_lang=lang)
    if not images:
        return total
    seen: set[int] = set()
    with pymupdf.open(pdf) as doc:
        for layout in sorted(ir.pages, key=lambda p: p.index):
            if layout.kind is PageKind.SCANNED or any(b.detector == "ocr" for b in layout.blocks):
                continue  # taranmış sayfa: scanned.py işledi
            page = doc[layout.index]
            images = page_images(doc, page, layout, s, seen)
            if not images:
                continue
            activity(Stage.ANALYZE, f"Görsel içi metin aranıyor: sayfa {layout.index + 1} "
                                    f"({len(images)} görsel)")
            n = max((int(b.id.rsplit("b", 1)[1]) for b in layout.blocks), default=-1) + 1
            order = max((b.reading_order for b in layout.blocks), default=-1) + 1
            for img in images:
                raw = [ln for ln in run_ocr(engine, img.rgb, s.ocr_target_px)
                       if is_translatable_label(ln.text, ln.box, ln.score, rules, s,
                                         source_lang=lang)]
                for group in group_lines(raw)[: s.max_labels_per_image]:
                    blk = _block(layout, n, order, img, group, "NotoSans-Regular")
                    if blk is None:
                        continue
                    layout.blocks.append(blk)
                    n += 1
                    order += 1
                    total += 1
    return total
