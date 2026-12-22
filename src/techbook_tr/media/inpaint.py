"""Raster görselde metin silme ve Türkçe metin basma (ek GPU modeli yok).

İki kademeli silme:
  - Düz arka plan (diyagramların çoğu): kutu çevresindeki halka pikselleri tek renkteyse
    kutu o rengin medyanıyla doldurulur (devre çizgilerini bulanıklaştırmaz).
  - Dokulu / fotoğraf arka plan: yalnızca metin pikselleri `cv2.inpaint(TELEA)` ile onarılır;
    OpenCV yoksa satır içi doğrusal harmanlama yedeği kullanılır.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import MediaSettings

try:  # opsiyonel: pip install -e ".[media]"
    import cv2  # type: ignore[import-not-found,unused-ignore]
except ImportError:  # pragma: no cover - ortama bağlı
    cv2 = None

Box = tuple[float, float, float, float]
#: Metin pikseli: arka plana bu kadar (L1) uzak
TEXT_DIST = 60
RING_W = 3


@dataclass(frozen=True)
class Background:
    color: tuple[int, int, int]
    flat: bool


def _clip(box: Box, w: int, h: int, pad: int = 0) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    cx0 = min(w, max(0, int(np.floor(x0)) - pad))
    cy0 = min(h, max(0, int(np.floor(y0)) - pad))
    cx1 = min(w, max(0, int(np.ceil(x1)) + pad))
    cy1 = min(h, max(0, int(np.ceil(y1)) + pad))
    return (cx0, cy0, max(cx0, cx1), max(cy0, cy1))


def pad_for(box: Box) -> int:
    return max(2, round(0.12 * (box[3] - box[1])))


def ring(img: np.ndarray, box: Box) -> np.ndarray:
    """Dolgu kutusunun hemen dışındaki `RING_W` piksellik bant (N, 3)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = _clip(box, w, h, pad_for(box))
    if x1 <= x0 or y1 <= y0:
        return np.empty((0, 3), dtype=img.dtype)
    ox0, oy0, ox1, oy1 = max(0, x0 - RING_W), max(0, y0 - RING_W), min(w, x1 + RING_W), min(h, y1 + RING_W)
    if ox1 <= ox0 or oy1 <= oy0:
        return np.empty((0, 3), dtype=img.dtype)
    mask = np.ones((oy1 - oy0, ox1 - ox0), dtype=bool)
    mask[y0 - oy0:y1 - oy0, x0 - ox0:x1 - ox0] = False
    return img[oy0:oy1, ox0:ox1][mask].reshape(-1, 3)


def analyse_background(img: np.ndarray, box: Box, settings: MediaSettings | None = None
                       ) -> Background:
    s = settings or MediaSettings()
    px = ring(img, box).astype(np.int32)
    if len(px) == 0:
        return Background((255, 255, 255), False)
    med = np.median(px, axis=0)
    close = (np.abs(px - med).max(axis=1) <= s.flat_tol).mean()
    flat = bool(close >= 0.85)
    return Background(tuple(int(v) for v in med), flat)  # type: ignore[arg-type]


def sample_ink(img: np.ndarray, box: Box, bg: tuple[int, int, int]) -> tuple[int, int, int]:
    """Kutudaki metin renginin tahmini: arka plandan en uzak (en koyu/belirgin) piksellerin medyanı.

    Kenar yumuşatma pikselleri açık griye çeker; bu yüzden yalnızca en uzak %10'luk dilim alınır.
    """
    h, w = img.shape[:2]
    x0, y0, x1, y1 = _clip(box, w, h)
    crop = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.int32)
    if len(crop) == 0:
        return (0, 0, 0)
    dist = np.abs(crop - np.array(bg)).sum(axis=1)
    if dist.max() < TEXT_DIST / 2:
        return (0, 0, 0) if sum(bg) > 380 else (255, 255, 255)
    far = crop[dist >= max(dist.max() * 0.9, TEXT_DIST / 2)]
    return tuple(int(v) for v in np.median(far, axis=0))  # type: ignore[return-value]


def ink_mask(region: np.ndarray, ink: tuple[int, int, int], bg: tuple[int, int, int],
             loose: bool = False) -> np.ndarray:
    """Metin pikselleri: mürekkep rengine, arka plan renginden daha yakın olanlar (+ kenar payı).

    Yalnızca mürekkebe benzeyen pikseller silinir: kutuya taşan fotoğraf/çizgi parçaları kalır.
    """
    px = region.astype(np.int32)
    d_ink = np.abs(px - np.array(ink)).sum(axis=2)
    d_bg = np.abs(px - np.array(bg)).sum(axis=2)
    span = max(int(np.abs(np.array(ink) - np.array(bg)).sum()), 1)
    ratio = 0.9 if loose else 0.6  # taranmış kırpıkta yumuşak kenar pikselleri de silinir (artık kalmaz)
    closer = (d_ink < 1.6 * d_bg) if loose else (d_ink < d_bg)  # yumuşak kenar: orta gri de silinir
    mask = ((d_ink < ratio * span) & closer & (d_bg >= TEXT_DIST / 2)).astype(np.uint8)
    k = 2 if loose else 1
    if cv2 is not None:
        return cv2.dilate(mask, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    out = mask.copy()
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            out |= np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
    return out


def ink_height(img: np.ndarray, box: Box, ink: tuple[int, int, int], bg: tuple[int, int, int]) -> float:
    """Kutudaki mürekkep piksellerinin gerçek dikey kapsamı (px); bulunamazsa kutu yüksekliği."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = _clip(box, w, h)
    region = img[y0:y1, x0:x1]
    if region.size == 0:
        return box[3] - box[1]
    rows = np.flatnonzero(ink_mask(region, ink, bg).any(axis=1))
    return float(rows.max() - rows.min() + 1) if len(rows) else box[3] - box[1]


def region_free(img: np.ndarray, box: Box, holes: list[Box], bg: tuple[int, int, int],
                tol: float = 0.03) -> bool:
    """`box`'ın özgün metin kutuları DIŞINDA kalan kısmında arka plandan farklı piksel oranı küçük mü?"""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = _clip(box, w, h)
    if x1 <= x0 or y1 <= y0:
        return False
    sub = img[y0:y1, x0:x1].astype(np.int32)
    busy = np.abs(sub - np.array(bg)).sum(axis=2) >= TEXT_DIST * 1.5
    hole = np.zeros(busy.shape, dtype=bool)
    for hb in holes:
        hx0, hy0, hx1, hy1 = _clip(hb, w, h)
        hole[max(0, hy0 - y0):max(0, hy1 - y0), max(0, hx0 - x0):max(0, hx1 - x0)] = True
    outside = ~hole
    area = int(outside.sum())
    return area == 0 or float((busy & outside).sum()) / area <= tol


def side_busy(img: np.ndarray, box: Box, bg: tuple[int, int, int]) -> tuple[bool, bool]:
    """Kutunun solunda / sağında (0,8 satır yüksekliği) çizgi, ok ya da başka içerik var mı."""
    h, w = img.shape[:2]
    lh = box[3] - box[1]
    out = []
    for xa, xb in ((box[0] - 0.8 * lh, box[0] - 1), (box[2] + 1, box[2] + 0.8 * lh)):
        x0, y0, x1, y1 = _clip((xa, box[1], xb, box[3]), w, h)
        if x1 <= x0 or y1 <= y0:
            out.append(False)
            continue
        sub = img[y0:y1, x0:x1].astype(np.int32)
        out.append(bool((np.abs(sub - np.array(bg)).sum(axis=2) >= TEXT_DIST * 1.5).mean() > 0.04))
    return out[0], out[1]


def _interp_rows(region: np.ndarray, mask: np.ndarray) -> None:
    """OpenCV yokken: maskeli parçaları satır boyunca komşu piksellerden doğrusal doldurur."""
    h, w = mask.shape
    for y in range(h):
        row = mask[y].astype(bool)
        if not row.any():
            continue
        xs = np.flatnonzero(~row)
        if len(xs) == 0:
            continue
        for c in range(3):
            region[y, :, c] = np.interp(np.arange(w), xs, region[y, xs, c]).astype(region.dtype)


def _keep_structure(img: np.ndarray, mask: np.ndarray, area: tuple[int, int, int, int],
                    box: Box, ink: tuple[int, int, int], bg: tuple[int, int, int]) -> np.ndarray:
    """Metin kutusunun dışına uzanan ince çizgi/ok/tablo kenarlığını silme maskesinden çıkarır.

    Kutuyu çevreleyen genişletilmiş alanda mürekkep bileşenleri bulunur; kutudan en az yarım
    satır yüksekliği taşan ve ince (kalınlığı satır yüksekliğinin ≤ %35'i) bileşenler yapıdır
    (çizgi, ok gövdesi, hücre kenarlığı) ve piksellerine dokunulmaz.
    """
    if cv2 is None:
        return mask
    h, w = img.shape[:2]
    lh = max(box[3] - box[1], 1.0)
    ext = int(round(2 * lh))
    x0, y0, x1, y1 = area
    ex0, ey0, ex1, ey1 = max(0, x0 - ext), max(0, y0 - ext), min(w, x1 + ext), min(h, y1 + ext)
    big = ink_mask(np.ascontiguousarray(img[ey0:ey1, ex0:ex1]), ink, bg)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(big, connectivity=8)
    slack = 0.5 * lh
    keep = np.zeros(n, dtype=bool)
    for i in range(1, n):
        cx, cy, cw, ch = (int(v) for v in stats[i, :4])
        gx0, gy0, gx1, gy1 = cx + ex0, cy + ey0, cx + cw + ex0, cy + ch + ey0
        beyond = (gx0 < box[0] - slack or gy0 < box[1] - slack
                  or gx1 > box[2] + slack or gy1 > box[3] + slack)
        if beyond and min(cw, ch) <= 0.35 * lh:
            keep[i] = True
    if not keep.any():
        return mask
    structure = keep[labels][y0 - ey0:y1 - ey0, x0 - ex0:x1 - ex0]
    return np.where(structure, 0, mask).astype(mask.dtype)


def _satellites(img: np.ndarray, area: tuple[int, int, int, int], box: Box,
                ink: tuple[int, int, int], bg: tuple[int, int, int]) -> np.ndarray:
    """Metin kutusunun hemen yanında kalan küçük alt/üst simge kırıntıları (OCR kutusu dışında).

    Bileşen küçük (satır yüksekliğinin ≤ %65'i, genişliği ≤ 1 katı), kutuya yatayda ≤ 0,3 satır
    yüksekliği yakın ve dikeyde kutunun üst/alt komşuluğunda ise silme maskesine alınır. Daha uzak
    (yan sütun) ya da büyük içerik değişmez.
    """
    h, w = img.shape[:2]
    out = np.zeros((area[3] - area[1], area[2] - area[0]), dtype=bool)
    if cv2 is None:
        return out
    lh = max(box[3] - box[1], 1.0)
    ext = int(round(lh))
    x0, y0, x1, y1 = area
    ex0, ey0, ex1, ey1 = max(0, x0 - ext), max(0, y0 - ext), min(w, x1 + ext), min(h, y1 + ext)
    big = ink_mask(np.ascontiguousarray(img[ey0:ey1, ex0:ex1]), ink, bg)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(big, connectivity=8)
    pick = np.zeros(n, dtype=bool)
    for i in range(1, n):
        cx, cy, cw, ch = (int(v) for v in stats[i, :4])
        gx0, gy0, gx1, gy1 = cx + ex0, cy + ey0, cx + cw + ex0, cy + ch + ey0
        inside = gx0 >= box[0] and gx1 <= box[2] and gy0 >= box[1] and gy1 <= box[3]
        if inside or ch > 0.65 * lh or cw > lh:
            continue
        gap = max(box[0] - gx1, gx0 - box[2], 0.0)
        mid = (gy0 + gy1) / 2
        if gap <= 0.3 * lh and box[1] - 0.3 * lh <= mid <= box[3] + 0.5 * lh:
            pick[i] = True
    if not pick.any():
        return out
    return pick[labels][y0 - ey0:y1 - ey0, x0 - ex0:x1 - ex0]


def erase(img: np.ndarray, box: Box, bg: Background, ink: tuple[int, int, int],
          satellites: bool = False) -> None:
    """Kutudaki özgün metin piksellerini siler (`img` yerinde değişir).

    Düz arka plan: metin pikselleri kenar rengiyle doldurulur. Dokulu: Telea onarımı.
    Mürekkebe benzemeyen pikseller (fotoğraf, ok, çizgi) hiçbir durumda değişmez.
    """
    h, w = img.shape[:2]
    x0, y0, x1, y1 = _clip(box, w, h, pad_for(box))
    if x1 <= x0 or y1 <= y0:
        return
    core = (x0, y0, x1, y1)
    if satellites:  # kırıntılar kutunun biraz dışındadır: silme alanı genişler, ana maske çekirdekte kalır
        ex = int(round(0.4 * max(box[3] - box[1], 1.0)))
        x0, y0, x1, y1 = _clip(box, w, h, pad_for(box) + ex)
    region = np.ascontiguousarray(img[y0:y1, x0:x1])
    mask = np.zeros(region.shape[:2], dtype=np.uint8)
    cx0, cy0, cx1, cy1 = core
    sub = np.ascontiguousarray(img[cy0:cy1, cx0:cx1])
    base = ink_mask(sub, ink, bg.color, loose=satellites)
    if base.any():
        base = _keep_structure(img, base, core, box, ink, bg.color)
    mask[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] = base
    if satellites:
        mask = np.maximum(mask, _satellites(img, (x0, y0, x1, y1), box, ink, bg.color).astype(mask.dtype))
    if not mask.any():
        return
    if bg.flat:
        region[mask.astype(bool)] = np.array(bg.color, dtype=img.dtype)
    elif cv2 is not None:
        region = cv2.inpaint(region, mask, 3, cv2.INPAINT_TELEA)
    else:
        _interp_rows(region, mask)
    img[y0:y1, x0:x1] = region


# --------------------------------------------------------------------------- yazı basma


@dataclass
class TextPlan:
    lines: list[str]
    size_px: float
    xs: list[float]
    baselines: list[float]
    box: Box
    font: ImageFont.FreeTypeFont
    ascent: float


def _wrap(text: str, font: ImageFont.FreeTypeFont, width: float) -> list[str] | None:
    words = text.split()
    if not words:
        return None
    lines: list[str] = []
    cur = ""
    for wd in words:
        trial = f"{cur} {wd}".strip()
        if font.getlength(trial) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = wd
    lines.append(cur)
    if any(font.getlength(ln) > width for ln in lines):
        return None
    return lines


def plan_text(text: str, line_boxes: list[Box], align: str, font_path: Path, img_size: tuple[int, int],
              settings: MediaSettings | None = None, *, ink_h: float | None = None,
              free: Callable[[Box], bool] | None = None,
              base_px: float | None = None, cjk: bool = False) -> TextPlan | None:
    """Metni özgün kutuya sığdırır; sığmazsa None (özgün görsel korunur).

    `ink_h`: özgün metnin gerçek harf yüksekliği (px) → yazı boyutu buradan kestirilir.
    `base_px`: verilirse başlangıç punto (px) budur (tablo: tüm hücreler ortak punto).
    `free(box)`: yeni metnin kapladığı alan boş mu (ok/çizgi/fotoğraf üstüne binmesin).
    `cjk`: özgün metin CJK; Türkçe karşılık 2–4× uzundur → tam genişlikli CJK harf yüksekliğine
    göre punto (ink/0.95), 2 ek satıra sarma ve daha geniş dikey pay (komşu çizgiyi `free` korur).
    """
    s = settings or MediaSettings()
    text = " ".join(text.split())
    if not text or not line_boxes:
        return None
    iw, ih = img_size
    x0 = min(b[0] for b in line_boxes)
    y0 = min(b[1] for b in line_boxes)
    x1 = max(b[2] for b in line_boxes)
    y1 = max(b[3] for b in line_boxes)
    n_orig = len(line_boxes)
    line_h = sum(b[3] - b[1] for b in line_boxes) / n_orig
    base = line_h / 1.3
    if ink_h:
        base = min(max(ink_h / (0.95 if cjk else 0.78), base), line_h / 1.05)
    if base_px:
        base = base_px
    avail_w = (x1 - x0) * (1 + s.max_grow)
    if align == "center":
        cx = (x0 + x1) / 2
        avail_w = min(avail_w, 2 * min(cx, iw - cx) - 2)
        left = cx - avail_w / 2
    elif align == "right":
        avail_w = min(avail_w, x1 - 1)
        left = x1 - avail_w
    else:
        left = x0
        avail_w = min(avail_w, iw - x0 - 1)
    if avail_w < 8:
        return None
    floor = max(6.0 if cjk else 7.0, base * s.min_scale)
    size = base
    widths_try = (1.0, 0.8, 0.65, 0.5, 0.4) if cjk else (1.0,)  # CJK: dar kutuda özgün genişliğe kadar sarma denenir
    while size >= floor - 1e-6:
        font = ImageFont.truetype(str(font_path), size=max(1, round(size * 4)) / 4)
        asc, desc = font.getmetrics()
        lh = (asc + desc) * 1.05
        for wfac in widths_try:
            aw = avail_w * wfac
            lft = (x0 + x1) / 2 - aw / 2 if align == "center" else x1 - aw if align == "right" else left
            lines = _wrap(text, font, aw)
            if lines is None:
                continue
            extra = 2 if cjk else 1
            extra_ok = len(lines) <= n_orig or (len(lines) <= n_orig + extra and size <= 0.85 * base)
            total = lh * len(lines)
            if total > ih or not (extra_ok and total <= max((y1 - y0) * (2.6 if cjk else 1.7), lh * 1.3) + 2):
                continue
            cy = (y0 + y1) / 2
            tops = [cy - total / 2]
            if cjk and len(lines) > n_orig:  # fazladan satır: özgün kutunun üstüne/altına hizalı da dene
                tops += [y0, y1 - total]
            for top0 in tops:
                top = min(max(0.0, top0), max(0.0, ih - total))
                xs, bls, widths = [], [], []
                for k, ln in enumerate(lines):
                    wd = font.getlength(ln)
                    widths.append(wd)
                    xs.append(lft + (aw - wd) / 2 if align == "center" else lft + aw - wd
                              if align == "right" else lft)
                    bls.append(top + k * lh + asc)
                box = (min(xs), top, max(x + w for x, w in zip(xs, widths, strict=True)), top + total)
                if free is None or free(box):
                    return TextPlan(lines, size, xs, bls, box, font, asc)
        size -= 0.5
    return None


def draw_text(pil: Image.Image, plan: TextPlan, ink: tuple[int, int, int],
              bg: tuple[int, int, int]) -> None:
    if sum(abs(a - b) for a, b in zip(ink, bg, strict=True)) < 150:  # silinen renkle okunmaz
        ink = (0, 0, 0) if sum(bg) > 380 else (255, 255, 255)
    d = ImageDraw.Draw(pil)
    for ln, x, y in zip(plan.lines, plan.xs, plan.baselines, strict=True):
        d.text((x, y), ln, font=plan.font, fill=ink, anchor="ls")
