"""Sentetik taranmış PDF: tam sayfa raster içinde şekil ve tablo kırpıkları (v1.2.0 medya çevirisi).

Sayfa 0 (taranmış): `figure` bölgesinde devre şeması (çizgiler + etiketler), altında `table`
bölgesinde dik tablo. Sayfa 1 (taranmış): tablo 90° döndürülmüş basılmıştır (metin dikey akar).
Tüm kutular 25 px'in katıdır: 300 dpi ızgarasında 6 pt'e oturur, kırpık = tuval alt dizisi.

`ScanMediaOcr` gerçek OCR yerine bilinen satırları, kırpığın içeriği beklenen (doğru yönde)
tuvale eşitse döndürür; yanlış yönde okunan kırpık boş döner (gerçek motorun dönük metinde
başarısızlığını taklit eder).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from techbook_tr.ingestion.base import DetectedRegion
from techbook_tr.ingestion.ocr_backend import RawOcrLine
from techbook_tr.schemas import BBox
from tests.fixtures.media_book import FONT

DPI = 300
PX = DPI / 72.0
PAGE_W_PX, PAGE_H_PX = 2100, 2900
W, H = PAGE_W_PX / PX, PAGE_H_PX / PX

FigBox = tuple[int, int, int, int]

#: Şekil bölgesi (px, sayfa 0) ve içindeki etiketler: (metin, kutu px, çevrilmeli mi)
FIG_REGION: FigBox = (300, 300, 1500, 1100)
FIG_LABELS: list[tuple[str, FigBox, bool]] = [
    ("Brush holders", (400, 380, 760, 440), True),
    ("Graphite carbon brush", (400, 620, 960, 680), True),
    ("Plate spring", (1050, 900, 1350, 960), True),
    ("R1", (400, 800, 470, 850), False),
    ("Tr1", (600, 800, 700, 850), False),
    ("(a)", (1000, 380, 1100, 430), False),
    ("12 V", (800, 800, 920, 850), False),
]
#: Tablo bölgesi (px) ve hücreleri: (metin, kutu px (tablo tuvalinde), çevrilmeli mi)
TABLE_SIZE = (1300, 700)
TABLE_CELLS: list[tuple[str, FigBox, bool]] = [
    ("Torque constant", (30, 60, 450, 120), True),
    ("0.098 07", (550, 60, 800, 120), False),
    ("UGJMED-10M", (900, 60, 1250, 120), False),
    ("Inertia", (30, 260, 250, 320), True),
    ("10^-6 kg m^2", (550, 260, 900, 320), False),
    ("Classes of insulation", (30, 460, 650, 520), True),
    ("4500", (900, 460, 1100, 520), False),
]
TABLE_AT = (300, 1400)  # sayfa 0'daki sol-üst (px)
ROT_TABLE_AT = (400, 500)  # sayfa 1'deki sol-üst (px; döndürülmüş boyutla)


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT), size)


def _tight(labels: list[tuple[str, FigBox, bool]]) -> list[tuple[str, FigBox, bool]]:
    """Kutu genişliğini yazının gerçek genişliğine sıkılaştırır (OCR kutusu gibi)."""
    out = []
    for text, (x0, y0, x1, y1), tr in labels:
        width = int(_font(int((y1 - y0) * 0.72)).getlength(text)) + 8
        out.append((text, (x0, y0, x0 + width, y1), tr))
    return out


FIG_LABELS = _tight(FIG_LABELS)
TABLE_CELLS = _tight(TABLE_CELLS)


def draw_labels(img: Image.Image, labels: list[tuple[str, FigBox, bool]], origin: tuple[int, int]
                = (0, 0)) -> None:
    d = ImageDraw.Draw(img)
    for text, (x0, y0, x1, y1), _ in labels:
        d.text((x0 + origin[0], y0 + origin[1]), text, font=_font(int((y1 - y0) * 0.72)),
               fill=(15, 15, 15))


def figure_canvas() -> np.ndarray:
    """Şekil kırpığı: devre çizgileri + etiketler (kırpık boyutunda)."""
    x0, y0, x1, y1 = FIG_REGION
    img = Image.new("RGB", (x1 - x0, y1 - y0), (250, 246, 232))
    d = ImageDraw.Draw(img)
    d.rectangle((20, 20, x1 - x0 - 20, y1 - y0 - 20), outline=(0, 0, 0), width=4)
    d.line((60, 400, 1140, 400), fill=(0, 0, 0), width=5)  # gövde hattı
    d.line((660, 340, 660, 600), fill=(0, 0, 0), width=5)  # etiket ile ok arası çizgi
    draw_labels(img, [(t, (a - x0, b - y0, c - x0, e - y0), tr) for t, (a, b, c, e), tr in
                      FIG_LABELS])
    return np.asarray(img).copy()


def table_canvas() -> np.ndarray:
    tw, th = TABLE_SIZE
    img = Image.new("RGB", (tw, th), (250, 246, 232))
    d = ImageDraw.Draw(img)
    for y in (0, 200, 400, th - 3):
        d.line((0, y, tw, y), fill=(0, 0, 0), width=4)
    for x in (0, 500, 850, tw - 3):
        d.line((x, 0, x, th), fill=(0, 0, 0), width=4)
    draw_labels(img, TABLE_CELLS)
    return np.asarray(img).copy()


@dataclass
class ScanMediaManifest:
    path: Path
    regions: dict[int, list[DetectedRegion]]
    figure_rect_px: FigBox
    table_rect_px: dict[int, FigBox]  # sayfa → tablo kutusu (sayfa pikseli)
    figure: np.ndarray
    table: np.ndarray
    page_canvases: dict[int, np.ndarray] = field(default_factory=dict)


def _pt(box: FigBox) -> BBox:
    return BBox(x0=box[0] / PX, y0=box[1] / PX, x1=box[2] / PX, y1=box[3] / PX)


def build_scan_media_pdf(path: Path) -> ScanMediaManifest:
    fig, table = figure_canvas(), table_canvas()
    paper = (250, 246, 232)
    p0 = np.full((PAGE_H_PX, PAGE_W_PX, 3), paper, dtype=np.uint8)
    fx0, fy0, fx1, fy1 = FIG_REGION
    p0[fy0:fy1, fx0:fx1] = fig
    tx, ty = TABLE_AT
    th, tw = table.shape[:2]
    p0[ty:ty + th, tx:tx + tw] = table
    rot = np.ascontiguousarray(np.rot90(table, 3))  # saat yönünde 90°: metin yukarıdan aşağı
    p1 = np.full((PAGE_H_PX, PAGE_W_PX, 3), paper, dtype=np.uint8)
    rx, ry = ROT_TABLE_AT
    p1[ry:ry + rot.shape[0], rx:rx + rot.shape[1]] = rot
    doc = pymupdf.open()
    for arr in (p0, p1):
        pix = pymupdf.Pixmap(pymupdf.csRGB, PAGE_W_PX, PAGE_H_PX, arr.tobytes(), False)
        doc.new_page(width=W, height=H).insert_image(pymupdf.Rect(0, 0, W, H), pixmap=pix)
    doc.save(path)
    t0 = (tx, ty, tx + tw, ty + th)
    t1 = (rx, ry, rx + rot.shape[1], ry + rot.shape[0])
    regions = {0: [DetectedRegion("figure", _pt(FIG_REGION), 0.95),
                   DetectedRegion("table", _pt(t0), 0.95)],
               1: [DetectedRegion("table", _pt(t1), 0.95)]}
    return ScanMediaManifest(path, regions, FIG_REGION, {0: t0, 1: t1}, fig, table,
                             {0: p0, 1: p1})


class ScanMediaOcr:
    """Kırpık beklenen tuvale eşitse bilinen satırları döndürür (yanlış yönde boş)."""

    def __init__(self, m: ScanMediaManifest, low: tuple[str, ...] = ()) -> None:
        fx, fy = FIG_REGION[0], FIG_REGION[1]
        fig_lines = [(t, (b[0] - fx, b[1] - fy, b[2] - fx, b[3] - fy)) for t, b, _ in FIG_LABELS]
        self.known = [(m.figure, fig_lines), (m.table, [(t, b) for t, b, _ in TABLE_CELLS])]
        self.low = low
        self.calls = 0
        self.released = 0

    def recognize(self, image: np.ndarray, *, offset_px: tuple[int, int] = (0, 0)
                  ) -> list[RawOcrLine]:
        self.calls += 1
        for canvas, lines in self.known:
            if image.shape == canvas.shape and np.abs(
                    image.astype(np.int16) - canvas.astype(np.int16)).mean() < 4:
                return [RawOcrLine(tuple(float(v) for v in b),  # type: ignore[arg-type]
                                   t, 0.4 if t in self.low else 0.97) for t, b in lines]
        return []

    def release(self) -> None:
        self.released += 1
