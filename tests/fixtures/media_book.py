"""Sentetik PDF: metin sayfası + gömülü PNG diyagram (çevrilecek ve korunacak etiketler).

Sayfa 0: gövde paragrafı + gömülü diyagram (düz beyaz arka plan).
Sayfa 1: gömülü diyagram, dokulu (degrade + gürültü) arka planlı.
Sayfa 2: tam sayfa "tarama" görseli (SCANNED benzeri; dokunulmamalı).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from techbook_tr.ingestion.ocr_backend import RawOcrLine

FONT = Path(__file__).parents[2] / "assets" / "fonts" / "NotoSans-Regular.ttf"
IMG_W, IMG_H = 800, 480
W, H = 595.0, 842.0

#: (metin, kutu px, çevrilmeli mi)
LABELS: list[tuple[str, tuple[int, int, int, int], bool]] = [
    ("COOLING FAN", (60, 60, 300, 100), True),
    ("POWER SUPPLY", (60, 200, 330, 240), True),
    ("INPUT SIGNAL", (480, 60, 740, 100), True),
    ("R1", (60, 340, 110, 372), False),
    ("VCC", (200, 340, 270, 372), False),
    ("12V", (330, 340, 400, 372), False),
    ("CARBON BRUSH", (450, 300, 680, 340), True),
    ("SIDE VIEW", (700, 120, 740, 400), False),  # dikey yazı kutusu
    ("© ACME 2014", (480, 430, 700, 462), False),
]


@dataclass
class MediaManifest:
    path: Path
    labels: list[tuple[str, tuple[int, int, int, int], bool]]
    image_size: tuple[int, int] = (IMG_W, IMG_H)


def make_diagram(textured: bool = False) -> Image.Image:
    rng = np.random.default_rng(7)
    if textured:
        grad = np.linspace(170, 235, IMG_W)[None, :, None].repeat(IMG_H, 0).repeat(3, 2)
        noise = rng.normal(0, 7, (IMG_H, IMG_W, 3))
        arr = np.clip(grad + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
    else:
        img = Image.new("RGB", (IMG_W, IMG_H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(FONT), 30)
    small = ImageFont.truetype(str(FONT), 26)
    d.rectangle((40, 40, 760, 440), outline=(30, 30, 30), width=3)
    d.line((320, 80, 460, 80), fill=(20, 20, 150), width=3)  # devre çizgisi
    d.line((320, 220, 460, 220), fill=(20, 20, 150), width=3)
    for text, box, _ in LABELS:
        x0, y0, _x1, _y1 = box
        if text == "SIDE VIEW":
            tile = Image.new("RGBA", (260, 40), (0, 0, 0, 0))
            ImageDraw.Draw(tile).text((4, 2), text, font=small, fill=(0, 0, 0, 255))
            img.paste(tile.rotate(90, expand=True), (x0, y0), tile.rotate(90, expand=True))
        else:
            d.text((x0 + 4, y0 + 2), text, font=font if len(text) > 4 else small, fill=(15, 15, 15))
    return img


def build_media_pdf(path: Path) -> MediaManifest:
    doc = pymupdf.open()
    p0 = doc.new_page(width=W, height=H)
    p0.insert_text((72, 90), "Cooling and power are described in the figure below.", fontsize=11)
    diag = make_diagram()
    p0.insert_image(pymupdf.Rect(72, 120, 72 + 400, 120 + 240), stream=_png(diag))
    p0.insert_text((72, 390), "FIGURE 1-1 Motor block diagram.", fontsize=9)
    p1 = doc.new_page(width=W, height=H)
    p1.insert_text((72, 90), "A textured background version.", fontsize=11)
    p1.insert_image(pymupdf.Rect(72, 120, 472, 360), stream=_png(make_diagram(textured=True)))
    p2 = doc.new_page(width=W, height=H)
    p2.insert_image(pymupdf.Rect(0, 0, W, H), stream=_png(make_diagram().resize((1200, 1600))))
    doc.save(path)
    return MediaManifest(path=path, labels=LABELS)


def _png(img: Image.Image) -> bytes:
    import io

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeMediaOcr:
    """Bilinen etiketleri, OCR için büyütülmüş görüntüde (ölçekli) döndürür."""

    def __init__(self, low: tuple[str, ...] = (), scale_hint: float | None = None) -> None:
        self.low = low
        self.calls = 0
        self.released = 0

    def recognize(self, image: np.ndarray, *, offset_px: tuple[int, int] = (0, 0)
                  ) -> list[RawOcrLine]:
        self.calls += 1
        w = image.shape[1]
        k = w / IMG_W
        out = []
        for text, (x0, y0, x1, y1), _ in LABELS:
            score = 0.4 if text in self.low else 0.97
            out.append(RawOcrLine((x0 * k, y0 * k, x1 * k, y1 * k), text, score))
        return out

    def release(self) -> None:
        self.released += 1
