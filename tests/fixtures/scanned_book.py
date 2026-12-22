"""Sentetik taranmış kitap: vektör sayfa çizilir, görüntüye çevrilir (0 gömülü metin).

Sayfa 0 (taranmış, krem kâğıt): üst bilgi + sayfa no, tam genişlik başlık, iki sütun gövde,
sol sütunda devre şeması (figure) + altyazı, sağ sütunda kesirli denklem (isolate_formula).
Sayfa 1 (taranmış, beyaz): tek sütun iki paragraf.
Sayfa 2 (vektör): normal metin → PyMuPDF hattında kalmalı.
Sayfa 3 (MIXED): tam sayfa görüntü + görünmez (render mode 3) OCR metin katmanı.

Testler gerçek model yerine `FakeDetector` (bilinen bölgeler) ve `FakeOcrEngine` (vektör
sayfadan okunan bilinen satırlar) kullanır.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf

from techbook_tr.ingestion.base import DetectedRegion
from techbook_tr.ingestion.ocr_backend import RawOcrLine
from techbook_tr.schemas import BBox

W, H = 504.0, 696.0
CREAM = (0.97, 0.94, 0.86)
SCAN_DPI = 150

HEADER = "CAPACITORS AND AC CIRCUITS"
TITLE = "2.4 RC circuits: charge and discharge over time"
LEFT = [
    "Circuits whose voltages vary from moment to moment can be studied with two",
    "approaches. One plots the voltage against time, while the other one plots the",
    "amplitude against signal frequency. Each view is useful for some tasks.",
]
LEFT2 = [
    "This section looks at how a capacitor circuit behaves over time, using the",
    "simple circuit shown in the figure below the paragraph.",
]
RIGHT = [
    "The product of resistance and capacitance is called the time constant of the",
    "circuit. For resistance in ohms and capacitance in farads the product is in seconds.",
]
RIGHT2 = [
    "This is a differential equation, and its solution is an exponential decay.",
]
CAPTION = "Figure 2.7. Discharge waveform of the capacitor."
SINGLE = [
    "Capacitors are used in timing circuits, filters and power supplies. The time",
    "constant tells how fast the capacitor charges through the resistor.",
]
SINGLE2 = [
    "A capacitor stores energy in its electric field, unlike a resistor which",
    "turns the energy into heat.",
]


@dataclass
class ScannedPageTruth:
    regions: list[DetectedRegion] = field(default_factory=list)
    lines: list[tuple[BBox, str]] = field(default_factory=list)  # pt


@dataclass
class ScannedManifest:
    path: Path
    truth: dict[int, ScannedPageTruth]
    figure: BBox
    formula: BBox
    paper: tuple[float, float, float] = CREAM


def _write(page: pymupdf.Page, x: float, y: float, lines: list[str], size: float = 8.0,
           font: str = "tiro", width: float = 200) -> BBox:
    """Satırları basar; kapladığı kutuyu döndürür (taban çizgisi aralığı 1.25 em)."""
    for i, t in enumerate(lines):
        page.insert_text((x, y + i * size * 1.25), t, fontsize=size, fontname=font)
    top = y - size * 0.9
    return BBox(x0=x - 1, y0=top, x1=x + width, y1=y + (len(lines) - 1) * size * 1.25 + size * 0.35)


def _vector_page_0(doc: pymupdf.Document) -> tuple[ScannedPageTruth, BBox, BBox]:
    p = doc.new_page(width=W, height=H)
    p.draw_rect(p.rect, color=None, fill=CREAM)
    t = ScannedPageTruth()
    reg = t.regions.append
    reg(DetectedRegion("abandon", _write(p, 40, 40, [HEADER], 7, width=130), 0.9))
    reg(DetectedRegion("abandon", _write(p, 450, 40, ["23"], 8, width=12), 0.9))
    reg(DetectedRegion("title", _write(p, 40, 80, [TITLE], 13, "hebo", 330), 0.95))
    reg(DetectedRegion("plain text", _write(p, 40, 120, LEFT, 6.5, width=200), 0.95))
    reg(DetectedRegion("plain text", _write(p, 40, 160, LEFT2, 6.5, width=200), 0.95))
    # devre şeması: direnç zikzakı + kondansatör + çerçeve (vektör, sonra piksel olur)
    fig = BBox(x0=60, y0=190, x1=220, y1=300)
    sh = p.new_shape()
    sh.draw_rect(pymupdf.Rect(70, 200, 210, 290))
    pts = [(90, 245)] + [(95 + 6 * i, 235 if i % 2 else 255) for i in range(8)] + [(145, 245)]
    sh.draw_polyline(pts)
    sh.draw_line((170, 225), (170, 265))
    sh.draw_line((178, 225), (178, 265))
    sh.draw_circle((120, 210), 6)
    sh.finish(color=(0, 0, 0), width=1.2)
    sh.commit()
    p.insert_text((150, 280), "R1", fontsize=7)  # şekil etiketi: şeklin parçası
    reg(DetectedRegion("figure", fig, 0.9))
    reg(DetectedRegion("plain text", BBox(x0=150, y0=273, x1=165, y1=282), 0.5))  # şekil içi
    reg(DetectedRegion("figure_caption", _write(p, 40, 315, [CAPTION], 6.5, width=200), 0.9))
    reg(DetectedRegion("plain text", _write(p, 262, 120, RIGHT, 6.5, width=210), 0.95))
    # kesirli denklem
    p.insert_text((300, 180), "dV", fontsize=9, fontname="tiit")
    p.draw_line((296, 184), (318, 184), color=(0, 0, 0), width=0.8)
    p.insert_text((300, 194), "dt", fontsize=9, fontname="tiit")
    p.insert_text((322, 188), "= - V / RC", fontsize=9, fontname="tiit")
    formula = BBox(x0=292, y0=170, x1=380, y1=198)
    reg(DetectedRegion("isolate_formula", formula, 0.9))
    reg(DetectedRegion("plain text", _write(p, 262, 215, RIGHT2, 6.5, width=210), 0.95))
    return t, fig, formula


def _vector_page_1(doc: pymupdf.Document) -> ScannedPageTruth:
    p = doc.new_page(width=W, height=H)
    t = ScannedPageTruth()
    t.regions.append(DetectedRegion("plain text", _write(p, 60, 100, SINGLE, 8, width=380), 0.95))
    t.regions.append(DetectedRegion("plain text", _write(p, 60, 140, SINGLE2, 8, width=380), 0.95))
    return t


def _truth_lines(page: pymupdf.Page) -> list[tuple[BBox, str]]:
    out = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            text = "".join(s["text"] for s in ln["spans"]).strip()
            if text:
                out.append((BBox.from_tuple(ln["bbox"]), text))
    return out


def build_scanned_pdf(path: Path) -> ScannedManifest:
    vec = pymupdf.open()
    t0, fig, formula = _vector_page_0(vec)
    t1 = _vector_page_1(vec)
    t0.lines, t1.lines = _truth_lines(vec[0]), _truth_lines(vec[1])

    doc = pymupdf.open()
    for i in range(2):
        pix = vec[i].get_pixmap(dpi=SCAN_DPI, alpha=False)
        doc.new_page(width=W, height=H).insert_image(pymupdf.Rect(0, 0, W, H), pixmap=pix)
    vp = doc.new_page(width=W, height=H)
    vp.insert_text((60, 100), "This vector page has a real text layer and stays vector.",
                   fontsize=10)
    mp = doc.new_page(width=W, height=H)
    mp.insert_image(pymupdf.Rect(0, 0, W, H), pixmap=vec[1].get_pixmap(dpi=SCAN_DPI, alpha=False))
    for bb, text in t1.lines:
        mp.insert_text((bb.x0, bb.y1 - 2), text, fontsize=8, render_mode=3)  # görünmez katman
    t3 = ScannedPageTruth(regions=list(t1.regions), lines=list(t1.lines))
    doc.save(path)
    return ScannedManifest(path=path, truth={0: t0, 1: t1, 3: t3}, figure=fig, formula=formula)


class FakeDetector:
    """Sayfa boyutuna göre değil, çağrı sırasına göre bilinen bölgeleri döndürür."""

    def __init__(self, per_call: list[list[DetectedRegion]]) -> None:
        self.per_call = per_call
        self.calls = 0
        self.released = 0

    def detect(self, page_png: bytes, page_size: tuple[float, float]) -> list[DetectedRegion]:
        regions = self.per_call[self.calls % len(self.per_call)]
        self.calls += 1
        return list(regions)

    def release(self) -> None:
        self.released += 1


class FakeOcrEngine:
    """Kırpığa düşen bilinen satırları (sayfa → piksel) döndürür; DBNet gibi kutuyu biraz büyütür."""

    def __init__(self, per_call_lines: list[list[tuple[BBox, str]]], dpi: int = 300,
                 low_score_words: tuple[str, ...] = (), detector: FakeDetector | None = None
                 ) -> None:
        self.per_page = per_call_lines
        self.dpi = dpi
        self.detector = detector  # sayfa sırası dedektörün çağrı sayısından
        self.released = 0
        self.low = low_score_words
        self.calls = 0

    def recognize(self, image: np.ndarray, *, offset_px: tuple[int, int] = (0, 0)
                  ) -> list[RawOcrLine]:
        self.calls += 1
        k = self.dpi / 72.0
        ox, oy = offset_px
        h, w = image.shape[:2]
        out = []
        page = max(self.detector.calls - 1, 0) if self.detector else 0
        for bb, text in self.per_page[page % len(self.per_page)]:
            cx, cy = bb.center[0] * k - ox, bb.center[1] * k - oy
            if 0 <= cx < w and 0 <= cy < h:
                pad = 0.1 * bb.height * k
                box = (max(0.0, bb.x0 * k - ox - pad), max(0.0, bb.y0 * k - oy - pad),
                       min(w, bb.x1 * k - ox + pad), min(h, bb.y1 * k - oy + pad))
                x0, y0, x1, y1 = (int(v) for v in box)
                if image[y0:y1 + 1, x0:x1 + 1].min() > 200:
                    continue  # bu alanda mürekkep yok (ör. maskelenmiş bölge): gerçek motor da görmez
                score = 0.3 if any(t in text for t in self.low) else 0.97
                out.append(RawOcrLine(box, text, score))
        return out

    def release(self) -> None:
        self.released += 1
