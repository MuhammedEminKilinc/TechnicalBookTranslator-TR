"""Tablo hücresi çevirisi için sentetik PDF (Faz 2 Adım 5).

Sayfa 1: koyu dolgulu (beyaz yazılı) başlık satırlı vektörel teknik tablo.
  Sütunlar: Component | Part No. | Rating | Description
  - "Part No." (1N4002, A1 ...) ve "Rating" (1A @ 100V, ±0.05, 2½) sütunları çevrilmez
  - "Component" ve "Description" hücreleri çevrilir; Description iki satıra sarar,
    "Rating" sütunu sağa, "Description" sola yaslıdır; çift satırlar açık gri dolguludur
  - tablo altında normal bir paragraf
Sayfa 2: 90° döndürülmüş (dikey metinli) tablo: hiçbir hücresi çevrilmez.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from reportlab.lib.colors import HexColor, black, white
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen.canvas import Canvas

PAGE_W, PAGE_H = letter
TX, TY = 54.0, 120.0  # tablonun sol üstü (üstten ölçülür)
COL_W = [90.0, 70.0, 70.0, 250.0]
ROW_H = [22.0, 26.0, 26.0, 26.0, 26.0]
HEADER = ["Component", "Part No.", "Rating", "Description"]
ROWS = [
    ["Rectifier diode", "1N4002", "1A @ 100V", "General purpose diode used in the power supply"],
    ["Resistor", "R1", "±0.05", "Limits the current through the LED"],
    ["Capacitor", "C4", "2½", "Filters the supply voltage"],
    ["Heater", "H1", "0.35–0.39", "Protects the motor against overload"],
]
FILL_HEADER = HexColor("#1F3A5F")
FILL_ALT = HexColor("#E6E6E6")


@dataclass
class TableManifest:
    path: Path
    page_count: int = 2
    header: list[str] = field(default_factory=lambda: list(HEADER))
    rows: list[list[str]] = field(default_factory=lambda: [list(r) for r in ROWS])
    col_x: list[float] = field(default_factory=lambda: [TX + sum(COL_W[:i]) for i in range(5)])
    paragraph: str = "The table above lists the components of the power supply."


def _draw_table(c: Canvas, x: float, y_top: float, rows: list[list[str]]) -> None:
    n_cols = len(COL_W)
    y = y_top
    for r, h in enumerate(ROW_H):
        x0 = x
        for k in range(n_cols):
            c.setFillColor(FILL_HEADER if r == 0 else (FILL_ALT if r % 2 == 0 else white))
            c.setStrokeColor(black)
            c.setLineWidth(0.6)
            c.rect(x0, y - h, COL_W[k], h, fill=1, stroke=1)
            c.setFillColor(white if r == 0 else black)
            text = rows[r][k]
            if k == 3 and r > 0 and len(text) > 34:
                cut = text.rfind(" ", 0, 34)
                lines = [text[:cut], text[cut + 1:]]
            else:
                lines = [text]
            font = "Helvetica-Bold" if r == 0 else "Helvetica"
            c.setFont(font, 8)
            for n, ln in enumerate(lines):
                base = y - h / 2 - 3 + (len(lines) - 1) * 4 - n * 9
                if k == 2 and r > 0:
                    c.drawRightString(x0 + COL_W[k] - 4, base, ln)
                else:
                    c.drawString(x0 + 4, base, ln)
            x0 += COL_W[k]
        y -= h


def build_table_pdf(path: Path) -> TableManifest:
    c = Canvas(str(path), pagesize=letter)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(TX, PAGE_H - 70, "Power supply components")
    _draw_table(c, TX, PAGE_H - TY, [HEADER, *ROWS])
    c.setFillColor(black)
    c.setFont("Times-Roman", 10)
    c.drawString(TX, PAGE_H - TY - sum(ROW_H) - 24, TableManifest(path).paragraph)
    c.showPage()
    # Sayfa 2: 90° döndürülmüş tablo
    c.saveState()
    c.translate(PAGE_W - 80, 80)
    c.rotate(90)
    _draw_table(c, 0, 0, [HEADER, *ROWS])
    c.restoreState()
    c.showPage()
    c.save()
    return TableManifest(path)
