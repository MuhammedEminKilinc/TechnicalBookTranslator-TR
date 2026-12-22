"""Sentetik test kitabı üreticisi.

Teknik kitaplarda sık görülen yerleşim zorluklarını içeriği bilinen
sayfalarda taklit eder ve doğrulama için bir `SampleManifest` döndürür:

Sayfa 1
  - Koyu üst şerit: beyaz, harf aralıklı "U N I T 1" + aynı şeritte siyah sayfa numarası
  - Başlık, iki sütunlu gövde metni, satır içi italik
  - Sözel formül: "Torque = Force × Radius" (kelimeler italik, semboller Symbol fontunda)
  - Sembolik (display) formül: "P = V × I"
  - Monospace kod bloğu
  - 4.5 pt telif satırı + sol kenarda dikey telif yazısı
Sayfa 2
  - Vektörel devre şeması + klemens kodları (A1, A2, F1, F2, L1, L2, M, OL)
  - "FIGURE 1-7" (kalın) + normal açıklama
  - Sarmalamalı paragraf: ilk 2 satır tam genişlik, kalan satırlar şeklin solunda dar
  - Satır içi URL ve "Figure 1-7" çapraz referansı
Sayfa 3 (çoklu alan: elektronik, makine, programlama)
  - Paragraf içi `inline code` (Courier span)
  - Sözdizimi renkli, girintili, satır başına çok span'li kod bloğu (boşluk yerine x ofseti)
  - Elektronik şema: R1, C4, U2, Q1, D2, VCC, GND, SDA, SCL, PWM, GPIO12 + "4.7 kΩ", "10 µF"
  - Teknik resim: "SECTION A-A", "DETAIL B", "Ø12", "±0.05", "45 HRC"
  - Sözel denklem "Stress = Force / Area" ve sembolik "σ = F / A"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from reportlab.lib.colors import black, white, HexColor
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen.canvas import Canvas

PAGE_W, PAGE_H = letter  # 612 x 792
MARGIN = 54.0
GUTTER = 18.0
COL_W = (PAGE_W - 2 * MARGIN - GUTTER) / 2
BODY_FONT, BODY_SIZE, LEADING = "Times-Roman", 10.0, 12.5

TERMINAL_CODES = ["A1", "A2", "F1", "F2", "L1", "L2", "M", "OL"]

LEFT_COL_PARAGRAPHS = [
    "A direct current motor converts electrical energy into mechanical energy. "
    "The armature rotates inside a magnetic field produced by the field poles, "
    "and the commutator reverses the current in each armature coil at the correct instant.",
    "The amount of turning force developed by the motor is called torque. "
    "Torque depends on the strength of the magnetic field and the armature current.",
]
RIGHT_COL_PARAGRAPHS = [
    "Electrical power delivered to the motor is the product of voltage and current. "
    "Motor nameplates list rated voltage, current, speed, and horsepower.",
    "Technicians often log measurements with a short script such as the one below.",
]
CODE_LINES = [
    "def torque(force, radius):",
    "    return force * radius  # lb-ft",
]
WRAP_PARAGRAPH = (
    "A shunt motor has its field winding connected in parallel with the armature. "
    "Because the field is connected directly across the supply, the field current "
    "remains nearly constant and the motor runs at an almost constant speed under "
    "changing load. The terminal markings shown in the diagram follow the standard "
    "used by most manufacturers, so the connections can be checked quickly before "
    "power is applied. For more details, see Figure 1-7 or visit "
    "www.example.com/motors for printable wiring charts."
)
UNIT_TITLE = "UNIT 1  THE DC SHUNT MOTOR"
COPYRIGHT = "Copyright 2026 Sample Press. All rights reserved. May not be copied or duplicated."
VERTICAL_COPYRIGHT = "Sample Press - Training Manual - Not for redistribution"


COMPONENT_LABELS = ["R1", "C4", "U2", "Q1", "D2", "VCC", "GND", "SDA", "SCL", "PWM", "GPIO12"]
# (girinti seviyesi, [(metin, renk)]) — renkler sözdizimi vurgusunu taklit eder
KW, FN, NUM, CMT, TXT = "#0000C0", "#795E26", "#098658", "#008000", "#000000"
HL_CODE = [
    (0, [("void", KW), (" loop() {", TXT)]),
    (1, [("int", KW), (" v = ", TXT), ("analogRead", FN), ("(A0);", TXT), ("  // read sensor", CMT)]),
    (1, [("if", KW), (" (v > ", TXT), ("512", NUM), (") {", TXT)]),
    (2, [("digitalWrite", FN), ("(", TXT), ("13", NUM), (", HIGH);", TXT)]),
    (1, [("}", TXT)]),
    (0, [("}", TXT)]),
]
HL_CODE_TEXT = ["".join(t for t, _ in parts) for _, parts in HL_CODE]
HL_CODE_INDENTS = [lvl * 4 for lvl, _ in HL_CODE]


BULLETS = [
    "• list the parts of a DC shunt motor.",
    "• explain how adding load to the shaft changes the armature current, torque, and speed of a DC shunt motor.",
    "• draw the connections for a shunt motor.",
]
FOOTER_BODY = "The torque output of the motor in pound-feet increases linearly with an increase in the load."
INDEX_LEFT = [
    "Branch circuit 1", "conductor size, 214–", "215", "Brushholder, 5f",
    "Brush-riding, repulsion-start induction-", ">run motor, 126f", "C", "Capacitor, 31, 32f",
]
INDEX_RIGHT = [
    "Centrifugal switch, 187", "CEMF", "elementary diagram of DC", ">*controller, 48f",
    "Commutator(s), 3f", "D", "DC drive examples, 44f, 58",
]
# '>' asılı girintili devam satırı; '*' ilk harften sonra yer kaplamayan boşluk glifi
# ('c ontroller' kerning artefaktı)
INDEX_EXPECTED = [
    "Branch circuit 1", "conductor size, 214–215", "Brushholder, 5f",
    "Brush-riding, repulsion-start induction-run motor, 126f", "Capacitor, 31, 32f",
    "Centrifugal switch, 187", "CEMF", "elementary diagram of DC controller, 48f",
    "Commutator(s), 3f", "DC drive examples, 44f, 58",
]


P6_OPENER = ["THE DC", "SHUNT MOTOR"]
P6_PROSE = "After studying this unit, the student should be able to"
P6_ZERO_SPACE = ("(3) M p", "rotective interlocks open in the DC circuit and the motor stops.")
P6_BODY = (
    "The sense of armature rotation of a DC motor follows from how the field current and "
    "the armature current are oriented to each other. Swapping the leads of only one of "
    "these two circuits makes the shaft turn the other way. Swapping the leads at the "
    "supply changes both currents at once, and their relative orientation is then the "
    "same as before, so the shaft continues to turn in its original sense."
)
P6_CAPTION = ["Torque is measured", "as the pulling force at some", "distance from the center of",
              "the motor shaft."]


@dataclass
class SampleManifest:
    path: Path
    page_count: int = 6
    unit_header_text: str = "U N I T 1  T H E D C S H U N T M O T O R"  # PyMuPDF'in ham okuması
    unit_header_normalized: str = "UNIT 1 THE DC SHUNT MOTOR"
    page_numbers: list[str] = field(default_factory=lambda: ["1", "2", "3", "4", "5", "6"])
    heading: str = "DC Motors"
    verbal_equation_words: list[str] = field(default_factory=lambda: ["Torque", "Force", "Radius"])
    verbal_equation_symbols: list[str] = field(default_factory=lambda: ["=", "×"])
    display_formula: str = "P = V × I"
    code_lines: list[str] = field(default_factory=lambda: list(CODE_LINES))
    terminal_codes: list[str] = field(default_factory=lambda: list(TERMINAL_CODES))
    caption_label: str = "FIGURE 1-7"
    caption_text: str = "Shunt motor connection."
    copyright_text: str = COPYRIGHT
    copyright_size: float = 4.5
    vertical_text: str = VERTICAL_COPYRIGHT
    url: str = "www.example.com/motors"
    cross_ref: str = "Figure 1-7"
    italic_word: str = "torque"
    #: Sayfa 2 şekil bölgesi (PyMuPDF koordinatları: sol-üst orijin)
    figure_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    wrap_full_width_lines: int = 2
    # Sayfa 3
    p3_heading: str = "Sensors and Microcontrollers"
    inline_code: str = "digitalWrite(13, HIGH)"
    hl_code_lines: list[str] = field(default_factory=lambda: list(HL_CODE_TEXT))
    hl_code_indents: list[int] = field(default_factory=lambda: list(HL_CODE_INDENTS))
    component_labels: list[str] = field(default_factory=lambda: list(COMPONENT_LABELS))
    value_labels: list[str] = field(default_factory=lambda: ["4.7 kΩ", "10 µF"])
    drawing_callouts: list[str] = field(default_factory=lambda: ["SECTION A-A", "DETAIL B"])
    dimension_labels: list[str] = field(default_factory=lambda: ["Ø12", "±0.05", "45 HRC"])
    mech_verbal_equation: str = "Stress = Force / Area"
    greek_formula: str = "σ = F / A"
    drop_cap_heading: str = "OBJECTIVES"
    figure_copyright: str = "© Sample Press 2026"
    rotated_figure_label: str = "Bearing housing"
    # Sayfa 4 (yerleşim regresyonları)
    runin_heading: str = "ROTATION"
    bullets: list[str] = field(default_factory=lambda: list(BULLETS))
    figure_sentence_start: str = "Figure 1-7 shows"
    units_equation: str = "= 120 lbs × 1/12 ft = 10 ft-lbs"
    fraction_linear: str = "Percent slip = (Synchronous speed − Rotor speed) / (Synchronous speed) × 100"
    table_cells: list[str] = field(default_factory=lambda: ["Heater", "H1", "0.35–0.39", "H2", "0.40–0.44"])
    footer_body_line: str = FOOTER_BODY
    # Sayfa 5 (dizin)
    index_entries: list[str] = field(default_factory=lambda: list(INDEX_EXPECTED))
    # Sayfa 6 (ek yerleşim regresyonları)
    p6_opener: list[str] = field(default_factory=lambda: list(P6_OPENER))
    p6_prose: str = P6_PROSE
    p6_fraction_linear: str = "Percent slip = (1200 - 1140) / (1200) × 100"
    p6_mixed_fraction: str = "Heater sizes 2, 2½ and 3"
    p6_zero_space: str = "(3) M protective interlocks open in the DC circuit and the motor stops."
    p6_body: str = P6_BODY
    p6_caption: str = "FIGURE 1-9 " + " ".join(P6_CAPTION)
    p6_figure_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    schematic_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    drawing_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    left_column_x: tuple[float, float] = (MARGIN, MARGIN + COL_W)
    right_column_x: tuple[float, float] = (MARGIN + COL_W + GUTTER, PAGE_W - MARGIN)


def _wrap(c: Canvas, text: str, font: str, size: float, width: float) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if c.stringWidth(trial, font, size) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _paragraph(c: Canvas, text: str, x: float, y: float, width: float) -> float:
    """Gövde paragrafını yazar; 'torque' kelimesini italik basar. Yeni y'yi döndürür."""
    for line in _wrap(c, text, BODY_FONT, BODY_SIZE, width):
        cx = x
        for i, word in enumerate(line.split(" ")):
            token = word if i == 0 else " " + word
            font = "Times-Italic" if word.strip(".,") == "torque" else BODY_FONT
            c.setFont(font, BODY_SIZE)
            c.drawString(cx, y, token)
            cx += c.stringWidth(token, font, BODY_SIZE)
        y -= LEADING
    return y - LEADING * 0.5


VERBAL_EQUATION_PARTS = [
    ("Torque", "Times-Italic"), (" = ", "Symbol"), ("Force", "Times-Italic"),
    (" × ", "Symbol"), ("Radius", "Times-Italic"),
]
DISPLAY_FORMULA_PARTS = [
    ("P", "Times-Italic"), (" = ", "Symbol"), ("V", "Times-Italic"),
    (" × ", "Symbol"), ("I", "Times-Italic"),
]


def _mixed(c: Canvas, parts: list[tuple[str, str]], x: float, y: float, size: float) -> None:
    """Kelimeler metin fontunda, operatörler Symbol (matematik) fontunda."""
    for text, font in parts:
        c.setFont(font, size)
        c.drawString(x, y, text)
        x += c.stringWidth(text, font, size)


def _unit_band(c: Canvas, page_no: int) -> None:
    c.setFillColor(HexColor("#1F3A5F"))
    c.rect(0, PAGE_H - 40, PAGE_W - 90, 40, stroke=0, fill=1)
    c.setFillColor(white)
    # Harf aralığı (tracking) ile: PyMuPDF bunu "U N I T 1  T H E D C" okur
    t = c.beginText(MARGIN, PAGE_H - 26)
    t.setFont("Helvetica-Bold", 11)
    t.setCharSpace(4)
    t.textOut(UNIT_TITLE)
    t.setCharSpace(0)  # Tc metin durumu kalıcıdır; sonraki metinlere sızmasın
    c.drawText(t)
    c.setFillColor(black)
    c.setFont("Helvetica-Bold", 12)
    c.drawRightString(PAGE_W - MARGIN, PAGE_H - 26, str(page_no))


def _copyright(c: Canvas) -> None:
    c.setFillColor(black)
    c.setFont("Helvetica", 4.5)
    c.drawString(MARGIN, 24, COPYRIGHT)
    c.saveState()
    c.translate(20, 200)
    c.rotate(90)
    c.setFont("Helvetica", 6)
    c.drawString(0, 0, VERTICAL_COPYRIGHT)
    c.restoreState()


def _page1(c: Canvas) -> None:
    _unit_band(c, 1)
    c.setFillColor(black)
    c.setFont("Times-Bold", 18)
    c.drawString(MARGIN, PAGE_H - 80, "DC Motors")

    top = PAGE_H - 110
    # Sol sütun
    y = top
    for p in LEFT_COL_PARAGRAPHS:
        y = _paragraph(c, p, MARGIN, y, COL_W)
    # Sözel formül: kelimeler italik, semboller Symbol fontunda
    _mixed(c, VERBAL_EQUATION_PARTS, MARGIN + 20, y, 11)

    # Sağ sütun
    rx = MARGIN + COL_W + GUTTER
    y = _paragraph(c, RIGHT_COL_PARAGRAPHS[0], rx, top, COL_W)
    # Sembolik formül (ortalanmış)
    fw = sum(c.stringWidth(t, f, 12) for t, f in DISPLAY_FORMULA_PARTS)
    _mixed(c, DISPLAY_FORMULA_PARTS, rx + (COL_W - fw) / 2, y, 12)
    y -= LEADING * 2
    y = _paragraph(c, RIGHT_COL_PARAGRAPHS[1], rx, y, COL_W)
    # Kod bloğu
    c.setFillColor(HexColor("#F2F2F2"))
    c.rect(rx - 4, y - LEADING * len(CODE_LINES) + 6, COL_W + 8, LEADING * len(CODE_LINES) + 6, stroke=0, fill=1)
    c.setFillColor(black)
    c.setFont("Courier", 9)
    for line in CODE_LINES:
        c.drawString(rx, y, line)
        y -= LEADING

    _copyright(c)


def _page2(c: Canvas, manifest: SampleManifest) -> None:
    _unit_band(c, 2)
    c.setFillColor(black)

    # Şekil sağda; sarmalamalı paragraf ilk 2 satırı tam genişlik
    full_w = PAGE_W - 2 * MARGIN
    fig_w, fig_h = 220.0, 170.0
    fig_x1 = PAGE_W - MARGIN
    fig_x0 = fig_x1 - fig_w
    narrow_w = fig_x0 - MARGIN - 14

    y = PAGE_H - 80
    lines_full = _wrap(c, WRAP_PARAGRAPH, BODY_FONT, BODY_SIZE, full_w)
    first_two = lines_full[: manifest.wrap_full_width_lines]
    rest_text = WRAP_PARAGRAPH[len(" ".join(first_two)):].strip()
    c.setFont(BODY_FONT, BODY_SIZE)
    for line in first_two:
        c.drawString(MARGIN, y, line)
        y -= LEADING
    fig_top = y + BODY_SIZE - 4  # şekil, tam genişlikli satırların hemen altında başlar
    for line in _wrap(c, rest_text, BODY_FONT, BODY_SIZE, narrow_w):
        c.drawString(MARGIN, y, line)
        y -= LEADING

    # Vektörel devre şeması
    fy1 = fig_top
    fy0 = fy1 - fig_h
    c.setStrokeColor(black)
    c.setLineWidth(1)
    c.rect(fig_x0, fy0, fig_w, fig_h, stroke=1, fill=0)
    cx, cy = fig_x0 + fig_w / 2, fy0 + fig_h / 2 + 10
    c.circle(cx, cy, 28, stroke=1, fill=0)  # armatür
    c.line(fig_x0 + 20, fy1 - 25, fig_x1 - 20, fy1 - 25)  # L1 hattı
    c.line(fig_x0 + 20, fy0 + 35, fig_x1 - 20, fy0 + 35)  # L2 hattı
    c.line(cx, cy + 28, cx, fy1 - 25)
    c.line(cx, cy - 28, cx, fy0 + 35)
    coil_x = fig_x0 + 40
    for i in range(4):  # şönt alan sargısı
        c.arc(coil_x - 8, cy - 30 + i * 15, coil_x + 8, cy - 15 + i * 15, 270, 180)
    c.line(coil_x, fy1 - 25, coil_x, cy + 30)
    c.line(coil_x, cy - 30, coil_x, fy0 + 35)
    c.setFont("Helvetica", 8)
    labels = {
        "A1": (cx + 6, cy + 34), "A2": (cx + 6, cy - 40), "F1": (coil_x + 10, cy + 26),
        "F2": (coil_x + 10, cy - 34), "L1": (fig_x0 + 8, fy1 - 22), "L2": (fig_x0 + 8, fy0 + 38),
        "M": (cx - 4, cy - 3), "OL": (fig_x1 - 40, fy1 - 22),
    }
    for text, (lx, ly) in labels.items():
        c.drawString(lx, ly, text)

    # Şekil altı yazısı: kalın etiket + normal metin
    c.setFont("Helvetica-Bold", 9)
    c.drawString(fig_x0, fy0 - 14, "FIGURE 1-7")
    lw = c.stringWidth("FIGURE 1-7 ", "Helvetica-Bold", 9)
    c.setFont("Helvetica", 9)
    c.drawString(fig_x0 + lw, fy0 - 14, "Shunt motor connection.")

    # reportlab alt-sol orijinli; manifest PyMuPDF (sol-üst) koordinatında
    manifest.figure_bbox = (fig_x0, PAGE_H - fy1, fig_x1, PAGE_H - fy0)
    _copyright(c)


def _page3(c: Canvas, manifest: SampleManifest) -> None:
    _unit_band(c, 3)
    c.setFillColor(black)
    c.setFont("Times-Bold", 16)
    c.drawString(MARGIN, PAGE_H - 80, manifest.p3_heading)

    # Drop cap: büyük "O" + "BJECTIVES"
    c.setFont("Times-Bold", 30)
    c.drawString(400, PAGE_H - 84, "O")
    ow = c.stringWidth("O", "Times-Bold", 30)
    c.setFont("Times-Bold", 11)
    c.drawString(400 + ow + 1, PAGE_H - 74, "BJECTIVES")

    # Paragraf içi inline code
    y = PAGE_H - 106
    x = MARGIN
    for text, font in [
        ("A microcontroller reads the sensor and drives the output. Call ", BODY_FONT),
        (manifest.inline_code, "Courier"),
        (" to switch the LED on.", BODY_FONT),
    ]:
        c.setFont(font, BODY_SIZE)
        c.drawString(x, y, text)
        x += c.stringWidth(text, font, BODY_SIZE)

    # Sözdizimi renkli kod (sol), girinti boşlukla değil x ofsetiyle
    y = PAGE_H - 140
    cw = c.stringWidth("M", "Courier", 9)
    for level, parts in HL_CODE:
        x = MARGIN + level * 4 * cw
        for text, color in parts:
            c.setFillColor(HexColor(color))
            c.setFont("Courier", 9)
            c.drawString(x, y, text)
            x += c.stringWidth(text, "Courier", 9)
        y -= 11
    c.setFillColor(black)

    # Elektronik şema (sağ üst)
    sx0, sy1, sw, sh = 330.0, PAGE_H - 125, 228.0, 150.0
    sy0 = sy1 - sh
    c.setStrokeColor(black)
    c.rect(sx0, sy0, sw, sh, stroke=1, fill=0)
    c.rect(sx0 + 90, sy0 + 45, 50, 60, stroke=1, fill=0)  # U2
    for i in range(4):
        c.line(sx0 + 20, sy0 + 55 + i * 12, sx0 + 90, sy0 + 55 + i * 12)
        c.line(sx0 + 140, sy0 + 55 + i * 12, sx0 + 210, sy0 + 55 + i * 12)
    c.line(sx0 + 30, sy1 - 15, sx0 + 30, sy0 + 15)
    c.circle(sx0 + 180, sy0 + 25, 8, stroke=1, fill=0)  # Q1
    c.setFont("Helvetica", 7.5)
    pos = {
        "R1": (sx0 + 34, sy1 - 22), "C4": (sx0 + 34, sy0 + 20), "U2": (sx0 + 108, sy0 + 108),
        "Q1": (sx0 + 192, sy0 + 22), "D2": (sx0 + 150, sy1 - 22), "VCC": (sx0 + 6, sy1 - 12),
        "GND": (sx0 + 6, sy0 + 6), "SDA": (sx0 + 60, sy0 + 58), "SCL": (sx0 + 60, sy0 + 70),
        "PWM": (sx0 + 146, sy0 + 58), "GPIO12": (sx0 + 146, sy0 + 70),
    }
    for text, (lx, ly) in pos.items():
        c.drawString(lx, ly, text)
    c.drawString(sx0 + 52, sy1 - 22, "4.7 kΩ")
    c.drawString(sx0 + 52, sy0 + 20, "10 µF")
    c.setFont("Helvetica", 6)
    c.drawString(sx0 + sw - 70, sy0 + 4, "© Sample Press 2026")
    c.setFont("Helvetica", 7.5)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(sx0, sy0 - 14, "FIGURE 2-3")
    c.setFont("Helvetica", 9)
    c.drawString(sx0 + c.stringWidth("FIGURE 2-3 ", "Helvetica-Bold", 9), sy0 - 14,
                 "Sensor interface circuit.")
    manifest.schematic_bbox = (sx0, PAGE_H - sy1, sx0 + sw, PAGE_H - sy0)

    # Teknik resim (sol alt)
    dx0, dy1, dw, dh = MARGIN, PAGE_H - 330, 230.0, 160.0
    dy0 = dy1 - dh
    c.rect(dx0, dy0, dw, dh, stroke=1, fill=0)
    c.rect(dx0 + 30, dy0 + 40, 90, 70, stroke=1, fill=0)
    c.circle(dx0 + 75, dy0 + 75, 12, stroke=1, fill=0)
    c.circle(dx0 + 180, dy0 + 75, 30, stroke=1, fill=0)
    c.line(dx0 + 20, dy0 + 125, dx0 + 130, dy0 + 125)
    c.line(dx0 + 20, dy0 + 120, dx0 + 20, dy0 + 130)
    c.line(dx0 + 130, dy0 + 120, dx0 + 130, dy0 + 130)
    c.setFont("Helvetica", 8)
    c.drawString(dx0 + 40, dy0 + 20, "SECTION A-A")
    c.drawString(dx0 + 160, dy0 + 20, "DETAIL B")
    c.drawString(dx0 + 66, dy0 + 128, "Ø12")
    c.drawString(dx0 + 92, dy0 + 128, "±0.05")
    c.drawString(dx0 + 150, dy0 + 110, "45 HRC")
    c.saveState()
    c.translate(dx0 + 14, dy0 + 60)
    c.rotate(90)
    c.drawString(0, 0, "Bearing housing")
    c.restoreState()
    manifest.drawing_bbox = (dx0, PAGE_H - dy1, dx0 + dw, PAGE_H - dy0)

    # Denklemler (sağ alt)
    ex = 330.0
    _mixed(c, [("Stress", "Times-Italic"), (" = ", "Symbol"), ("Force", "Times-Italic"),
               (" / ", "Symbol"), ("Area", "Times-Italic")], ex, PAGE_H - 380, 11)
    _mixed(c, [("σ", "Symbol"), (" = ", "Symbol"), ("F", "Times-Italic"), (" / ", "Symbol"),
               ("A", "Times-Italic")], ex + 30, PAGE_H - 410, 12)
    _copyright(c)


def _page4(c: Canvas, manifest: SampleManifest) -> None:
    _unit_band(c, 4)
    c.setFillColor(black)
    y = PAGE_H - 80
    c.setFont("Helvetica-Bold", 10)
    c.drawString(MARGIN, y, manifest.runin_heading)
    y -= LEADING
    y = _paragraph(c, "The sense of armature rotation of a DC motor follows from how the field current "
                      "and the armature current are oriented to each other.", MARGIN, y, 500)
    c.setFont(BODY_FONT, BODY_SIZE)
    c.drawString(MARGIN, y, "After studying this unit, the student should be able to")
    y -= LEADING
    for item in BULLETS:
        for k, ln in enumerate(_wrap(c, item, BODY_FONT, BODY_SIZE, 300)):
            c.drawString(MARGIN + (0 if k == 0 else 8), y, ln)
            y -= LEADING
    y -= LEADING * 0.5
    y = _paragraph(c, "Figure 1-7 shows the torque produced by a pulling force at the radius of "
                      "a motor pulley.", MARGIN, y, 500)
    # Birimli sayısal denklem (ortalanmış)
    _mixed(c, [("= 120 lbs ", BODY_FONT), ("×", "Symbol"), (" 1/12 ft = 10 ft-lbs", BODY_FONT)], 200, y, 10)
    y -= LEADING * 3
    # Kesirli denklem
    c.setFont("Times-Italic", 10)
    c.drawString(120, y - 4, "Percent slip =")
    num, den = "Synchronous speed − Rotor speed", "Synchronous speed"
    nx = 200
    nw = c.stringWidth(num, BODY_FONT, 10)
    c.setFont(BODY_FONT, 10)
    c.drawString(nx, y + 4, num.replace("−", "-"))
    c.setLineWidth(0.6)
    c.line(nx, y + 1, nx + nw, y + 1)
    c.drawString(nx + (nw - c.stringWidth(den, BODY_FONT, 10)) / 2, y - 10, den)
    _mixed(c, [("×", "Symbol"), (" 100", BODY_FONT)], nx + nw + 6, y - 4, 10)
    y -= LEADING * 3
    # Tablo
    tx, ty, cw, ch = MARGIN, y, 90.0, 14.0
    rows = [["Heater", "Min A", "Max A"], ["H1", "0.35–0.39", "0.39"], ["H2", "0.40–0.44", "0.44"]]
    c.setLineWidth(0.5)
    for r in range(len(rows) + 1):
        c.line(tx, ty - r * ch, tx + 3 * cw, ty - r * ch)
    for k in range(4):
        c.line(tx + k * cw, ty, tx + k * cw, ty - len(rows) * ch)
    c.setFont("Helvetica", 8)
    for r, row in enumerate(rows):
        for k, cell in enumerate(row):
            c.drawString(tx + k * cw + 4, ty - r * ch - 10, cell)
    # Alt bölgeye taşan gövde satırı + 5.0 pt telif
    c.setFont(BODY_FONT, BODY_SIZE)
    c.drawString(MARGIN, PAGE_H * (1 - 0.935), FOOTER_BODY)
    c.setFont("Helvetica", 5.0)
    c.drawString(MARGIN, 14, "Copyright 2026 Sample Press. All Rights Reserved. May not be copied.")


def _page5(c: Canvas) -> None:
    _unit_band(c, 5)
    c.setFillColor(black)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(PAGE_W - MARGIN - 40, PAGE_H - 60, "INDEX")
    for col, entries in enumerate((INDEX_LEFT, INDEX_RIGHT)):
        x, y = MARGIN + col * (COL_W + GUTTER), PAGE_H - 90
        for e in entries:
            if len(e) == 1:
                c.setFont("Helvetica-Bold", 11)
                y -= 6
                c.drawString(x + 40, y, e)
                # Harfin altında sütun çizgisi (kesir çizgisi sanılmamalı)
                c.setLineWidth(0.5)
                c.line(x, y - 3, x + 127, y - 3)
                y -= 16
                continue
            c.setFont(BODY_FONT, 8)
            if e.startswith(">"):
                e, indent = e[1:], 22
            else:
                indent = 22 if e[0].isdigit() else (8 if e[0].islower() else 0)
            if e.startswith("*"):
                _zero_advance_space(c, x + indent, y, e[1], e[2:], BODY_FONT, 8)
            else:
                c.drawString(x + indent, y, e)
            y -= 10


def _zero_advance_space(c: Canvas, x: float, y: float, head: str, tail: str, font: str, size: float) -> None:
    """'head' + boşluk glifi + boşluk genişliği kadar geri kaydırma + 'tail' (TJ ile).

    PyMuPDF bunu 'c ontroller' okur: boşluk glifi var ama sonraki harf aynı x'ten başlar.
    """
    t = c.beginText(x, y)
    t.setFont(font, size)
    space_units = round(c.stringWidth(" ", font, 1000))

    def esc(v: str) -> str:
        return v.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    t._code.append(f"[({esc(head)}) ( ) {space_units} ({esc(tail)})] TJ")
    c.drawText(t)




def _page6(c: Canvas, manifest: SampleManifest) -> None:
    _unit_band(c, 6)
    # Bölüm açılışı: koyu şerit içinde dev beyaz başlık + 'UNIT'
    c.setFillColor(HexColor("#231F20"))
    c.rect(0, 610, PAGE_W, 130, stroke=0, fill=1)
    # Şeridin sağında fotoğraf: açılış bir şekil bölgesi olur
    from PIL import Image
    from reportlab.lib.utils import ImageReader

    photo = Image.new("RGB", (60, 60), (120, 140, 160))
    c.drawImage(ImageReader(photo), 440, 614, width=110, height=110)
    c.setFillColor(HexColor("#00AEEF"))
    c.setFont("Helvetica-BoldOblique", 40)
    c.drawString(150, 695, "UNIT")
    c.setFillColor(white)
    c.setFont("Helvetica-Bold", 50)
    c.drawString(370, 650, "1")  # ünite numarası rozeti (başlık bandı buna taşmamalı)
    c.setFont("Helvetica-Bold", 24)
    c.drawString(240, 664, P6_OPENER[0])
    c.drawString(150, 638, P6_OPENER[1])
    # Daire olarak çizilmiş 'O' + 'BJECTIVES'
    c.setStrokeColor(HexColor("#00AEEF"))
    c.setLineWidth(3)
    c.circle(70, 584, 11, stroke=1, fill=0)
    c.setStrokeColor(black)
    c.setFillColor(HexColor("#00AEEF"))
    c.setFont("Helvetica-Bold", 10.5)
    c.drawString(86, 580, "BJECTIVES")
    c.setFillColor(black)
    c.setFont(BODY_FONT, BODY_SIZE)
    c.drawString(86, 566, P6_PROSE)
    # Sayısal kesir: pay, 'Percent slip =' ile aynı metin nesnesinde (taban çizgisi yukarıda)
    y = 530
    t = c.beginText(90, y)
    t.setFont("Times-Italic", 10)
    t.textOut("Percent slip = ")
    t.setFont(BODY_FONT, 10)
    t.setRise(7)
    t.textOut("1200 - 1140")
    t.setRise(0)
    c.drawText(t)
    nx = 90 + c.stringWidth("Percent slip = ", "Times-Italic", 10)
    nw = c.stringWidth("1200 - 1140", BODY_FONT, 10)
    c.setLineWidth(0.6)
    c.line(nx, y + 4, nx + nw, y + 4)
    c.drawString(nx + (nw - c.stringWidth("1200", BODY_FONT, 10)) / 2, y - 7, "1200")
    _mixed(c, [("×", "Symbol"), (" 100", BODY_FONT)], nx + nw + 6, y, 10)
    # Küçük puntolu karışık kesir: '2' + ¹/₂ → '2½'
    y = 500
    t = c.beginText(MARGIN, y)
    t.setFont(BODY_FONT, 10)
    t.textOut("Heater sizes 2, 2")
    t.setFont(BODY_FONT, 6)
    t.setRise(3)
    t.textOut("1")
    t.setRise(0)
    t.setFont(BODY_FONT, 10)
    t.textOut("/")
    t.setFont(BODY_FONT, 6)
    t.textOut("2")
    t.setFont(BODY_FONT, 10)
    t.textOut(" and 3 are listed in the selection table of the motor starter.")
    c.drawText(t)
    # Yer kaplamayan boşluk glifi: 'M p rotective'
    _zero_advance_space(c, MARGIN, 485, P6_ZERO_SPACE[0], P6_ZERO_SPACE[1], BODY_FONT, BODY_SIZE)
    # Şema: 'L3' ve 'STOP' aynı satır nesnesinde ama farklı taban çizgisinde
    fx0, fy0, fx1, fy1 = 330.0, 330.0, 540.0, 440.0
    c.setLineWidth(1)
    c.rect(fx0 + 10, fy0 + 10, 120, 60, stroke=1, fill=0)
    for k in range(4):
        c.line(fx0 + 10 + 30 * k, fy0 + 70, fx0 + 10 + 30 * k, fy0 + 95)
    c.circle(fx0 + 160, fy0 + 40, 12, stroke=1, fill=0)
    c.line(fx0 + 130, fy0 + 40, fx0 + 148, fy0 + 40)
    c.line(fx0 + 172, fy0 + 40, fx1, fy0 + 40)
    t = c.beginText(fx0 + 40, fy0 + 98)
    t.setFont("Helvetica", 7.5)
    t.textOut("L3 ")
    t.setRise(-6)
    t.textOut("STOP")
    t.setRise(0)
    c.drawText(t)
    c.setFont("Helvetica", 8)
    c.drawString(fx0 + 30, fy0 + 30, "25 POUNDS")
    c.drawString(fx0 + 30, fy0 + 21, "OF FORCE")  # iki satıra bölünmüş tek çağrı
    manifest.p6_figure_bbox = (fx0 + 10, PAGE_H - (fy0 + 104), fx1, PAGE_H - (fy0 + 10))
    # Altyazı (renkli, 9 pt, çok satırlı) gövde satırlarıyla aynı taban çizgilerinde
    blue = HexColor("#00AEEF")
    y = fy0 - 5
    c.setFillColor(blue)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(fx0, y, "FIGURE 1-9 ")
    c.setFont("Helvetica", 9)
    c.drawString(fx0 + c.stringWidth("FIGURE 1-9 ", "Helvetica-Bold", 9), y, P6_CAPTION[0])
    for k, ln in enumerate(P6_CAPTION[1:], start=1):
        c.drawString(fx0, y - k * LEADING, ln)
    c.setFillColor(black)
    by = y
    for ln in _wrap(c, P6_BODY, BODY_FONT, BODY_SIZE, 250):
        c.setFont(BODY_FONT, BODY_SIZE)
        c.drawString(MARGIN + 6, by, ln)
        by -= LEADING
    _copyright(c)


def build_sample_pdf(path: Path) -> SampleManifest:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = SampleManifest(path=path)
    c = Canvas(str(path), pagesize=letter)
    c.setTitle("Sample Electricity Book")
    _page1(c)
    c.showPage()
    _page2(c, manifest)
    c.showPage()
    _page3(c, manifest)
    c.showPage()
    _page4(c, manifest)
    c.showPage()
    _page5(c)
    c.showPage()
    _page6(c, manifest)
    c.showPage()
    c.save()
    return manifest


if __name__ == "__main__":
    import sys

    out = Path(sys.argv[1] if len(sys.argv) > 1 else "sample_book.pdf")
    m = build_sample_pdf(out)
    print(f"yazıldı: {m.path}")
