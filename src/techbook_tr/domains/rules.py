"""Alan profilleri: ingestion ve koruma (protection) katmanlarının ortak kural setleri.

Her profil (`electrical`, `electronics`, `mechanical`, `mechatronics`, `programming`,
`manufacturing`)
şunları tanımlar:
  - label_patterns: şema/resim içindeki kısa, çevrilmeyecek etiketler (A1, R1, GPIO12)
  - value_patterns: değer + birim etiketleri (4.7 kΩ, Ø12, ±0.05, 45 HRC)
  - callout_patterns: kelimesi çevrilen, harf/numarası korunan resim çağrıları (SECTION A-A)
  - units: paragraf içinde maskelenecek birimler (Adım 3'te `protection` kullanır)

Yeni bir alan eklemek için bu dosyaya bir `DomainRules` eklemek yeterlidir.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cache

# --- Ortak (her profilde etkin) -----------------------------------------------------------

MATH_FONT_HINTS = (
    "symbol", "math", "mathematicalpi", "cmmi", "cmsy", "cmex", "msam", "msbm", "stix",
    "mt extra", "mtextra", "euclid", "lucidanewmath", "rmtmi", "esint", "wasy",
)
MONO_FONT_HINTS = (
    "courier", "mono", "consolas", "menlo", "inconsolata", "cmtt", "lettergothic", "lucidaconsole",
    "sourcecode", "firacode", "jetbrains", "andalemono", "monaco", "ubuntumono", "cascadia",
    "sfmono", "lmmono", "txtt", "beramono",
)
SERIF_FONT_HINTS = (
    "times", "serif", "georgia", "garamond", "minion", "palatino", "cambria", "cmr", "lmroman",
    "baskerville", "caslon", "century", "bookman", "utopia", "charter", "plantin", "sabon",
    "janson", "stone serif", "melior", "goudy", "nimbusrom",
)
GREEK = "αβγδεζηθικλμνξοπρστυφχψωΓΔΘΛΞΠΣΦΨΩ∆Ω"
MATH_OPERATORS = "=≠≈≡≤≥<>±∓×÷·∙/∕−+−∑∏∫∂∇√∞∝∈∉⊂⊆∪∩→←↔⇒⇔°′″"

# Değer + birim ve ölçü/tolerans: tüm alanlarda şema/resim içinde korunur.
_NUM = r"[-+±]?\d+(?:[.,]\d+)?"
COMMON_VALUE_PATTERNS = (
    rf"^[Ø⌀∅]\s?{_NUM}(?:\s?(?:mm|in|cm|\"))?$",  # Ø12, Ø 12 mm
    rf"^R\s?{_NUM}$",  # R5 yarıçap
    rf"^±\s?{_NUM}(?:\s?(?:mm|in|°))?$",  # ±0.05
    rf"^{_NUM}\s?[°]$",  # 45°
    rf"^{_NUM}\s?(?:mm|cm|m|in|ft|\")$",
    rf"^{_NUM}\s?[xX×]\s?{_NUM}(?:\s?(?:mm|in))?$",  # 20 x 30
    rf"^M\d+(?:[xX×]{_NUM})?$",  # M8, M8x1.25 vida
)


@dataclass(frozen=True)
class DomainRules:
    name: str
    label_patterns: tuple[str, ...] = ()
    value_patterns: tuple[str, ...] = ()
    callout_patterns: tuple[str, ...] = ()
    units: tuple[str, ...] = ()
    description: str = ""


ELECTRICAL = DomainRules(
    name="electrical",
    description="Elektrik makineleri, motor kontrol, tesisat",
    label_patterns=(
        r"^(?:A|F|S|L|T|M|N|G|H|X|U|V|W|K|P|R|B|C|D|E|J|Q|Y|Z)\d{1,2}$",  # A1, F2, L3, T1, U1
        r"^(?:OL|CR|TR|TD|PB|LS|FS|PS|SS|CB|SW|MS|FU|CT|PT|DS|LT|TS|HL|SOL|MTR|M|N|G|PE|GND|COM|NO|NC)\d{0,2}$",
        r"^\d{1,3}$",  # klemens / tel numarası
        r"^[A-Z]{1,2}\d?[+-]$",  # A+, F1-
    ),
    value_patterns=(
        rf"^{_NUM}\s?(?:V|A|W|kW|MW|VA|kVA|hp|HP|Hz|rpm|RPM|Ω|kΩ|MΩ|VAC|VDC|mA|mV|kV)$",
    ),
    callout_patterns=(
        # Buton/kumanda sözcükleri: kısa olsalar da kod değil kelimedir, tutarlı biçimde çevrilir
        r"^(?:START|STOP|RUN|JOG|FWD|FORWARD|REV|REVERSE|OFF|ON|AUTO|HAND|MANUAL|TEST|TRIP|FAST|"
        r"SLOW|OPEN|CLOSE|EMERGENCY STOP|E-STOP)$",
    ),
    units=("V", "A", "W", "kW", "MW", "VA", "kVA", "kVAR", "hp", "Hz", "rpm", "Ω", "kΩ", "MΩ",
           "VAC", "VDC", "mA", "mV", "kV", "lb-ft", "lb-in", "ft-lbs", "ft-lb", "in-lb", "in-lbs",
           "oz-in", "in-oz", "RPM", "N·m", "Nm", "kWh", "pf", "PF"),
)

ELECTRONICS = DomainRules(
    name="electronics",
    description="Elektronik devreler, gömülü sistemler",
    label_patterns=(
        r"^(?:R|C|L|U|Q|D|J|P|K|IC|TP|SW|LED|Y|X|F|T|VR|RV|RN|FB|BT|JP|CN|ZD|TR|IR|LS)\d{1,3}[A-Z]?$",
        r"^(?:VCC|VDD|VSS|VEE|VBAT|VIN|VOUT|VREF|AVCC|AGND|DGND|PGND|GND|SDA|SCL|MISO|MOSI|SCK|SCLK|"
        r"CS|SS|NSS|TX|RX|TXD|RXD|RTS|CTS|PWM|EN|RST|RESET|NRST|NC|CLK|XTAL\d?|BOOT\d?|SWDIO|SWCLK|"
        r"MCLR|AREF|IOREF|CE|OE|WE|WR|RD|ALE|INT\d*|IRQ\d*|DIR|STEP|HIGH|LOW)$",
        r"^(?:GPIO|IO|ADC|DAC|PWM|AIN|AN|D|A|PA|PB|PC|PD|PE|PF|PG|PH|RA|RB|RC|P\d\.)\d{1,2}$",
        r"^(?:\+|-)?\d{1,2}(?:\.\d)?V\d?$",  # 5V, 3.3V, +12V
        r"^3V3$",
        r"^(?:V|I)[a-z]{1,4}\d?$",  # Vcc, Vin, Iout
    ),
    value_patterns=(
        rf"^{_NUM}\s?(?:[pnµumkKMG]?(?:Ω|F|H|Hz)|[kKM]|[pnµu]|R\d*|dB|dBm|dBi|Vpp|Vrms|Vp|mA|µA|uA|nA|mV|µV|mW|W|V|A)$",
        r"^\d+[RKMkpnuµ]\d+$",  # 4K7, 2R2, 4n7
    ),
    units=("Ω", "kΩ", "MΩ", "µF", "uF", "nF", "pF", "mH", "µH", "uH", "nH", "dB", "dBm", "dBi",
           "Vpp", "Vrms", "Vp", "mA", "µA", "uA", "nA", "mV", "µV", "mW", "Hz", "kHz", "MHz",
           "GHz", "bps", "kbps", "Mbps", "V", "A", "W"),
)

MECHANICAL = DomainRules(
    name="mechanical",
    description="Makine tasarımı, teknik resim, mukavemet, termodinamik",
    label_patterns=(
        r"^[A-Z]$",  # kesit / detay harfi
        r"^[A-Z]-[A-Z]$",  # A-A
        r"^(?:Ra|Rz|Rmax)\s?\d+(?:[.,]\d+)?$",  # yüzey pürüzlülüğü
        r"^[A-Z]{1,2}\d{1,2}$",  # parça/konum numarası: P1, B2
        r"^\(\d{1,3}\)$",  # balon numarası (12)
    ),
    value_patterns=(
        rf"^{_NUM}\s?(?:HRC|HRB|HB|HV|MPa|GPa|kPa|Pa|bar|psi|ksi|N|kN|MN|N·m|Nm|kN·m|J|kJ|kg|g|t|"
        r"°C|K|rpm|µm|um|mm²|mm2|m/s|m/s²|rad/s)$",
        rf"^{_NUM}\s?[hHgGfFeEdDcCjJkKmMnNpPrRsS]\d{{1,2}}$",  # 25 H7, 20 g6 tolerans sınıfı
        rf"^[hHgGfFeEdDcCjJkKmMnNpPrRsS]\d{{1,2}}/[hHgGfFeEdDcCjJkKmMnNpPrRsS]\d{{1,2}}$",  # H7/g6
        r"^IT\d{1,2}$",
    ),
    callout_patterns=(
        r"^(?:SECTION|DETAIL|VIEW|SECT\.?|DET\.?|AUXILIARY VIEW|ENLARGED VIEW)\s+[A-Z](?:\s?-\s?[A-Z])?"
        r"(?:\s*\(\d+\s?:\s?\d+\))?$",
        r"^(?:SCALE)\s+\d+\s?:\s?\d+$",
    ),
    units=("mm", "cm", "m", "µm", "in", "ft", "MPa", "GPa", "kPa", "Pa", "bar", "psi", "ksi", "N",
           "kN", "N·m", "Nm", "kN·m", "J", "kJ", "kg", "HRC", "HRB", "HB", "HV", "°C", "K",
           "rpm", "m/s", "m/s²", "rad/s", "W", "kW", "℃"),
)

MECHATRONICS = DomainRules(
    name="mechatronics",
    description="Mekatronik: sensör, aktüatör, PLC, pnömatik/hidrolik",
    label_patterns=(
        r"^(?:B|S|M|Y|K|H|Q|A|F|X|P|V|Z)\d{1,3}(?:\.\d{1,2})?$",  # IEC 81346: B1, Y2, K1.3
        r"^-?[A-Z]{1,2}\d{1,3}(?::\d{1,2})?$",  # -K1, -X1:3
        r"^(?:I|Q|M|DB|T|C)\d{1,3}\.\d$",  # PLC adresleri I0.1, Q1.0
        r"^%[IQM][XBWD]?\d+(?:\.\d+)?$",  # %IX0.1
        r"^(?:1|2|3|4|5|12|14)$",  # valf port numaraları
        r"^(?:P|T|A|B|R|S|X|Y)\d?$",  # hidrolik/pnömatik port harfleri
    ),
    value_patterns=(
        rf"^{_NUM}\s?(?:bar|psi|l/min|L/min|mm/s|°/s|ms|µs|us|s|Hz|kHz|N|mm|V|mA|rpm)$",
    ),
    units=("bar", "psi", "l/min", "L/min", "mm/s", "°/s", "ms", "µs", "s", "N", "mm", "V", "mA",
           "rpm", "Hz", "kHz", "Nm", "N·m"),
)

PROGRAMMING = DomainRules(
    name="programming",
    description="Programlama, yazılım mühendisliği, bilgisayar bilimleri",
    label_patterns=(
        r"^0x[0-9A-Fa-f]+$",
        r"^[A-Za-z_][A-Za-z0-9_]*\(\)$",  # foo()
        r"^[a-z]+(?:_[a-z0-9]+)+$",  # snake_case tanımlayıcı
        r"^[a-z]+(?:[A-Z][a-z0-9]+)+$",  # camelCase
    ),
    units=("KB", "MB", "GB", "TB", "KiB", "MiB", "GiB", "ms", "µs", "ns", "ops/s", "req/s"),
)

#: Çelik/malzeme kodları: Cr12MoV, W18Cr4V, SKD11, S45C, SUS304, YG8, WC-Co, 45#, GB/T 1299, JIS G4051
_STEEL_CODE = (
    r"(?:Cr12MoV|Cr12Mo1V1|Cr12|Cr5Mo1V|W18Cr4V|W6Mo5Cr4V2|Cr4W2MoV|CrWMn|9SiCr|GCr15|H13|H11|"
    r"D2|A2|O1|M2|T10A?|T8A?|SKD\d{1,2}|SKH\d{1,2}|SKS\d{1,2}|SK\d|S\d{2}C|SCM\d{3}|SCr\d{3}|"
    r"SNCM\d{3}|SUS\d{3}[A-Z]?|SUJ\d|SPCC|SS400|YG\d{1,2}[A-Z]?|YT\d{1,2}|YW\d|WC-?Co|"
    r"\d{2}#|\d{2}Cr(?:Mo)?|\d{2}CrNi\w*|\d{2}Mn\d?|\d{2}CrMnTi|\d{2}CrMoV\w*)"
)
_STANDARD_CODE = r"(?:GB/T|GB|JIS|DIN|ISO|ASTM|AISI|SAE|EN|JB/T)\s?[A-Z]?\s?\d[\d.\-:]*"
_HARDNESS = r"(?:HRC|HRA|HRB|HB[SW]?|HV)\s?\d{1,4}(?:\s?[~～\-–]\s?\d{1,4})?"

MANUFACTURING = DomainRules(
    name="manufacturing",
    description="İmalat, kalıphane, soğuk ekstrüzyon, dövme ve pres teknolojileri",
    label_patterns=(
        rf"^{_STEEL_CODE}$",
        rf"^{_STANDARD_CODE}$",
        rf"^{_HARDNESS}$",
        r"^(?:HRC|HRA|HRB|HBW?|HV|HS)$",
        r"^(?:Ra|Rz|Rmax|Rq)\s?\d+(?:[.,]\d+)?(?:\s?[µu]m)?$",  # yüzey pürüzlülüğü Ra0.4, Rz3.2
        r"^[A-Z]{1,2}\d{1,2}$",  # parça/konum numarası: P1, B2
        r"^\(\d{1,3}\)$",
    ),
    value_patterns=(
        rf"^{_NUM}\s?(?:kN|MN|tf|kgf|MPa|GPa|kPa|Pa|N/mm²|N/mm2|spm|mm/s|m/min|m/s|rpm|°C|℃|µm|um|"
        r"mm²|mm2|mm|cm|kg|t|g|s|ms|%|kW|N|J|kJ)$",
        rf"^{_NUM}\s?[~～\-–]\s?{_NUM}\s?(?:HRC|HB|HV|MPa|mm|°C|℃|kN|MN|tf|µm)$",
        rf"^{_HARDNESS}$",
        r"^\d{2}#$",  # 45#, 20# çelik kalitesi
    ),
    units=("kN", "MN", "tf", "kgf", "MPa", "GPa", "kPa", "Pa", "N/mm²", "spm", "mm/s", "m/min",
           "m/s", "rpm", "°C", "℃", "µm", "um", "mm", "cm", "m", "kg", "HRC", "HRA", "HRB",
           "HB", "HV", "kW", "N", "J", "kJ"),
)

PROFILES: dict[str, DomainRules] = {
    r.name: r for r in (ELECTRICAL, ELECTRONICS, MECHANICAL, MECHATRONICS, PROGRAMMING, MANUFACTURING)
}
ALL_DOMAINS: tuple[str, ...] = tuple(PROFILES)


@dataclass(frozen=True)
class RuleSet:
    """Seçili profillerin birleşimi; derlenmiş regex'lerle hızlı eşleştirme."""

    domains: tuple[str, ...]
    labels: tuple[re.Pattern[str], ...] = field(repr=False)
    values: tuple[re.Pattern[str], ...] = field(repr=False)
    callouts: tuple[re.Pattern[str], ...] = field(repr=False)
    units: frozenset[str] = field(repr=False)

    def is_label(self, text: str) -> bool:
        t = text.strip()
        return bool(t) and any(p.match(t) for p in self.labels)

    def is_value(self, text: str) -> bool:
        t = _norm_ws(text)
        return bool(t) and any(p.match(t) for p in self.values)

    def is_callout(self, text: str) -> bool:
        t = _norm_ws(text)
        return bool(t) and any(p.match(t) for p in self.callouts)

    def is_protected_token(self, text: str) -> bool:
        return self.is_label(text) or self.is_value(text)


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace(" ", " ")).strip()


@cache
def get_ruleset(domains: tuple[str, ...] = ALL_DOMAINS) -> RuleSet:
    unknown = [d for d in domains if d not in PROFILES]
    if unknown:
        raise ValueError(f"bilinmeyen alan profili: {unknown} (mevcut: {sorted(PROFILES)})")
    rules = [PROFILES[d] for d in domains]
    return RuleSet(
        domains=domains,
        labels=tuple(re.compile(p) for r in rules for p in r.label_patterns),
        values=tuple(re.compile(p) for p in COMMON_VALUE_PATTERNS)
        + tuple(re.compile(p) for r in rules for p in r.value_patterns),
        callouts=tuple(re.compile(p, re.IGNORECASE) for r in rules for p in r.callout_patterns),
        units=frozenset(u for r in rules for u in r.units),
    )
