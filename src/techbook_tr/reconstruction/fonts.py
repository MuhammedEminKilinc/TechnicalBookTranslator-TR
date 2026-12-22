"""Türkçe glif kapsamlı OFL fontlar ve `FontInfo` → yüz (face) eşlemesi.

Paketle gelen fontlar `assets/fonts/` altındadır (Noto Sans, Noto Serif, JetBrains Mono; OFL 1.1).
Dizin bulunamazsa veya bir yüz Türkçe harfleri kapsamıyorsa sistem fontlarına düşülür.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Literal

import pymupdf
from fontTools.ttLib import TTFont

from ..schemas.document import FontInfo

Family = Literal["serif", "sans", "mono"]

#: Çıktıda mutlaka basılabilmesi gereken Türkçe harfler
TURKISH_CHARS = "ğüşıİöçĞÜŞÖÇ"
#: Teknik metinde sık geçen ek simgeler (eksikse yalnızca uyarı)
TECH_CHARS = "×−±°µΩΔσπ≤≥½·–—"

_STYLE_SUFFIX = {(False, False): "Regular", (True, False): "Bold",
                 (False, True): "Italic", (True, True): "BoldItalic"}
_FAMILY_FILES: dict[Family, str] = {"sans": "NotoSans", "serif": "NotoSerif", "mono": "JetBrainsMono"}

#: Simge yedekleri: paket fontlarında olmayan madde imleri (●, ■, ✓) için
_SYMBOL_FALLBACKS = ["C:/Windows/Fonts/seguisym.ttf", "C:/Windows/Fonts/segoeui.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                     "/System/Library/Fonts/Apple Symbols.ttf"]

#: Sistem yedekleri (Windows, Linux, macOS) — ilk bulunan kullanılır
_SYSTEM_FALLBACKS: dict[Family, list[str]] = {
    "sans": ["C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
             "/System/Library/Fonts/Supplemental/Arial.ttf"],
    "serif": ["C:/Windows/Fonts/times.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
              "/System/Library/Fonts/Supplemental/Times New Roman.ttf"],
    "mono": ["C:/Windows/Fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
             "/System/Library/Fonts/Menlo.ttc"],
}


def default_font_dir() -> Path | None:
    """TECHBOOK_FONT_DIR → paket içi (kurulu wheel) → repo kökü (editable kurulum)."""
    env = os.environ.get("TECHBOOK_FONT_DIR")
    here = Path(__file__).resolve()
    for cand in (Path(env) if env else None, here.parents[1] / "assets" / "fonts",
                 here.parents[3] / "assets" / "fonts"):
        if cand is not None and cand.is_dir():
            return cand
    return None


def font_codepoints(path: Path) -> frozenset[int]:
    with TTFont(path, lazy=True, fontNumber=0) as tt:
        cmap = tt.getBestCmap() or {}
    return frozenset(cmap)


@dataclass
class FontFace:
    family: Family
    bold: bool
    italic: bool
    path: Path
    alias_override: str | None = None

    @property
    def alias(self) -> str:
        """Sayfaya gömülürken kullanılan kısa ad (PyMuPDF `fontname`)."""
        if self.alias_override:
            return self.alias_override
        return f"tb{self.family[:2]}{'b' if self.bold else ''}{'i' if self.italic else ''}"

    @cached_property
    def codepoints(self) -> frozenset[int]:
        return font_codepoints(self.path)

    @cached_property
    def font(self) -> pymupdf.Font:
        return pymupdf.Font(fontfile=str(self.path))

    def missing(self, text: str) -> str:
        cps = self.codepoints
        return "".join(sorted({c for c in text if not c.isspace() and ord(c) not in cps}))

    def covers(self, text: str) -> bool:
        return not self.missing(text)

    def width(self, text: str, size: float) -> float:
        return float(self.font.text_length(text, fontsize=size))


@dataclass
class FontRegistry:
    """Aile × kalın × italik → `FontFace`. Türkçe kapsamı olmayan yüz kabul edilmez."""

    faces: dict[tuple[Family, bool, bool], FontFace] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    symbol_faces: list[FontFace] = field(default_factory=list)
    _seg_cache: dict[tuple[str, str], list[tuple[str, FontFace]]] = field(default_factory=dict)

    @classmethod
    def load(cls, font_dir: Path | None = None, *, required: str = TURKISH_CHARS) -> FontRegistry:
        reg = cls()
        font_dir = font_dir or default_font_dir()
        for fam, stem in _FAMILY_FILES.items():
            for (b, i), suffix in _STYLE_SUFFIX.items():
                path = font_dir / f"{stem}-{suffix}.ttf" if font_dir else None
                if path is not None and path.is_file():
                    face = FontFace(fam, b, i, path)
                    if face.covers(required):
                        reg.faces[(fam, b, i)] = face
                        continue
                    reg.warnings.append(f"{path.name}: Türkçe glif eksik {face.missing(required)}")
            if (fam, False, False) not in reg.faces:
                for sys_path in _SYSTEM_FALLBACKS[fam]:
                    p = Path(sys_path)
                    if p.is_file() and (face := FontFace(fam, False, False, p)).covers(required):
                        reg.faces[(fam, False, False)] = face
                        reg.warnings.append(f"{fam}: sistem yedeği {p}")
                        break
        for idx, sym in enumerate(_SYMBOL_FALLBACKS):
            if Path(sym).is_file():
                reg.symbol_faces.append(
                    FontFace("sans", False, False, Path(sym), alias_override=f"tbsym{idx}")
                )
        if not reg.faces:
            raise FileNotFoundError("Türkçe kapsamlı hiçbir font bulunamadı (assets/fonts eksik?)")
        return reg

    def fallback_for(self, ch: str, face: FontFace) -> FontFace:
        """`face`'te olmayan karakter için yedek: aynı stil diğer aileler → simge fontları."""
        cp = ord(ch)
        for cand in (*(self.faces.get((f, face.bold, face.italic)) for f in ("sans", "serif", "mono")),
                     *(self.faces.get((f, False, False)) for f in ("sans", "serif", "mono")),
                     *self.symbol_faces):
            if cand is not None and cp in cand.codepoints:
                return cand
        return face

    def segments(self, text: str, face: FontFace) -> list[tuple[str, FontFace]]:
        """Metni glif kapsamına göre (metin, yüz) parçalarına böler: '● Motor' → [(●, mono), ...]."""
        key = (text, face.alias)
        if key in self._seg_cache:
            return self._seg_cache[key]
        out: list[tuple[str, FontFace]] = []
        cps = face.codepoints
        for ch in text:
            f = face if ch.isspace() or ord(ch) in cps else self.fallback_for(ch, face)
            if out and out[-1][1] is f:
                out[-1] = (out[-1][0] + ch, f)
            else:
                out.append((ch, f))
        self._seg_cache[key] = out
        return out

    def face(self, family: Family, bold: bool = False, italic: bool = False) -> FontFace:
        """İstenen yüz yoksa önce stil, sonra aile gevşetilir (mono → sans → serif)."""
        order: list[Family] = [family, *(f for f in ("sans", "serif", "mono") if f != family)]
        for fam in order:
            for b, i in ((bold, italic), (bold, False), (False, italic), (False, False)):
                if (fam, b, i) in self.faces:
                    return self.faces[(fam, b, i)]
        raise KeyError(family)  # pragma: no cover — load() en az bir yüz garanti eder

    def for_font(self, font: FontInfo, *, bold: bool | None = None,
                 italic: bool | None = None) -> FontFace:
        """Kaynak span fontu → stil eşlemesi. Math fontları sans ailesine gider (Noto Sans ×, Ω, Δ)."""
        fam = font.style_family
        family: Family = "sans" if fam == "math" else fam
        return self.face(family, font.is_bold if bold is None else bold,
                         font.is_italic if italic is None else italic)


def color_hex(color: int) -> str:
    """sRGB int → '#RRGGBB' (her zaman 6 hane: 0x0000ff → '#0000ff', '#ff' değil)."""
    return f"#{color & 0xFFFFFF:06x}"


def color_rgb(color: int) -> tuple[float, float, float]:
    c = color & 0xFFFFFF
    return ((c >> 16) & 0xFF) / 255, ((c >> 8) & 0xFF) / 255, (c & 0xFF) / 255


__all__ = ["TECH_CHARS", "TURKISH_CHARS", "FontFace", "FontRegistry", "color_hex", "color_rgb",
           "default_font_dir", "font_codepoints"]
