"""Tanı aracı: bir sayfa bölgesinin ham PyMuPDF verisini kısa metin olarak döker.

Kullanım:
    python scripts/dump_raw.py kitap.pdf --page 5 --clip 40,340,500,400 [--chars] [--drawings]

Her satır: bbox, yön, span'ler (font, boyut, bayraklar, metin). Normal metinde olup
TEXT_INHIBIT_SPACES metninde olmayan (PyMuPDF'in sentezlediği) boşluklar için iki yandaki
glif aralığı punto oranı olarak yazılır: [syn gap=0.12em].
"""

from __future__ import annotations

import argparse
from typing import Any

import pymupdf


def _lines(page: pymupdf.Page, clip: pymupdf.Rect, inhibit: bool) -> list[dict[str, Any]]:
    flags = pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP
    if inhibit:
        flags |= pymupdf.TEXT_INHIBIT_SPACES
    d = page.get_text("rawdict", flags=flags, clip=clip, sort=False)
    return [ln for b in d["blocks"] if b.get("type", 0) == 0 for ln in b["lines"]]


def _fmt(t: Any) -> str:
    return "(" + ",".join(f"{v:.1f}" for v in t) + ")"


def _synth_gaps(ln: dict[str, Any], alt: dict[str, Any] | None) -> list[str]:
    chars = [c for s in ln["spans"] for c in s["chars"]]
    if alt is None:
        return []
    alt_chars = [c["c"] for s in alt["spans"] for c in s["chars"]]
    out, j = [], 0
    size = max(s["size"] for s in ln["spans"]) or 1
    for i, c in enumerate(chars):
        if j < len(alt_chars) and alt_chars[j] == c["c"]:
            j += 1
            continue
        if c["c"] == " " and 0 < i < len(chars) - 1:
            prev, nxt = chars[i - 1], chars[i + 1]
            gap = (nxt["bbox"][0] - prev["bbox"][2]) / size
            out.append(f"'{prev['c']}|{nxt['c']}' gap={gap:.2f}em")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--page", type=int, required=True)
    ap.add_argument("--clip", default="")
    ap.add_argument("--chars", action="store_true", help="her glifin x0-x1 değerini yaz")
    ap.add_argument("--drawings", action="store_true")
    a = ap.parse_args()
    doc = pymupdf.open(a.pdf)
    page = doc[a.page]
    clip = pymupdf.Rect(*map(float, a.clip.split(","))) if a.clip else page.rect
    print(f"## sayfa {a.page} clip={_fmt(clip)}")
    alt = {(round(ln["bbox"][0]), round(ln["bbox"][1])): ln for ln in _lines(page, clip, True)}
    for ln in _lines(page, clip, False):
        key = (round(ln["bbox"][0]), round(ln["bbox"][1]))
        print(f"LINE {_fmt(ln['bbox'])} dir={_fmt(ln['dir'])} wmode={ln.get('wmode', 0)}")
        for s in ln["spans"]:
            text = "".join(c["c"] for c in s["chars"])
            print(f"  SPAN {_fmt(s['bbox'])} {s['font']} {s['size']:.2f} fl={s['flags']} "
                  f"col={s['color']:06x} {text!r}")
            if a.chars:
                print("    " + " ".join(f"{c['c']}:{c['bbox'][0]:.1f}-{c['bbox'][2]:.1f}" for c in s["chars"]))
        al = alt.get(key)
        if al is not None:
            alt_text = "".join(c["c"] for s in al["spans"] for c in s["chars"])
            print(f"  INHIBIT {alt_text!r}")
        gaps = _synth_gaps(ln, al)
        if gaps:
            print("  SYNTH " + "; ".join(gaps))
    if a.drawings:
        for d in page.get_drawings():
            r = d["rect"]
            if not r.intersects(clip) and not (r.width == 0 or r.height == 0):
                continue
            if not clip.contains(r) and not r.intersects(clip):
                continue
            fill = d.get("fill")
            print(f"DRAW {d.get('type')} {_fmt(r)} items={len(d['items'])} "
                  f"fill={fill} width={d.get('width')}")
    for info in page.get_image_info():
        if pymupdf.Rect(info["bbox"]).intersects(clip):
            print(f"IMAGE {_fmt(info['bbox'])}")


if __name__ == "__main__":
    main()
