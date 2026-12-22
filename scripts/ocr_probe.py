"""Taranmış sayfa OCR tanısı: bölgeler, bloklar ve layout öncesi/sonrası VRAM.

    python scripts/ocr_probe.py books/ornek_kitap.pdf --pages 2 [--out out/ocr_probe] [--no-layout]

Her sayfa için <out>/page_NNNN.png: bölgeler (kırmızı = korunan, mavi = metin blokları ve okuma
sırası numarası) çizilir. Bitince nvidia-smi ile kalan VRAM kullanımı yazdırılır.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import time
from pathlib import Path

import pymupdf

from techbook_tr.config import OcrSettings
from techbook_tr.ingestion import OcrBackend
from techbook_tr.reconstruction import parse_pages


def vram() -> str:
    if not shutil.which("nvidia-smi"):
        return "nvidia-smi yok"
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                       capture_output=True, text=True, check=False)
    return r.stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--pages", default=None, help="1 tabanlı: 1-3,5")
    ap.add_argument("--out", type=Path, default=Path("out/ocr_probe"))
    ap.add_argument("--no-layout", action="store_true", help="DocLayout-YOLO olmadan (tam sayfa OCR)")
    ap.add_argument("--mode", default="auto", choices=["auto", "always", "off"])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    with pymupdf.open(a.pdf) as d:
        pages = parse_pages(a.pages, d.page_count)
    print("VRAM önce:", vram())
    t = time.monotonic()
    backend = OcrBackend(settings=OcrSettings(mode=a.mode), auto_detector=not a.no_layout)
    ir = backend.analyze(a.pdf, pages)
    print(f"analiz: {time.monotonic() - t:.1f} sn, OCR sayfaları: {[i + 1 for i in backend.ocr_pages]}")
    print("VRAM layout sonrası (süreç bırakıldı):", vram())
    a.out.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(a.pdf) as d:
        for p in ir.pages:
            print(f"\n=== sayfa {p.index + 1}: {p.kind}, {p.columns} sütun, "
                  f"{len(p.figure_regions)} korunan bölge")
            page = d[p.index]
            for r in p.figure_regions:
                page.draw_rect(pymupdf.Rect(*r.as_tuple()), color=(0.9, 0.1, 0.1), width=1.2)
            for b in sorted(p.blocks, key=lambda b: b.reading_order):
                font = b.lines[0].spans[0].font if b.lines and b.lines[0].spans else None
                size = f"{font.size:.1f}pt #{font.color:06x}" if font else ""
                flag = "" if b.translatable else f" [korunur: {b.skip_reason}]"
                print(f"  {b.reading_order:>2} {b.kind:<15} s{b.column} {size} "
                      f"conf={b.confidence:.2f}{flag} {b.source_text[:80]!r}")
                rect = pymupdf.Rect(*b.bbox.as_tuple())
                page.draw_rect(rect, color=(0.1, 0.3, 0.9), width=0.8)
                page.insert_text((rect.x0, rect.y0 + 6), str(b.reading_order), fontsize=7,
                                 color=(0.1, 0.3, 0.9))
            out = a.out / f"page_{p.index + 1:04d}.png"
            page.get_pixmap(dpi=110).save(out)
            print(f"  → {out}")


if __name__ == "__main__":
    main()
