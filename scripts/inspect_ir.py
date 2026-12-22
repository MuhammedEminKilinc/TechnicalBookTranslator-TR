"""Ingestion çıktısını incelemek için: blok listesi (blocks.txt), IR JSON ve renkli overlay PNG'leri.

Kullanım:
    python scripts/inspect_ir.py kitap.pdf --out books/inspect [--pages 0,2] [--domains electrical,electronics]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pymupdf

from techbook_tr.domains import ALL_DOMAINS
from techbook_tr.ingestion import PyMuPDFBackend
from techbook_tr.schemas import BlockKind

COLORS: dict[BlockKind, tuple[float, float, float]] = {
    BlockKind.PARAGRAPH: (0.0, 0.45, 0.9),
    BlockKind.HEADING: (0.55, 0.0, 0.75),
    BlockKind.LIST_ITEM: (0.0, 0.6, 0.6),
    BlockKind.CAPTION: (0.9, 0.5, 0.0),
    BlockKind.RUNNING_HEADER: (0.5, 0.5, 0.5),
    BlockKind.PAGE_NUMBER: (0.3, 0.3, 0.3),
    BlockKind.CODE: (0.1, 0.6, 0.1),
    BlockKind.FORMULA: (0.85, 0.0, 0.0),
    BlockKind.VERBAL_EQUATION: (0.9, 0.2, 0.6),
    BlockKind.DIAGRAM_LABEL: (0.6, 0.4, 0.2),
    BlockKind.DRAWING_CALLOUT: (0.95, 0.7, 0.0),
    BlockKind.COPYRIGHT: (0.7, 0.7, 0.7),
    BlockKind.TABLE: (0.2, 0.2, 0.8),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--out", type=Path, default=Path("inspect"))
    ap.add_argument("--pages", default=None, help="0 tabanlı, virgülle: 0,2,5")
    ap.add_argument("--domains", default=",".join(ALL_DOMAINS))
    ap.add_argument("--dpi", type=int, default=110)
    args = ap.parse_args()

    pages = [int(p) for p in args.pages.split(",")] if args.pages else None
    backend = PyMuPDFBackend(domains=tuple(d for d in args.domains.split(",") if d))
    ir = backend.analyze(args.pdf, pages=pages)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ir.json").write_text(ir.model_dump_json(indent=1), encoding="utf-8")

    lines_out: list[str] = []
    with pymupdf.open(args.pdf) as doc:
        for p in ir.pages:
            lines_out.append(
                f"=== sayfa {p.index} ({p.width:.0f}x{p.height:.0f}) tür={p.kind.value} "
                f"sütun={p.columns} şekil={[tuple(round(v) for v in f.as_tuple()) for f in p.figure_regions]}"
            )
            page = doc[p.index]
            shape = page.new_shape()
            for f in p.figure_regions:
                shape.draw_rect(pymupdf.Rect(f.as_tuple()))
                shape.finish(color=(1, 0, 0), width=1.5, dashes="[6 3] 0")
            for b in p.blocks:
                color = COLORS.get(b.kind, (0, 0, 0))
                shape.draw_rect(pymupdf.Rect(b.bbox.as_tuple()))
                shape.finish(color=color, width=0.8)
                for band in b.line_bands:
                    shape.draw_rect(pymupdf.Rect(band.as_tuple()))
                    shape.finish(color=color, width=0.3, dashes="[2 2] 0")
                shape.insert_text((b.bbox.x0, max(b.bbox.y0 - 1, 6)),
                                  f"{b.reading_order}:{b.kind.value[:4]}", fontsize=5, color=color)
                text = b.source_text if b.translatable else " | ".join(ln.text.strip() for ln in b.lines)
                bb = " ".join(f"{v:.0f}" for v in b.bbox.as_tuple())
                lines_out.append(
                    f"{b.id} {b.kind.value:<15} {'T' if b.translatable else '-'} "
                    f"col={b.column} [{bb}] bands={len(b.line_bands)} "
                    f"skip={b.skip_reason.value if b.skip_reason else ''} | {text[:110]!r}"
                )
            shape.commit()
            page.get_pixmap(dpi=args.dpi).save(args.out / f"page_{p.index:04d}.png")
    (args.out / "blocks.txt").write_text("\n".join(lines_out), encoding="utf-8")
    print(f"{len(ir.pages)} sayfa -> {args.out}")


if __name__ == "__main__":
    main()
