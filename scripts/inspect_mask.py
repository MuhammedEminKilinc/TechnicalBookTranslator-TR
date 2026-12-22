"""Maskeleme incelemesi: her çevrilebilir bloğun maskeli metnini ve yer tutucularını yazar.

Kullanım:
    python scripts/inspect_mask.py kitap.pdf --out books/inspect [--pages 0,1] [--domains electrical]

Çıktı: masked.txt (blok başına: id, tür, maskeli metin, yer tutucular) ve özet sayılar.
Ayrıca her birim için kendi kendine bütünlük kontrolü ve geri dönüş (unmask) kontrolü yapılır.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from techbook_tr.domains import ALL_DOMAINS, get_ruleset
from techbook_tr.ingestion import PyMuPDFBackend
from techbook_tr.protection import IntegrityValidator, mask_block, unmask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--out", default="inspect")
    ap.add_argument("--pages", default="")
    ap.add_argument("--domains", default=",".join(ALL_DOMAINS))
    a = ap.parse_args()
    domains = tuple(d for d in a.domains.split(",") if d)
    pages = [int(p) for p in a.pages.split(",") if p] or None
    ir = PyMuPDFBackend(domains=domains).analyze(Path(a.pdf), pages=pages)
    rules = get_ruleset(domains)
    v = IntegrityValidator()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kinds: Counter[str] = Counter()
    problems = []
    lines = []
    for b in ir.iter_blocks_in_reading_order():
        u = mask_block(b, rules)
        if u is None:
            continue
        for p in u.placeholders:
            kinds[p.kind.value] += 1
        back = unmask(u.masked_text, u.placeholders, translate_refs=False, keep_style_tags=False)
        if re.sub(r"\s+", " ", back).strip() != re.sub(r"\s+", " ", u.source_text).strip():
            problems.append(f"{u.id}: geri dönüş farklı")
        if not v.check(u, u.masked_text).ok:
            problems.append(f"{u.id}: öz-denetim başarısız")
        lines.append(f"{u.id} {b.kind.value} | {u.masked_text}")
        for p in u.placeholders:
            lines.append(f"    {p.token} = {p.original!r}")
    (out / "masked.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(ir.pages)} sayfa, yer tutucular: {dict(kinds)}")
    print("sorun yok" if not problems else "\n".join(problems))
    print(f"-> {out / 'masked.txt'}")


if __name__ == "__main__":
    main()
