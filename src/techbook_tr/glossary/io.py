"""Sözlük dosyaları ve harici inceleme paketi (Prompt Pack).

- `glossary.json`: kararlı sıralı (anahtar sırası sabit, terimler alfabetik) → git diff dostu
- `export_candidates`: aday terimler JSON'u (kararlı sıralı)
- `build_prompt_pack`: harici bir sohbete (Claude, ChatGPT vb.) yapıştırılacak hazır metin
- `import_reviewed`: sohbetten dönen JSON'u (çıplak liste, `{"entries": [...]}` veya tam
  `Glossary`; ```json bloklu metin de olur) sözlüğe insan onaylı olarak işler
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..fsutil import atomic_write_text

from pydantic import ValidationError

from ..schemas.geometry import Strict
from ..schemas.glossary import DomainProfile, Glossary, GlossaryEntry, TermOrigin, TermPolicy
from .extractor import TermCandidate

PACK_FORMAT_VERSION = 1


def _sorted_entries(entries: list[GlossaryEntry]) -> list[GlossaryEntry]:
    return sorted(entries, key=lambda e: (e.key(), e.source))


def dumps_glossary(g: Glossary) -> str:
    g = g.model_copy(update={"entries": _sorted_entries(g.entries),
                             "seeded_from": sorted(set(g.seeded_from))})
    return json.dumps(g.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"


def save_glossary(g: Glossary, path: Path) -> None:
    atomic_write_text(path, dumps_glossary(g))


def load_glossary(path: Path) -> Glossary:
    return Glossary.model_validate_json(path.read_text(encoding="utf-8"))


# --- adaylar ve prompt paketi ---------------------------------------------------------------
def _candidate_rows(cands: list[TermCandidate], draft: Glossary | None) -> list[dict[str, Any]]:
    rows = []
    for c in sorted(cands, key=lambda c: (c.source.casefold(), c.source)):
        row: dict[str, Any] = {
            "source": c.source, "frequency": c.frequency,
            "sources": [s.value for s in c.sources], "variants": c.variants,
        }
        if draft is not None and (e := draft.lookup(c.source)) is not None:
            row["target"] = e.target
            row["policy"] = e.policy.value
        rows.append(row)
    return rows


def export_candidates(cands: list[TermCandidate], profile: DomainProfile, path: Path,
                      draft: Glossary | None = None) -> None:
    data = {
        "format": "techbook_tr.candidates", "version": PACK_FORMAT_VERSION,
        "domain": profile.model_dump(mode="json"), "candidates": _candidate_rows(cands, draft),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_prompt_pack(cands: list[TermCandidate], profile: DomainProfile,
                      examples: list[GlossaryEntry] = (), draft: Glossary | None = None) -> str:  # type: ignore[assignment]
    """Harici sohbete yapıştırılacak, kendi içinde eksiksiz inceleme isteği (Markdown)."""
    rows = _candidate_rows(cands, draft)
    ex = [{"source": e.source, "target": e.target, "policy": e.policy.value} for e in examples]
    domains = ", ".join(profile.rule_profiles or [profile.domain])
    notes = "".join(f"\n- {n}" for n in profile.style_notes)
    return f"""# Teknik terim sözlüğü incelemesi (EN → TR)

Bir İngilizce teknik kitabın Türkçe çevirisi için terim sözlüğü hazırlıyoruz.
Kitabın alanı: **{profile.domain}** (alt alanlar: {domains}).{notes}

## Görev
Aşağıdaki aday listesindeki her terim için Türkçe teknik karşılığı belirle.

## Kurallar
1. Türkiye'deki mühendislik ders kitaplarında ve TSE terminolojisinde yerleşmiş karşılığı kullan.
2. Karşılığı tekil, küçük harfli ve yalın halde yaz (çekim eki olmadan).
3. Birim kısaltmaları, kısaltmalar ve ürün adları aynen kalacaksa `"policy": "keep"` ve `"target": null` yaz.
4. Sabit karşılığı olan terimlerde `"policy": "fixed"` kullan; okurun İngilizcesini de görmesi
   faydalı olan terimlerde `"policy": "gloss_first"` kullan.
5. Çıktıya yalnızca teknik kavramları al; genel kelimeleri listeden çıkar.
6. `target` alanı dolu gelen satırlar önerilen taslaktır; doğruysa aynen koru, değilse düzelt.
7. Gerekirse `note` alanına kısa bir açıklama yaz.

## Onaylı örnekler (bu kitapta da geçerli)
```json
{json.dumps(ex, ensure_ascii=False, indent=2)}
```

## Adaylar ({len(rows)} terim)
```json
{json.dumps(rows, ensure_ascii=False, indent=2)}
```

## Çıktı biçimi
Yalnızca tek bir JSON dizisi döndür:
```json
[{{"source": "...", "target": "...", "policy": "fixed", "note": null}}]
```
"""


# --- geri içe aktarma -----------------------------------------------------------------------
class ImportReport(Strict):
    added: list[str] = []
    updated: list[str] = []
    errors: list[str] = []


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _parse_payload(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for block in reversed(_FENCE.findall(text)):  # sohbette en son JSON bloğu geçerlidir
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            continue
    m = re.search(r"\[\s*\{.*\}\s*\]", text, re.DOTALL)
    if m:
        return json.loads(m.group(0))
    raise ValueError("metinde geçerli JSON bulunamadı")


def import_reviewed(source: Path | str, base: Glossary, *, lock: bool = True
                    ) -> tuple[Glossary, ImportReport]:
    """İncelenmiş terimleri `base` sözlüğüne işler (insan onayı: origin=human, locked=lock).

    İnsan kararı her zaman kazanır; aynı terim varsa güncellenir. Hatalı satırlar atlanır ve
    raporda listelenir.
    """
    text = source.read_text(encoding="utf-8") if isinstance(source, Path) else source
    data = _parse_payload(text)
    rows = data.get("entries", data) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError("beklenen: terim listesi veya {'entries': [...]}")
    by_key = {e.key(): e for e in base.entries}
    rep = ImportReport()
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("source"), str) or not row["source"].strip():
            rep.errors.append(f"#{i}: 'source' yok")
            continue
        row = {k: v for k, v in row.items() if k in GlossaryEntry.model_fields}
        row.setdefault("policy", TermPolicy.KEEP.value if not row.get("target") else TermPolicy.FIXED.value)
        if row["policy"] == TermPolicy.KEEP.value:
            row["target"] = None
        src = row["source"]
        # Önce tam anahtar (case_sensitive=True dahil), sonra büyük/küçük duyarsız eşleşme
        old = by_key.get(src) or by_key.get(src.casefold()) or base.lookup(src)
        old_key = old.key() if old is not None else None
        keep = {} if old is None else {
            k: getattr(old, k) for k in ("frequency", "first_seen_block", "domains", "case_sensitive")
        }
        try:
            e = GlossaryEntry.model_validate(
                {**keep, **row, "origin": TermOrigin.HUMAN.value, "locked": lock}
            )
        except ValidationError as exc:
            rep.errors.append(f"{src}: {exc.errors()[0]['msg']}")
            continue
        if old_key is not None and old_key != e.key():
            by_key.pop(old_key, None)
        (rep.updated if (old is not None or e.key() in by_key) else rep.added).append(e.source)
        by_key[e.key()] = e
    g = base.model_copy(update={"entries": _sorted_entries(list(by_key.values()))})
    return Glossary.model_validate(g.model_dump()), rep
