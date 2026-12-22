"""Kitap sözlüğü aşaması (pipeline `glossary` adımı): tohum + çıkarım + isteğe bağlı otomatik çeviri.

`BookGlossaryBuilder(ir, partial_path, base)`:
- aday terimleri kitaptan çıkarır (`extractor.py`), paket + kullanıcı tohumlarını birleştirir;
- `auto=True` ise karşılıksız yeni terimleri (en çok `max_terms`) `TermTranslator` ile küçük
  partiler hâlinde çevirir; her parti `ProgressEvent` yayınlar ve ara sözlüğü
  `partial_path`'e yazar → iptal/kesintide `--resume` yalnızca kalan terimleri çevirir;
- `base` (önceki/kullanıcı düzenlemeli glossary.json) verilirse ona asla dokunmaz, yalnızca
  eksik terimleri ekler.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ..languages import CJK_LETTER_RE, is_cjk_lang
from ..progress import EventKind, Stage, emit
from ..schemas.document import DocumentIR
from ..schemas.glossary import DomainProfile, Glossary, TermOrigin
from .builder import TermTranslator, build_glossary, pending_candidates
from .extractor import AMBIGUOUS_UNITS, TermSource, extract_candidates
from .io import dumps_glossary, load_glossary
from .morph import is_common_word, is_stopword
from .seed import load_seeds

TermTranslatorFactory = Callable[[], TermTranslator]


def _atomic_save(g: Glossary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(dumps_glossary(g), encoding="utf-8")
    tmp.replace(path)


def _count_cjk_hits(g: Glossary, ir: DocumentIR) -> Glossary:
    """CJK tohum terimlerinin kitaptaki geçiş sayısı (boşluksuz metinde alt dize sayımı)."""
    text = "\n".join(b.source_text for b in ir.iter_blocks_in_reading_order())
    entries = []
    for e in g.entries:
        n = text.count(e.source) if CJK_LETTER_RE.search(e.source) and e.frequency == 0 else 0
        entries.append(e.model_copy(update={"frequency": n}) if n else e)
    return g.model_copy(update={"entries": entries})


class BookGlossaryBuilder:
    """Pipeline'ın `glossary_builder`'ı: `builder(ir, partial_path=None, base=None) → Glossary`."""

    def __init__(self, domains: Sequence[str], *, auto: bool = False, max_terms: int = 150,
                 batch_size: int = 15, translator: TermTranslator | None = None,
                 translator_factory: TermTranslatorFactory | None = None,
                 seed_dirs: Sequence[Path] = (), user_seed_dir: Path | None = None,
                 base: Glossary | None = None, source_lang: str | None = None) -> None:
        self.domains = list(domains)
        #: Kaynak dil; None → kitabın `ir.source_lang`'ı (pipeline çözümü) kullanılır
        self.source_lang = source_lang
        self.auto = auto
        self.max_terms = max_terms
        self.batch_size = batch_size
        self._translator = translator
        self._factory = translator_factory
        self.seed_dirs = list(seed_dirs)
        self.user_seed_dir = user_seed_dir
        #: Harici/önceden onaylanmış kitap sözlüğü (`--glossary`): terimleri korunur
        self.base = base

    @property
    def key(self) -> dict[str, object]:
        """Checkpoint anahtarı: otomatik çeviri yapıldı mı, hangi sınırla."""
        key: dict[str, object] = {"auto": self.auto,
                                  "max_terms": self.max_terms if self.auto else None,
                                  "domains": self.domains}
        if self.source_lang and self.source_lang != "en":
            key["source_lang"] = self.source_lang
        return key

    def translator(self) -> TermTranslator | None:
        if self._translator is None and self._factory is not None:
            self._translator = self._factory()
        return self._translator

    def __call__(self, ir: DocumentIR, partial_path: Path | None = None,
                 base: Glossary | None = None) -> Glossary:
        g = self._build(ir, partial_path, base)
        if partial_path is not None and partial_path.exists():
            partial_path.unlink()  # sözlük tamamlandı; çağıran glossary.json'a yazar
        return g

    def _build(self, ir: DocumentIR, partial_path: Path | None,
               base: Glossary | None) -> Glossary:
        domains = self.domains
        lang = self.source_lang or ir.source_lang or "en"
        if lang != ir.source_lang:
            ir = ir.model_copy(update={"source_lang": lang})
        cands = extract_candidates(ir, domains)
        seed = load_seeds(domains, self.seed_dirs, user_dir=self.user_seed_dir)
        profile = DomainProfile(domain=domains[0] if domains else "general", rule_profiles=domains)
        if base is None:
            base = self.base
        if partial_path is not None and partial_path.exists():
            part = load_glossary(partial_path)  # yarım kalan otomatik sözlük: kaldığı yerden
            if base is None:
                base = part
            else:
                # Kilitli/insan terimleri `base`'te korunur; yarım kalan otomatik çeviriler eklenir
                have = {e.key() for e in base.entries}
                extra = [e for e in part.entries if e.key() not in have]
                if extra:
                    base = base.model_copy(update={"entries": [*base.entries, *extra]})
            emit(Stage.GLOSSARY, EventKind.INFO,
                 f"Sözlük: yarım kalan otomatik çeviri sürdürülüyor ({len(base.entries)} terim hazır)",
                 entries=len(base.entries))
        g = build_glossary(cands, profile, seed=seed, base=base)
        if is_cjk_lang(lang):
            g = _count_cjk_hits(g, ir)
        matched = sum(1 for e in g.entries if e.origin is TermOrigin.SEED and e.frequency > 0)
        user_files = [s for s in seed.seeded_from if s.startswith("user:")]
        emit(Stage.GLOSSARY, EventKind.INFO,
             f"{len(cands)} aday terim bulundu, {matched} tohum terim kitapta eşleşti "
             f"({len(seed.entries)} tohum terim yüklendi"
             + (f", {len(user_files)} kalıcı kullanıcı sözlüğü" if user_files else "") + ")",
             candidates=len(cands), seed_matched=matched, seed_total=len(seed.entries),
             user_seed_files=len(user_files))
        if not self.auto or self.max_terms <= 0:
            return g
        tr = self.translator()
        if tr is None:
            return g
        if hasattr(tr, "source_lang"):
            tr.source_lang = lang  # terim istemi "Simplified Chinese→Turkish" vb. olur
        # Yalnızca dizinde 1 kez geçip gövdede/başlıklarda hiç görülmeyen adayları ve
        # İngilizce edat/tek-harf belirsiz birimleri ("in", "s", "m"…) oto-sözlüğe alma
        def _auto_eligible(c: Any) -> bool:
            if c.source in AMBIGUOUS_UNITS or is_stopword(c.source):
                return False
            if c.n_words == 1 and c.source.islower() and is_common_word(c.source):
                return False  # genel fiil/zarf/sıfat: otomatik sözlüğe girmez
            return c.frequency > 0 or TermSource.INDEX not in c.sources

        auto_cands = [c for c in cands if _auto_eligible(c)]
        if not auto_cands:
            auto_cands = [c for c in cands
                          if c.source not in AMBIGUOUS_UNITS and not is_stopword(c.source)
                          and not (c.n_words == 1 and c.source.islower()
                                   and is_common_word(c.source))]
        if not pending_candidates(auto_cands, g):
            emit(Stage.GLOSSARY, EventKind.INFO, "Sözlük: tüm terimlerin karşılığı var")
            return g

        def save_partial(part: Glossary) -> None:
            if partial_path is not None:
                _atomic_save(part, partial_path)

        # Önceki (yarım) çalıştırmada otomatik çevrilenler bütçeden düşülür: toplam ≤ max_terms
        already = sum(1 for e in g.entries if e.origin is TermOrigin.EXTRACTED)
        budget = max(0, self.max_terms - already)
        return build_glossary(auto_cands, profile, base=g, translator=tr, max_terms=budget,
                              batch_size=self.batch_size, on_batch=save_partial,
                              progress_offset=already)


__all__ = ["BookGlossaryBuilder", "TermTranslatorFactory"]
