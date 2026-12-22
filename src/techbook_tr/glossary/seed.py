"""Alan bazlı kalıcı tohum sözlükler (seed glossary).

Paketle gelen onaylı terimler `glossary/seeds/<alan>.json` içindedir. Kullanıcının kalıcı
tohum sözlüğü proje kaynak kodunun dışında, kullanıcı dizinindedir (varsayılan
`~/.techbook_tr/seeds/<alan>.json`, `TECHBOOK_GLOSSARY__USER_SEED_DIR` ile değişir) ve
`load_seeds` tarafından otomatik birleştirilir: öncelik kullanıcı > ek dizinler > paket.
Bir kitapta onaylanan terimler `save_user_seeds` ile buraya eklenir ve sonraki tüm
kitaplarda otomatik miras alınır.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ..config import Settings
from ..domains import ALL_DOMAINS
from ..schemas.glossary import DomainProfile, Glossary, GlossaryEntry, TermOrigin
from .io import load_glossary, save_glossary

PACKAGE_SEED_DIR = Path(__file__).parent / "seeds"


def user_seed_dir() -> Path:
    """Kullanıcının kalıcı tohum sözlük dizini (ayarlardan; `~` açılmış)."""
    return Settings().glossary.resolved_seed_dir()


def seed_files(domains: Iterable[str], extra_dirs: Iterable[Path] = ()) -> list[Path]:
    dirs: list[Path] = []
    for d in (PACKAGE_SEED_DIR, *extra_dirs):
        if d not in dirs:
            dirs.append(d)
    return [d / f"{dom}.json" for dom in domains for d in dirs if (d / f"{dom}.json").exists()]


def load_seeds(domains: Iterable[str] = ALL_DOMAINS, extra_dirs: Iterable[Path] = (), *,
               user_dir: Path | None = None, include_user: bool = True) -> Glossary:
    """Seçili alanların tohum sözlüklerini birleştirir (paket + ek dizinler + kullanıcı).

    Öncelik: kullanıcı dizini > ek dizinler > paket; alanlar arasında ilk sıradaki alan
    kazanır, ancak kilitli terim kilitsiz terimin yerini alır. `user_dir` verilmezse
    ayarlardaki kalıcı dizin (`~/.techbook_tr/seeds`) kullanılır.
    """
    domains = list(domains)
    extra_dirs = [Path(d).expanduser() for d in extra_dirs]
    if include_user:
        extra_dirs.append(Path(user_dir).expanduser() if user_dir else user_seed_dir())
    by_key: dict[str, GlossaryEntry] = {}
    used: list[str] = []
    for dom in domains:
        files = [f for f in seed_files([dom], extra_dirs)]
        layer: dict[str, GlossaryEntry] = {}
        for f in files:  # paket önce, kullanıcı sonra (üstüne yazar)
            for e in load_glossary(f).entries:
                layer[e.key()] = e.model_copy(update={
                    "origin": TermOrigin.SEED, "domains": sorted(set(e.domains) | {dom}),
                })
            used.append(f"package:{f.name}" if f.parent == PACKAGE_SEED_DIR else f"user:{f}")
        for k, e in layer.items():
            cur = by_key.get(k)
            if cur is None or (e.locked and not cur.locked):
                by_key[k] = e
            elif cur.target == e.target:
                by_key[k] = cur.model_copy(update={"domains": sorted(set(cur.domains) | set(e.domains))})
    profile = DomainProfile(domain=domains[0] if domains else "general", rule_profiles=domains)
    return Glossary(domain=profile, entries=sorted(by_key.values(), key=lambda e: e.key()),
                    seeded_from=used)


def promote_to_seed(g: Glossary, domain: str, seed_dir: Path, *, only_locked: bool = True,
                    keys: Iterable[str] | None = None) -> int:
    """Kitap sözlüğündeki onaylı terimleri `seed_dir/<domain>.json` dosyasına ekler/günceller.

    `only_locked`: kitapta onaylanan (kilitli) ve tohumdan aynen gelmemiş terimler.
    `keys` verilirse yalnızca o terimler (kilitli olmasalar da; kullanıcı açıkça seçti)
    kaydedilir. Kaydedilen terimler kilitli (insan onaylı) olarak saklanır.
    """
    if domain not in ALL_DOMAINS:
        raise ValueError(f"bilinmeyen alan: {domain}")
    wanted = {k.casefold() for k in keys} if keys is not None else None
    seed_dir.mkdir(parents=True, exist_ok=True)
    path = seed_dir / f"{domain}.json"
    base = load_glossary(path) if path.exists() else Glossary(
        domain=DomainProfile(domain=domain, rule_profiles=[domain]))
    by_key = {e.key(): e for e in base.entries}
    n = 0
    for e in g.entries:
        if wanted is not None:
            if e.key().casefold() not in wanted:
                continue
        elif only_locked and (not e.locked or e.origin is TermOrigin.SEED):
            continue  # zaten tohumdan gelen (değiştirilmemiş) terim tekrar yazılmaz
        by_key[e.key()] = e.model_copy(update={
            "origin": TermOrigin.SEED, "frequency": 0, "first_seen_block": None, "locked": True,
            "domains": sorted(set(e.domains) | {domain}),
        })
        n += 1
    entries = sorted(by_key.values(), key=lambda e: e.key())
    save_glossary(base.model_copy(update={"entries": entries}), path)
    return n


def save_user_seeds(g: Glossary, domain: str | None = None, *, keys: Iterable[str] | None = None,
                    only_locked: bool = True, user_dir: Path | None = None) -> tuple[int, Path]:
    """Onaylı terimleri kullanıcının kalıcı tohum sözlüğüne yazar → (terim sayısı, dosya).

    `domain` verilmezse kitabın birincil alanı kullanılır.
    """
    dom = domain or g.domain.domain
    d = Path(user_dir).expanduser() if user_dir else user_seed_dir()
    n = promote_to_seed(g, dom, d, only_locked=only_locked, keys=keys)
    return n, d / f"{dom}.json"
