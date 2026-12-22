"""Pass 1 çıktısı: alan profili ve terim sözlüğü (insan düzenlemesine uygun JSON)."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import Field, model_validator

from .geometry import Strict


class TermPolicy(StrEnum):
    KEEP = "keep"  # çevrilmez: "Kubernetes", "thread"
    FIXED = "fixed"  # sabit karşılık: "armature" → "endüvi"
    GLOSS_FIRST = "gloss_first"  # ilk geçişte: "endüvi (armature)", sonra yalnızca "endüvi"


class TermOrigin(StrEnum):
    SEED = "seed"  # alanın kalıcı tohum sözlüğünden geldi (önceki kitaplarda onaylandı)
    EXTRACTED = "extracted"  # bu kitabın Pass 1 çıkarımı
    HUMAN = "human"  # kullanıcı ekledi/düzenledi


class GlossaryEntry(Strict):
    source: str = Field(min_length=1)
    target: str | None = None
    policy: TermPolicy
    pos: str | None = None
    case_sensitive: bool = False
    note: str | None = None
    frequency: int = Field(default=0, ge=0)
    first_seen_block: str | None = None
    locked: bool = False  # insan onayladı: LLM değiştiremez
    origin: TermOrigin = TermOrigin.EXTRACTED
    domains: list[str] = []  # boş = alan bağımsız
    #: Terimin kaynak dili (tohum sözlük): boş = İngilizce. Latin yazılı başka kaynak dilde
    #: (ör. Almanca) farklı dilin tohum terimleri uygulanmaz (İngilizce 'die' ≠ Almanca 'die').
    lang: str | None = None

    @model_validator(mode="after")
    def _target_rules(self) -> GlossaryEntry:
        if self.policy is TermPolicy.KEEP and self.target not in (None, self.source):
            raise ValueError(f"KEEP terimin hedefi olamaz: {self.source}")
        if self.policy is not TermPolicy.KEEP and not self.target:
            raise ValueError(f"{self.policy} terim için target zorunlu: {self.source}")
        return self

    def key(self) -> str:
        return self.source if self.case_sensitive else self.source.casefold()


class DomainProfile(Strict):
    domain: str
    #: Etkin ingestion/koruma kural setleri: electrical, electronics, mechanical,
    #: mechatronics, programming (birden çok olabilir).
    rule_profiles: list[str] = []
    subdomains: list[str] = []
    audience: str | None = None
    tone: Literal["formal", "neutral"] = "neutral"
    style_notes: list[str] = []


class Glossary(Strict):
    version: int = 1
    domain: DomainProfile
    entries: list[GlossaryEntry] = []
    #: Bu sözlüğün başlatıldığı tohum sözlük dosyaları (kitaplar arası kalıcı sözlük)
    seeded_from: list[str] = []

    @model_validator(mode="after")
    def _unique(self) -> Glossary:
        keys = [e.key() for e in self.entries]
        dup = {k for k in keys if keys.count(k) > 1}
        if dup:
            raise ValueError(f"tekrarlanan terim(ler): {sorted(dup)}")
        return self

    def merge_seed(self, seed: Glossary) -> Glossary:
        """Tohum terimleri ekler; bu kitapta insan tarafından kilitlenmiş terimler korunur."""
        by_key = {e.key(): e for e in self.entries}
        for s in seed.entries:
            cur = by_key.get(s.key())
            if cur is None or not cur.locked:
                by_key[s.key()] = s.model_copy(update={"origin": TermOrigin.SEED})
        return self.model_copy(update={"entries": sorted(by_key.values(), key=lambda e: e.key())})

    def lookup(self, term: str) -> GlossaryEntry | None:
        for e in self.entries:
            if (term if e.case_sensitive else term.casefold()) == e.key():
                return e
        return None
