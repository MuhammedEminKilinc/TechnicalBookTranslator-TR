"""Çeviri birimleri, yer tutucular ve sayfa/bölüm paketleri.

Paketleme: ardışık birimler `[b001]...[/b001]` etiketleriyle 400–600 kelimelik
`TranslationBatch` içinde tek LLM çağrısıyla çevrilir; yanıt etiket bazında geri ayrıştırılır.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from enum import StrEnum

from pydantic import Field, computed_field, model_validator

from ..languages import is_cjk_char
from .document import FontInfo
from .geometry import Strict


class PlaceholderKind(StrEnum):
    MATH = "MATH"
    SYM = "SYM"  # sözel formül içindeki tek sembol (=, ×)
    CODE = "CODE"
    URL = "URL"
    CMD = "CMD"
    REF = "REF"  # Figure 1-7, Listing 3
    UNIT = "UNIT"  # sayı + sembol/SI birimi: 4.7 kΩ, 25 MPa, Ø12, ±0.05
    TERM = "TERM"  # KEEP politikalı glossary terimi


PLACEHOLDER_RE = re.compile(r"<(MATH|SYM|CODE|URL|CMD|REF|UNIT|TERM)_(\d{3,})>")
#: Stil etiketleri: çeviride korunur, reconstruction'da insert_htmlbox ile basılır.
STYLE_TAG_RE = re.compile(r"</?(b|i)>")
BATCH_TAG_RE = re.compile(r"\[(b\d{3})\](.*?)\[/\1\]", re.DOTALL)
LOOSE_BATCH_TAG_RE = re.compile(r"\[/?b\d{3}\]")


class Placeholder(Strict):
    token: str = Field(pattern=PLACEHOLDER_RE.pattern.join("^$"))
    kind: PlaceholderKind
    original: str = Field(min_length=1)
    span_font: FontInfo | None = None

    @model_validator(mode="after")
    def _kind_matches(self) -> Placeholder:
        if not self.token.startswith(f"<{self.kind.value}_"):
            raise ValueError(f"token türü uyuşmuyor: {self.token} / {self.kind}")
        return self


class ModelTier(StrEnum):
    FAST = "fast"
    STRONG = "strong"


def placeholder_multiset(text: str) -> Counter[str]:
    return Counter(m.group(0) for m in PLACEHOLDER_RE.finditer(text))


def style_tags_balanced(text: str) -> bool:
    stack: list[str] = []
    for m in STYLE_TAG_RE.finditer(text):
        tag, closing = m.group(1), m.group(0).startswith("</")
        if not closing:
            stack.append(tag)
        elif not stack or stack.pop() != tag:
            return False
    return not stack


def text_word_count(text: str) -> int:
    """Boşlukla ayrılmış kelimeler + CJK karakterlerin yarısı (yukarı yuvarlanır)."""
    cjk = sum(1 for c in text if is_cjk_char(c) and not c.isspace())
    if not cjk:
        return len(text.split())
    rest = "".join(" " if is_cjk_char(c) else c for c in text)
    return math.ceil(cjk / 2) + len(rest.split())


def unit_fingerprint(unit: "TranslationUnit") -> str:
    """Birim metninin yer tutucu numarasından bağımsız parmak izi (belge boyu benzersiz token'lardan etkilenmez)."""
    order: list[str] = []
    for m in PLACEHOLDER_RE.finditer(unit.masked_text):
        if m.group(0) not in order:
            order.append(m.group(0))
    local = {t: f"<{t[1:t.index('_')]}_{i + 1:03d}>" for i, t in enumerate(order)}
    norm = PLACEHOLDER_RE.sub(lambda m: local[m.group(0)], unit.masked_text)
    import hashlib

    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


class TranslationUnit(Strict):
    """Mantıksal bir paragraf/blok. Sayfa veya sütun sınırını aşabilir."""

    id: str
    block_ids: list[str] = Field(min_length=1)
    source_text: str
    masked_text: str  # yer tutucu + <b>/<i> stil etiketli
    placeholders: list[Placeholder] = []
    active_terms: list[str] = []
    section_path: list[str] = []
    char_budget: int | None = Field(default=None, gt=0)
    #: Aynı gruptaki ardışık birimler (tablo hücreleri) mümkünse aynı pakette çevrilir
    group_id: str | None = None

    @model_validator(mode="after")
    def _placeholders_match_text(self) -> TranslationUnit:
        in_text = placeholder_multiset(self.masked_text)
        declared = Counter(p.token for p in self.placeholders)
        if in_text != declared:
            raise ValueError(f"{self.id}: masked_text ile placeholders uyuşmuyor")
        if not style_tags_balanced(self.masked_text):
            raise ValueError(f"{self.id}: dengesiz <b>/<i> etiketi")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def word_count(self) -> int:
        """Kelime sayısı; CJK karakterler boşluksuz aktığından iki karakter ≈ bir kelime sayılır."""
        return text_word_count(PLACEHOLDER_RE.sub(" X ", self.masked_text))


class TranslationBatch(Strict):
    """Bir LLM çağrısına giden paket: ardışık birimler + bağlam + model katmanı."""

    id: str
    units: list[TranslationUnit] = Field(min_length=1)
    context_before: list[str] = []  # önceki 1–2 paragrafın ÇEVRİLMİŞ hali
    tier: ModelTier = ModelTier.FAST

    @model_validator(mode="after")
    def _limit(self) -> TranslationBatch:
        if len(self.units) > 999:
            raise ValueError("bir pakette en fazla 999 birim olabilir")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def word_count(self) -> int:
        return sum(u.word_count for u in self.units)

    def tag(self, i: int) -> str:
        return f"b{i + 1:03d}"

    def to_tagged_text(self) -> str:
        return "\n".join(f"[{self.tag(i)}]{u.masked_text}[/{self.tag(i)}]" for i, u in enumerate(self.units))

    def parse_tagged_response(self, response: str) -> dict[str, str]:
        """LLM yanıtını unit_id → çeviri olarak ayrıştırır.

        Eksik, fazla veya tekrarlanan etiket `BatchIntegrityError` fırlatır; çağıran
        paketi ikiye bölüp yeniden dener.
        """
        found: dict[str, str] = {}
        for m in BATCH_TAG_RE.finditer(response):
            tag = m.group(1)
            if tag in found:
                raise BatchIntegrityError(f"tekrarlanan etiket: {tag}")
            body = m.group(2).strip()
            if LOOSE_BATCH_TAG_RE.search(body):
                raise BatchIntegrityError(f"iç içe/kaçak etiket: {tag}")
            found[tag] = body
        expected = {self.tag(i) for i in range(len(self.units))}
        missing, extra = expected - found.keys(), found.keys() - expected
        if missing or extra:
            raise BatchIntegrityError(f"eksik={sorted(missing)} fazla={sorted(extra)}")
        return {u.id: found[self.tag(i)] for i, u in enumerate(self.units)}


class BatchIntegrityError(ValueError):
    pass


class TranslationStatus(StrEnum):
    OK = "ok"
    REPAIRED = "repaired"
    FAILED = "failed"
    SKIPPED = "skipped"
    HUMAN_EDITED = "human_edited"


class TranslationResult(Strict):
    unit_id: str
    masked_translation: str
    translation: str
    model: str
    attempts: int = Field(ge=1)
    status: TranslationStatus
    placeholder_ok: bool
    term_violations: list[str] = []
    length_ratio: float = Field(ge=0)
    confidence: float = Field(default=1.0, ge=0, le=1)
    cost_usd: float = Field(default=0.0, ge=0)
    #: Çevrilen birimin parmak izi (`unit_fingerprint`): checkpoint başka bir bloğa uymasın
    src_hash: str | None = None
