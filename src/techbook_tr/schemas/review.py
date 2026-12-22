"""İnsan incelemesi: QA'den geçemeyen veya düşük güvenli bloklar için `needs_review.json`.

Akış: pipeline dosyayı yazar → kullanıcı `edited_translation` alanlarını doldurur →
`techbook-tr translate ... --resume` dosyayı içe aktarır ve yalnızca PDF'i yeniden basar.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import Field, model_validator

from .geometry import BBox, Strict
from .qa import IssueCode


class ReviewReason(StrEnum):
    QA_ERROR = "qa_error"
    LOW_CONFIDENCE = "low_confidence"
    TRANSLATION_FAILED = "translation_failed"
    TERM_VIOLATION = "term_violation"
    #: Doğrulama kapısına göre ayrıntılı gerekçeler (v1.4.0)
    MISSING_NUMBER = "missing_number"
    PLACEHOLDER = "placeholder"
    FOREIGN_SCRIPT = "foreign_script"
    LENGTH = "length"
    #: Ağ/model çağrısı hatası: çeviri hiç alınamadı (Devam Et'te yeniden denenir)
    CALL_ERROR = "call_error"
    #: Otomatik hakem/kalite skoru eşiğin altında
    LOW_SCORE = "low_score"


class ReviewDecision(StrEnum):
    PENDING = "pending"
    ACCEPT = "accept"  # mevcut çeviri kabul
    EDITED = "edited"  # edited_translation kullanılır
    KEEP_SOURCE = "keep_source"  # orijinal İngilizce kalsın
    #: İkinci otomatik kontrol (hakem/DeepL) kabul etti; current_translation kullanılır
    AUTO_ACCEPT = "auto_accept"


class ReviewItem(Strict):
    unit_id: str
    block_ids: list[str] = Field(min_length=1)
    page_index: int = Field(ge=0)
    bbox: BBox | None = None
    reasons: list[ReviewReason] = Field(min_length=1)
    issue_codes: list[IssueCode] = []
    source_text: str
    current_translation: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    decision: ReviewDecision = ReviewDecision.PENDING
    edited_translation: str | None = None
    reviewer_note: str | None = None
    #: İkinci kontrolün 0-100 skoru ve kısa notu (otomatik kabul/ret gerekçesi)
    quality_score: float | None = Field(default=None, ge=0, le=100)
    judge_note: str | None = None

    @model_validator(mode="after")
    def _decision_rules(self) -> ReviewItem:
        if self.decision is ReviewDecision.EDITED and not self.edited_translation:
            raise ValueError(f"{self.unit_id}: EDITED kararı için edited_translation zorunlu")
        if self.decision in (ReviewDecision.ACCEPT, ReviewDecision.AUTO_ACCEPT) \
                and self.current_translation is None:
            raise ValueError(f"{self.unit_id}: kabul edilecek çeviri yok")
        return self

    def final_text(self) -> str | None:
        match self.decision:
            case ReviewDecision.EDITED:
                return self.edited_translation
            case ReviewDecision.ACCEPT | ReviewDecision.AUTO_ACCEPT:
                return self.current_translation
            case ReviewDecision.KEEP_SOURCE:
                return self.source_text
            case _:
                return None


class ReviewFile(Strict):
    schema_version: str = "1.0"
    document_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime
    items: list[ReviewItem] = []

    @property
    def pending(self) -> list[ReviewItem]:
        return [i for i in self.items if i.decision is ReviewDecision.PENDING]
