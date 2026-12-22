"""Adım 5: çeviri motoru (paketleme, bağlam, LiteLLM, önbellek, doğrulama, onarım, inceleme)."""

from .cache import TranslationCache
from .context import ContextTracker, prepare_batch
from .engine import (
    EngineOutput,
    TranslationEngine,
    drop_duplicate_ref_labels,
    extract_single,
    safe_unmask,
)
from .llm_translator import (
    BatchRequest,
    FakeTranslator,
    LLMTranslator,
    RepairRequest,
    Translator,
    batch_messages,
    repair_messages,
)
from .router import ChatReply, ModelRouter, strip_think
from .segmenter import make_batches, split_batch
from .validator import (
    TranslationValidator,
    ValidationReport,
    load_needs_review,
    term_violations,
    write_needs_review,
)

__all__ = [
    "BatchRequest",
    "ChatReply",
    "ContextTracker",
    "EngineOutput",
    "FakeTranslator",
    "LLMTranslator",
    "ModelRouter",
    "RepairRequest",
    "TranslationCache",
    "TranslationEngine",
    "TranslationValidator",
    "Translator",
    "ValidationReport",
    "batch_messages",
    "drop_duplicate_ref_labels",
    "extract_single",
    "load_needs_review",
    "make_batches",
    "prepare_batch",
    "repair_messages",
    "safe_unmask",
    "split_batch",
    "strip_think",
    "term_violations",
    "write_needs_review",
]
