"""Terim sözlüğü: otomatik çıkarım, alan tohum sözlükleri, harici inceleme, eşleştirme."""

from .auto import BookGlossaryBuilder
from .builder import (
    FakeTermTranslator,
    LLMTermTranslator,
    TermTranslator,
    build_glossary,
    pending_candidates,
)
from .extractor import ExtractorConfig, TermCandidate, TermExtractor, TermSource, extract_candidates
from .io import (
    build_prompt_pack,
    dumps_glossary,
    export_candidates,
    import_reviewed,
    load_glossary,
    save_glossary,
)
from .matcher import TermMatcher, format_terms_for_prompt
from .seed import PACKAGE_SEED_DIR, load_seeds, promote_to_seed, save_user_seeds, user_seed_dir

__all__ = [
    "PACKAGE_SEED_DIR", "BookGlossaryBuilder", "ExtractorConfig", "FakeTermTranslator", "LLMTermTranslator",
    "TermCandidate", "TermExtractor", "TermMatcher", "TermSource", "TermTranslator",
    "build_glossary", "build_prompt_pack", "dumps_glossary", "export_candidates",
    "extract_candidates", "format_terms_for_prompt", "import_reviewed", "load_glossary",
    "load_seeds", "pending_candidates", "promote_to_seed", "save_glossary", "save_user_seeds",
    "user_seed_dir",
]
