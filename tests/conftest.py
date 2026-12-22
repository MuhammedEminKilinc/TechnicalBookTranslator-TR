from __future__ import annotations

from pathlib import Path

import pytest

from tests.fixtures.sample_book import SampleManifest, build_sample_pdf


@pytest.fixture(autouse=True)
def isolated_user_seeds(tmp_path_factory: pytest.TempPathFactory,
                        monkeypatch: pytest.MonkeyPatch) -> Path:
    """Testler kullanıcının gerçek ~/.techbook_tr/seeds dizinini okumaz/yazmaz."""
    d = tmp_path_factory.mktemp("user_seeds")
    monkeypatch.setenv("TECHBOOK_GLOSSARY__USER_SEED_DIR", str(d))
    return d


@pytest.fixture(scope="session")
def sample_book(tmp_path_factory: pytest.TempPathFactory) -> SampleManifest:
    """İçeriği bilinen 2 sayfalık sentetik teknik kitap (oturum başına bir kez üretilir)."""
    return build_sample_pdf(tmp_path_factory.mktemp("fixtures") / "sample_book.pdf")


@pytest.fixture
def real_book_path() -> Path | None:
    """İsteğe bağlı PDF: TECHBOOK_REAL_BOOK ortam değişkeniyle verilir (repoya girmez)."""
    import os

    p = os.environ.get("TECHBOOK_REAL_BOOK")
    return Path(p) if p else None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """`live` testleri yalnızca `-m live` ile çalışır (Ollama/API gerektirir)."""
    if "live" in (config.getoption("-m") or ""):
        return
    skip = pytest.mark.skip(reason="canlı LLM testi: -m live ile çalıştırın")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)
