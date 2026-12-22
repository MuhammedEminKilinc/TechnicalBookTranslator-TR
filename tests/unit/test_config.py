from __future__ import annotations

import pytest
from pydantic import ValidationError

from techbook_tr.config import LLMProfile, Settings


def test_default_profiles() -> None:
    s = Settings()
    assert s.active_profile.kind == "local"  # varsayılan: yerel Ollama
    local = s.profiles["local"]
    assert local.api_base == "http://localhost:11434"
    assert local.max_concurrency == 1  # 8 GB VRAM: tek istek
    assert s.layout.release_gpu_after_layout


def test_profile_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TECHBOOK_PROFILE", "local")
    assert Settings().active_profile.kind == "local"


def test_unknown_profile_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TECHBOOK_PROFILE", "yok")
    with pytest.raises(ValidationError, match="bilinmeyen profil"):
        Settings()


def test_batch_window_validated() -> None:
    with pytest.raises(ValidationError):
        LLMProfile(kind="api", fast_model="a", strong_model="b",
                   batch_min_words=700, batch_max_words=600)


def test_local_profile_qwen3_think_options() -> None:
    local = Settings().profiles["local"]
    assert local.fast_model == local.strong_model == "ollama_chat/qwen3:8b"
    # Normal çeviri düşünmesiz, onarım düşünerek; Ollama bağlam/keep_alive varsayılanları ekli
    assert local.request_extra_body() == {
        "keep_alive": "15m", "options": {"num_ctx": 8192, "seed": 42}, "think": False,
    }
    assert local.request_extra_body(repair=True) == {
        "keep_alive": "15m", "options": {"num_ctx": 8192, "seed": 42}, "think": True,
    }
    # API profilinde think gönderilmez
    assert Settings().profiles["api"].request_extra_body(repair=True) == {}


def test_think_override_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TECHBOOK_PROFILES__LOCAL__THINK_ON_REPAIR", "false")
    s = Settings()
    assert s.profiles["local"].request_extra_body(repair=True)["think"] is False
