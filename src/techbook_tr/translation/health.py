"""Çeviri başlamadan önce yerel LLM (Ollama) sağlık denetimi: sorun varsa anlaşılır hata."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from ..config import LLMProfile


def ollama_model_name(model: str) -> str:
    """'ollama_chat/qwen3:8b' → 'qwen3:8b'."""
    return model.split("/", 1)[-1]


def check_ollama(profile: LLMProfile, *, timeout: float = 3.0) -> None:
    """Ollama çalışmıyorsa ya da model kurulu değilse `RuntimeError` fırlatır.

    Aksi hâlde ilk pakette tüm birimler çağrı hatasıyla düşer ve saatler boşa gider.
    Yalnızca yerel (ollama) profilde çalışır; API profilinde ağ denetimi yapılmaz.
    """
    if profile.kind != "local" or not profile.fast_model.startswith("ollama"):
        return
    base = (profile.api_base or "http://localhost:11434").rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=timeout) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise RuntimeError(f"Ollama'ya ulaşılamıyor ({base}): {exc}. Ollama'yı başlatın "
                           "(ollama serve) ve işi 'Devam Et' ile sürdürün.") from exc
    have = {m.get("name", "") for m in tags.get("models", []) if isinstance(m, dict)}
    have |= {n.removesuffix(":latest") for n in have}
    need = {profile.fast_model, profile.strong_model}
    missing = sorted(ollama_model_name(m) for m in need if ollama_model_name(m) not in have)
    if missing:
        raise RuntimeError(f"Ollama'da model kurulu değil: {', '.join(missing)} "
                           f"(ollama pull {missing[0]})")


__all__ = ["check_ollama", "ollama_model_name"]
