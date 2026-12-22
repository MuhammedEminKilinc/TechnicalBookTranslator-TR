"""Model yönlendirme + retry (tenacity) + hız sınırı (aiolimiter) + eşzamanlılık.

`local` profil: normal çeviri `think=False`, onarım `think=True` (profilin `think_on_repair`).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from aiolimiter import AsyncLimiter
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from ..config import LLMProfile
from ..schemas.translation import ModelTier

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*\Z", re.DOTALL)

Message = dict[str, str]
ACompletion = Callable[..., Awaitable[Any]]


def strip_think(text: str) -> str:
    out = _THINK_RE.sub("", text)
    return _THINK_UNCLOSED_RE.sub("", out).strip()


def retryable_errors() -> tuple[type[BaseException], ...]:
    errs: list[type[BaseException]] = [TimeoutError, ConnectionError]
    try:
        from litellm import exceptions as le

        for name in ("Timeout", "APIConnectionError", "RateLimitError", "ServiceUnavailableError",
                     "InternalServerError"):
            exc = getattr(le, name, None)
            if isinstance(exc, type):
                errs.append(exc)
    except ImportError:  # pragma: no cover
        pass
    return tuple(errs)


#: Geçici sunucu hataları (Ollama "prediction aborted" → 500, model yeniden yükleniyor → 503)
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
_RETRYABLE_NAMES = frozenset({"InternalServerError", "ServiceUnavailableError", "APIConnectionError",
                              "Timeout", "RateLimitError", "BadGatewayError"})
_TRANSIENT_MSG_RE = re.compile(r"prediction aborted|server busy|model is loading|"
                               r"connection (?:reset|refused|aborted)|temporarily unavailable",
                               re.IGNORECASE)


def is_retryable(exc: BaseException) -> bool:
    """Geçici hata mı: bilinen sınıf, 5xx/429 durum kodu ya da geçici Ollama mesajı.

    litellm sürümleri Ollama hatasını farklı sınıflarla sarabiliyor (InternalServerError,
    APIError, OllamaError); sınıf adı + durum kodu + mesajla sürümden bağımsız tanınır.
    """
    if isinstance(exc, retryable_errors()):
        return True
    if any(c.__name__ in _RETRYABLE_NAMES for c in type(exc).__mro__):
        return True
    code = getattr(exc, "status_code", None)
    if isinstance(code, int) and code in RETRYABLE_STATUS:
        return True
    return bool(_TRANSIENT_MSG_RE.search(str(exc)))


class TruncatedOutputError(Exception):
    """Model yanıtı `finish_reason=length` ile kesildi: aynı istek aynı sonucu verir, paket bölünmeli."""


@dataclass
class ChatReply:
    text: str
    model: str
    cached: bool = False
    cache_key: str | None = None


class ModelRouter:
    def __init__(self, profile: LLMProfile, *, acompletion: ACompletion | None = None,
                 max_attempts: int = 6, wait_min: float = 2.0, wait_max: float = 30.0,
                 temperature: float = 0.0) -> None:
        self.profile = profile
        self._acompletion = acompletion
        self.max_attempts = max_attempts
        self.wait_min, self.wait_max = wait_min, wait_max
        self.temperature = temperature
        self._loop: asyncio.AbstractEventLoop | None = None
        self._limiter: AsyncLimiter | None = None
        self._sem: asyncio.Semaphore | None = None
        self.calls = 0

    def model_for(self, tier: ModelTier = ModelTier.FAST, repair: bool = False) -> str:
        if repair or tier is ModelTier.STRONG:
            return self.profile.strong_model
        return self.profile.fast_model

    def request_params(self, repair: bool = False) -> dict[str, Any]:
        """Önbellek anahtarına da giren çağrı parametreleri (model hariç)."""
        params: dict[str, Any] = {"temperature": self.temperature}
        extra = self.profile.request_extra_body(repair=repair)
        if extra:
            params["extra_body"] = extra
        return params

    def _gates(self) -> tuple[AsyncLimiter, asyncio.Semaphore]:
        """Hız sınırı + eşzamanlılık; her olay döngüsü için yeniden kurulur."""
        loop = asyncio.get_running_loop()
        if self._loop is not loop or self._limiter is None or self._sem is None:
            self._loop = loop
            self._limiter = AsyncLimiter(self.profile.requests_per_minute, 60)
            self._sem = asyncio.Semaphore(self.profile.max_concurrency)
        return self._limiter, self._sem

    async def complete(self, messages: list[Message], *, tier: ModelTier = ModelTier.FAST,
                       repair: bool = False) -> ChatReply:
        acompletion = self._acompletion
        if acompletion is None:
            import litellm

            acompletion = litellm.acompletion
        model = self.model_for(tier, repair)
        kwargs: dict[str, Any] = {"model": model, "messages": messages,
                                  "timeout": self.profile.timeout_s, **self.request_params(repair)}
        if self.profile.api_base:
            kwargs["api_base"] = self.profile.api_base
        limiter, sem = self._gates()
        retrying = AsyncRetrying(
            stop=stop_after_attempt(self.max_attempts),
            wait=wait_exponential(min=self.wait_min, max=self.wait_max),
            retry=retry_if_exception(is_retryable), reraise=True,
        )
        resp: Any = None
        async for attempt in retrying:
            with attempt:
                async with sem, limiter:
                    self.calls += 1
                    resp = await acompletion(**kwargs)
        choice = resp.choices[0]
        content = choice.message.content or ""
        if getattr(choice, "finish_reason", None) == "length":
            raise TruncatedOutputError(f"{model} yanıtı bağlam/çıktı sınırında kesildi")
        return ChatReply(text=strip_think(content), model=model)


__all__ = ["ChatReply", "ModelRouter", "TruncatedOutputError", "is_retryable", "retryable_errors", "strip_think"]
