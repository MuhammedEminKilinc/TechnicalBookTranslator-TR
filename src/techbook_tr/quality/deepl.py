"""İsteğe bağlı ikinci çeviri motoru: DeepL API (yalnızca başarısız/düşük puanlı birimler).

- Anahtar yalnızca `TECHBOOK_DEEPL__API_KEY` ortam değişkeninden gelir; hiçbir yere yazılmaz,
  hata iletilerine/günlüğe girmez. Anahtar yoksa istemci kapalıdır.
- Dışarı yalnızca metin öbekleri gider (`<x>REF_001</x>` biçiminde sarılmış yer tutucularla);
  yer tutucular `tag_handling=xml` + `ignore_tags=x` ile çevrilmeden korunur.
- Kota: yerel karakter sayacı + `/v2/usage`; kalan oran eşiğin altına inince kendiliğinden kapanır.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from html import escape, unescape

import httpx

from ..config import DeepLSettings
from ..schemas.quality import DeepLUsage
from ..schemas.translation import PLACEHOLDER_RE, STYLE_TAG_RE

_SRC = {"en": "EN", "zh": "ZH", "ja": "JA", "de": "DE"}
_X_BACK = re.compile(r"<x>\s*((?:MATH|SYM|CODE|URL|CMD|REF|UNIT|TERM)_\d{3,})\s*</x>")


class DeepLError(Exception):
    pass


class QuotaExceeded(DeepLError):
    pass


def to_xml(masked: str) -> str:
    """Yer tutucuları `<x>REF_017</x>` yapar, düz metni XML için kaçırır, <b>/<i> korunur."""
    out: list[str] = []
    pos = 0
    for m in re.finditer(f"{PLACEHOLDER_RE.pattern}|{STYLE_TAG_RE.pattern}", masked):
        out.append(escape(masked[pos:m.start()], quote=False))
        tok = m.group(0)
        if PLACEHOLDER_RE.fullmatch(tok):
            out.append(f"<x>{tok[1:-1]}</x>")
        else:
            out.append(tok)
        pos = m.end()
    out.append(escape(masked[pos:], quote=False))
    return "".join(out)


def from_xml(text: str) -> str:
    """`to_xml`in tersi: `<x>REF_017</x>` → `<REF_017>`, kaçışlar açılır."""
    text = _X_BACK.sub(lambda m: f"<{m.group(1)}>", text)
    return unescape(text)


class DeepLClient:
    def __init__(self, settings: DeepLSettings, *, transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.settings = settings
        self._key = settings.api_key.get_secret_value() if settings.api_key else ""
        self._http = httpx.Client(timeout=settings.timeout_s, transport=transport)
        self._sleep = sleep
        self.used_run = 0
        self.units_translated = 0
        self.disabled_reason: str | None = None if settings.active else "anahtar yok / kapalı"
        self._count: int | None = None
        self._limit: int | None = None
        self._usage_loaded = False

    @property
    def enabled(self) -> bool:
        return self.disabled_reason is None

    @property
    def base_url(self) -> str:
        if self.settings.base_url:
            return self.settings.base_url.rstrip("/")
        host = "api-free.deepl.com" if self._key.endswith(":fx") else "api.deepl.com"
        return f"https://{host}"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"DeepL-Auth-Key {self._key}"}

    def close(self) -> None:
        self._http.close()

    def load_usage(self) -> None:
        if self._usage_loaded or not self.enabled:
            return
        self._usage_loaded = True
        try:
            r = self._http.get(f"{self.base_url}/v2/usage", headers=self._headers())
        except httpx.HTTPError as e:
            self.disabled_reason = f"kota okunamadı ({type(e).__name__})"
            return
        if r.status_code == 403:
            self.disabled_reason = "anahtar geçersiz (403)"
            return
        if r.status_code != 200:
            self.disabled_reason = f"kota okunamadı (HTTP {r.status_code})"
            return
        data = r.json()
        self._count = int(data.get("character_count", 0))
        self._limit = int(data.get("character_limit", 0)) or None

    def remaining(self) -> int | None:
        if self._limit is None or self._count is None:
            return None
        return self._limit - self._count - self.used_run

    def can_afford(self, chars: int) -> bool:
        """Kota yeterli mi ve tüketimden sonra kalan oran eşiğin üstünde mi."""
        if not self.enabled:
            return False
        self.load_usage()
        if not self.enabled:
            return False
        rem = self.remaining()
        if rem is None or self._limit is None:
            return True
        if rem - chars < self._limit * self.settings.min_remaining_ratio:
            self.disabled_reason = "kota eşiğin altında"
            return False
        return True

    def translate_masked(self, masked: Sequence[str], source_lang: str = "en") -> list[str]:
        """Yer tutuculu metinleri Türkçeye çevirir; sonuçlar yer tutuculu (masked) biçimde döner."""
        if not self.enabled:
            raise DeepLError(self.disabled_reason or "kapalı")
        xml = [to_xml(m) for m in masked]
        chars = sum(len(x) for x in xml)
        if not self.can_afford(chars):
            raise QuotaExceeded(self.disabled_reason or "kota")
        body = {"text": xml, "target_lang": "TR", "source_lang": _SRC.get(source_lang, "EN"),
                "tag_handling": "xml", "ignore_tags": ["x"], "preserve_formatting": True}
        for attempt in range(3):
            try:
                r = self._http.post(f"{self.base_url}/v2/translate", json=body,
                                    headers=self._headers())
            except httpx.HTTPError as e:
                if attempt == 2:
                    raise DeepLError(f"bağlantı hatası ({type(e).__name__})") from None
                self._sleep(2 ** attempt)
                continue
            if r.status_code == 456:
                self.disabled_reason = "kota doldu (456)"
                raise QuotaExceeded("kota doldu")
            if r.status_code in (403, 401):
                self.disabled_reason = f"anahtar reddedildi ({r.status_code})"
                raise DeepLError(self.disabled_reason)
            if r.status_code in (429, 500, 502, 503, 504):
                if attempt == 2:
                    raise DeepLError(f"HTTP {r.status_code}")
                self._sleep(2 ** (attempt + 1))
                continue
            if r.status_code != 200:
                raise DeepLError(f"HTTP {r.status_code}")
            items = r.json().get("translations", [])
            if len(items) != len(xml):
                raise DeepLError("yanıt sayısı uyuşmuyor")
            self.used_run += chars
            self.units_translated += len(xml)
            return [from_xml(str(i.get("text", ""))) for i in items]
        raise DeepLError("başarısız")  # pragma: no cover

    def usage_report(self) -> DeepLUsage:
        return DeepLUsage(enabled=self.settings.active, chars_used_run=self.used_run,
                          character_count=(self._count + self.used_run
                                           if self._count is not None else None),
                          character_limit=self._limit, units_translated=self.units_translated,
                          disabled_reason=self.disabled_reason)


__all__ = ["DeepLClient", "DeepLError", "QuotaExceeded", "from_xml", "to_xml"]
