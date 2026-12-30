import base64
import json
from collections.abc import AsyncIterator
from urllib.parse import quote

import httpx

from services.orchestrator.platform_context import reported_tokens
from services.orchestrator.providers.base import Provider, ProviderError


class GeminiProvider(Provider):
    name = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str,
        model: str | None,
        daily_budget: int,
        timeout: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(daily_budget=daily_budget, family="gemini")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        request_timeout = httpx.Timeout(timeout, connect=min(timeout, 3.0))
        self.client = httpx.AsyncClient(timeout=request_timeout, transport=transport)

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.model)

    @property
    def capabilities(self) -> frozenset[str]:
        return frozenset({"text", "vision"})

    async def _generate(self, prompt: str, image_bytes: bytes | None, mime_type: str) -> str:
        if not self.api_key or not self.model:
            raise ProviderError("Provider gemini is not configured")
        parts: list[dict[str, object]] = [{"text": prompt}]
        if image_bytes is not None:
            parts.insert(
                0,
                {
                    "inline_data": {
                        "mime_type": mime_type,
                        "data": base64.b64encode(image_bytes).decode("ascii"),
                    }
                },
            )
        url = f"{self.base_url}/models/{quote(self.model, safe='')}:generateContent"
        response = await self.client.post(
            url,
            headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
            json={
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
            },
        )
        if response.is_error:
            raise ProviderError(f"Provider gemini returned HTTP {response.status_code}")
        try:
            data = response.json()
            count = (data.get("usageMetadata") or {}).get("totalTokenCount")
            if isinstance(count, int) and count >= 0:
                reported_tokens.set(count)
            return str(data["candidates"][0]["content"]["parts"][0]["text"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderError("Provider gemini returned an invalid response") from exc

    async def aclose(self) -> None:
        await self.client.aclose()

    async def stream_generate(
        self, prompt: str, image_bytes: bytes | None = None, mime_type: str = "image/png"
    ) -> AsyncIterator[str]:
        if not self.available() or not self.api_key or not self.model:
            raise ProviderError("Provider gemini is unavailable or not configured")
        parts: list[dict[str, object]] = [{"text": prompt}]
        if image_bytes is not None:
            parts.insert(
                0,
                {
                    "inline_data": {
                        "mime_type": mime_type,
                        "data": base64.b64encode(image_bytes).decode("ascii"),
                    }
                },
            )
        url = f"{self.base_url}/models/{quote(self.model, safe='')}:streamGenerateContent?alt=sse"
        self.stats.session_requests += 1
        self.stats.requests_today += 1
        async with self.client.stream(
            "POST",
            url,
            headers={
                "x-goog-api-key": self.api_key,
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
            json={
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
            },
        ) as response:
            if response.is_error:
                self.stats.failures += 1
                raise ProviderError(f"Provider gemini returned HTTP {response.status_code}")
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                try:
                    data = json.loads(line[5:].strip())
                    count = (data.get("usageMetadata") or {}).get("totalTokenCount")
                    if isinstance(count, int) and count >= 0:
                        reported_tokens.set(count)
                    if not data.get("candidates") and data.get("usageMetadata"):
                        continue
                    text = data["candidates"][0]["content"]["parts"][0].get("text")
                except (KeyError, IndexError, TypeError, ValueError) as exc:
                    self.stats.failures += 1
                    raise ProviderError("Provider gemini returned an invalid stream") from exc
                if text:
                    yield str(text)
