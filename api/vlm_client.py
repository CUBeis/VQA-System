"""
Provider-agnostic Vision-Language Model client
==============================================
Talks to any OpenAI-compatible chat/completions endpoint. Defaults to NVIDIA NIM
(configured in ``utils.config.VLM``). Kept deliberately thin: it forwards a
prepared ``messages`` list and returns the assistant's text — the conversation
logic lives in ``api.chat_service``.

Testability: a client object can be injected, so unit tests never touch the
network and never need to construct real ``openai`` exceptions.
"""

import base64
from typing import List, Dict, Optional, Any

from utils.config import VLM as DEFAULT_VLM


class VLMError(RuntimeError):
    """A VLM request failed."""


class VLMNotConfigured(VLMError):
    """No API key is configured, so the VLM cannot be reached."""


def image_to_data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    """Encode raw image bytes as a base64 ``data:`` URL for the chat API."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _is_rate_limit(exc: Exception) -> bool:
    """Heuristic that avoids coupling to a specific SDK exception class."""
    if getattr(exc, "status_code", None) == 429:
        return True
    return "ratelimit" in type(exc).__name__.lower()


class VLMClient:
    """Thin wrapper over an OpenAI-compatible chat client."""

    def __init__(self, config=DEFAULT_VLM, client: Optional[Any] = None):
        self.config = config
        self._client = client  # injectable for tests

    @property
    def client(self):
        """Lazily build the real OpenAI client pointed at the NIM base URL."""
        if self._client is None:
            if not self.config.is_configured:
                raise VLMNotConfigured(
                    "No VLM API key configured (set NVIDIA_API_KEY). "
                    "Chat is unavailable until a key is provided."
                )
            from openai import OpenAI  # imported lazily so tests don't need it
            self._client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                # Our own loop handles retries; the SDK's hidden retries would
                # stack timeouts into multi-minute hangs on serverless.
                max_retries=0,
                timeout=getattr(self.config, "request_timeout", 60),
            )
        return self._client

    def chat(
        self,
        messages: List[Dict],
        model: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> Dict:
        """Send a prepared messages list and return the assistant reply.

        Returns ``{"text": str, "model": str, "usage": dict | None}``.
        Retries on rate-limit up to ``config.max_retries``; other failures are
        wrapped in ``VLMError``.
        """
        model = model or self.config.model_id
        max_retries = max(1, int(getattr(self.config, "max_retries", 3)))

        last_exc: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=getattr(self.config, "request_timeout", 60),
                )
                text = resp.choices[0].message.content
                usage_obj = getattr(resp, "usage", None)
                usage = usage_obj.model_dump() if usage_obj is not None else None
                return {"text": text, "model": model, "usage": usage}
            except VLMNotConfigured:
                raise
            except Exception as exc:  # noqa: BLE001 - normalize to VLMError
                last_exc = exc
                if _is_rate_limit(exc) and attempt < max_retries - 1:
                    continue
                if _is_rate_limit(exc):
                    raise VLMError(
                        f"VLM rate-limited after {max_retries} attempts"
                    ) from exc
                raise VLMError(str(exc)) from exc

        # Unreachable, but keeps type-checkers happy.
        raise VLMError(str(last_exc) if last_exc else "unknown VLM error")
