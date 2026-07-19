from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from api.vlm_client import (
    VLMClient, VLMError, VLMNotConfigured, image_to_data_url,
)
from utils.config import VLMConfig


def _resp(text="a red car", tokens=12):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(model_dump=lambda: {"total_tokens": tokens}),
    )


class _RateLimit(Exception):
    status_code = 429


def _cfg(**kw):
    # A configured VLM config (api key present) with small retry count.
    base = dict(api_key="test-key", max_retries=3)
    base.update(kw)
    cfg = VLMConfig()
    for k, v in base.items():
        setattr(cfg, k, v)
    return cfg


def test_image_to_data_url_prefix():
    url = image_to_data_url(b"\xff\xd8\xff", mime="image/jpeg")
    assert url.startswith("data:image/jpeg;base64,")


def test_chat_success_returns_text_and_model():
    fake = Mock()
    fake.chat.completions.create.return_value = _resp("blue")
    client = VLMClient(config=_cfg(model_id="meta/llama-3.2-90b-vision-instruct"),
                       client=fake)
    out = client.chat([{"role": "user", "content": "what color?"}])
    assert out["text"] == "blue"
    assert out["model"] == "meta/llama-3.2-90b-vision-instruct"
    assert out["usage"] == {"total_tokens": 12}


def test_chat_retries_on_rate_limit_then_succeeds():
    fake = Mock()
    fake.chat.completions.create.side_effect = [_RateLimit(), _resp("dog")]
    client = VLMClient(config=_cfg(), client=fake)
    out = client.chat([{"role": "user", "content": "what animal?"}])
    assert out["text"] == "dog"
    assert fake.chat.completions.create.call_count == 2


def test_chat_wraps_non_retryable_error():
    fake = Mock()
    fake.chat.completions.create.side_effect = ValueError("boom")
    client = VLMClient(config=_cfg(), client=fake)
    with pytest.raises(VLMError):
        client.chat([{"role": "user", "content": "hi"}])


def test_chat_raises_when_not_configured_and_no_client():
    cfg = VLMConfig()
    cfg.api_key = None
    client = VLMClient(config=cfg)  # no injected client, no key
    with pytest.raises(VLMNotConfigured):
        client.chat([{"role": "user", "content": "hi"}])
