from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from api.main import app, get_chat_service
from api.chat_service import ChatService

# NOTE: TestClient(app) is used WITHOUT the context manager so the app's
# startup event does not run.

IMG_URL = "data:image/jpeg;base64,AAAA"


def _service(reply="a cat"):
    vlm = Mock()
    vlm.chat.return_value = {"text": reply, "model": "m", "usage": None}
    return ChatService(vlm_client=vlm)


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


def test_chat_returns_answer():
    app.dependency_overrides[get_chat_service] = lambda: _service("a cat")
    client = TestClient(app)
    r = client.post("/chat", json={
        "question": "what is it?", "image_data_url": IMG_URL, "history": [],
    })
    assert r.status_code == 200, r.text
    assert r.json()["answer"] == "a cat"
    assert r.json()["model"] == "m"


def test_chat_forwards_history_turns():
    svc = _service("blue")
    app.dependency_overrides[get_chat_service] = lambda: svc
    client = TestClient(app)
    r = client.post("/chat", json={
        "question": "q2",
        "image_data_url": IMG_URL,
        "history": [{"role": "user", "text": "q1"},
                    {"role": "assistant", "text": "a1"}],
    })
    assert r.status_code == 200, r.text
    messages = svc.vlm.chat.call_args.args[0]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]


def test_chat_rejects_non_image_data_url():
    app.dependency_overrides[get_chat_service] = lambda: _service()
    client = TestClient(app)
    r = client.post("/chat", json={
        "question": "q", "image_data_url": "data:text/plain;base64,xx", "history": [],
    })
    assert r.status_code == 400


def test_chat_missing_image_is_422():
    app.dependency_overrides[get_chat_service] = lambda: _service()
    client = TestClient(app)
    r = client.post("/chat", json={"question": "q"})
    assert r.status_code == 422


def test_chat_oversized_image_is_413():
    app.dependency_overrides[get_chat_service] = lambda: _service()
    client = TestClient(app)
    huge = "data:image/jpeg;base64," + "A" * 6_000_001
    r = client.post("/chat", json={
        "question": "q", "image_data_url": huge, "history": [],
    })
    assert r.status_code == 413
