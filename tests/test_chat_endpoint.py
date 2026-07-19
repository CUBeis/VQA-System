from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from api.main import app, get_chat_service
from api.chat_service import ChatService

# NOTE: TestClient(app) is used WITHOUT the context manager so the app's
# startup event (which pre-loads the heavy inference engine) does not run.

JPEG = b"\xff\xd8\xff\xe0fake"


def _service(reply="a cat"):
    vlm = Mock()
    vlm.chat.return_value = {"text": reply, "model": "m", "usage": None}
    return ChatService(vlm_client=vlm)


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


def test_chat_first_turn_with_image_returns_session_and_answer():
    app.dependency_overrides[get_chat_service] = lambda: _service("a cat")
    client = TestClient(app)
    r = client.post(
        "/chat",
        data={"question": "what is it?"},
        files={"image": ("x.jpg", JPEG, "image/jpeg")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "a cat"
    assert body["session_id"]


def test_chat_followup_uses_same_session():
    svc = _service("blue")
    app.dependency_overrides[get_chat_service] = lambda: svc
    client = TestClient(app)
    r1 = client.post(
        "/chat",
        data={"question": "q1"},
        files={"image": ("x.jpg", JPEG, "image/jpeg")},
    )
    sid = r1.json()["session_id"]
    r2 = client.post("/chat", data={"question": "q2 follow up", "session_id": sid})
    assert r2.status_code == 200, r2.text
    assert r2.json()["session_id"] == sid


def test_chat_without_image_or_session_is_400():
    app.dependency_overrides[get_chat_service] = lambda: _service()
    client = TestClient(app)
    r = client.post("/chat", data={"question": "q", "session_id": "ghost"})
    assert r.status_code == 400
