from unittest.mock import Mock

import pytest

from api.chat_service import ChatService

IMG = b"\xff\xd8\xff\xe0fake-jpeg-bytes"


def _fake_vlm(reply="a red car"):
    vlm = Mock()
    vlm.chat.return_value = {"text": reply, "model": "meta/llama-3.2-90b-vision-instruct",
                             "usage": None}
    return vlm


def test_start_session_stores_image_as_data_url():
    svc = ChatService(vlm_client=_fake_vlm())
    sess = svc.start_session("s1", IMG, mime="image/jpeg")
    assert sess.image_data_url.startswith("data:image/jpeg;base64,")


def test_ask_returns_answer_and_records_history():
    vlm = _fake_vlm("blue")
    svc = ChatService(vlm_client=vlm)
    svc.start_session("s1", IMG)
    out = svc.ask("s1", "what color is it?")
    assert out["answer"] == "blue"
    assert out["model"] == "meta/llama-3.2-90b-vision-instruct"
    sess = svc.sessions["s1"]
    assert len(sess.history) == 2  # user + assistant


def test_image_attached_only_to_first_user_message():
    vlm = _fake_vlm()
    svc = ChatService(vlm_client=vlm)
    svc.start_session("s1", IMG)
    svc.ask("s1", "q1")
    messages = vlm.chat.call_args.args[0]
    user_msgs = [m for m in messages if m["role"] == "user"]
    # first (and only) user message carries a list content with an image part
    assert isinstance(user_msgs[0]["content"], list)
    assert any(part.get("type") == "image_url" for part in user_msgs[0]["content"])


def test_multi_turn_includes_prior_history_and_pins_image_once():
    vlm = _fake_vlm("second answer")
    svc = ChatService(vlm_client=vlm)
    svc.start_session("s1", IMG)
    svc.ask("s1", "q1")
    svc.ask("s1", "q2 follow up")
    messages = vlm.chat.call_args.args[0]  # messages from the 2nd ask
    roles = [m["role"] for m in messages]
    assert roles == ["system", "user", "assistant", "user"]
    user_msgs = [m for m in messages if m["role"] == "user"]
    # only the FIRST user message pins the image
    assert isinstance(user_msgs[0]["content"], list)
    assert isinstance(user_msgs[1]["content"], str)


def test_classic_fn_invoked_when_provided():
    svc = ChatService(vlm_client=_fake_vlm())
    svc.start_session("s1", IMG)
    classic = Mock(return_value={"top_answer": "car"})
    out = svc.ask("s1", "what is it?", classic_fn=classic)
    assert out["classic"] == {"top_answer": "car"}
    classic.assert_called_once()


def test_unknown_session_raises():
    svc = ChatService(vlm_client=_fake_vlm())
    with pytest.raises(KeyError):
        svc.ask("nope", "hi")
