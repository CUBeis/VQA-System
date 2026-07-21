from unittest.mock import Mock

from api.chat_service import ChatService

IMG_URL = "data:image/jpeg;base64,AAAA"


def _fake_vlm(reply="a red car"):
    vlm = Mock()
    vlm.chat.return_value = {"text": reply, "model": "meta/llama-3.2-90b-vision-instruct",
                             "usage": None}
    return vlm


def test_ask_returns_answer_and_model():
    svc = ChatService(vlm_client=_fake_vlm("blue"))
    out = svc.ask(IMG_URL, [], "what color is it?")
    assert out == {"answer": "blue", "model": "meta/llama-3.2-90b-vision-instruct"}


def test_image_attached_only_to_first_user_message():
    vlm = _fake_vlm()
    svc = ChatService(vlm_client=vlm)
    svc.ask(IMG_URL, [], "q1")
    messages = vlm.chat.call_args.args[0]
    assert messages[0]["role"] == "system"
    user_msgs = [m for m in messages if m["role"] == "user"]
    assert isinstance(user_msgs[0]["content"], list)
    assert any(p.get("type") == "image_url" for p in user_msgs[0]["content"])


def test_multi_turn_history_roles_and_single_image():
    vlm = _fake_vlm("second answer")
    svc = ChatService(vlm_client=vlm)
    history = [{"role": "user", "text": "q1"}, {"role": "assistant", "text": "a1"}]
    svc.ask(IMG_URL, history, "q2 follow up")
    messages = vlm.chat.call_args.args[0]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    user_msgs = [m for m in messages if m["role"] == "user"]
    assert isinstance(user_msgs[0]["content"], list)   # image pinned here
    assert isinstance(user_msgs[1]["content"], str)    # follow-up is plain text


def test_history_trimmed_to_max_turns_and_image_stays_in_window():
    vlm = _fake_vlm()
    svc = ChatService(vlm_client=vlm, max_history_turns=2)
    history = []
    for i in range(10):
        history.append({"role": "user", "text": f"q{i}"})
        history.append({"role": "assistant", "text": f"a{i}"})
    svc.ask(IMG_URL, history, "new question")
    messages = vlm.chat.call_args.args[0]
    # system + (2 turns * 2 entries kept) + new user = 6
    assert len(messages) == 6
    first_user = next(m for m in messages if m["role"] == "user")
    assert isinstance(first_user["content"], list)  # image re-attached inside window


def test_service_is_stateless():
    svc = ChatService(vlm_client=_fake_vlm())
    assert not hasattr(svc, "sessions")
