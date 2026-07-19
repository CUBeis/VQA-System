"""
Conversational VQA chat service
===============================
Holds per-session state (the pinned image + rolling text history) and assembles
the multi-turn ``messages`` payload for the VLM client, so follow-up questions
("what about the one on the left?") work.

The image is base64-pinned to the session and re-attached to the first user
message of every (context-trimmed) request — chat/completions is stateless, so
the full context is re-sent each turn.

Sessions are in-memory (fine for a single-instance demo). ``classic_fn`` is an
optional injected callback that runs the from-scratch baseline for a live
side-by-side, keeping this service decoupled from the heavy inference engine.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from api.vlm_client import VLMClient, image_to_data_url

SYSTEM_PROMPT = (
    "You are a helpful visual question answering assistant. Answer questions "
    "about the provided image concisely and accurately. If the image does not "
    "contain enough information to answer, say so rather than guessing."
)


@dataclass
class Session:
    session_id: str
    image_data_url: str
    mime: str = "image/jpeg"
    history: List[Dict[str, str]] = field(default_factory=list)  # {"role","text"}


class ChatService:
    """Multi-turn, image-grounded chat over a VLM client."""

    def __init__(self, vlm_client: Optional[Any] = None, max_history_turns: int = 8):
        self.vlm = vlm_client if vlm_client is not None else VLMClient()
        self.sessions: Dict[str, Session] = {}
        self.max_history_turns = max_history_turns

    def start_session(self, session_id: str, image_bytes: bytes,
                      mime: str = "image/jpeg") -> Session:
        session = Session(session_id, image_to_data_url(image_bytes, mime), mime)
        self.sessions[session_id] = session
        return session

    def _build_messages(self, session: Session, new_user_text: str) -> List[Dict]:
        messages: List[Dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        recent = session.history[-2 * self.max_history_turns:]
        turns = recent + [{"role": "user", "text": new_user_text}]
        image_attached = False
        for turn in turns:
            if turn["role"] == "user" and not image_attached:
                content: Any = [
                    {"type": "text", "text": turn["text"]},
                    {"type": "image_url",
                     "image_url": {"url": session.image_data_url}},
                ]
                image_attached = True
            else:
                content = turn["text"]
            messages.append({"role": turn["role"], "content": content})
        return messages

    def ask(self, session_id: str, user_text: str,
            classic_fn: Optional[Callable[[Session, str], Any]] = None) -> Dict:
        session = self.sessions.get(session_id)
        if session is None:
            raise KeyError(session_id)

        messages = self._build_messages(session, user_text)
        result = self.vlm.chat(messages)

        session.history.append({"role": "user", "text": user_text})
        session.history.append({"role": "assistant", "text": result["text"]})

        out: Dict[str, Any] = {"answer": result["text"], "model": result["model"]}
        if classic_fn is not None:
            out["classic"] = classic_fn(session, user_text)
        return out
