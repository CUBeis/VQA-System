"""
Conversational VQA chat service — stateless
===========================================
The client (browser) owns the conversation: it holds the downscaled image as a
``data:`` URL plus the rolling text history, and sends both with every request.
This service just assembles the multi-turn ``messages`` payload and calls the
VLM — no per-session server state, so the backend survives restarts and cold
starts and scales horizontally for free.

The image is attached to the first user message inside the (trimmed) context
window each turn — chat/completions is stateless upstream too, so the full
context is re-sent every time.
"""

from typing import Any, Dict, List, Optional

from api.vlm_client import VLMClient

SYSTEM_PROMPT = (
    "You are a helpful visual question answering assistant. Answer questions "
    "about the provided image concisely and accurately. If the image does not "
    "contain enough information to answer, say so rather than guessing. "
    "Always reply in the same language the user asked in — for example, answer "
    "Arabic questions in Arabic and English questions in English."
)


class ChatService:
    """Stateless multi-turn, image-grounded chat over a VLM client."""

    def __init__(self, vlm_client: Optional[Any] = None, max_history_turns: int = 8):
        self.vlm = vlm_client if vlm_client is not None else VLMClient()
        self.max_history_turns = max_history_turns

    def _build_messages(
        self,
        image_data_url: str,
        history: List[Dict[str, str]],
        question: str,
    ) -> List[Dict]:
        """Assemble system prompt + trimmed history + new question, pinning the
        image to the first user message inside the window."""
        messages: List[Dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        turns = list(history[-2 * self.max_history_turns:])
        turns.append({"role": "user", "text": question})

        image_attached = False
        for turn in turns:
            if turn["role"] == "user" and not image_attached:
                content: Any = [
                    {"type": "text", "text": turn["text"]},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ]
                image_attached = True
            else:
                content = turn["text"]
            messages.append({"role": turn["role"], "content": content})
        return messages

    def ask(
        self,
        image_data_url: str,
        history: List[Dict[str, str]],
        question: str,
    ) -> Dict:
        """One conversational turn. ``history`` is the client-held list of
        ``{"role": "user"|"assistant", "text": ...}`` entries, oldest first."""
        messages = self._build_messages(image_data_url, history, question)
        result = self.vlm.chat(messages)
        return {"answer": result["text"], "model": result["model"]}
