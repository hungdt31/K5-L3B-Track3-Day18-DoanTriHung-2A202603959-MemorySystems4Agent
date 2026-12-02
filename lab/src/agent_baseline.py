from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import unicodedata

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    _MULTI_VALUE_FIELDS,
    _merge_unique_phrases,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model

_FIELD_QUERY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "name": ("tên gì", "tên mình", "là ai", "tên,", "tên và"),
    "location": ("ở đâu", "nơi ở", "nơi mình", "còn ở", "sống ở"),
    "profession": ("nghề gì", "nghề nghiệp", "nghề hiện tại", "làm nghề", "công việc"),
    "response_style": ("style", "kiểu trả lời", "cách trả lời", "trả lời như thế nào"),
    "interests": ("mối quan tâm", "quan tâm", "sở thích"),
    "favorite_drink": ("đồ uống", "uống gì"),
    "favorite_food": ("món ăn", "ăn gì"),
    "pet": ("nuôi con gì", "thú cưng", "nuôi gì", "corgi", "chó", "mèo"),
}


def _casefold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _detect_requested_fields(message: str) -> list[str]:
    low = _casefold(message)
    is_summary_request = any(
        kw in low for kw in ("tóm tắt ngắn về mình", "mô tả ngắn gọn mình là ai", "nhắc lại giúp mình")
    )
    requested: list[str] = []
    for field_name, keywords in _FIELD_QUERY_KEYWORDS.items():
        if any(kw in low for kw in keywords):
            requested.append(field_name)
    if not requested and is_summary_request:
        requested = ["name", "location", "profession", "interests"]
    return requested


def _is_recall_query(message: str) -> bool:
    low = _casefold(message).strip()
    if not low:
        return False
    if "?" in low:
        return True
    query_cues = (
        "nhắc lại",
        "hãy nhắc",
        "cho mình biết",
        "tóm tắt",
        "mô tả ngắn gọn",
        "thử nhớ lại",
        "ở đâu",
        "tên gì",
        "là gì",
        "nghề gì",
        "con gì",
    )
    return any(cue in low for cue in query_cues)


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A (Baseline): within-session memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting using within-session memory only."""
        _ = user_id  # Baseline intentionally ignores user_id for cross-thread persistence.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _extract_session_facts(self, session: SessionState) -> dict[str, str]:
        facts: dict[str, str] = {}
        for msg in session.messages:
            if msg.get("role") != "user":
                continue
            updates = extract_profile_updates(msg.get("content", ""))
            for key, value in updates.items():
                if key in _MULTI_VALUE_FIELDS and key in facts:
                    facts[key] = _merge_unique_phrases(facts[key], value)
                else:
                    facts[key] = value
        return facts

    def _generate_offline_text(self, session: SessionState, message: str) -> str:
        if _is_recall_query(message):
            requested = _detect_requested_fields(message)
            facts = self._extract_session_facts(session)
            target_fields = requested or list(facts.keys())
            found_parts = [
                f"{PROFILE_FIELDS.get(k, k)}: {facts[k]}"
                for k in target_fields
                if k in facts
            ]
            if found_parts:
                return "Trong phiên hiện tại, mình ghi nhận: " + "; ".join(found_parts) + "."
            return "Mình chưa có thông tin này trong phiên trò chuyện hiện tại."

        new_facts = extract_profile_updates(message)
        if new_facts:
            summary_keys = ", ".join(PROFILE_FIELDS.get(k, k) for k in new_facts)
            return f"Mình đã ghi nhận trong phiên hiện tại ({summary_keys})."
        return "Mình đã nhận thông tin của bạn trong phiên hiện tại."

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Baseline processes the full conversation history of the current thread on every turn.
        turn_prompt_tokens = sum(
            estimate_tokens(msg["content"]) for msg in session.messages
        )
        response_text = self._generate_offline_text(session, message)
        session.messages.append({"role": "assistant", "content": response_text})

        turn_agent_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        session.token_usage += turn_agent_tokens
        session.prompt_tokens_processed += turn_prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "agent_tokens": turn_agent_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
