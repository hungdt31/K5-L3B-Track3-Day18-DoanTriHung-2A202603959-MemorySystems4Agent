from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import unicodedata

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    _MULTI_VALUE_FIELDS,
    _merge_unique_phrases,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model

_FIELD_QUERY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "name": ("tên gì", "tên mình", "là ai", "tên,", "tên và", "giúp mình tên"),
    "location": ("ở đâu", "nơi ở", "nơi mình", "còn ở", "sống ở"),
    "profession": ("nghề gì", "nghề nghiệp", "nghề hiện tại", "làm nghề", "công việc"),
    "response_style": ("style", "kiểu trả lời", "cách trả lời", "trả lời như thế nào"),
    "interests": ("mối quan tâm", "quan tâm", "sở thích"),
    "favorite_drink": ("đồ uống", "uống gì"),
    "favorite_food": ("món ăn", "ăn gì"),
    "pet": ("nuôi con gì", "thú cưng", "nuôi gì"),
}


def _casefold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _detect_requested_fields(message: str) -> list[str]:
    low = _casefold(message)
    is_summary_request = any(
        kw in low
        for kw in (
            "tóm tắt ngắn về mình",
            "mô tả ngắn gọn mình là ai",
            "nhắc lại giúp mình",
        )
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
        "tóm tắt ngắn về mình",
        "mô tả ngắn gọn mình là ai",
        "thử nhớ lại",
        "ở đâu",
        "tên gì",
        "là gì",
        "nghề gì",
        "con gì",
        "đâu mới là",
    )
    return any(cue in low for cue in query_cues)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent with within-session, persistent `User.md`, and compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scoped_keys: dict[str, set[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def _scoped_thread_id(self, user_id: str, thread_id: str) -> str:
        return f"{user_id}::{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and optional live mode."""
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scoped_keys = self._thread_scoped_keys.get(thread_id)
        if not scoped_keys:
            return 0
        return sum(self.compact_memory.compaction_count(key) for key in scoped_keys)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        scoped_id = self._scoped_thread_id(user_id, thread_id)
        self._thread_scoped_keys.setdefault(thread_id, set()).add(scoped_id)

        # 1. Extract stable profile facts from incoming message.
        updates = extract_profile_updates(message)

        # 2. Persist those facts into `User.md`.
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        # 3. Append the user message into compact memory.
        self.compact_memory.append(scoped_id, "user", message)

        # 4. Estimate prompt-context load (`User.md` + summary + recent messages, user msg counted once).
        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Generate deterministic response using persisted profile + compact context.
        response_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant reply and update token counters.
        self.compact_memory.append(scoped_id, "assistant", response_text)
        turn_agent_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_agent_tokens
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "agent_tokens": turn_agent_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate the context carried into one turn: `User.md` + summary + recent messages."""
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(self._scoped_thread_id(user_id, thread_id))
        summary_text = str(ctx["summary"])
        messages: list[dict[str, str]] = ctx["messages"]  # type: ignore[assignment]
        return (
            estimate_tokens(profile_text)
            + estimate_tokens(summary_text)
            + sum(estimate_tokens(msg["content"]) for msg in messages)
        )

    def _collect_memory_facts(self, user_id: str, thread_id: str) -> dict[str, str]:
        """Combine persisted `User.md` facts with any extra facts from the current thread."""
        facts = self.profile_store.read_facts(user_id)

        # Fallback if `User.md` was populated directly with freeform text.
        if not facts:
            raw_profile = self.profile_store.read_text(user_id)
            if raw_profile.strip():
                facts.update(extract_profile_updates(raw_profile))

        # Also check current thread's summary/recent messages for any field not yet in `User.md`.
        ctx = self.compact_memory.context(self._scoped_thread_id(user_id, thread_id))
        thread_facts: dict[str, str] = {}
        summary = str(ctx["summary"])
        if summary:
            thread_facts.update(extract_profile_updates(summary))
        for msg in ctx["messages"]:  # type: ignore[union-attr]
            if msg.get("role") == "user":
                for k, v in extract_profile_updates(msg.get("content", "")).items():
                    if k in _MULTI_VALUE_FIELDS and k in thread_facts:
                        thread_facts[k] = _merge_unique_phrases(thread_facts[k], v)
                    else:
                        thread_facts[k] = v

        for k, v in thread_facts.items():
            if k not in facts:
                facts[k] = v
        return facts

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Return a deterministic answer using persisted memory and thread context."""
        facts = self._collect_memory_facts(user_id, thread_id)

        if _is_recall_query(message):
            requested = _detect_requested_fields(message)
            target_fields = requested or [k for k in PROFILE_FIELDS if k in facts]
            items = [
                f"{PROFILE_FIELDS.get(k, k)}: {facts[k]}"
                for k in target_fields
                if k in facts
            ]
            if not items and facts:
                items = [f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items()]

            if items:
                prefer_bullets = "bullet" in _casefold(facts.get("response_style", ""))
                if prefer_bullets:
                    lines = [f"- {item}" for item in items]
                    return "Theo hồ sơ hiện tại của bạn:\n" + "\n".join(lines)
                return "Theo hồ sơ hiện tại của bạn: " + "; ".join(items) + "."

            raw_profile = self.profile_store.read_text(user_id).strip()
            if raw_profile:
                return f"Thông tin hiện có trong hồ sơ của bạn: {raw_profile}"
            return "Mình chưa có thông tin này trong hồ sơ của bạn."

        updates = extract_profile_updates(message)
        if updates:
            updated_labels = ", ".join(PROFILE_FIELDS.get(k, k) for k in updates)
            return f"Mình đã cập nhật hồ sơ của bạn ({updated_labels})."
        return "Mình đã ghi nhận nội dung bạn chia sẻ."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
