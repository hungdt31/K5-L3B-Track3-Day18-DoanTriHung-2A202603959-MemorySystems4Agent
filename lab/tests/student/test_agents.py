from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated config in tmp_path with a low compact threshold for tests."""
    base = load_config(Path(__file__).resolve().parents[3])
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=120,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, read, edited once, isolated, and path-contained."""
    store = UserProfileStore(tmp_path / "profiles")

    assert store.read_text("student_a") == ""
    assert store.file_size("student_a") == 0

    written_path = store.write_text("student_a", "Vũng Tàu và Vũng Tàu")
    assert written_path == store.path_for("student_a")
    assert written_path.exists()
    assert store.read_text("student_a") == "Vũng Tàu và Vũng Tàu"

    assert store.edit_text("student_a", "Vũng Tàu", "Quy Nhơn") is True
    assert store.read_text("student_a") == "Quy Nhơn và Vũng Tàu"
    assert store.edit_text("student_a", "chuỗi không có", "x") is False
    assert store.file_size("student_a") == len("Quy Nhơn và Vũng Tàu".encode("utf-8"))

    # User isolation
    store.write_text("student_b", "Cần Thơ")
    assert store.read_text("student_b") == "Cần Thơ"
    assert store.read_text("student_a") == "Quy Nhơn và Vũng Tàu"

    # Path traversal protection
    with pytest.raises(ValueError):
        store.path_for("../../escape")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction, keep recent messages, and preserve early facts."""
    _ = tmp_path
    manager = CompactMemoryManager(threshold_tokens=90, keep_messages=2)

    manager.append("thread_long", "user", "Mình tên là Hải Nam. Mình đang sống ở Đà Lạt.")
    for idx in range(10):
        manager.append(
            "thread_long",
            "user",
            f"Đoạn bối cảnh kỹ thuật dài dùng để kích hoạt nén lịch sử hội thoại số {idx}. " * 5,
        )
    manager.append("thread_long", "user", "Tin nhắn gần nhất 1")
    manager.append("thread_long", "assistant", "Tin nhắn gần nhất 2")

    ctx = manager.context("thread_long")
    assert manager.compaction_count("thread_long") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread_long")
    assert len(ctx["messages"]) == 2
    assert ctx["messages"] == [
        {"role": "user", "content": "Tin nhắn gần nhất 1"},
        {"role": "assistant", "content": "Tin nhắn gần nhất 2"},
    ]
    summary_norm = _norm(str(ctx["summary"]))
    assert "hải nam" in summary_norm
    assert "đà lạt" in summary_norm

    # Independent thread stays untouched
    manager.append("thread_short", "user", "Xin chào ngắn gọn")
    assert manager.compaction_count("thread_short") == 0
    assert manager.context("thread_short")["messages"] == [
        {"role": "user", "content": "Xin chào ngắn gọn"}
    ]


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across new sessions and restarts while Baseline forgets."""
    cfg_base = make_config(tmp_path / "base")
    cfg_adv = make_config(tmp_path / "adv")

    baseline = BaselineAgent(cfg_base, force_offline=True)
    advanced = AdvancedAgent(cfg_adv, force_offline=True)

    intro = "Mình tên là Thu Hà. Mình đang sống ở Quy Nhơn và làm data scientist. Món ăn yêu thích là bún bò."
    baseline.reply("thuha", "sess_1", intro)
    advanced.reply("thuha", "sess_1", intro)

    # Baseline remembers in the same thread, forgets in a fresh thread, writes no User.md
    base_same = _norm(baseline.reply("thuha", "sess_1", "Mình tên gì và ở đâu?")["response"])
    base_fresh = _norm(baseline.reply("thuha", "sess_2", "Mình tên gì và ở đâu?")["response"])
    assert "thu hà" in base_same and "quy nhơn" in base_same
    assert "thu hà" not in base_fresh and "quy nhơn" not in base_fresh
    assert baseline.memory_file_size("thuha") == 0

    # Advanced persists to disk and recalls after creating a brand-new instance
    assert advanced.memory_file_size("thuha") > 0
    restarted = AdvancedAgent(cfg_adv, force_offline=True)
    adv_fresh = _norm(
        restarted.reply(
            "thuha",
            "sess_fresh",
            "Mình tên gì, đang ở đâu, làm nghề gì và món ăn yêu thích là gì?",
        )["response"]
    )
    assert "thu hà" in adv_fresh
    assert "quy nhơn" in adv_fresh
    assert "data scientist" in adv_fresh
    assert "bún bò" in adv_fresh


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of Baseline vs Advanced on the same long thread."""
    cfg_base = make_config(tmp_path / "base")
    cfg_adv = make_config(tmp_path / "adv")

    baseline = BaselineAgent(cfg_base, force_offline=True)
    advanced = AdvancedAgent(cfg_adv, force_offline=True)

    turns = ["Mình tên là Quốc Bảo. Mình đang sống ở Cần Thơ."] + [
        f"Lượt hội thoại dài số {idx}: " + ("phân tích kiến trúc hệ thống bộ nhớ cho AI agent. " * 10)
        for idx in range(20)
    ]

    for msg in turns:
        baseline.reply("quocbao", "long_thread", msg)
        advanced.reply("quocbao", "long_thread", msg)

    assert advanced.compaction_count("long_thread") > 0
    assert baseline.compaction_count("long_thread") == 0
    assert 0 < advanced.prompt_token_usage("long_thread") < baseline.prompt_token_usage("long_thread")

    # Even after many compactions, Advanced still recalls the user's profile in a fresh thread
    recall_ans = _norm(advanced.reply("quocbao", "fresh_check", "Mình tên gì và ở đâu?")["response"])
    assert "quốc bảo" in recall_ans and "cần thơ" in recall_ans


def test_correction_and_noise_outside_dataset(tmp_path: Path) -> None:
    """Verify unseen corrections overwrite old facts and jokes/trips/questions are ignored."""
    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("user_ext", "t1", "Mình đang sống ở Cần Thơ. Mình làm QA engineer.")
    agent.reply("user_ext", "t1", "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Vũng Tàu.")
    agent.reply("user_ext", "t1", "Mình không còn làm QA engineer nữa, giờ chuyển sang security engineer.")
    agent.reply("user_ext", "t1", "Tokyo chỉ là nơi đi công tác, mình không sống ở đó.")
    agent.reply("user_ext", "t1", "DevOps chỉ là câu đùa, nghề của mình vẫn là security engineer.")
    agent.reply("user_ext", "t2", "Mình có sống ở Cần Thơ không?")

    answer = _norm(agent.reply("user_ext", "t3", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"])
    assert "vũng tàu" in answer and "security engineer" in answer
    assert "cần thơ" not in answer
    assert "tokyo" not in answer
    assert "qa engineer" not in answer
    assert "devops" not in answer


def test_multi_user_same_thread_id_isolation(tmp_path: Path) -> None:
    """Verify two users reusing the same thread_id do not leak profile or compact memory."""
    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("alpha", "common_thread", "Mình tên là Minh Châu. Mình ở Hải Phòng.")
    agent.reply("beta", "common_thread", "Mình tên là Gia Huy. Mình ở Nha Trang.")

    ans_alpha = _norm(agent.reply("alpha", "common_thread", "Mình tên gì và ở đâu?")["response"])
    ans_beta = _norm(agent.reply("beta", "common_thread", "Mình tên gì và ở đâu?")["response"])

    assert "minh châu" in ans_alpha and "hải phòng" in ans_alpha
    assert "gia huy" not in ans_alpha and "nha trang" not in ans_alpha
    assert "gia huy" in ans_beta and "nha trang" in ans_beta
    assert "minh châu" not in ans_beta and "hải phòng" not in ans_beta
