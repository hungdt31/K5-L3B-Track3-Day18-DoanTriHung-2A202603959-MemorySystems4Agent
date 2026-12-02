from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""
    raw = Path(path).read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of conversations in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0.0 / 0.5 / 1.0 depending on how many expected facts appear in answer."""
    if not expected:
        return 0.0
    normalized_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in normalized_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality heuristic in [0.0, 5.0] for offline mode.

    Formula:
    - Empty answer -> 0.0
    - Fact coverage (0.0 - 3.0): 3.0 * (matched_expected / len(expected)) if expected else 0.0
    - Structure & clarity (0.0 - 1.0): +0.5 if len >= 12 chars, +0.5 if punctuated/bulleted
    - Conciseness & directness (0.0 - 1.0): +0.5 if len <= 400 chars,
      +0.5 if not hedging ("chưa có thông tin" / "không biết") or at least 1 fact matched
    """
    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0

    normalized_answer = _norm(cleaned)
    hits = sum(1 for item in expected if _norm(item) in normalized_answer) if expected else 0
    coverage = (hits / len(expected)) if expected else 0.0

    score = 3.0 * coverage
    if len(cleaned) >= 12:
        score += 0.5
    if any(mark in cleaned for mark in (".", ":", ";", "\n- ")):
        score += 0.5
    if len(cleaned) <= 400:
        score += 0.5
    hedging = any(cue in normalized_answer for cue in ("chưa có thông tin", "không biết"))
    if not hedging or hits > 0:
        score += 0.5

    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(
    agent_name: str,
    agent,
    conversations: list[dict[str, Any]],
    config: LabConfig,
) -> BenchmarkRow:
    """Evaluate one agent over a list of conversations using the unified benchmark protocol."""
    _ = config
    user_ids: list[str] = []
    seen_users: set[str] = set()
    for conv in conversations:
        uid = conv["user_id"]
        if uid not in seen_users:
            seen_users.add(uid)
            user_ids.append(uid)

    initial_memory = sum(agent.memory_file_size(uid) for uid in user_ids)

    all_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))

        train_thread = f"{conv_id}-train-{conv_idx}"
        all_threads.append(train_thread)
        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}-recall-{conv_idx}-{q_idx}"
            all_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, item["question"])
            answer = str(result.get("response", ""))
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in all_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in all_threads)
    compactions = sum(agent.compaction_count(tid) for tid in all_threads)
    final_memory = sum(agent.memory_file_size(uid) for uid in user_ids)
    memory_growth_bytes = final_memory - initial_memory

    avg_recall = (sum(recall_scores) / len(recall_scores)) if recall_scores else 0.0
    avg_quality = (sum(quality_scores) / len(quality_scores)) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=round(avg_recall, 4),
        response_quality=round(avg_quality, 2),
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a Markdown comparison table."""
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def _run_suite(title: str, conversations: list[dict[str, Any]], base_config: LabConfig) -> str:
    turn_count = sum(len(c.get("turns", [])) for c in conversations)
    recall_count = sum(len(c.get("recall_questions", [])) for c in conversations)

    with tempfile.TemporaryDirectory() as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]

    header = (
        f"## {title} "
        f"({len(conversations)} conversation(s), {turn_count} turns, {recall_count} recall questions)"
    )
    return f"{header}\n\n{format_rows(rows)}"


def main() -> None:
    """Run Standard and Long-Context Stress benchmarks in isolated temporary state."""
    config = load_config(Path(__file__).resolve().parents[2])
    standard_conversations = load_conversations(config.data_dir / "conversations.json")
    stress_conversations = load_conversations(config.data_dir / "advanced_long_context.json")

    print(_run_suite("Standard Benchmark", standard_conversations, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark", stress_conversations, config))


if __name__ == "__main__":
    main()
