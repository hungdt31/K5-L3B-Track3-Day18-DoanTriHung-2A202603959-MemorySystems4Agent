from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import unicodedata

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_FACT_LINE_RE = re.compile(r"^- \*\*([a-z_]+)\*\*:\s*(.+)$")
_SUMMARY_FACT_RE = re.compile(r"^- \[fact\] ([a-z_]+):\s*(.+)$")

_QUESTION_MARKERS = (
    "phải không",
    "đúng không",
    "nhớ không",
    "biết không",
    "tên gì",
    "làm nghề gì",
    "nghề gì",
    "ở đâu",
    "là gì",
    "như thế nào",
    "nuôi con gì",
    "đâu mới là",
    "bạn có thể nhắc lại",
    "nhắc lại giúp",
    "nhắc lại xem",
    "thử nhớ lại",
    "thử mô tả",
)

_LOCATION_NOISE_MARKERS = (
    "chỉ là nơi",
    "đi họp",
    "bay ra họp",
    "đi công tác",
    "không sống ở",
    "không phải nơi ở",
    "đừng lấy",
    "ví dụ cũ",
    "nếu sau này",
)

_PROFESSION_NOISE_MARKERS = (
    "câu đùa",
    "nói đùa",
    "đùa với",
    "hay là chuyển sang",
    "đừng nói",
    "thông tin cũ",
    "không phải",
)

_NON_PROFESSION_PREFIXES = (
    "việc",
    "sạch",
    "bài",
    "gì",
    "được",
    "memory",
    "thêm",
    "lại",
    "cho",
    "ra",
    "rõ",
    "quá",
    "cái",
    "nhiều",
    "hơn",
    "sai",
    "đúng",
    "một",
    "nghiệp",
    "cũ",
    "mới",
    "hiện",
    "này",
    "đó",
)

_STYLE_DESCRIPTORS = (
    "ngắn",
    "gọn",
    "bullet",
    "ví dụ",
    "trade-off",
    "cấu trúc",
    "rõ ý",
    "thực tế",
    "thực chiến",
    "định lượng",
    "số liệu",
    "chi tiết",
    "từng bước",
    "dễ hiểu",
    "đơn giản",
)

_PET_WORDS = (
    "corgi",
    "chó",
    "mèo",
    "cún",
    "hamster",
    "thỏ",
    "chim",
    "cá",
    "rùa",
    "vẹt",
    "poodle",
    "husky",
    "shiba",
    "golden",
)

_MULTI_VALUE_FIELDS = {"interests", "response_style"}


def _casefold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _clean_value(value: str) -> str:
    cleaned = normalize_text(value)
    cleaned = cleaned.strip(" .,:;!?\"'()[]{}")
    cleaned = re.sub(r"\s+(?:nhé|nha|ạ|nữa|đâu|cả|đó|này|vậy)$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip(" .,:;!?\"'()[]{}")


def _is_question(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if s.endswith("?"):
        return True
    low = _casefold(s)
    if any(marker in low for marker in _QUESTION_MARKERS):
        return True
    if (low.startswith("nhắc lại ") and not low.startswith("nhắc lại lần cuối")) or low.startswith("hãy nhắc "):
        return True
    if re.search(r"\b(?:có|còn)\b[^.,;!?]{1,50}\bkhông\s*\.?$", low) and not re.search(
        r"\b(?:không còn|không phải|không sống|không thích|không muốn)\b", low
    ):
        return True
    return False


def _merge_unique_phrases(existing: str, new_val: str, max_parts: int = 6) -> str:
    parts: list[str] = []
    seen: list[str] = []
    for chunk in (existing, new_val):
        if not chunk:
            continue
        for piece in re.split(r"[;,]\s*", chunk):
            item = _clean_value(piece)
            if not item:
                continue
            item_low = _casefold(item)
            if any(item_low == s or item_low in s for s in seen):
                continue
            # If the new piece is a strict superset of an older shorter piece, replace it.
            replaced = False
            for idx, prev_low in enumerate(seen):
                if prev_low in item_low:
                    parts[idx] = item
                    seen[idx] = item_low
                    replaced = True
                    break
            if not replaced:
                parts.append(item)
                seen.append(item_low)
    return "; ".join(parts[:max_parts])


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str):
            raise ValueError("user_id must be a string")
        cleaned = unicodedata.normalize("NFC", user_id).strip()
        if not cleaned or cleaned in {".", ".."}:
            raise ValueError(f"Invalid user_id: {user_id!r}")
        if any(bad in cleaned for bad in ("/", "\\", ":", "\x00", "..")):
            raise ValueError(f"Unsafe user_id: {user_id!r}")
        if cleaned.startswith("."):
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        root = Path(self.root_dir).resolve()
        target = (root / cleaned / "User.md").resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"user_id escapes root_dir: {user_id!r}")
        return Path(self.root_dir) / cleaned / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        content = self.read_text(user_id)
        facts: dict[str, str] = {}
        for line in content.splitlines():
            match = _FACT_LINE_RE.match(line.strip())
            if match:
                facts[match.group(1)] = match.group(2).strip()
        return facts

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path | None:
        if not updates:
            return None
        facts = self.read_facts(user_id)
        changed = False
        for key, raw_value in updates.items():
            value = _clean_value(raw_value)
            if not value:
                continue
            if key in _MULTI_VALUE_FIELDS and key in facts:
                merged = _merge_unique_phrases(facts[key], value)
                if merged != facts[key]:
                    facts[key] = merged
                    changed = True
            elif facts.get(key) != value:
                facts[key] = value
                changed = True
        if not changed and self.path_for(user_id).exists():
            return self.path_for(user_id)

        lines = ["# User Profile", ""]
        ordered_keys = [k for k in PROFILE_FIELDS if k in facts] + [
            k for k in facts if k not in PROFILE_FIELDS
        ]
        for key in ordered_keys:
            lines.append(f"- **{key}**: {facts[key]}")
        return self.write_text(user_id, "\n".join(lines) + "\n")


def _extract_name(sentence: str) -> str | None:
    low = _casefold(sentence)
    if "tên" not in low:
        return None
    # Skip pet-name phrases like "con corgi tên Bơ".
    pet_prefix = r"(?:bé|con|chú|em)\s+(?:" + "|".join(_PET_WORDS) + r")\s+tên"
    if re.search(pet_prefix, low):
        return None

    patterns = (
        r"(?:mình|tôi|em|anh|chị)\s+tên(?:\s+là)?\s+([^\n.,;!?]+)",
        r"tên\s+(?:mình|tôi)\s+là\s+([^\n.,;!?]+)",
        r"(?:nhắc lại[^:]*:\s*)tên\s+([^\n.,;!?]+)",
    )
    for pat in patterns:
        match = re.search(pat, sentence, flags=re.IGNORECASE)
        if not match:
            continue
        candidate = match.group(1)
        candidate = re.split(
            r"\s+(?:và|nhưng|hiện|đang|ở|làm|thích|nghề|còn)\b",
            candidate,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        candidate = _clean_value(candidate)
        if candidate and not any(w in _casefold(candidate) for w in ("gì", "nào", "ai", "không")):
            if 1 <= len(candidate.split()) <= 4:
                return candidate
    return None


def _extract_location(sentence: str) -> str | None:
    locs = find_known_locations(sentence)
    if not locs:
        return None
    low = _casefold(sentence)
    if any(marker in low for marker in _LOCATION_NOISE_MARKERS):
        return None

    # Explicit "từ <old> sang <new>" transition.
    transition = re.search(
        r"(?:cập\s+nhật|chuyển|đổi)[^.,;!?]*?\btừ\b([^.,;!?]+?)\bsang\b([^.,;!?]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if transition:
        new_locs = find_known_locations(transition.group(2))
        if new_locs:
            return new_locs[0][0]

    # Split sentence into clauses to isolate negated/past clauses from current residency.
    clauses = re.split(r"[,;]+|\b(?:nhưng|chứ|tuy nhiên|dù)\b", sentence, flags=re.IGNORECASE)
    residency_re = re.compile(
        r"(?:(?:đang|hiện(?:\s+tại)?|vẫn|giờ)\s+(?:sống\s+ở|ở|làm\s+việc\s+ở)"
        r"|(?:mình|tôi)\s+(?:sống\s+ở|ở)"
        r"|chuyển\s+(?:sang|về|đến|tới)(?:\s+sống)?\s*(?:ở)?"
        r"|nơi\s+ở(?:\s+hiện\s+tại)?\s+(?:là|ở))",
        flags=re.IGNORECASE,
    )
    past_or_neg_re = re.compile(
        r"\b(?:không\s+còn|không\s+ở|không\s+sống|lúc\s+đầu|trước\s+đó|trước\s+đây|đừng\s+lấy|chỉ\s+là\s+nơi|đi\s+họp|công\s+tác)\b",
        flags=re.IGNORECASE,
    )

    chosen: str | None = None
    for clause in clauses:
        clause_norm = normalize_text(clause)
        if not clause_norm:
            continue
        clause_locs = find_known_locations(clause_norm)
        if not clause_locs:
            continue
        if past_or_neg_re.search(_casefold(clause_norm)):
            continue
        if residency_re.search(clause_norm):
            chosen = clause_locs[-1][0]
    return chosen


def _clean_profession(raw: str) -> str | None:
    candidate = re.split(
        r"\s+(?:cho|tại|ở|nhưng|chứ|vì|nữa|để|nên|và\s+(?:đang|mình|tôi|còn|nơi|hiện))\b",
        raw,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    candidate = _clean_value(candidate)
    if not candidate:
        return None
    low = _casefold(candidate)
    if any(low == p or low.startswith(p + " ") for p in _NON_PROFESSION_PREFIXES):
        return None
    if find_known_locations(candidate) and len(candidate.split()) <= 3:
        return None
    if len(candidate.split()) > 6:
        return None
    return candidate


def _extract_profession(sentence: str) -> str | None:
    low = _casefold(sentence)

    # Explicit transition "từ <old> sang <new>" in a profession sentence.
    if any(w in low for w in ("nghề", "công việc", "làm")):
        trans = re.search(
            r"\btừ\b[^.,;!?]+?\bsang\b\s+([A-Za-zÀ-ỹ0-9/\- ]{2,40})",
            sentence,
            flags=re.IGNORECASE,
        )
        if trans and not any(m in low for m in _PROFESSION_NOISE_MARKERS):
            cand = _clean_profession(trans.group(1))
            if cand and "engineer" in _casefold(cand):
                return cand

    clauses = re.split(r"[,;]+|\b(?:nhưng|chứ|tuy nhiên)\b", sentence, flags=re.IGNORECASE)
    neg_re = re.compile(
        r"\b(?:không\s+còn|không\s+làm|không\s+phải|câu\s+đùa|nói\s+đùa|đùa\s+với|hay\s+là\s+chuyển\s+sang|đừng\s+nói|thông\s+tin\s+cũ)\b",
        flags=re.IGNORECASE,
    )

    patterns = (
        r"nghề(?:\s+nghiệp)?(?:\s+(?:của\s+mình|hiện\s+tại))?(?:\s+thì)?\s+(?:vẫn\s+là|là)\s+([^\n.,;!?]+)",
        r"\bnghề\s+(?!nghiệp\b)([A-Za-zÀ-ỹ0-9/\- ]{2,40})",
        r"(?:đang\s+làm|làm\s+nghề|(?:mình|tôi|và)\s+làm)\s+(?:vị\s+trí\s+)?([^\n.,;!?]+)",
        r"(?:giờ|hiện\s+tại)\s+(?:đã\s+)?chuyển\s+sang\s+(?:làm\s+)?([^\n.,;!?]+)",
    )

    chosen: str | None = None
    for clause in clauses:
        clause_norm = normalize_text(clause)
        if not clause_norm or neg_re.search(_casefold(clause_norm)):
            continue
        for pat in patterns:
            match = re.search(pat, clause_norm, flags=re.IGNORECASE)
            if not match:
                continue
            cand = _clean_profession(match.group(1))
            if cand:
                chosen = cand
                break
    return chosen


def _extract_response_style(sentence: str) -> str | None:
    low = _casefold(sentence)
    style_context = (
        "trả lời",
        "style",
        "giải thích",
        "trình bày",
        "bullet",
    )
    if not any(ctx in low for ctx in style_context):
        return None
    if not any(desc in low for desc in _STYLE_DESCRIPTORS):
        return None
    if re.search(r"\b(?:sẽ\s+hỏi\s+lại|hỏi\s+lại\s+về)\b", low):
        return None

    patterns = (
        r"(?:style\s+trả\s+lời(?:\s+cũng\s+vẫn\s+giữ\s+nguyên)?(?:\s*[:là]\s*))"
        r"([^\n.!?]+)",
        r"(?:muốn\s+(?:bạn\s+)?(?:trả\s+lời|câu\s+trả\s+lời|style\s+trả\s+lời)|hãy\s+trả\s+lời|trả\s+lời)\s+"
        r"(?:theo\s+dạng\s+|thành\s+)?([^\n.!?]+)",
        r"(?:cách\s+(?:giải\s+thích|trình\s+bày))\s+([^\n.!?]+)",
    )
    neg_style_re = re.compile(r"\b(?:không\s+thích|đừng|tránh)\b", flags=re.IGNORECASE)
    for pat in patterns:
        match = re.search(pat, sentence, flags=re.IGNORECASE)
        if not match:
            continue
        raw = match.group(1)
        # Drop any negated sub-clause (e.g. "không thích câu trả lời quá lan man").
        prefix = sentence[: match.start()]
        if neg_style_re.search(prefix.split(",")[-1]):
            continue
        positive_parts = [
            p.strip()
            for p in re.split(r"[,;]+", raw)
            if p.strip() and not neg_style_re.search(p) and "lan man" not in _casefold(p)
        ]
        cand = _clean_value(", ".join(positive_parts))
        cand_low = _casefold(cand)
        if cand and any(desc in cand_low for desc in _STYLE_DESCRIPTORS):
            cand = re.split(
                r"\s+(?:khi\s+(?:có\s+thể|nói\s+về)|như\s+mình\s+từng|nên\s+nếu)\b",
                cand,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            cand = _clean_value(cand)
            if cand and len(cand) <= 140:
                return cand
    return None


def _extract_favorite_drink(sentence: str) -> str | None:
    low = _casefold(sentence)
    if any(neg in low for neg in ("không uống", "không thích uống", "bỏ uống")):
        return None
    patterns = (
        r"đồ\s+uống\s+yêu\s+thích(?:\s+của\s+mình)?\s+(?:vẫn\s+)?là\s+([^\n.,;!?]+)",
        r"(?:vẫn\s+uống|thích\s+uống|hay\s+uống)\s+([^\n.,;!?]+)",
    )
    for pat in patterns:
        match = re.search(pat, sentence, flags=re.IGNORECASE)
        if not match:
            continue
        cand = re.split(
            r"\s+(?:như\s+cũ|nhưng|mỗi|để|vào)\b",
            match.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        cand = _clean_value(cand)
        if cand and 1 <= len(cand.split()) <= 6:
            return cand
    return None


def _extract_favorite_food(sentence: str) -> str | None:
    low = _casefold(sentence)
    if any(neg in low for neg in ("không ăn", "không thích ăn")):
        return None
    patterns = (
        r"món(?:\s+ăn)?\s+yêu\s+thích(?:\s+của\s+mình)?\s+(?:vẫn\s+)?là\s+([^\n.,;!?]+)",
        r"món\s+ruột(?:\s+của\s+mình)?\s+là\s+([^\n.,;!?]+)",
        r"\băn\s+([^\n.,;!?]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột",
        r"thích\s+ăn\s+([^\n.,;!?]+)",
    )
    for pat in patterns:
        match = re.search(pat, sentence, flags=re.IGNORECASE)
        if not match:
            continue
        cand = _clean_value(match.group(1))
        if cand and 1 <= len(cand.split()) <= 6:
            return cand
    return None


def _extract_pet(sentence: str) -> str | None:
    low = _casefold(sentence)
    if "không nuôi" in low:
        return None
    match = re.search(
        r"(?:mình|tôi)\s+(?:có\s+)?nuôi\s+(?:một\s+)?(?:bé|con|chú|em)?\s*([^\n.,;!?]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if match:
        cand = _clean_value(match.group(1))
        if cand and 1 <= len(cand.split()) <= 6:
            return cand

    pet_pat = r"(?:bé|con|chú)\s+((?:" + "|".join(_PET_WORDS) + r")(?:\s+(?:tên\s+)?[A-ZÀ-Ỹ][\wÀ-ỹ]*)?)"
    match2 = re.search(pet_pat, sentence, flags=re.IGNORECASE)
    if match2:
        cand = _clean_value(match2.group(1))
        if cand:
            return cand
    return None


def _extract_interests(sentence: str) -> str | None:
    low = _casefold(sentence)
    if any(neg in low for neg in ("không thích", "không quan tâm")):
        return None
    # Skip sentences purely talking about response style, news interpretation, or generic opinions.
    if any(
        skip in low
        for skip in (
            "cách giải thích",
            "câu trả lời",
            "tin này",
            "kiểu khái quát",
            "markdown",
            "chạy bộ",
            "nghe lo-fi",
            "energy policy",
        )
    ):
        return None

    patterns = (
        r"(?:mình|tôi)\s+(?:đang\s+)?quan\s+tâm(?:\s+nhiều)?\s+(?:đến|tới)\s+([^\n.!?]+)",
        r"(?:dài\s+hạn\s*:\s*)?(?:mình|tôi)\s+(?:vẫn\s+)?thích\s+([^\n.!?]+)",
    )
    for pat in patterns:
        match = re.search(pat, sentence, flags=re.IGNORECASE)
        if not match:
            continue
        raw = match.group(1)
        # Drop style clause if appended at the end ("..., và cách giải thích...").
        raw = re.split(
            r"(?:,\s*)?\bvà\s+cách\s+(?:giải\s+thích|trình\s+bày)\b",
            raw,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        raw = re.split(r"\s+(?:vì|nên|khi|để)\b", raw, maxsplit=1, flags=re.IGNORECASE)[0]
        # Only keep if it looks like a concrete list of interests (not a long opinion sentence).
        cleaned = _clean_value(raw)
        if cleaned and 1 <= len(cleaned.split()) <= 12:
            return cleaned
    return None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts, ignoring questions and noise."""
    normalized = normalize_text(message)
    if not normalized:
        return {}

    updates: dict[str, str] = {}
    for sentence in split_sentences(normalized):
        if _is_question(sentence):
            continue

        extractors = (
            ("name", _extract_name),
            ("location", _extract_location),
            ("profession", _extract_profession),
            ("response_style", _extract_response_style),
            ("favorite_drink", _extract_favorite_drink),
            ("favorite_food", _extract_favorite_food),
            ("pet", _extract_pet),
            ("interests", _extract_interests),
        )
        for key, fn in extractors:
            value = fn(sentence)
            if not value:
                continue
            if key in _MULTI_VALUE_FIELDS and key in updates:
                updates[key] = _merge_unique_phrases(updates[key], value)
            else:
                updates[key] = value

    return updates


def _compact_snippet(content: str, max_chars: int = 100) -> str:
    text = normalize_text(content)
    if not text:
        return ""
    first_sentence = split_sentences(text)[0] if split_sentences(text) else text
    snippet = first_sentence
    if len(snippet) > max_chars:
        snippet = snippet[: max_chars - 3].rstrip() + "..."
    return snippet


def _parse_summary(summary: str) -> tuple[dict[str, str], list[str]]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    for raw_line in (summary or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        fact_match = _SUMMARY_FACT_RE.match(line)
        if fact_match:
            facts[fact_match.group(1)] = fact_match.group(2).strip()
        else:
            notes.append(line)
    return facts, notes


def _render_summary(facts: dict[str, str], notes: list[str], max_items: int = 6) -> str:
    lines: list[str] = []
    ordered_keys = [k for k in PROFILE_FIELDS if k in facts] + [
        k for k in facts if k not in PROFILE_FIELDS
    ]
    for key in ordered_keys:
        lines.append(f"- [fact] {key}: {facts[key]}")

    deduped_notes: list[str] = []
    seen_notes: set[str] = set()
    for note in notes:
        key = _casefold(note)
        if key not in seen_notes:
            seen_notes.add(key)
            deduped_notes.append(note)

    remaining_slots = max(1, max_items - len(lines)) if deduped_notes else 0
    if remaining_slots > 0:
        lines.extend(deduped_notes[-remaining_slots:])
    return "\n".join(lines)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving stable facts."""
    if not messages:
        return ""

    facts: dict[str, str] = {}
    notes: list[str] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue

        if role == "user":
            extracted = extract_profile_updates(content)
            for key, value in extracted.items():
                if key in _MULTI_VALUE_FIELDS and key in facts:
                    facts[key] = _merge_unique_phrases(facts[key], value)
                else:
                    facts[key] = value

        snippet = _compact_snippet(content, max_chars=96)
        if snippet:
            notes.append(f"- {role}: {snippet}")

    return _render_summary(facts, notes, max_items=max_items)


def _merge_summary(existing_summary: str, older_messages: list[dict[str, str]], max_items: int = 6) -> str:
    facts, notes = _parse_summary(existing_summary)
    new_summary = summarize_messages(older_messages, max_items=max_items)
    new_facts, new_notes = _parse_summary(new_summary)

    for key, value in new_facts.items():
        if key in _MULTI_VALUE_FIELDS and key in facts:
            facts[key] = _merge_unique_phrases(facts[key], value)
        else:
            facts[key] = value

    notes.extend(new_notes)
    return _render_summary(facts, notes, max_items=max_items)


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary: str = entry["summary"]  # type: ignore[assignment]
        total_tokens = estimate_tokens(summary) + sum(
            estimate_tokens(msg["content"]) for msg in messages
        )

        if total_tokens > self.threshold_tokens and len(messages) > self.keep_messages:
            if self.keep_messages > 0:
                older = messages[:-self.keep_messages]
                recent = messages[-self.keep_messages:]
            else:
                older = list(messages)
                recent = []
            entry["summary"] = _merge_summary(summary, older)
            entry["messages"] = recent
            entry["compactions"] = int(entry["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        entry = self.state[thread_id]
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        return {
            "messages": [dict(msg) for msg in messages],
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])  # type: ignore[arg-type]
