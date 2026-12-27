"""Idempotent dialogue importer (.md / Google Docs, simple_json, chatgpt_json) (pure stdlib).

Implements docs/ARCHITECTURE.md §2.4 and §7.1:
- Markdown / Google Docs (.md): UTF-8 BOM (`utf-8-sig`), CRLF normalization, Google Docs
  backslash unescaping outside fenced code blocks, fenced code block protection (` ``` ` / `~~~`),
  built-in RU/EN speaker markers + optional custom `speaker_map`.
- Simple JSON (`simple_json`): list of messages or `{conversation_id, title?, messages}`.
- ChatGPT export (`chatgpt_json`): tree `mapping` active-branch walk from `current_node` to root
  with cycle guard, preserving native `<conversation_id>:<node_id>`.
- Rolling prefix SHA-256 (`external_id = "<fmt>:<turn_index>:<rolling_sha256>"` with empty
  initial seed `""`, independent of filename) for idempotent incremental v1 -> v2 re-imports.
- Strips `<think>...</think>` from assistant messages (`metadata.think_stripped = true`).
- `role='system'` -> `trust_tier='U'`, `sleep_status='skipped'` (absent from `events_fts`).
- `--dry-run` strictly read-only; live import holds `<data_dir>/.lock`, runs pre-flight crash
  recovery, commits in a single `BEGIN IMMEDIATE` transaction, increments `event_seq` strictly
  for newly inserted non-skipped rows (`--seq-mode turns|session`), and optionally runs sleep.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ai_memory.config import MemoryConfig
from ai_memory.core.locks import DataDirLock
from ai_memory.core.models import (
    ImportReport,
    Role,
    estimate_tokens,
)
from ai_memory.core.ports import SnapshotStore, StoragePort
from ai_memory.errors import ImportFormatError, ValidationError
from ai_memory.llm.client import strip_think_blocks
from ai_memory.pipelines.recovery import recover_interrupted_sleep_runs
from ai_memory.pipelines.sleep import SleepPipeline

ImportFormat = Literal["auto", "md", "simple_json", "chatgpt_json"]
SeqMode = Literal["turns", "session"]

_BUILTIN_SPEAKER_ROLES: dict[str, Role] = {
    # User markers
    "user": "user",
    "user prompt": "user",
    "пользователь": "user",
    "вы": "user",
    "you": "user",
    "human": "user",
    "человек": "user",
    "me": "user",
    "я": "user",
    # Assistant markers
    "assistant": "assistant",
    "response": "assistant",
    "ассистент": "assistant",
    "chatgpt": "assistant",
    "gemini": "assistant",
    "claude": "assistant",
    "ai": "assistant",
    "ии": "assistant",
    "model": "assistant",
    "модель": "assistant",
    "bot": "assistant",
    "бот": "assistant",
    # Tool / System markers
    "tool": "tool",
    "инструмент": "tool",
    "function": "tool",
    "функция": "tool",
    "system": "system",
    "система": "system",
}

_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_FENCE_UNESCAPE_RE = re.compile(r"\\([`~])")
_GDOCS_UNESCAPABLE_CHARS: frozenset[str] = frozenset(
    r"\*_[]()~`#+-—.:<>!$&=" "|"
)
_SERVICE_MD_LINK_RE = re.compile(
    r"!?\[[^\]]*\]\(https?://(?:[a-z0-9-]+\.)?googleusercontent\.com/"
    r"(?:lmdx_content|action_card_content)/[^\s)]+\)",
    re.IGNORECASE,
)
_SERVICE_BARE_URL_RE = re.compile(
    r"(?:<https?://(?:[a-z0-9-]+\.)?googleusercontent\.com/"
    r"(?:lmdx_content|action_card_content)/[^\s>`\"']+>|"
    r"https?://(?:[a-z0-9-]+\.)?googleusercontent\.com/"
    r"(?:lmdx_content|action_card_content)/[^\s>)`\"'*]*[^\s>)`\"'*.,;:!?])",
    re.IGNORECASE,
)
_EMPTY_IMAGE_PLACEHOLDER_RE = re.compile(
    r"^\s*(?:\*{1,2}|_{1,2})?!\[\]\(\s*\)(?:\*{1,2}|_{1,2})?\s*$"
)
_HR_LINE_RE = re.compile(
    r"^\s*(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})\s*$"
)
_SETEXT_H2_UNDERLINE_RE = re.compile(r"\s*-+\s*")
_HEADING_LINE_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*$")
# Separate patterns so leading */_ of message text (e.g. `User: __init__`, `**Assistant**: *note*`)
# is NEVER stripped, while wrapped labels AND full-line wrapped prompts (`*User prompt: text*`) work.
# Pattern A: wrapper spans across colon: `**User:** text`, `**User :** text`, `**User: ** text`
# (requires wrapper directly after `:` OR followed by whitespace/EOL so `*User prompt: *quoted* end*`
# falls through cleanly to Pattern C).
_INLINE_SPEAKER_WRAPPED_COLON_RE = re.compile(
    r"^\s*(\*\*|__|\*|_)([^:*_\n]{1,64}?)\s*:(?:\1\s*(.*)|\s+\1(?:\s+(.*)|\s*))$"
)
# Pattern B: wrapper closed BEFORE colon (`**User**: text`, `**User** : text`) or plain (`User: text`)
_INLINE_SPEAKER_PLAIN_RE = re.compile(
    r"^\s*(?:(\*\*|__|\*|_)([^:*_\n]{1,64}?)\1|([^:*_\n]{1,64}?))\s*:\s*(.*)$"
)
# Pattern C: wrapper spans the ENTIRE line: `*User prompt: text...*` or `**Response: heading...**`
_INLINE_SPEAKER_FULL_LINE_WRAPPED_RE = re.compile(
    r"^\s*(\*\*|__|\*|_)([^:*_\n]{1,64}?)\s*:\s*(.+?)\1\s*$"
)


@dataclass(frozen=True, slots=True)
class ParsedMessage:
    """Normalized parsed message ready for rolling-hash external_id assignment."""

    session_id: str
    session_title: str | None
    role: Role
    content: str
    source: str
    native_external_id: str | None = None
    tool_name: str | None = None
    created_at: str | None = None
    extra_metadata: dict[str, Any] | None = None


def _collapse_service_urls(text: str) -> str:
    if "googleusercontent.com/" not in text.lower():
        return text
    collapsed = _SERVICE_MD_LINK_RE.sub("[attachment]", text)
    return _SERVICE_BARE_URL_RE.sub("[attachment]", collapsed)


def _unescape_gdocs_line(line: str, *, collapse_service_urls: bool = True) -> str:
    """Unescape Google Docs Markdown escapes and collapse service URLs strictly outside inline code."""
    if not line:
        return line
    if "\\" not in line and "googleusercontent.com/" not in line.lower():
        return line

    out: list[str] = []
    plain_buf: list[str] = []
    n = len(line)
    i = 0

    def _flush_plain() -> None:
        if not plain_buf:
            return
        chunk = "".join(plain_buf)
        plain_buf.clear()
        if collapse_service_urls:
            chunk = _collapse_service_urls(chunk)
        out.append(chunk)

    while i < n:
        ch = line[i]
        if ch == "\\" and i + 1 < n and line[i + 1] in _GDOCS_UNESCAPABLE_CHARS:
            plain_buf.append(line[i + 1])
            i += 2
            continue

        if ch == "`":
            # CommonMark inline code span: N backticks match the next exact run of N backticks.
            j = i
            while j < n and line[j] == "`":
                j += 1
            tick_len = j - i
            search = j
            closing_end: int | None = None
            while search < n:
                if line[search] == "`":
                    k = search
                    while k < n and line[k] == "`":
                        k += 1
                    if k - search == tick_len:
                        closing_end = k
                        break
                    search = k
                else:
                    search += 1

            if closing_end is not None:
                _flush_plain()
                out.append(line[i:closing_end])
                i = closing_end
                continue

            # Unclosed backtick run -> treat as plain text
            plain_buf.append(line[i:j])
            i = j
            continue

        plain_buf.append(ch)
        i += 1

    _flush_plain()
    return "".join(out)


def _match_inline_speaker(
    text: str, speaker_lookup: Mapping[str, Role]
) -> tuple[Role, str] | None:
    m_wrap = _INLINE_SPEAKER_WRAPPED_COLON_RE.match(text)
    if m_wrap:
        wrapper = m_wrap.group(1)
        label = " ".join(m_wrap.group(2).strip().lower().split())
        role = speaker_lookup.get(label)
        if role is not None:
            branch1_body = m_wrap.group(3)
            branch2_body = m_wrap.group(4)
            # If space appeared between ':' and wrapper (branch 2) AND trailing text ends with
            # the same wrapper (e.g. `*User prompt: * пункт*` or `*User prompt: * 2 * 3*`),
            # fall through to Pattern C so full-line emphasis is stripped cleanly.
            if not (
                branch1_body is None
                and branch2_body
                and branch2_body.rstrip().endswith(wrapper)
            ):
                body = branch1_body if branch1_body is not None else (branch2_body or "")
                return role, body.strip()

    m_plain = _INLINE_SPEAKER_PLAIN_RE.match(text)
    if m_plain:
        raw_label = m_plain.group(2) if m_plain.group(2) is not None else m_plain.group(3)
        if raw_label is not None:
            label = " ".join(raw_label.strip().lower().split())
            role = speaker_lookup.get(label)
            if role is not None:
                return role, m_plain.group(4).strip()

    m_full = _INLINE_SPEAKER_FULL_LINE_WRAPPED_RE.match(text)
    if m_full:
        label = " ".join(m_full.group(2).strip().lower().split())
        role = speaker_lookup.get(label)
        if role is not None:
            return role, m_full.group(3).strip()

    return None


def _match_speaker_line(
    line: str, speaker_lookup: Mapping[str, Role]
) -> tuple[Role, str] | None:
    """Detect a speaker marker line (heading or bold/italic/plain `Speaker: ...`) outside code fences."""
    cleaned = _unescape_gdocs_line(line)

    m_head = _HEADING_LINE_RE.match(cleaned)
    if m_head:
        heading_body = m_head.group(1).strip()
        head_inline = _match_inline_speaker(heading_body, speaker_lookup)
        if head_inline is not None:
            return head_inline
        stripped_label = heading_body.strip("*_ \t:").lower()
        stripped_label = " ".join(stripped_label.split())
        role = speaker_lookup.get(stripped_label)
        if role is not None:
            return role, ""

    return _match_inline_speaker(cleaned, speaker_lookup)


def _trim_boundary_separators(lines: list[str]) -> list[str]:
    """Strip leading/trailing blank lines and standalone horizontal rules at turn boundaries.

    Preserves interior `---` section dividers AND Setext heading underlines (`Title\\n---`
    without a preceding blank line).
    """
    start = 0
    end = len(lines)

    while start < end:
        cur = lines[start]
        if not cur.strip() or _HR_LINE_RE.match(cur):
            start += 1
        else:
            break

    while end > start:
        cur = lines[end - 1]
        if not cur.strip():
            end -= 1
        elif _HR_LINE_RE.match(cur):
            # Only strip trailing horizontal rule if preceded by a blank line or start of message,
            # or if the line is not a CommonMark Setext H2 underline (e.g. `***`, `___`, `- - -`).
            prev_is_blank_or_start = (end - 1 == start) or not lines[end - 2].strip()
            is_setext_underline = bool(_SETEXT_H2_UNDERLINE_RE.fullmatch(cur))
            if prev_is_blank_or_start or not is_setext_underline:
                end -= 1
            else:
                break
        else:
            break

    return lines[start:end]


def parse_markdown_dialogue(
    text: str,
    *,
    session_id: str,
    title: str | None = None,
    speaker_map: Mapping[str, Role] | None = None,
) -> list[ParsedMessage]:
    """Parse Markdown / Google Docs exported dialogue with fenced & inline code protection."""
    speaker_lookup: dict[str, Role] = dict(_BUILTIN_SPEAKER_ROLES)
    if speaker_map:
        for k, v in speaker_map.items():
            if v not in ("user", "assistant", "tool", "system"):
                raise ImportFormatError(f"Invalid role {v!r} in speaker_map for {k!r}")
            speaker_lookup[" ".join(k.strip().lower().split())] = v

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    messages: list[ParsedMessage] = []
    current_role: Role | None = None
    current_lines: list[str] = []
    open_fence_char: str | None = None
    open_fence_len = 0

    def _flush() -> None:
        nonlocal current_role, current_lines
        if current_role is None:
            current_lines = []
            return
        trimmed = _trim_boundary_separators(current_lines)
        body = "\n".join(trimmed).strip()
        if body:
            messages.append(
                ParsedMessage(
                    session_id=session_id,
                    session_title=title,
                    role=current_role,
                    content=body,
                    source="import_md",
                )
            )
        current_role = None
        current_lines = []

    for raw_line in lines:
        # Recognize both normal (``` / ~~~) and Google Docs escaped (\`\`\` / \~\~\~) fences!
        fence_probe = _FENCE_UNESCAPE_RE.sub(r"\1", raw_line)
        fence_match = _FENCE_RE.match(fence_probe)
        if fence_match:
            token = fence_match.group(1)
            f_char = token[0]
            f_len = len(token)
            info_str = fence_probe[fence_match.end() :]
            # CommonMark §4.5: backtick code fence info string cannot contain '`'
            # (prevents single-line ```code``` spans from opening a phantom fence!).
            if open_fence_char is None:
                if not (f_char == "`" and "`" in info_str):
                    open_fence_char = f_char
                    open_fence_len = f_len
                    if current_role is not None:
                        current_lines.append(fence_probe)
                    continue
            elif (
                f_char == open_fence_char
                and f_len >= open_fence_len
                and fence_probe.strip() == token
            ):
                open_fence_char = None
                open_fence_len = 0
                if current_role is not None:
                    current_lines.append(fence_probe)
                continue
            # Otherwise it's a nested/different fence marker inside an open code block -> keep raw!

        if open_fence_char is not None:
            # Inside fenced code block: NEVER unescape, collapse URLs, or split on speaker markers!
            if current_role is not None:
                current_lines.append(raw_line)
            continue

        speaker_hit = _match_speaker_line(raw_line, speaker_lookup)
        if speaker_hit is not None:
            _flush()
            new_role, inline_text = speaker_hit
            current_role = new_role
            if inline_text and not _EMPTY_IMAGE_PLACEHOLDER_RE.match(inline_text):
                current_lines = [inline_text]
            else:
                current_lines = []
            continue

        if current_role is not None:
            cleaned_line = _unescape_gdocs_line(raw_line)
            if _EMPTY_IMAGE_PLACEHOLDER_RE.match(cleaned_line):
                if current_lines and current_lines[-1].strip():
                    current_lines.append("")
                continue
            current_lines.append(cleaned_line)

    _flush()
    if not messages:
        raise ImportFormatError(
            "No dialogue messages found in Markdown file (expected speaker headers like "
            "'**User:**' / '## Пользователь' / '*User prompt: ...*' / 'Response:')."
        )
    return messages


def _normalize_json_role(raw_role: Any) -> Role | None:
    if not isinstance(raw_role, str):
        return None
    low = raw_role.strip().lower()
    if low in ("user", "human"):
        return "user"
    if low in ("assistant", "model", "ai"):
        return "assistant"
    if low in ("tool", "function"):
        return "tool"
    if low == "system":
        return "system"
    return None


def _iso_from_unix_ts(ts: Any) -> str | None:
    if isinstance(ts, (int, float)) and not isinstance(ts, bool) and ts > 0:
        try:
            return datetime.fromtimestamp(float(ts), tz=UTC).isoformat().replace("+00:00", "Z")
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(ts, str) and ts.strip():
        return ts.strip()
    return None


def parse_simple_json(
    data: Any,
    *,
    default_session_id: str,
    default_title: str | None = None,
) -> list[ParsedMessage]:
    """Parse `simple_json` list or `{conversation_id, title?, messages}` object."""
    conv_id: str | None = None
    title = default_title
    raw_messages: Any

    if isinstance(data, list):
        raw_messages = data
    elif isinstance(data, dict) and isinstance(data.get("messages"), list):
        raw_conv = data.get("conversation_id")
        if isinstance(raw_conv, str) and raw_conv.strip():
            conv_id = raw_conv.strip()
        raw_title = data.get("title")
        if isinstance(raw_title, str) and raw_title.strip():
            title = raw_title.strip()
        raw_messages = data["messages"]
    else:
        raise ImportFormatError(
            "simple_json expects a JSON array of messages or an object with 'messages' array"
        )

    session_id = f"import_json:{conv_id}" if conv_id else default_session_id
    out: list[ParsedMessage] = []
    for idx, item in enumerate(raw_messages):
        if not isinstance(item, dict):
            raise ImportFormatError(f"simple_json message at index {idx} must be an object")
        role = _normalize_json_role(item.get("role"))
        if role is None:
            raise ImportFormatError(
                f"Unsupported role {item.get('role')!r} at simple_json index {idx}"
            )
        raw_content = item.get("content")
        if not isinstance(raw_content, str):
            raise ImportFormatError(
                f"simple_json content at index {idx} must be a string"
            )
        text = raw_content.strip()
        if not text:
            continue
        native_id: str | None = None
        msg_id = item.get("id")
        if (
            conv_id is not None
            and msg_id is not None
            and str(msg_id).strip()
        ):
            native_id = f"{conv_id}:{str(msg_id).strip()}"
        tool_name = item.get("tool_name")
        out.append(
            ParsedMessage(
                session_id=session_id,
                session_title=title,
                role=role,
                content=text,
                source="import_json",
                native_external_id=native_id,
                tool_name=tool_name.strip() if isinstance(tool_name, str) and tool_name.strip() else None,
                created_at=_iso_from_unix_ts(item.get("timestamp")),
            )
        )

    if not out:
        raise ImportFormatError("No non-empty messages found in simple_json payload")
    return out


def _extract_chatgpt_content(msg_obj: Mapping[str, Any]) -> str:
    content = msg_obj.get("content")
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, dict):
        return ""
    parts = content.get("parts")
    if isinstance(parts, list):
        text_parts: list[str] = []
        for p in parts:
            if isinstance(p, str) and p.strip():
                text_parts.append(p)
            elif isinstance(p, dict):
                txt = p.get("text")
                if isinstance(txt, str) and txt.strip():
                    text_parts.append(txt)
        return "\n".join(text_parts).strip()
    txt = content.get("text")
    return txt.strip() if isinstance(txt, str) else ""


def parse_chatgpt_json(data: Any) -> list[ParsedMessage]:
    """Parse ChatGPT `conversations.json` export (single conversation or list)."""
    if isinstance(data, dict) and isinstance(data.get("mapping"), dict):
        conversations = [data]
    elif isinstance(data, list) and data and all(
        isinstance(c, dict) and isinstance(c.get("mapping"), dict) for c in data
    ):
        conversations = data
    else:
        raise ImportFormatError(
            "chatgpt_json expects a conversation object or list with 'mapping' dicts"
        )

    out: list[ParsedMessage] = []
    for conv_idx, conv in enumerate(conversations):
        mapping: dict[str, Any] = conv["mapping"]
        conv_id_raw = conv.get("id") or conv.get("conversation_id") or f"conv_{conv_idx}"
        conv_id = str(conv_id_raw).strip()
        title_raw = conv.get("title")
        title = title_raw.strip() if isinstance(title_raw, str) and title_raw.strip() else None
        session_id = f"import_chatgpt:{conv_id}"

        current_node_id = conv.get("current_node")
        if not isinstance(current_node_id, str) or current_node_id not in mapping:
            # Fallback: pick leaf node with no children
            leaves = [
                nid
                for nid, node in mapping.items()
                if isinstance(node, dict) and not node.get("children")
            ]
            current_node_id = leaves[-1] if leaves else None
        if not current_node_id:
            continue

        # Walk active branch from current_node up to root with cycle guard
        chain: list[tuple[str, dict[str, Any]]] = []
        visited: set[str] = set()
        cursor: str | None = current_node_id
        while cursor is not None and cursor in mapping and cursor not in visited:
            visited.add(cursor)
            node_obj = mapping[cursor]
            if isinstance(node_obj, dict):
                chain.append((cursor, node_obj))
                parent = node_obj.get("parent")
                cursor = parent if isinstance(parent, str) else None
            else:
                break
        chain.reverse()

        for node_id, node_obj in chain:
            msg_obj = node_obj.get("message")
            if not isinstance(msg_obj, dict):
                continue
            meta = msg_obj.get("metadata")
            if isinstance(meta, dict) and meta.get("is_visually_hidden_from_conversation") is True:
                continue
            author = msg_obj.get("author")
            raw_role = author.get("role") if isinstance(author, dict) else None
            role = _normalize_json_role(raw_role)
            if role is None:
                continue
            text = _extract_chatgpt_content(msg_obj)
            if not text:
                continue
            tool_name = (
                author.get("name")
                if isinstance(author, dict) and isinstance(author.get("name"), str)
                else None
            )
            out.append(
                ParsedMessage(
                    session_id=session_id,
                    session_title=title,
                    role=role,
                    content=text,
                    source="import_json",
                    native_external_id=f"{conv_id}:{node_id}",
                    tool_name=tool_name if role == "tool" else None,
                    created_at=_iso_from_unix_ts(msg_obj.get("create_time")),
                )
            )

    if not out:
        raise ImportFormatError("No non-empty visible messages found in chatgpt_json export")
    return out


def _detect_format(path: Path, raw_text: str, requested: ImportFormat) -> tuple[str, Any]:
    """Resolve format ('md' | 'simple_json' | 'chatgpt_json') and return parsed JSON if JSON."""
    if requested == "md":
        return "md", None

    if requested in ("simple_json", "chatgpt_json"):
        try:
            return requested, json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ImportFormatError(f"Invalid JSON in {path}: {exc.msg}") from exc

    # requested == "auto"
    stripped = raw_text.lstrip()
    if path.suffix.lower() == ".json" or stripped.startswith(("{", "[")):
        try:
            loaded = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            if path.suffix.lower() == ".json":
                raise ImportFormatError(f"Invalid JSON in {path}: {exc.msg}") from exc
            return "md", None
        if (isinstance(loaded, dict) and isinstance(loaded.get("mapping"), dict)) or (
            isinstance(loaded, list)
            and loaded
            and isinstance(loaded[0], dict)
            and isinstance(loaded[0].get("mapping"), dict)
        ):
            return "chatgpt_json", loaded
        return "simple_json", loaded

    return "md", None


def _prepare_event_records(
    parsed_messages: Sequence[ParsedMessage],
    *,
    fmt_tag: str,
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """Apply `<think>` stripping, role->sleep_status mapping, rolling SHA-256, and turn grouping."""
    sessions_seen: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []

    rolling_hash = ""  # Empty initial seed "" independent of filename (§2.4 & §7.1 п. 3)!
    turn_idx = 0
    for msg in parsed_messages:
        content = msg.content
        meta: dict[str, Any] = dict(msg.extra_metadata or {})
        if msg.role == "assistant":
            cleaned, stripped = strip_think_blocks(content)
            content = cleaned
            if stripped:
                meta["think_stripped"] = True
            # MINOR-3: Skip assistant messages that become empty after stripping <think> blocks
            if not content.strip():
                continue

        sleep_status = "skipped" if msg.role == "system" else "pending"
        norm_text = " ".join(content.strip().split())
        rolling_hash = hashlib.sha256(
            f"{rolling_hash}{msg.role}\0{norm_text}".encode("utf-8")
        ).hexdigest()

        external_id = (
            msg.native_external_id
            if msg.native_external_id
            else f"{fmt_tag}:{turn_idx}:{rolling_hash}"
        )
        turn_idx += 1

        if msg.session_id not in sessions_seen:
            sessions_seen[msg.session_id] = {
                "session_id": msg.session_id,
                "title": msg.session_title,
                "source": msg.source,
                "metadata": {"format": fmt_tag},
            }

        records.append(
            {
                "session_id": msg.session_id,
                "role": msg.role,
                "content": content,
                "source": msg.source,
                "external_id": external_id,
                "sleep_status": sleep_status,
                "tool_name": msg.tool_name,
                "tool_call_id": None,
                "created_at": msg.created_at,
                "metadata": meta,
            }
        )

    # Group into logical turns (starting on role='user', session boundary, or first message)
    turns: list[list[dict[str, Any]]] = []
    cur_turn: list[dict[str, Any]] = []
    for rec in records:
        if cur_turn and (
            rec["role"] == "user" or rec["session_id"] != cur_turn[-1]["session_id"]
        ):
            turns.append(cur_turn)
            cur_turn = [rec]
        else:
            cur_turn.append(rec)
    if cur_turn:
        turns.append(cur_turn)

    return list(sessions_seen.values()), turns


class ImportPipeline:
    """Idempotent dialogue importer (.md / Google Docs / .json) strictly per §7.1."""

    def __init__(
        self,
        *,
        config: MemoryConfig,
        storage: StoragePort,
        snapshots: SnapshotStore | None = None,
        sleep_pipeline: SleepPipeline | None = None,
    ) -> None:
        self._config = config
        self._storage = storage
        self._snapshots = snapshots
        self._sleep = sleep_pipeline

    def import_file(
        self,
        file_path: Path | str,
        *,
        fmt: ImportFormat = "auto",
        seq_mode: SeqMode | None = None,
        dry_run: bool = False,
        run_sleep: bool = True,
        max_batches: int | None = None,
        session_id: str | None = None,
        speaker_map: Mapping[str, Role] | None = None,
    ) -> ImportReport:
        """Import dialogue file into L2 idempotently, optionally running multi-batch sleep."""
        if fmt not in ("auto", "md", "simple_json", "chatgpt_json"):
            raise ImportFormatError(f"Unsupported format: {fmt!r}")
        if seq_mode is not None and seq_mode not in ("turns", "session"):
            raise ImportFormatError(f"Unsupported seq_mode: {seq_mode!r}")
        if max_batches is not None and (
            isinstance(max_batches, bool) or max_batches < 1
        ):
            raise ValidationError("max_batches must be a positive integer (>= 1)")

        path = Path(file_path)
        if not path.is_file():
            raise ImportFormatError(f"Import file not found: {path}")

        try:
            raw_text = path.read_bytes().decode("utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise ImportFormatError(f"Failed to read UTF-8 file {path}: {exc}") from exc

        detected, loaded_json = _detect_format(path, raw_text, fmt)
        default_sid = session_id or f"import_{detected}:{path.stem}"
        if detected == "md":
            parsed = parse_markdown_dialogue(
                raw_text,
                session_id=default_sid,
                title=path.stem,
                speaker_map=speaker_map,
            )
            fmt_tag = "md"
        elif detected == "simple_json":
            parsed = parse_simple_json(
                loaded_json,
                default_session_id=default_sid,
                default_title=path.stem,
            )
            fmt_tag = "json"
        else:
            parsed = parse_chatgpt_json(loaded_json)
            fmt_tag = "json"

        sessions, turns = _prepare_event_records(parsed, fmt_tag=fmt_tag)
        flat_records = [rec for t in turns for rec in t]
        if not flat_records:
            raise ImportFormatError(
                "No non-empty messages remain after cleaning (e.g. only <think> blocks)."
            )
        role_counts = Counter(rec["role"] for rec in flat_records)
        est_tokens = sum(
            estimate_tokens(rec["content"])
            for rec in flat_records
            if rec["sleep_status"] != "skipped"
        )
        non_skipped_count = sum(
            1 for rec in flat_records if rec["sleep_status"] != "skipped"
        )
        est_batches = max(
            1 if non_skipped_count > 0 else 0,
            max(
                (non_skipped_count + self._config.sleep.batch_max_events - 1)
                // self._config.sleep.batch_max_events,
                (est_tokens + self._config.sleep.batch_max_tokens - 1)
                // self._config.sleep.batch_max_tokens,
            ),
        )

        effective_seq_mode: SeqMode = seq_mode if seq_mode is not None else "turns"
        warnings: list[str] = []

        # Warn if > 50 logical turns into a non-empty L1 graph without explicit --seq-mode (§7.1 п. 4)
        if seq_mode is None and len(turns) > 50:
            active_nodes_count = sum(
                1 for n in self._storage.export_l1_snapshot().nodes if n.status == "active"
            )
            if active_nodes_count > 0:
                warnings.append(
                    f"Importing {len(turns)} logical turns into a non-empty memory graph "
                    f"({active_nodes_count} active nodes) with default --seq-mode turns; "
                    "consider passing --seq-mode session to avoid aging existing nodes."
                )

        # Strictly read-only --dry-run (§7.1 п. 4)
        if dry_run:
            existing_by_source: dict[str, set[str]] = {}
            by_source_ext: dict[str, list[str]] = {}
            for rec in flat_records:
                ext = rec.get("external_id")
                if ext is not None:
                    by_source_ext.setdefault(rec["source"], []).append(ext)
            for src, ext_ids in by_source_ext.items():
                existing_by_source[src] = self._storage.find_existing_external_ids(
                    src, ext_ids
                )

            seen_in_file: set[tuple[str, str]] = set()
            dup_count = 0
            new_count = 0
            skipped_sys = 0
            for rec in flat_records:
                src = rec["source"]
                ext = rec["external_id"]
                if ext in existing_by_source.get(src, set()) or (src, ext) in seen_in_file:
                    dup_count += 1
                else:
                    seen_in_file.add((src, ext))
                    new_count += 1
                    if rec["sleep_status"] == "skipped":
                        skipped_sys += 1

            return ImportReport(
                source_path=str(path),
                detected_format=detected,
                session_ids=tuple(s["session_id"] for s in sessions),
                seq_mode=effective_seq_mode,
                dry_run=True,
                total_parsed=len(flat_records),
                inserted_count=new_count,
                duplicate_count=dup_count,
                skipped_system_count=skipped_sys,
                logical_turns_parsed=len(turns),
                event_seq_ticks_added=0,
                estimated_tokens=est_tokens,
                estimated_sleep_batches=est_batches,
                roles_breakdown=dict(role_counts),
                warnings=tuple(warnings),
                sleep_report=None,
            )

        # Live atomic import under <data_dir>/.lock (§7.1 п. 4)
        with DataDirLock(
            self._config.data_dir,
            op_name="import",
            timeout_sec=self._config.sleep.lock_timeout_sec,
        ):
            if self._snapshots is not None:
                self._snapshots.ensure_initialized()
                rec_report = recover_interrupted_sleep_runs(
                    self._storage,
                    self._snapshots,
                    forgetting_cfg=self._config.forgetting,
                )
                if rec_report.had_interrupted_runs:
                    warnings.append(
                        f"pre_flight_recovery_handled:{len(rec_report.actions)}_interrupted_sleep_runs"
                    )

            stats = self._storage.import_events_batch_atomic(
                sessions=sessions,
                turns_with_events=turns,
                seq_mode=effective_seq_mode,
            )

        sleep_report = None
        if (
            run_sleep
            and self._sleep is not None
            and stats["pending_inserted"] > 0
        ):
            sleep_report = self._sleep.run_sleep(max_batches=max_batches)

        return ImportReport(
            source_path=str(path),
            detected_format=detected,
            session_ids=tuple(s["session_id"] for s in sessions),
            seq_mode=effective_seq_mode,
            dry_run=False,
            total_parsed=len(flat_records),
            inserted_count=int(stats["inserted_count"]),
            duplicate_count=int(stats["duplicate_count"]),
            skipped_system_count=int(stats["skipped_inserted"]),
            logical_turns_parsed=len(turns),
            event_seq_ticks_added=int(stats["ticks_added"]),
            estimated_tokens=est_tokens,
            estimated_sleep_batches=est_batches,
            roles_breakdown=dict(role_counts),
            warnings=tuple(warnings),
            sleep_report=sleep_report,
        )
