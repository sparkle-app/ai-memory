"""SQLite storage adapter (Stage 1 base StoragePort: L0/L1/L2, FTS5, RO URI, kv_state)."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_memory.config import (
    RUNTIME_INT_SETTING_MINS,
    CompressionConfig,
    ForgettingConfig,
    MemoryConfig,
    validate_runtime_setting,
)
from ai_memory.core.forgetting import (
    compute_bridge_node_ids,
    compute_node_freshness,
    evaluate_forgetting,
)
from ai_memory.core.models import (
    ROLE_TO_TRUST_TIER,
    TRUST_RANK,
    ActivationKind,
    Conflict,
    ConflictCandidate,
    DistinctPair,
    Edge,
    Event,
    FtsNodeRow,
    L1SnapshotState,
    Node,
    NodeActivation,
    NodeCreateInput,
    NodeSource,
    NodeWithNeighbors,
    PendingEventHit,
    Role,
    RuntimeSettings,
    SessionRecord,
    SleepRun,
    SleepRunStatus,
    SleepStatus,
    Trigger,
    estimate_tokens,
)
from ai_memory.core.ports import TextAnalyzer
from ai_memory.errors import (
    ConflictStateError,
    EntityNotFoundError,
    StorageError,
    UnsupportedSchemaVersionError,
    ValidationError,
)
from ai_memory.nlp.analyzer import RuEnTextAnalyzer
from ai_memory.storage.migrations import (
    CURRENT_SCHEMA_VERSION,
    apply_migrations,
    get_schema_version,
)

_CONSCIOUS_ACTIVATION_KINDS: frozenset[str] = frozenset(
    {"expand_node", "used_in_answer"}
)
_SINGLE_PER_KIND_ACTIVATION_KINDS: frozenset[str] = frozenset(
    {"user_pinned", "manual_restore"}
)
_ALL_ACTIVATION_KINDS: frozenset[str] = frozenset(
    {"expand_node", "used_in_answer", "sleep_created", "user_pinned", "manual_restore"}
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _canonical_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def _content_hash(role: str, content: str) -> str:
    return hashlib.sha256(f"{role}\0{content}".encode("utf-8")).hexdigest()


def build_readonly_sqlite_uri(db_path: Path) -> str:
    """Build Windows/POSIX-safe read-only SQLite URI (percent-encodes #, %, spaces)."""
    return f"{db_path.resolve().as_uri()}?mode=ro"


def open_readonly_connection(db_path: Path) -> sqlite3.Connection:
    """Open a strictly read-only SQLite connection per docs/ARCHITECTURE.md §2.2."""
    uri = build_readonly_sqlite_uri(db_path)
    try:
        conn = sqlite3.connect(uri, uri=True, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA trusted_schema = OFF")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 3000")
        return conn
    except sqlite3.Error as exc:
        raise StorageError(f"Failed to open read-only SQLite DB {db_path}: {exc}") from exc


def _read_runtime_settings_from_conn(
    conn: sqlite3.Connection, defaults: MemoryConfig
) -> tuple[RuntimeSettings, set[str]]:
    values: dict[str, int | str] = {
        "max_history_tokens": defaults.projection.max_history_tokens,
        "max_l0_tokens": defaults.projection.max_l0_tokens,
        "total_dynamic_token_budget": defaults.projection.total_dynamic_token_budget,
        "max_pending_fallback_tokens": defaults.projection.max_pending_fallback_tokens,
        "projection_mode": defaults.projection.projection_mode,
        "compression_profile": defaults.compression.preset,
    }
    overrides: set[str] = set()
    rows = conn.execute(
        "SELECT key, value FROM kv_state WHERE key LIKE 'setting.%'"
    ).fetchall()
    for row in rows:
        raw_key = str(row["key"])
        setting_key = raw_key.removeprefix("setting.")
        if setting_key not in values:
            continue
        raw_val = str(row["value"])
        if setting_key in RUNTIME_INT_SETTING_MINS:
            try:
                parsed: int | str = int(raw_val, 10)
            except ValueError as exc:
                raise ValidationError(
                    f"Corrupted int runtime setting {setting_key!r} in kv_state: {raw_val!r}"
                ) from exc
        else:
            parsed = raw_val
        values[setting_key] = validate_runtime_setting(setting_key, parsed)
        overrides.add(setting_key)

    return (
        RuntimeSettings(
            max_history_tokens=int(values["max_history_tokens"]),
            max_l0_tokens=int(values["max_l0_tokens"]),
            total_dynamic_token_budget=int(values["total_dynamic_token_budget"]),
            max_pending_fallback_tokens=int(values["max_pending_fallback_tokens"]),
            projection_mode=str(values["projection_mode"]),
            compression_profile=str(values["compression_profile"]),
        ),
        overrides,
    )


def _read_profile_summary_from_conn(conn: sqlite3.Connection) -> dict[str, Any]:
    schema_version = get_schema_version(conn)
    kv_rows = conn.execute(
        "SELECT key, value FROM kv_state WHERE key IN ('profile_id', 'event_seq', 'sleep_cycle_count')"
    ).fetchall()
    kv = {str(r["key"]): str(r["value"]) for r in kv_rows}
    profile_id = kv.get("profile_id")
    event_seq = int(kv.get("event_seq", "0"))
    sleep_cycle_count = int(kv.get("sleep_cycle_count", "0"))

    node_counts = {"active": 0, "archived": 0, "merged": 0, "reconsidered": 0}
    for r in conn.execute(
        "SELECT status, COUNT(*) AS cnt FROM nodes GROUP BY status"
    ).fetchall():
        st = str(r["status"])
        if st in node_counts:
            node_counts[st] = int(r["cnt"])

    l0_pinned = int(
        conn.execute(
            "SELECT COUNT(*) FROM nodes WHERE status = 'active' AND l0_status = 'pinned'"
        ).fetchone()[0]
    )
    l0_candidates = int(
        conn.execute(
            "SELECT COUNT(*) FROM nodes WHERE status = 'active' AND l0_status = 'candidate'"
        ).fetchone()[0]
    )
    open_conflicts = int(
        conn.execute(
            "SELECT COUNT(*) FROM conflicts WHERE status = 'open'"
        ).fetchone()[0]
    )
    pending_events = int(
        conn.execute(
            "SELECT COUNT(*) FROM events WHERE sleep_status = 'pending'"
        ).fetchone()[0]
    )
    sessions_count = int(
        conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    )
    running_sleep_runs = int(
        conn.execute(
            "SELECT COUNT(*) FROM sleep_runs WHERE status = 'running'"
        ).fetchone()[0]
    )
    return {
        "profile_id": profile_id,
        "schema_version": schema_version,
        "event_seq": event_seq,
        "sleep_cycle_count": sleep_cycle_count,
        "nodes_active": node_counts["active"],
        "nodes_archived": node_counts["archived"],
        "nodes_merged": node_counts["merged"],
        "l0_pinned": l0_pinned,
        "l0_candidates": l0_candidates,
        "open_conflicts": open_conflicts,
        "pending_events": pending_events,
        "sessions_count": sessions_count,
        "running_sleep_runs": running_sleep_runs,
    }


def _export_l1_snapshot_from_conn(conn: sqlite3.Connection) -> L1SnapshotState:
    nodes = tuple(
        _row_to_node(r)
        for r in conn.execute("SELECT * FROM nodes ORDER BY node_id").fetchall()
    )
    sources = tuple(
        _row_to_node_source(r)
        for r in conn.execute(
            "SELECT * FROM node_sources ORDER BY node_id, event_id"
        ).fetchall()
    )
    triggers = tuple(
        _row_to_trigger(r)
        for r in conn.execute(
            "SELECT * FROM triggers ORDER BY node_id, normalized_phrase"
        ).fetchall()
    )
    edges = tuple(
        _row_to_edge(r)
        for r in conn.execute(
            "SELECT * FROM edges ORDER BY src_id, dst_id, relation_type"
        ).fetchall()
    )
    distinct_pairs = tuple(
        _row_to_distinct_pair(r)
        for r in conn.execute(
            "SELECT * FROM distinct_pairs ORDER BY node_a, node_b"
        ).fetchall()
    )
    activations = tuple(
        _row_to_node_activation(r)
        for r in conn.execute(
            """
            SELECT * FROM node_activations
            ORDER BY node_id, event_seq, activation_kind,
                     CASE WHEN event_id IS NULL THEN 0 ELSE 1 END, event_id
            """
        ).fetchall()
    )
    conflicts = tuple(
        _row_to_conflict(r)
        for r in conn.execute(
            "SELECT * FROM conflicts ORDER BY fingerprint"
        ).fetchall()
    )
    return L1SnapshotState(
        nodes=nodes,
        node_sources=sources,
        triggers=triggers,
        edges=edges,
        distinct_pairs=distinct_pairs,
        node_activations=activations,
        conflicts=conflicts,
    )


def read_ui_status_readonly(
    db_path: Path, defaults: MemoryConfig
) -> tuple[dict[str, Any], RuntimeSettings, list[Node]]:
    """Strictly read-only SQLite read (`PRAGMA query_only=ON`) for UI status endpoint."""
    conn = open_readonly_connection(db_path)
    try:
        ver = get_schema_version(conn)
        if ver > CURRENT_SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(ver, CURRENT_SCHEMA_VERSION)
        summary = _read_profile_summary_from_conn(conn)
        settings, _ = _read_runtime_settings_from_conn(conn, defaults)
        l0_rows = conn.execute(
            """
            SELECT * FROM nodes
            WHERE status = 'active' AND l0_status = 'pinned'
            ORDER BY created_at ASC, node_id ASC
            """
        ).fetchall()
        l0_nodes = [_row_to_node(r) for r in l0_rows]
        return summary, settings, l0_nodes
    except (StorageError, ValidationError, UnsupportedSchemaVersionError):
        raise
    except sqlite3.Error as exc:
        raise StorageError(f"Failed reading profile status from {db_path}: {exc}") from exc
    finally:
        conn.close()


def read_ui_runtime_settings_readonly(
    db_path: Path, defaults: MemoryConfig
) -> tuple[RuntimeSettings, set[str]]:
    """Strictly read-only SQLite read (`PRAGMA query_only=ON`) for UI config endpoint."""
    conn = open_readonly_connection(db_path)
    try:
        ver = get_schema_version(conn)
        if ver > CURRENT_SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(ver, CURRENT_SCHEMA_VERSION)
        return _read_runtime_settings_from_conn(conn, defaults)
    except (StorageError, ValidationError, UnsupportedSchemaVersionError):
        raise
    except sqlite3.Error as exc:
        raise StorageError(f"Failed reading runtime settings from {db_path}: {exc}") from exc
    finally:
        conn.close()


def export_l1_snapshot_readonly(db_path: Path) -> L1SnapshotState:
    """Strictly read-only L1 snapshot export (`PRAGMA query_only=ON`)."""
    conn = open_readonly_connection(db_path)
    try:
        return _export_l1_snapshot_from_conn(conn)
    except sqlite3.Error as exc:
        raise StorageError(f"Failed reading L1 snapshot from {db_path}: {exc}") from exc
    finally:
        conn.close()


def _list_sessions_from_conn(
    conn: sqlite3.Connection, *, limit: int = 50
) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT
            s.session_id,
            s.title,
            s.source,
            s.created_at,
            s.updated_at,
            COALESCE(SUM(CASE WHEN e.role = 'user' THEN 1 ELSE 0 END), 0) AS turn_count,
            COALESCE(SUM(CASE WHEN e.role IN ('user', 'assistant') THEN 1 ELSE 0 END), 0) AS message_count,
            MAX(e.created_at) AS last_event_at,
            (
                SELECT e2.content
                FROM events e2
                WHERE e2.session_id = s.session_id AND e2.role = 'user'
                ORDER BY e2.id ASC
                LIMIT 1
            ) AS first_user_msg
        FROM sessions s
        LEFT JOIN events e ON e.session_id = s.session_id
        GROUP BY s.session_id
        ORDER BY COALESCE(MAX(e.created_at), s.updated_at, s.created_at) DESC,
                 s.session_id DESC
        LIMIT ?
        """,
        (max(1, int(limit)),),
    ).fetchall()

    out: list[dict[str, Any]] = []
    for row in rows:
        raw_title = (str(row["title"]).strip() if row["title"] is not None else "")
        if not raw_title and row["first_user_msg"]:
            snippet = " ".join(str(row["first_user_msg"]).split())
            raw_title = snippet[:52] + ("…" if len(snippet) > 52 else "")
        out.append(
            {
                "session_id": str(row["session_id"]),
                "title": raw_title or str(row["session_id"]),
                "source": str(row["source"]),
                "turn_count": int(row["turn_count"]),
                "message_count": int(row["message_count"]),
                "last_event_at": (
                    str(row["last_event_at"])
                    if row["last_event_at"] is not None
                    else str(row["updated_at"])
                ),
                "created_at": str(row["created_at"]),
            }
        )
    return out


def _estimate_sleep_minutes_from_conn(
    conn: sqlite3.Connection, defaults: MemoryConfig
) -> tuple[int, int, float]:
    """Return `(pending_count, pending_tokens, estimated_sleep_minutes)` read-only."""
    pending_rows = conn.execute(
        "SELECT content FROM events WHERE sleep_status = 'pending' ORDER BY id ASC"
    ).fetchall()
    pending_count = len(pending_rows)
    pending_tokens = sum(estimate_tokens(str(r["content"])) for r in pending_rows)
    if pending_tokens <= 0:
        return pending_count, 0, 0.0

    run_rows = conn.execute(
        """
        SELECT status, started_at, finished_at, report_json
        FROM sleep_runs
        WHERE status IN ('committed', 'no_op')
        ORDER BY sleep_run_id ASC
        """
    ).fetchall()
    qualifying: list[tuple[int, float]] = []
    for r in run_rows:
        raw_rep = r["report_json"]
        if not raw_rep:
            continue
        try:
            rep = json.loads(str(raw_rep))
        except json.JSONDecodeError:
            continue
        if not isinstance(rep, dict):
            continue
        tok = rep.get("events_processed_tokens")
        if not isinstance(tok, int) or isinstance(tok, bool) or tok <= 0:
            continue
        dur_min: float | None = None
        raw_dur = rep.get("duration_minutes")
        if (
            isinstance(raw_dur, (int, float))
            and not isinstance(raw_dur, bool)
            and float(raw_dur) > 0.0
        ):
            dur_min = float(raw_dur)
        else:
            ts0 = str(r["started_at"] or "").strip()
            ts1 = str(r["finished_at"] or "").strip()
            if ts0 and ts1:
                try:
                    t0 = datetime.fromisoformat(
                        ts0[:-1] + "+00:00" if ts0.endswith("Z") else ts0
                    ).timestamp()
                    t1 = datetime.fromisoformat(
                        ts1[:-1] + "+00:00" if ts1.endswith("Z") else ts1
                    ).timestamp()
                    if t1 > t0:
                        dur_min = (t1 - t0) / 60.0
                except ValueError:
                    pass
        if dur_min is not None and dur_min > 0.0:
            qualifying.append((tok, dur_min))

    recent = qualifying[-5:]
    if recent:
        total_tok = sum(t for t, _ in recent)
        total_min = sum(d for _, d in recent)
        tpm = (
            total_tok / total_min
            if total_min > 0.0
            else defaults.sleep.default_tokens_per_minute
        )
    else:
        tpm = defaults.sleep.default_tokens_per_minute

    est = max(0.1, round(pending_tokens / max(1.0, tpm), 1))
    return pending_count, pending_tokens, est


def read_ui_sessions_readonly(
    db_path: Path, *, limit: int = 50
) -> list[dict[str, Any]]:
    """Strictly read-only SQLite read (`PRAGMA query_only=ON`) for UI sessions list."""
    conn = open_readonly_connection(db_path)
    try:
        ver = get_schema_version(conn)
        if ver > CURRENT_SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(ver, CURRENT_SCHEMA_VERSION)
        return _list_sessions_from_conn(conn, limit=limit)
    except (StorageError, UnsupportedSchemaVersionError):
        raise
    except sqlite3.Error as exc:
        raise StorageError(f"Failed listing sessions from {db_path}: {exc}") from exc
    finally:
        conn.close()


def read_ui_session_messages_readonly(
    db_path: Path,
    session_id: str,
    defaults: MemoryConfig,
    *,
    limit: int = 200,
) -> tuple[bool, list[dict[str, Any]], dict[str, Any] | None]:
    """Read-only clean dialogue history + live ContextStatus snapshot for one session."""
    conn = open_readonly_connection(db_path)
    try:
        ver = get_schema_version(conn)
        if ver > CURRENT_SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(ver, CURRENT_SCHEMA_VERSION)

        sess_row = conn.execute(
            "SELECT session_id, title, source FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if sess_row is None:
            return False, [], None

        rows_desc = conn.execute(
            """
            SELECT id, event_seq, role, content, created_at, sleep_status, metadata_json
            FROM events
            WHERE session_id = ?
              AND role IN ('user', 'assistant')
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, max(1, int(limit))),
        ).fetchall()
        rows_asc = list(reversed(rows_desc))

        messages: list[dict[str, Any]] = []
        for r in rows_asc:
            shown_n1_n2: list[str] = []
            shown_beacons: list[str] = []
            think_stripped = False
            try:
                meta = json.loads(str(r["metadata_json"] or "{}"))
            except json.JSONDecodeError:
                meta = {}
            if isinstance(meta, dict):
                raw_n12 = meta.get("shown_n1_n2_ids")
                if isinstance(raw_n12, list):
                    shown_n1_n2 = [str(x) for x in raw_n12 if isinstance(x, str)]
                raw_b = meta.get("shown_beacon_ids")
                if isinstance(raw_b, list):
                    shown_beacons = [str(x) for x in raw_b if isinstance(x, str)]
                think_stripped = bool(meta.get("think_stripped", False))

            messages.append(
                {
                    "event_id": int(r["id"]),
                    "event_seq": int(r["event_seq"]),
                    "role": str(r["role"]),
                    "content": str(r["content"]),
                    "created_at": str(r["created_at"]),
                    "sleep_status": str(r["sleep_status"]),
                    "shown_n1_n2_ids": shown_n1_n2,
                    "shown_beacon_ids": shown_beacons,
                    "think_stripped": think_stripped,
                }
            )

        # Compute live ContextStatus snapshot strictly read-only for the top strip
        settings, _ = _read_runtime_settings_from_conn(conn, defaults)
        all_dialogue = conn.execute(
            """
            SELECT id, role, content, sleep_status
            FROM events
            WHERE session_id = ? AND role IN ('user', 'assistant')
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()
        turns: list[list[sqlite3.Row]] = []
        cur_turn: list[sqlite3.Row] = []
        for r in all_dialogue:
            if str(r["role"]) == "user" and cur_turn:
                turns.append(cur_turn)
                cur_turn = [r]
            else:
                cur_turn.append(r)
        if cur_turn:
            turns.append(cur_turn)

        selected_rev: list[list[sqlite3.Row]] = []
        hist_tokens = 0
        max_turns = defaults.projection.max_history_turns
        for t in reversed(turns):
            if max_turns is not None and len(selected_rev) >= max_turns:
                break
            t_tok = sum(estimate_tokens(str(ev["content"])) for ev in t)
            if hist_tokens + t_tok > settings.max_history_tokens:
                break
            selected_rev.append(t)
            hist_tokens += t_tok

        packed_rows = [ev for t in reversed(selected_rev) for ev in t]
        window_start_id = int(packed_rows[0]["id"]) if packed_rows else (
            int(all_dialogue[-1]["id"]) + 1 if all_dialogue else 0
        )
        dropped_row = conn.execute(
            """
            SELECT COUNT(*) FROM events
            WHERE session_id = ?
              AND role = 'user'
              AND sleep_status = 'pending'
              AND id < ?
            """,
            (session_id, window_start_id),
        ).fetchone()
        dropped_pending = int(dropped_row[0]) if dropped_row is not None else 0

        l0_rows = conn.execute(
            """
            SELECT * FROM nodes
            WHERE status = 'active' AND l0_status = 'pinned'
            ORDER BY created_at ASC, node_id ASC
            """
        ).fetchall()
        l0_nodes = [_row_to_node(r) for r in l0_rows]
        from ai_memory.llm.prompts import build_solver_system_prompt

        _, l0_tokens_used = build_solver_system_prompt(l0_nodes)
        _, _, est_sleep_min = _estimate_sleep_minutes_from_conn(conn, defaults)
        fill_pct = round(100.0 * hist_tokens / settings.max_history_tokens, 1)
        is_overflow = dropped_pending > 0
        overflow_warning = (
            f"Контекст переполнен, возможно частичное забывание фактов до сна. "
            f"Сон займёт ~{est_sleep_min:.1f} мин"
            if is_overflow
            else None
        )
        context_status = {
            "history_tokens_used": hist_tokens,
            "history_token_budget": settings.max_history_tokens,
            "fill_percent": fill_pct,
            "l0_tokens_used": l0_tokens_used,
            "max_l0_tokens": settings.max_l0_tokens,
            "l0_budget_exceeded": l0_tokens_used > settings.max_l0_tokens,
            "is_overflow": is_overflow,
            "dropped_pending_turns": dropped_pending,
            "estimated_sleep_minutes": est_sleep_min,
            "overflow_warning": overflow_warning,
        }
        return True, messages, context_status
    except (StorageError, ValidationError, UnsupportedSchemaVersionError):
        raise
    except sqlite3.Error as exc:
        raise StorageError(
            f"Failed reading messages for session {session_id!r}: {exc}"
        ) from exc
    finally:
        conn.close()


def read_ui_trace_fallback_readonly(
    db_path: Path, assistant_event_id: int
) -> dict[str, Any] | None:
    """Read-only fallback TurnTrace from persisted L2 metadata_json + tool events."""
    conn = open_readonly_connection(db_path)
    try:
        ver = get_schema_version(conn)
        if ver > CURRENT_SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(ver, CURRENT_SCHEMA_VERSION)

        ev_row = conn.execute(
            """
            SELECT id, session_id, event_seq, role, created_at, metadata_json
            FROM events
            WHERE id = ? AND role = 'assistant'
            """,
            (assistant_event_id,),
        ).fetchone()
        if ev_row is None:
            return None

        session_id = str(ev_row["session_id"])
        event_seq = int(ev_row["event_seq"])
        try:
            meta = json.loads(str(ev_row["metadata_json"] or "{}"))
        except json.JSONDecodeError:
            meta = {}
        shown_n1_n2 = (
            [str(x) for x in meta.get("shown_n1_n2_ids", []) if isinstance(x, str)]
            if isinstance(meta, dict)
            else []
        )
        shown_beacons = (
            [str(x) for x in meta.get("shown_beacon_ids", []) if isinstance(x, str)]
            if isinstance(meta, dict)
            else []
        )

        # Find user event & expand_node tool calls from the same turn
        user_row = conn.execute(
            """
            SELECT id FROM events
            WHERE session_id = ? AND event_seq = ? AND role = 'user' AND id < ?
            ORDER BY id DESC LIMIT 1
            """,
            (session_id, event_seq, assistant_event_id),
        ).fetchone()
        user_event_id = int(user_row["id"]) if user_row is not None else None

        act_rows = conn.execute(
            """
            SELECT node_id FROM node_activations
            WHERE event_id = ? AND activation_kind = 'expand_node'
            ORDER BY activation_id ASC
            """,
            (assistant_event_id,),
        ).fetchall()
        expanded_ids = [str(r["node_id"]) for r in act_rows]

        all_nids = list(dict.fromkeys([*shown_n1_n2, *shown_beacons, *expanded_ids]))
        node_summaries: dict[str, dict[str, Any]] = {}
        if all_nids:
            ph = ",".join("?" for _ in all_nids)
            for nr in conn.execute(
                f"SELECT node_id, title, trust_tier, node_type, status FROM nodes WHERE node_id IN ({ph})",
                all_nids,
            ).fetchall():
                node_summaries[str(nr["node_id"])] = {
                    "node_id": str(nr["node_id"]),
                    "title": str(nr["title"]),
                    "trust_tier": str(nr["trust_tier"]),
                    "node_type": str(nr["node_type"]),
                    "status": str(nr["status"]),
                }

        return {
            "session_id": session_id,
            "event_seq": event_seq,
            "user_event_id": user_event_id,
            "assistant_event_id": assistant_event_id,
            "created_at": str(ev_row["created_at"]),
            "fts_query": None,
            "gate_score": None,
            "gate_passed": None,
            "gate_reason": "persisted_metadata_only",
            "candidate_hits": [],
            "shown_n1_n2_ids": shown_n1_n2,
            "shown_beacon_ids": shown_beacons,
            "pending_fallback_event_ids": [],
            "expanded_node_ids": expanded_ids,
            "context_status": None,
            "warnings": [],
            "timings_ms": {},
            "node_summaries": node_summaries,
        }
    except (StorageError, ValidationError, UnsupportedSchemaVersionError):
        raise
    except sqlite3.Error as exc:
        raise StorageError(
            f"Failed reading fallback trace for event {assistant_event_id}: {exc}"
        ) from exc
    finally:
        conn.close()


def read_ui_sleep_plan_readonly(
    db_path: Path,
    defaults: MemoryConfig,
    *,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Strictly read-only dry-run sleep plan (`PRAGMA query_only=ON`)."""
    effective_max = (
        defaults.sleep.max_batches_per_call if max_batches is None else max_batches
    )
    if isinstance(effective_max, bool) or effective_max < 1:
        raise ValidationError("max_batches must be a positive integer")

    conn = open_readonly_connection(db_path)
    try:
        ver = get_schema_version(conn)
        if ver > CURRENT_SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(ver, CURRENT_SCHEMA_VERSION)

        rows = conn.execute(
            "SELECT * FROM events WHERE sleep_status = 'pending' ORDER BY id ASC"
        ).fetchall()
        pending_events = [_row_to_event(r) for r in rows]

        # Group into logical turns & pack identically to SleepPipeline
        turns: list[list[Event]] = []
        cur_turn: list[Event] = []
        for ev in pending_events:
            if ev.role == "user" and cur_turn:
                turns.append(cur_turn)
                cur_turn = [ev]
            else:
                cur_turn.append(ev)
        if cur_turn:
            turns.append(cur_turn)

        batches_count = 0
        cur_e = 0
        cur_t = 0
        for turn in turns:
            t_e = len(turn)
            t_t = sum(estimate_tokens(ev.content) for ev in turn)
            if cur_e > 0 and (
                cur_e + t_e > defaults.sleep.batch_max_events
                or cur_t + t_t > defaults.sleep.batch_max_tokens
            ):
                batches_count += 1
                cur_e = t_e
                cur_t = t_t
            else:
                cur_e += t_e
                cur_t += t_t
        if cur_e > 0:
            batches_count += 1

        pending_count, pending_tokens, est_min = _estimate_sleep_minutes_from_conn(
            conn, defaults
        )
        running_row = conn.execute(
            "SELECT COUNT(*) FROM sleep_runs WHERE status = 'running'"
        ).fetchone()
        running_count = int(running_row[0]) if running_row is not None else 0

        return {
            "pending_events": pending_count,
            "estimated_tokens": pending_tokens,
            "total_batches": batches_count,
            "planned_batches": min(batches_count, effective_max),
            "max_batches": effective_max,
            "estimated_sleep_minutes": est_min,
            "running_sleep_runs": running_count,
        }
    except (StorageError, ValidationError, UnsupportedSchemaVersionError):
        raise
    except sqlite3.Error as exc:
        raise StorageError(f"Failed reading sleep plan from {db_path}: {exc}") from exc
    finally:
        conn.close()


_ALLOWED_LIST_NODE_STATUSES: frozenset[str] = frozenset(
    {"active", "archived", "merged", "reconsidered", "all"}
)
_ALLOWED_LIST_NODE_TIERS: frozenset[str] = frozenset({"U", "T", "A"})
_ALLOWED_LIST_NODE_L0: frozenset[str] = frozenset(
    {"none", "candidate", "pinned", "dismissed", "non_l0"}
)
_ALLOWED_CONFLICT_STATUSES: frozenset[str] = frozenset(
    {"open", "resolved", "dismissed", "all"}
)


def _fold_search_text(text: str) -> str:
    return text.casefold().replace("ё", "е")


def _list_nodes_from_conn(
    conn: sqlite3.Connection,
    *,
    status: str = "active",
    trust_tier: str | None = None,
    l0_status: str | None = None,
    query: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[int, list[Node]]:
    if status not in _ALLOWED_LIST_NODE_STATUSES:
        raise ValidationError(
            f"status must be one of {sorted(_ALLOWED_LIST_NODE_STATUSES)}, got {status!r}"
        )
    if trust_tier is not None and trust_tier not in _ALLOWED_LIST_NODE_TIERS:
        raise ValidationError(
            f"trust_tier must be one of {sorted(_ALLOWED_LIST_NODE_TIERS)}, got {trust_tier!r}"
        )
    if l0_status is not None and l0_status not in _ALLOWED_LIST_NODE_L0:
        raise ValidationError(
            f"l0_status must be one of {sorted(_ALLOWED_LIST_NODE_L0)}, got {l0_status!r}"
        )
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValidationError("limit must be a positive integer")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValidationError("offset must be a non-negative integer")

    clauses: list[str] = []
    params: list[Any] = []
    if status != "all":
        clauses.append("status = ?")
        params.append(status)
    if trust_tier is not None:
        clauses.append("trust_tier = ?")
        params.append(trust_tier)
    if l0_status == "non_l0":
        clauses.append("l0_status NOT IN ('pinned', 'candidate')")
    elif l0_status is not None:
        clauses.append("l0_status = ?")
        params.append(l0_status)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    order_sql = """
        ORDER BY
            CASE WHEN l0_status = 'pinned' THEN 0 ELSE 1 END ASC,
            CASE WHEN status = 'active' THEN 0 WHEN status = 'archived' THEN 1 WHEN status = 'reconsidered' THEN 2 ELSE 3 END ASC,
            decay_score DESC,
            updated_at DESC,
            node_id ASC
    """

    q_clean = query.strip() if isinstance(query, str) else ""
    if not q_clean:
        total = int(
            conn.execute(f"SELECT COUNT(*) FROM nodes {where_sql}", params).fetchone()[0]
        )
        rows = conn.execute(
            f"SELECT * FROM nodes {where_sql} {order_sql} LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()
        return total, [_row_to_node(r) for r in rows]

    # Case-insensitive + yo->ye Cyrillic-safe search across node fields and triggers
    rows = conn.execute(f"SELECT * FROM nodes {where_sql} {order_sql}", params).fetchall()
    if not rows:
        return 0, []

    nodes = [_row_to_node(r) for r in rows]
    nids = [n.node_id for n in nodes]
    triggers_by_node: dict[str, list[str]] = {}
    for start in range(0, len(nids), 400):
        chunk = nids[start : start + 400]
        ph = ",".join("?" for _ in chunk)
        for tr in conn.execute(
            f"SELECT node_id, raw_phrase, normalized_phrase FROM triggers WHERE node_id IN ({ph})",
            chunk,
        ).fetchall():
            triggers_by_node.setdefault(str(tr["node_id"]), []).append(
                f"{tr['raw_phrase']} {tr['normalized_phrase']}"
            )

    terms = [t for t in _fold_search_text(q_clean).split() if t]
    matched: list[Node] = []
    for n in nodes:
        haystack = _fold_search_text(
            " ".join(
                [
                    n.node_id,
                    n.title,
                    n.beacon,
                    n.n2_summary,
                    n.n1_full,
                    n.rationale or "",
                    n.cluster_id or "",
                    " ".join(triggers_by_node.get(n.node_id, ())),
                ]
            )
        )
        if all(t in haystack for t in terms):
            matched.append(n)

    return len(matched), matched[offset : offset + limit]


def read_ui_l0_readonly(
    db_path: Path, defaults: MemoryConfig
) -> dict[str, Any]:
    """Strictly read-only L0 pinned + candidates + soft budget (`PRAGMA query_only=ON`)."""
    from ai_memory.llm.prompts import build_solver_system_prompt

    conn = open_readonly_connection(db_path)
    try:
        ver = get_schema_version(conn)
        if ver > CURRENT_SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(ver, CURRENT_SCHEMA_VERSION)
        settings, _ = _read_runtime_settings_from_conn(conn, defaults)
        pinned = [
            _row_to_node(r)
            for r in conn.execute(
                """
                SELECT * FROM nodes
                WHERE status = 'active' AND l0_status = 'pinned'
                ORDER BY created_at ASC, node_id ASC
                """
            ).fetchall()
        ]
        candidates = [
            _row_to_node(r)
            for r in conn.execute(
                """
                SELECT * FROM nodes
                WHERE status = 'active' AND l0_status = 'candidate'
                ORDER BY updated_at DESC, node_id ASC
                """
            ).fetchall()
        ]
        _, l0_tokens_used = build_solver_system_prompt(pinned)
        return {
            "pinned": pinned,
            "candidates": candidates,
            "l0_tokens_used": l0_tokens_used,
            "max_l0_tokens": settings.max_l0_tokens,
            "l0_budget_exceeded": l0_tokens_used > settings.max_l0_tokens,
        }
    except (StorageError, ValidationError, UnsupportedSchemaVersionError):
        raise
    except sqlite3.Error as exc:
        raise StorageError(f"Failed reading L0 state from {db_path}: {exc}") from exc
    finally:
        conn.close()


def read_ui_nodes_list_readonly(
    db_path: Path,
    *,
    status: str = "active",
    trust_tier: str | None = None,
    l0_status: str | None = None,
    query: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[int, list[Node]]:
    """Strictly read-only paginated node listing with Cyrillic-safe search."""
    conn = open_readonly_connection(db_path)
    try:
        ver = get_schema_version(conn)
        if ver > CURRENT_SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(ver, CURRENT_SCHEMA_VERSION)
        return _list_nodes_from_conn(
            conn,
            status=status,
            trust_tier=trust_tier,
            l0_status=l0_status,
            query=query,
            limit=limit,
            offset=offset,
        )
    except (StorageError, ValidationError, UnsupportedSchemaVersionError):
        raise
    except sqlite3.Error as exc:
        raise StorageError(f"Failed listing nodes from {db_path}: {exc}") from exc
    finally:
        conn.close()


def read_ui_node_detail_readonly(
    db_path: Path, node_id: str
) -> dict[str, Any] | None:
    """Strictly read-only full node card (triggers, sources, edges, neighbor summaries, activations)."""
    conn = open_readonly_connection(db_path)
    try:
        ver = get_schema_version(conn)
        if ver > CURRENT_SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(ver, CURRENT_SCHEMA_VERSION)

        row = conn.execute(
            "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
        ).fetchone()
        if row is None:
            return None
        node = _row_to_node(row)

        triggers = [
            _row_to_trigger(r)
            for r in conn.execute(
                "SELECT * FROM triggers WHERE node_id = ? ORDER BY weight DESC, normalized_phrase ASC",
                (node_id,),
            ).fetchall()
        ]
        source_rows = conn.execute(
            """
            SELECT ns.node_id, ns.event_id, ns.evidence_quote, ns.added_at,
                   e.role AS ev_role, e.created_at AS ev_created_at,
                   e.session_id AS ev_session_id, e.content AS ev_content
            FROM node_sources ns
            LEFT JOIN events e ON e.id = ns.event_id
            WHERE ns.node_id = ?
            ORDER BY ns.event_id ASC
            """,
            (node_id,),
        ).fetchall()
        sources = [
            {
                "event_id": int(sr["event_id"]),
                "evidence_quote": sr["evidence_quote"],
                "added_at": str(sr["added_at"]),
                "event_role": sr["ev_role"],
                "event_created_at": sr["ev_created_at"],
                "event_session_id": sr["ev_session_id"],
                "event_content_preview": (
                    str(sr["ev_content"])[:220] if sr["ev_content"] is not None else None
                ),
            }
            for sr in source_rows
        ]
        outgoing_edges = [
            _row_to_edge(r)
            for r in conn.execute(
                "SELECT * FROM edges WHERE src_id = ? ORDER BY status ASC, relation_type ASC, dst_id ASC",
                (node_id,),
            ).fetchall()
        ]
        incoming_edges = [
            _row_to_edge(r)
            for r in conn.execute(
                "SELECT * FROM edges WHERE dst_id = ? ORDER BY status ASC, relation_type ASC, src_id ASC",
                (node_id,),
            ).fetchall()
        ]
        neighbor_ids = list(
            dict.fromkeys(
                [
                    *(e.dst_id for e in outgoing_edges),
                    *(e.src_id for e in incoming_edges),
                    *(
                        [node.merged_into_node_id]
                        if node.merged_into_node_id
                        else []
                    ),
                ]
            )
        )
        neighbor_nodes: dict[str, dict[str, Any]] = {}
        if neighbor_ids:
            ph = ",".join("?" for _ in neighbor_ids)
            for nr in conn.execute(
                f"SELECT node_id, title, trust_tier, node_type, status, l0_status, cluster_id FROM nodes WHERE node_id IN ({ph})",
                neighbor_ids,
            ).fetchall():
                neighbor_nodes[str(nr["node_id"])] = {
                    "node_id": str(nr["node_id"]),
                    "title": str(nr["title"]),
                    "trust_tier": str(nr["trust_tier"]),
                    "node_type": str(nr["node_type"]),
                    "status": str(nr["status"]),
                    "l0_status": str(nr["l0_status"]),
                    "cluster_id": nr["cluster_id"],
                }

        activations = [
            _row_to_node_activation(r)
            for r in conn.execute(
                """
                SELECT * FROM node_activations
                WHERE node_id = ?
                ORDER BY event_seq DESC, activation_id DESC
                LIMIT 50
                """,
                (node_id,),
            ).fetchall()
        ]

        return {
            "node": node,
            "triggers": triggers,
            "sources": sources,
            "outgoing_edges": outgoing_edges,
            "incoming_edges": incoming_edges,
            "neighbor_nodes": neighbor_nodes,
            "activations": activations,
        }
    except (StorageError, ValidationError, UnsupportedSchemaVersionError):
        raise
    except sqlite3.Error as exc:
        raise StorageError(f"Failed reading node {node_id!r} from {db_path}: {exc}") from exc
    finally:
        conn.close()


def read_ui_conflicts_readonly(
    db_path: Path, *, status: str = "open"
) -> list[dict[str, Any]]:
    """Strictly read-only conflicts list enriched with node_a/node_b summaries."""
    if status not in _ALLOWED_CONFLICT_STATUSES:
        raise ValidationError(
            f"status must be one of {sorted(_ALLOWED_CONFLICT_STATUSES)}, got {status!r}"
        )
    conn = open_readonly_connection(db_path)
    try:
        ver = get_schema_version(conn)
        if ver > CURRENT_SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(ver, CURRENT_SCHEMA_VERSION)

        if status == "all":
            rows = conn.execute(
                """
                SELECT * FROM conflicts
                ORDER BY
                    CASE WHEN status = 'open' THEN 0 ELSE 1 END ASC,
                    created_at DESC,
                    conflict_id ASC
                """
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM conflicts
                WHERE status = ?
                ORDER BY created_at DESC, conflict_id ASC
                """,
                (status,),
            ).fetchall()

        conflicts = [_row_to_conflict(r) for r in rows]
        nids = list(
            dict.fromkeys(
                [
                    *(c.node_a_id for c in conflicts),
                    *(c.node_b_id for c in conflicts if c.node_b_id),
                ]
            )
        )
        summaries: dict[str, dict[str, Any]] = {}
        if nids:
            for start in range(0, len(nids), 400):
                chunk = nids[start : start + 400]
                ph = ",".join("?" for _ in chunk)
                for nr in conn.execute(
                    f"SELECT node_id, title, trust_tier, node_type, status, l0_status FROM nodes WHERE node_id IN ({ph})",
                    chunk,
                ).fetchall():
                    summaries[str(nr["node_id"])] = {
                        "node_id": str(nr["node_id"]),
                        "title": str(nr["title"]),
                        "trust_tier": str(nr["trust_tier"]),
                        "node_type": str(nr["node_type"]),
                        "status": str(nr["status"]),
                        "l0_status": str(nr["l0_status"]),
                    }

        out: list[dict[str, Any]] = []
        for c in conflicts:
            parsed_payload: Any = None
            if c.proposed_payload_json:
                try:
                    parsed_payload = json.loads(c.proposed_payload_json)
                except json.JSONDecodeError:
                    parsed_payload = None
            out.append(
                {
                    "conflict": c,
                    "node_a": summaries.get(c.node_a_id),
                    "node_b": summaries.get(c.node_b_id) if c.node_b_id else None,
                    "proposed_payload": parsed_payload,
                }
            )
        return out
    except (StorageError, ValidationError, UnsupportedSchemaVersionError):
        raise
    except sqlite3.Error as exc:
        raise StorageError(f"Failed listing conflicts from {db_path}: {exc}") from exc
    finally:
        conn.close()


def read_ui_history_readonly(
    db_path: Path, *, limit: int = 30
) -> dict[str, Any]:
    """Strictly read-only sleep_runs history + snapshot_base_sleep_run_id."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValidationError("limit must be a positive integer")
    conn = open_readonly_connection(db_path)
    try:
        ver = get_schema_version(conn)
        if ver > CURRENT_SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(ver, CURRENT_SCHEMA_VERSION)
        base_row = conn.execute(
            "SELECT value FROM kv_state WHERE key = 'snapshot_base_sleep_run_id'"
        ).fetchone()
        base_run_id = int(base_row["value"]) if base_row is not None else 0
        running_count = int(
            conn.execute(
                "SELECT COUNT(*) FROM sleep_runs WHERE status = 'running'"
            ).fetchone()[0]
        )
        rows = conn.execute(
            "SELECT * FROM sleep_runs ORDER BY sleep_run_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return {
            "snapshot_base_sleep_run_id": base_run_id,
            "running_sleep_runs": running_count,
            "runs": [_row_to_sleep_run(r) for r in rows],
        }
    except (StorageError, ValidationError, UnsupportedSchemaVersionError):
        raise
    except sqlite3.Error as exc:
        raise StorageError(f"Failed reading sleep history from {db_path}: {exc}") from exc
    finally:
        conn.close()


def read_ui_node_summaries_readonly(
    db_path: Path, node_ids: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Strictly read-only node title/tier/status lookup for UI Diff/Trace enrichment."""
    unique_ids = list(dict.fromkeys(str(n) for n in node_ids if n))
    if not unique_ids:
        return {}
    conn = open_readonly_connection(db_path)
    try:
        ver = get_schema_version(conn)
        if ver > CURRENT_SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(ver, CURRENT_SCHEMA_VERSION)
        summaries: dict[str, dict[str, Any]] = {}
        for start in range(0, len(unique_ids), 400):
            chunk = unique_ids[start : start + 400]
            ph = ",".join("?" for _ in chunk)
            for nr in conn.execute(
                f"SELECT node_id, title, trust_tier, node_type, status, l0_status FROM nodes WHERE node_id IN ({ph})",
                chunk,
            ).fetchall():
                summaries[str(nr["node_id"])] = {
                    "node_id": str(nr["node_id"]),
                    "title": str(nr["title"]),
                    "trust_tier": str(nr["trust_tier"]),
                    "node_type": str(nr["node_type"]),
                    "status": str(nr["status"]),
                    "l0_status": str(nr["l0_status"]),
                }
        return summaries
    except (StorageError, ValidationError, UnsupportedSchemaVersionError):
        raise
    except sqlite3.Error as exc:
        raise StorageError(f"Failed reading node summaries from {db_path}: {exc}") from exc
    finally:
        conn.close()


class ReadOnlyRollbackPlanAdapter:
    """Strictly read-only subset of StoragePort consumed by `pipelines.recovery.plan_rollback`."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None

    def __enter__(self) -> ReadOnlyRollbackPlanAdapter:
        conn = open_readonly_connection(self._db_path)
        try:
            ver = get_schema_version(conn)
            if ver > CURRENT_SCHEMA_VERSION:
                conn.close()
                raise UnsupportedSchemaVersionError(ver, CURRENT_SCHEMA_VERSION)
        except Exception:
            conn.close()
            raise
        self._conn = conn
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    @property
    def conn(self) -> sqlite3.Connection:
        assert self._conn is not None
        return self._conn

    def count_running_sleep_runs(self) -> int:
        return int(
            self.conn.execute(
                "SELECT COUNT(*) FROM sleep_runs WHERE status = 'running'"
            ).fetchone()[0]
        )

    def get_snapshot_base_sleep_run_id(self) -> int:
        row = self.conn.execute(
            "SELECT value FROM kv_state WHERE key = 'snapshot_base_sleep_run_id'"
        ).fetchone()
        return int(row["value"]) if row is not None else 0

    def list_sleep_runs(self, limit: int | None = None) -> list[SleepRun]:
        if limit is None:
            rows = self.conn.execute(
                "SELECT * FROM sleep_runs ORDER BY sleep_run_id DESC"
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM sleep_runs ORDER BY sleep_run_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_sleep_run(r) for r in rows]

    def get_active_sleep_runs_above(self, base_run_id: int) -> list[SleepRun]:
        rows = self.conn.execute(
            """
            SELECT * FROM sleep_runs
            WHERE sleep_run_id > ? AND status IN ('committed', 'no_op')
            ORDER BY sleep_run_id ASC
            """,
            (base_run_id,),
        ).fetchall()
        return [_row_to_sleep_run(r) for r in rows]

    def get_rolled_back_sleep_runs_above(self, base_run_id: int) -> list[SleepRun]:
        rows = self.conn.execute(
            """
            SELECT * FROM sleep_runs
            WHERE sleep_run_id > ? AND status = 'rolled_back'
            ORDER BY sleep_run_id ASC
            """,
            (base_run_id,),
        ).fetchall()
        return [_row_to_sleep_run(r) for r in rows]

    def count_processed_events_for_runs(self, run_ids: Sequence[int]) -> int:
        if not run_ids:
            return 0
        ph = ",".join("?" for _ in run_ids)
        row = self.conn.execute(
            f"""
            SELECT COUNT(*) FROM events
            WHERE sleep_run_id IN ({ph}) AND sleep_status = 'processed'
            """,
            list(run_ids),
        ).fetchone()
        return int(row[0]) if row is not None else 0

    def export_l1_snapshot(self) -> L1SnapshotState:
        return _export_l1_snapshot_from_conn(self.conn)


def _row_to_session(row: sqlite3.Row) -> SessionRecord:
    return SessionRecord(
        session_id=row["session_id"],
        title=row["title"],
        source=row["source"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        metadata_json=row["metadata_json"],
    )


def _row_to_event(row: sqlite3.Row) -> Event:
    return Event(
        id=int(row["id"]),
        session_id=row["session_id"],
        event_seq=int(row["event_seq"]),
        role=row["role"],
        trust_tier=row["trust_tier"],
        content=row["content"],
        tool_name=row["tool_name"],
        tool_call_id=row["tool_call_id"],
        source=row["source"],
        external_id=row["external_id"],
        content_hash=row["content_hash"],
        sleep_status=row["sleep_status"],
        sleep_run_id=(
            int(row["sleep_run_id"]) if row["sleep_run_id"] is not None else None
        ),
        processed_at=row["processed_at"],
        created_at=row["created_at"],
        metadata_json=row["metadata_json"],
    )


def _row_to_node(row: sqlite3.Row) -> Node:
    return Node(
        id=int(row["id"]),
        node_id=row["node_id"],
        node_type=row["node_type"],
        title=row["title"],
        beacon=row["beacon"],
        n2_summary=row["n2_summary"],
        n1_full=row["n1_full"],
        extra_levels_json=row["extra_levels_json"],
        compression_profile=row["compression_profile"],
        rationale=row["rationale"],
        trust_tier=row["trust_tier"],
        epistemic_status=row["epistemic_status"],
        status=row["status"],
        merged_into_node_id=row["merged_into_node_id"],
        l0_status=row["l0_status"],
        l0_candidate_reason=row["l0_candidate_reason"],
        l0_pinned_event_id=(
            int(row["l0_pinned_event_id"])
            if row["l0_pinned_event_id"] is not None
            else None
        ),
        is_eviction_protected=bool(row["is_eviction_protected"]),
        cluster_id=row["cluster_id"],
        activation_count=int(row["activation_count"]),
        decay_score=float(row["decay_score"]),
        created_event_seq=int(row["created_event_seq"]),
        last_activated_event_seq=int(row["last_activated_event_seq"]),
        sleep_cycles_survived=int(row["sleep_cycles_survived"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_trigger(row: sqlite3.Row) -> Trigger:
    return Trigger(
        trigger_id=int(row["trigger_id"]),
        node_id=row["node_id"],
        raw_phrase=row["raw_phrase"],
        normalized_phrase=row["normalized_phrase"],
        lemmatized_phrase=row["lemmatized_phrase"],
        trigger_kind=row["trigger_kind"],
        weight=float(row["weight"]),
        created_at=row["created_at"],
    )


def _row_to_node_source(row: sqlite3.Row) -> NodeSource:
    return NodeSource(
        node_id=row["node_id"],
        event_id=int(row["event_id"]),
        evidence_quote=row["evidence_quote"],
        added_at=row["added_at"],
    )


def _row_to_edge(row: sqlite3.Row) -> Edge:
    return Edge(
        src_id=row["src_id"],
        dst_id=row["dst_id"],
        relation_type=row["relation_type"],
        prior_weight=float(row["prior_weight"]),
        co_activation_count=int(row["co_activation_count"]),
        transition_count=int(row["transition_count"]),
        trust_tier=row["trust_tier"],
        source_event_id=(
            int(row["source_event_id"]) if row["source_event_id"] is not None else None
        ),
        evidence_quote=row["evidence_quote"],
        status=row["status"],
        last_co_activated_seq=(
            int(row["last_co_activated_seq"])
            if row["last_co_activated_seq"] is not None
            else None
        ),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_distinct_pair(row: sqlite3.Row) -> DistinctPair:
    return DistinctPair(
        node_a=row["node_a"],
        node_b=row["node_b"],
        reason=row["reason"],
        created_at=row["created_at"],
    )


def _row_to_node_activation(row: sqlite3.Row) -> NodeActivation:
    return NodeActivation(
        activation_id=int(row["activation_id"]),
        node_id=row["node_id"],
        event_seq=int(row["event_seq"]),
        event_id=int(row["event_id"]) if row["event_id"] is not None else None,
        activation_kind=row["activation_kind"],
        created_at=row["created_at"],
    )


def _row_to_conflict(row: sqlite3.Row) -> Conflict:
    return Conflict(
        conflict_id=row["conflict_id"],
        node_a_id=row["node_a_id"],
        node_b_id=row["node_b_id"],
        source_event_id=(
            int(row["source_event_id"]) if row["source_event_id"] is not None else None
        ),
        conflict_type=row["conflict_type"],
        fingerprint=row["fingerprint"],
        status=row["status"],
        description=row["description"],
        proposed_payload_json=row["proposed_payload_json"],
        resolution_note=row["resolution_note"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_sleep_run(row: sqlite3.Row) -> SleepRun:
    return SleepRun(
        sleep_run_id=int(row["sleep_run_id"]),
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        status=row["status"],
        events_processed_count=int(row["events_processed_count"]),
        ops_applied_count=int(row["ops_applied_count"]),
        ops_rejected_count=int(row["ops_rejected_count"]),
        pre_snapshot_ref=row["pre_snapshot_ref"],
        post_snapshot_ref=row["post_snapshot_ref"],
        report_json=row["report_json"],
        error_message=row["error_message"],
    )


def _null_safe_max(a: int | None, b: int | None) -> int | None:
    if a is None:
        return b
    if b is None:
        return a
    return a if a >= b else b


def _new_node_id() -> str:
    return f"n_{uuid.uuid4().hex[:12]}"


def _new_conflict_id() -> str:
    return f"c_{uuid.uuid4().hex[:12]}"


def _deterministic_compression_fallback(
    title: str, n1_full: str, *, beacon_max_words: int = 5
) -> tuple[str, str]:
    """Deterministic fallback for n2_summary & beacon on manual resolve_conflict (§3.4)."""
    clean_n1 = " ".join(n1_full.split())
    n2_summary = clean_n1[:240].strip() if clean_n1 else title.strip()
    if len(clean_n1) > 240:
        n2_summary = n2_summary.rstrip(".,;: ") + "..."
    title_words = title.strip().split()
    if not title_words:
        title_words = n2_summary.split()
    beacon = " ".join(title_words[: max(2, beacon_max_words)])
    return n2_summary or title.strip(), beacon or "fact"


class SQLiteStore:
    """SQLite implementation of StoragePort (WAL, FTS5, foreign_keys=ON, v1 schema)."""

    def __init__(
        self,
        data_dir: Path | str,
        *,
        analyzer: TextAnalyzer | None = None,
        auto_migrate: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.db_path = self.data_dir / "memory.db"
        self.profile_json_path = self.data_dir / "profile.json"
        self._analyzer: TextAnalyzer = analyzer if analyzer is not None else RuEnTextAnalyzer()
        self._conn: sqlite3.Connection | None = None
        self._savepoint_counter = 0

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._open_rw(auto_migrate=auto_migrate)

    def _open_rw(self, *, auto_migrate: bool) -> None:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(self.db_path), isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA temp_store = MEMORY")
            if auto_migrate:
                apply_migrations(conn, db_path=self.db_path)
            else:
                ver = get_schema_version(conn)
                if ver > CURRENT_SCHEMA_VERSION:
                    raise UnsupportedSchemaVersionError(ver, CURRENT_SCHEMA_VERSION)
            self._conn = conn
        except UnsupportedSchemaVersionError:
            if conn is not None:
                conn.close()
            raise
        except StorageError:
            if conn is not None:
                conn.close()
            raise
        except sqlite3.Error as exc:
            if conn is not None:
                conn.close()
            raise StorageError(f"Failed to open SQLite DB {self.db_path}: {exc}") from exc

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise StorageError("SQLiteStore connection is closed")
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> SQLiteStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @contextmanager
    def write_transaction(self) -> Iterator[sqlite3.Connection]:
        """Atomic write transaction (BEGIN IMMEDIATE or nested SAVEPOINT)."""
        conn = self.conn
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        else:
            self._savepoint_counter += 1
            sp_name = f"sp_ai_mem_{self._savepoint_counter}"
            conn.execute(f"SAVEPOINT {sp_name}")
            try:
                yield conn
                conn.execute(f"RELEASE SAVEPOINT {sp_name}")
            except BaseException:
                conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                raise

    def open_readonly(self) -> sqlite3.Connection:
        """Open a fresh read-only connection with query_only=ON and trusted_schema=OFF."""
        return open_readonly_connection(self.db_path)

    def init_profile_metadata(self) -> dict[str, Any]:
        """Idempotently create/sync <data_dir>/profile.json from kv_state.profile_id."""
        profile_id = self.get_kv("profile_id")
        if not profile_id:
            raise StorageError("Missing profile_id in kv_state")
        schema_version = get_schema_version(self.conn)

        created_at = _utc_now_iso()
        if self.profile_json_path.is_file():
            try:
                existing = json.loads(
                    self.profile_json_path.read_text(encoding="utf-8")
                )
                if (
                    isinstance(existing, dict)
                    and existing.get("profile_id") == profile_id
                    and isinstance(existing.get("created_at"), str)
                ):
                    created_at = existing["created_at"]
            except (OSError, json.JSONDecodeError):
                pass

        payload = {
            "profile_id": profile_id,
            "created_at": created_at,
            "schema_version": schema_version,
        }
        tmp_path = self.data_dir / f"profile.json.tmp.{os.getpid()}"
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, self.profile_json_path)
        return payload

    def check_integrity(self) -> bool:
        row = self.conn.execute("PRAGMA integrity_check").fetchone()
        return row is not None and str(row[0]).lower() == "ok"

    # ------------------------------------------------------------------
    # kv_state & typed runtime settings (§4.1)
    # ------------------------------------------------------------------

    def get_kv(self, key: str) -> str | None:
        row = self.conn.execute(
            "SELECT value FROM kv_state WHERE key = ?", (key,)
        ).fetchone()
        return str(row["value"]) if row is not None else None

    def set_kv(self, key: str, value: str) -> None:
        if not isinstance(key, str) or not key.strip():
            raise ValidationError("kv_state key must be a non-empty string")
        if not isinstance(value, str):
            raise ValidationError("kv_state value must be a string")
        now = _utc_now_iso()
        try:
            with self.write_transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO kv_state (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    (key, value, now),
                )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to set kv_state {key!r}: {exc}") from exc

    def get_event_seq(self) -> int:
        val = self.get_kv("event_seq")
        return int(val) if val is not None else 0

    def get_sleep_cycle_count(self) -> int:
        val = self.get_kv("sleep_cycle_count")
        return int(val) if val is not None else 0

    def get_snapshot_base_sleep_run_id(self) -> int:
        val = self.get_kv("snapshot_base_sleep_run_id")
        return int(val) if val is not None else 0

    def get_runtime_settings(self, defaults: MemoryConfig) -> RuntimeSettings:
        """Read dynamic runtime settings (defaults merged with kv_state setting.*)."""
        values: dict[str, int | str] = {
            "max_history_tokens": defaults.projection.max_history_tokens,
            "max_l0_tokens": defaults.projection.max_l0_tokens,
            "total_dynamic_token_budget": defaults.projection.total_dynamic_token_budget,
            "max_pending_fallback_tokens": defaults.projection.max_pending_fallback_tokens,
            "projection_mode": defaults.projection.projection_mode,
            "compression_profile": defaults.compression.preset,
        }
        rows = self.conn.execute(
            "SELECT key, value FROM kv_state WHERE key LIKE 'setting.%'"
        ).fetchall()
        for row in rows:
            raw_key = str(row["key"])
            setting_key = raw_key.removeprefix("setting.")
            if setting_key not in values:
                continue
            raw_val = str(row["value"])
            if setting_key in RUNTIME_INT_SETTING_MINS:
                try:
                    parsed: int | str = int(raw_val, 10)
                except ValueError as exc:
                    raise ValidationError(
                        f"Corrupted int runtime setting {setting_key!r} in kv_state: {raw_val!r}"
                    ) from exc
            else:
                parsed = raw_val
            values[setting_key] = validate_runtime_setting(setting_key, parsed)

        return RuntimeSettings(
            max_history_tokens=int(values["max_history_tokens"]),
            max_l0_tokens=int(values["max_l0_tokens"]),
            total_dynamic_token_budget=int(values["total_dynamic_token_budget"]),
            max_pending_fallback_tokens=int(values["max_pending_fallback_tokens"]),
            projection_mode=str(values["projection_mode"]),
            compression_profile=str(values["compression_profile"]),
        )

    def list_runtime_setting_overrides(self) -> set[str]:
        """Return runtime setting keys explicitly overridden in `kv_state`."""
        rows = self.conn.execute(
            "SELECT key FROM kv_state WHERE key LIKE 'setting.%'"
        ).fetchall()
        out: set[str] = set()
        for row in rows:
            setting_key = str(row["key"]).removeprefix("setting.")
            if setting_key in RUNTIME_INT_SETTING_MINS or setting_key in {
                "projection_mode",
                "compression_profile",
            }:
                out.add(setting_key)
        return out

    def set_runtime_setting(self, key: str, value: int | str) -> int | str:
        """Validate and persist a runtime setting under kv_state('setting.<key>')."""
        validated = validate_runtime_setting(key, value)
        self.set_kv(f"setting.{key}", str(validated))
        return validated

    def set_runtime_settings_batch(
        self, updates: Mapping[str, int | str]
    ) -> dict[str, int | str]:
        """Validate and persist multiple runtime settings atomically in one transaction."""
        validated: dict[str, int | str] = {
            k: validate_runtime_setting(k, v) for k, v in updates.items()
        }
        if not validated:
            return {}
        now = _utc_now_iso()
        try:
            with self.write_transaction() as conn:
                for key, val in validated.items():
                    conn.execute(
                        """
                        INSERT INTO kv_state (key, value, updated_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET
                            value = excluded.value,
                            updated_at = excluded.updated_at
                        """,
                        (f"setting.{key}", str(val), now),
                    )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to batch-update runtime settings: {exc}") from exc
        return validated

    def get_profile_summary(self) -> dict[str, Any]:
        """Return lightweight read-only counters for UI header/status views (no DDL changes)."""
        conn = self.conn
        schema_version = get_schema_version(conn)
        profile_id = self.get_kv("profile_id")
        event_seq = self.get_event_seq()
        sleep_cycle_count = self.get_sleep_cycle_count()

        node_counts = {"active": 0, "archived": 0, "merged": 0, "reconsidered": 0}
        for r in conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM nodes GROUP BY status"
        ).fetchall():
            st = str(r["status"])
            if st in node_counts:
                node_counts[st] = int(r["cnt"])

        l0_pinned = int(
            conn.execute(
                "SELECT COUNT(*) FROM nodes WHERE status = 'active' AND l0_status = 'pinned'"
            ).fetchone()[0]
        )
        l0_candidates = int(
            conn.execute(
                "SELECT COUNT(*) FROM nodes WHERE status = 'active' AND l0_status = 'candidate'"
            ).fetchone()[0]
        )
        open_conflicts = int(
            conn.execute(
                "SELECT COUNT(*) FROM conflicts WHERE status = 'open'"
            ).fetchone()[0]
        )
        pending_events = int(
            conn.execute(
                "SELECT COUNT(*) FROM events WHERE sleep_status = 'pending'"
            ).fetchone()[0]
        )
        sessions_count = int(
            conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        )
        running_sleep_runs = int(
            conn.execute(
                "SELECT COUNT(*) FROM sleep_runs WHERE status = 'running'"
            ).fetchone()[0]
        )
        return {
            "profile_id": profile_id,
            "schema_version": schema_version,
            "event_seq": event_seq,
            "sleep_cycle_count": sleep_cycle_count,
            "nodes_active": node_counts["active"],
            "nodes_archived": node_counts["archived"],
            "nodes_merged": node_counts["merged"],
            "l0_pinned": l0_pinned,
            "l0_candidates": l0_candidates,
            "open_conflicts": open_conflicts,
            "pending_events": pending_events,
            "sessions_count": sessions_count,
            "running_sleep_runs": running_sleep_runs,
        }

    # ------------------------------------------------------------------
    # L2 — sessions, append-only events, events_fts
    # ------------------------------------------------------------------

    def ensure_session(
        self,
        session_id: str,
        *,
        title: str | None = None,
        source: str = "cli_chat",
        metadata: dict[str, Any] | None = None,
    ) -> SessionRecord:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValidationError("session_id must be a non-empty string")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValidationError("session metadata must be a dict")
        now = _utc_now_iso()
        meta_json = _canonical_json(metadata or {})
        try:
            with self.write_transaction() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO sessions (
                        session_id, title, source, created_at, updated_at, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (session_id, title, source, now, now, meta_json),
                )
                row = conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to ensure session {session_id!r}: {exc}") from exc
        assert row is not None
        return _row_to_session(row)

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        """List dialogue sessions ordered by latest activity."""
        if isinstance(limit, bool) or limit < 1:
            raise ValidationError("limit must be a positive integer")
        try:
            return _list_sessions_from_conn(self.conn, limit=limit)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed listing sessions: {exc}") from exc

    def list_nodes(
        self,
        *,
        status: str = "active",
        trust_tier: str | None = None,
        l0_status: str | None = None,
        query: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, list[Node]]:
        """List L1 nodes with optional status/tier/l0 filters and Cyrillic-safe substring search."""
        try:
            return _list_nodes_from_conn(
                self.conn,
                status=status,
                trust_tier=trust_tier,
                l0_status=l0_status,
                query=query,
                limit=limit,
                offset=offset,
            )
        except (StorageError, ValidationError):
            raise
        except sqlite3.Error as exc:
            raise StorageError(f"Failed listing nodes: {exc}") from exc

    def append_event(
        self,
        *,
        session_id: str,
        role: Role,
        content: str,
        source: str = "cli_chat",
        event_seq: int | None = None,
        increment_seq: bool = False,
        sleep_status: SleepStatus = "pending",
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        external_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        ignore_duplicate: bool = False,
    ) -> tuple[Event, bool]:
        """Append an immutable event to L2 (strictly INSERT / INSERT OR IGNORE).

        - Never uses INSERT OR REPLACE.
        - Increments kv_state.event_seq ONLY when a new row is actually inserted
          (cursor.rowcount == 1) and increment_seq=True with event_seq=None.
        - Indexes into events_fts (rowid = events.id) ONLY when inserted and
          sleep_status != 'skipped'.
        """
        if role not in ROLE_TO_TRUST_TIER:
            raise ValidationError(f"Unsupported event role: {role!r}")
        trust_tier = ROLE_TO_TRUST_TIER[role]
        if role == "system" and sleep_status != "skipped":
            raise ValidationError(
                "Events with role='system' must always use sleep_status='skipped'"
            )
        if sleep_status not in {"pending", "processed", "skipped"}:
            raise ValidationError(f"Invalid sleep_status: {sleep_status!r}")
        if event_seq is not None and (isinstance(event_seq, bool) or event_seq < 0):
            raise ValidationError(f"event_seq must be a non-negative int, got {event_seq!r}")

        if metadata is not None and not isinstance(metadata, dict):
            raise ValidationError("event metadata must be a dict")

        now = _utc_now_iso()
        meta_json = _canonical_json(metadata or {})
        c_hash = _content_hash(role, content)
        on_conflict_clause = (
            " ON CONFLICT(source, external_id) WHERE external_id IS NOT NULL DO NOTHING"
            if ignore_duplicate
            else ""
        )

        try:
            with self.write_transaction() as conn:
                seq_row = conn.execute(
                    "SELECT value FROM kv_state WHERE key = 'event_seq'"
                ).fetchone()
                current_seq = int(seq_row["value"]) if seq_row is not None else 0
                should_bump_seq = increment_seq and event_seq is None
                effective_seq = (
                    current_seq + 1
                    if should_bump_seq
                    else (event_seq if event_seq is not None else current_seq)
                )

                cur = conn.execute(
                    f"""
                    INSERT INTO events (
                        session_id, event_seq, role, trust_tier, content,
                        tool_name, tool_call_id, source, external_id,
                        content_hash, sleep_status, sleep_run_id,
                        processed_at, created_at, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
                    {on_conflict_clause}
                    """,
                    (
                        session_id,
                        effective_seq,
                        role,
                        trust_tier,
                        content,
                        tool_name,
                        tool_call_id,
                        source,
                        external_id,
                        c_hash,
                        sleep_status,
                        now,
                        meta_json,
                    ),
                )

                if cur.rowcount == 0 and ignore_duplicate:
                    if external_id is None:
                        raise StorageError(
                            "Event insert affected 0 rows with external_id=None"
                        )
                    existing_row = conn.execute(
                        "SELECT * FROM events WHERE source = ? AND external_id = ?",
                        (source, external_id),
                    ).fetchone()
                    if existing_row is None:
                        raise StorageError(
                            f"Duplicate event ({source!r}, {external_id!r}) not found after conflict"
                        )
                    return _row_to_event(existing_row), False

                event_id = int(cur.lastrowid)
                if should_bump_seq:
                    conn.execute(
                        "UPDATE kv_state SET value = ?, updated_at = ? WHERE key = 'event_seq'",
                        (str(effective_seq), now),
                    )

                if sleep_status != "skipped":
                    body_fts = self._analyzer.build_fts_document(content)
                    conn.execute(
                        "INSERT INTO events_fts (rowid, body_fts_norm) VALUES (?, ?)",
                        (event_id, body_fts),
                    )

                inserted_row = conn.execute(
                    "SELECT * FROM events WHERE id = ?", (event_id,)
                ).fetchone()
                assert inserted_row is not None
                return _row_to_event(inserted_row), True
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to append event: {exc}") from exc

    def get_event(self, event_id: int) -> Event | None:
        row = self.conn.execute(
            "SELECT * FROM events WHERE id = ?", (event_id,)
        ).fetchone()
        return _row_to_event(row) if row is not None else None

    def get_unprocessed_events(self, limit: int | None = None) -> list[Event]:
        if limit is not None:
            rows = self.conn.execute(
                "SELECT * FROM events WHERE sleep_status = 'pending' ORDER BY id ASC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM events WHERE sleep_status = 'pending' ORDER BY id ASC"
            ).fetchall()
        return [_row_to_event(r) for r in rows]

    def get_events_by_ids(self, event_ids: Sequence[int]) -> dict[int, Event]:
        """Batch-fetch L2 events by primary key id."""
        if not event_ids:
            return {}
        unique_ids = list(dict.fromkeys(int(eid) for eid in event_ids))
        out: dict[int, Event] = {}
        # Chunk at 500 to stay well under SQLite SQLITE_MAX_VARIABLE_NUMBER
        for i in range(0, len(unique_ids), 500):
            chunk = unique_ids[i : i + 500]
            ph = ",".join("?" for _ in chunk)
            rows = self.conn.execute(
                f"SELECT * FROM events WHERE id IN ({ph})",
                chunk,
            ).fetchall()
            for r in rows:
                ev = _row_to_event(r)
                out[ev.id] = ev
        return out

    def find_existing_external_ids(
        self, source: str, external_ids: Sequence[str]
    ) -> set[str]:
        """Read-only lookup of already-imported external_ids (used by import --dry-run)."""
        if not external_ids:
            return set()
        unique_ids = list(dict.fromkeys(external_ids))
        found: set[str] = set()
        for i in range(0, len(unique_ids), 500):
            chunk = unique_ids[i : i + 500]
            ph = ",".join("?" for _ in chunk)
            rows = self.conn.execute(
                f"SELECT external_id FROM events WHERE source = ? AND external_id IN ({ph})",
                [source, *chunk],
            ).fetchall()
            for r in rows:
                if r["external_id"] is not None:
                    found.add(str(r["external_id"]))
        return found

    def import_events_batch_atomic(
        self,
        *,
        sessions: Sequence[Mapping[str, Any]],
        turns_with_events: Sequence[Sequence[Mapping[str, Any]]],
        seq_mode: str,
        reuse_session_seq: bool = False,
    ) -> dict[str, int]:
        """Atomically import sessions and events in a single BEGIN IMMEDIATE transaction (§7.1).

        - Uses ON CONFLICT(source, external_id) WHERE external_id IS NOT NULL DO NOTHING
          (never INSERT OR REPLACE).
        - Inserts into events_fts ONLY when cursor.rowcount == 1 AND sleep_status != 'skipped'.
        - Increments kv_state.event_seq strictly for real new non-skipped inserts:
          * seq_mode == 'turns': +1 per logical turn with >=1 new non-skipped row;
          * seq_mode == 'session': +1 once per call iff >=1 new non-skipped row overall
            (or, when reuse_session_seq=True, once per non-empty session_id across calls,
            reusing MAX(event_seq) of existing non-skipped events for that session_id).
        """
        if seq_mode not in ("turns", "session"):
            raise ValidationError(f"Unsupported seq_mode: {seq_mode!r}")

        now = _utc_now_iso()
        inserted_count = 0
        duplicate_count = 0
        skipped_inserted = 0
        pending_inserted = 0
        ticks_added = 0

        try:
            with self.write_transaction() as conn:
                sessions_by_id: dict[str, Mapping[str, Any]] = {
                    str(sess["session_id"]): sess for sess in sessions
                }
                ensured_sessions: set[str] = set()

                def _ensure_session_lazy(sid: str) -> None:
                    # MINOR-4: Create session row ONLY when a genuinely new event is inserted!
                    if sid in ensured_sessions:
                        return
                    sess = sessions_by_id.get(sid, {"session_id": sid})
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO sessions (
                            session_id, title, source, created_at, updated_at, metadata_json
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sid,
                            sess.get("title"),
                            str(sess.get("source", "import_md")),
                            now,
                            now,
                            _canonical_json(dict(sess.get("metadata") or {})),
                        ),
                    )
                    ensured_sessions.add(sid)

                seq_row = conn.execute(
                    "SELECT value FROM kv_state WHERE key = 'event_seq'"
                ).fetchone()
                cur_seq = int(seq_row["value"]) if seq_row is not None else 0

                def _exists_ext(src: str, ext_id: str | None) -> bool:
                    if ext_id is None:
                        return False
                    r = conn.execute(
                        "SELECT 1 FROM events WHERE source = ? AND external_id = ? LIMIT 1",
                        (src, ext_id),
                    ).fetchone()
                    return r is not None

                session_tick_bumped = False
                session_seq_cache: dict[str, int] = {}
                anonymous_seq: int | None = None
                reuse_per_session = seq_mode == "session" and reuse_session_seq

                for turn_items in turns_with_events:
                    if not turn_items:
                        continue

                    # Pre-check whether this turn has at least 1 NEW non-skipped event
                    # (deduplicating intra-batch external_ids too)
                    has_new_non_skipped = any(
                        item["sleep_status"] != "skipped"
                        and not _exists_ext(str(item["source"]), item.get("external_id"))
                        for item in turn_items
                    )

                    if seq_mode == "turns" and has_new_non_skipped:
                        cur_seq += 1
                        ticks_added += 1
                    elif (
                        seq_mode == "session"
                        and not reuse_per_session
                        and has_new_non_skipped
                        and not session_tick_bumped
                    ):
                        cur_seq += 1
                        ticks_added += 1
                        session_tick_bumped = True

                    turn_seq = cur_seq
                    for item in turn_items:
                        role = str(item["role"])
                        if role not in ROLE_TO_TRUST_TIER:
                            raise ValidationError(f"Unsupported event role: {role!r}")
                        trust_tier = ROLE_TO_TRUST_TIER[role]  # type: ignore[index]
                        sleep_status = str(item["sleep_status"])
                        content = str(item["content"])
                        source = str(item["source"])
                        external_id = item.get("external_id")
                        if _exists_ext(source, external_id):
                            duplicate_count += 1
                            continue
                        sid = str(item.get("session_id") or "")
                        _ensure_session_lazy(sid)
                        if reuse_per_session:
                            if sid.strip():
                                if sid in session_seq_cache:
                                    item_seq = session_seq_cache[sid]
                                else:
                                    max_row = conn.execute(
                                        """
                                        SELECT MAX(event_seq) AS max_seq
                                        FROM events
                                        WHERE session_id = ? AND sleep_status != 'skipped'
                                        """,
                                        (sid,),
                                    ).fetchone()
                                    if max_row is not None and max_row["max_seq"] is not None:
                                        item_seq = int(max_row["max_seq"])
                                        session_seq_cache[sid] = item_seq
                                    elif sleep_status != "skipped":
                                        cur_seq += 1
                                        ticks_added += 1
                                        item_seq = cur_seq
                                        session_seq_cache[sid] = item_seq
                                    else:
                                        item_seq = cur_seq
                            else:
                                if anonymous_seq is None:
                                    if sleep_status != "skipped":
                                        cur_seq += 1
                                        ticks_added += 1
                                        anonymous_seq = cur_seq
                                        item_seq = anonymous_seq
                                    else:
                                        item_seq = cur_seq
                                else:
                                    item_seq = anonymous_seq
                        else:
                            item_seq = turn_seq
                        meta_json = _canonical_json(dict(item.get("metadata") or {}))
                        c_hash = _content_hash(role, content)
                        created_at = str(item.get("created_at") or now)

                        cur = conn.execute(
                            """
                            INSERT INTO events (
                                session_id, event_seq, role, trust_tier, content,
                                tool_name, tool_call_id, source, external_id,
                                content_hash, sleep_status, sleep_run_id,
                                processed_at, created_at, metadata_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
                            ON CONFLICT(source, external_id)
                            WHERE external_id IS NOT NULL
                            DO NOTHING
                            """,
                            (
                                sid,
                                item_seq,
                                role,
                                trust_tier,
                                content,
                                item.get("tool_name"),
                                item.get("tool_call_id"),
                                source,
                                external_id,
                                c_hash,
                                sleep_status,
                                created_at,
                                meta_json,
                            ),
                        )
                        if cur.rowcount == 0:
                            duplicate_count += 1
                            continue

                        event_id = int(cur.lastrowid)
                        inserted_count += 1
                        if sleep_status == "skipped":
                            skipped_inserted += 1
                        else:
                            pending_inserted += 1
                            body_fts = self._analyzer.build_fts_document(content)
                            conn.execute(
                                "INSERT INTO events_fts (rowid, body_fts_norm) VALUES (?, ?)",
                                (event_id, body_fts),
                            )

                if ticks_added > 0:
                    conn.execute(
                        "UPDATE kv_state SET value = ?, updated_at = ? WHERE key = 'event_seq'",
                        (str(cur_seq), now),
                    )

                return {
                    "inserted_count": inserted_count,
                    "duplicate_count": duplicate_count,
                    "skipped_inserted": skipped_inserted,
                    "pending_inserted": pending_inserted,
                    "ticks_added": ticks_added,
                    "final_event_seq": cur_seq,
                }
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to import events batch: {exc}") from exc

    def mark_events_processed(
        self,
        event_ids: Sequence[int],
        sleep_run_id: int,
        processed_at: str | None = None,
    ) -> int:
        """Update strictly the 3 allowlisted sleep-queue columns on events."""
        if not event_ids:
            return 0
        ts = processed_at or _utc_now_iso()
        placeholders = ",".join("?" for _ in event_ids)
        params: list[Any] = [sleep_run_id, ts, *event_ids]
        try:
            with self.write_transaction() as conn:
                cur = conn.execute(
                    f"""
                    UPDATE events
                    SET sleep_status = 'processed',
                        sleep_run_id = ?,
                        processed_at = ?
                    WHERE id IN ({placeholders})
                      AND sleep_status = 'pending'
                    """,
                    params,
                )
                return int(cur.rowcount)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to mark events processed: {exc}") from exc

    def search_events_fts(
        self,
        fts_query: str,
        *,
        pending_only: bool = False,
        exclude_session_id: str | None = None,
        before_event_id: int | None = None,
        max_event_id: int | None = None,
        limit: int = 10,
    ) -> list[PendingEventHit]:
        """Read-only FTS5 search over events_fts; always reads raw events.content via JOIN."""
        if not fts_query or not fts_query.strip():
            return []
        clauses = ["events_fts MATCH ?"]
        params: list[Any] = [fts_query]
        if pending_only:
            clauses.append("e.sleep_status = 'pending'")
        if exclude_session_id is not None and before_event_id is not None:
            clauses.append("(e.session_id != ? OR e.id < ?)")
            params.extend([exclude_session_id, before_event_id])
        elif exclude_session_id is not None:
            clauses.append("e.session_id != ?")
            params.append(exclude_session_id)
        elif before_event_id is not None:
            clauses.append("e.id < ?")
            params.append(before_event_id)
        if max_event_id is not None:
            clauses.append("e.id < ?")
            params.append(max_event_id)

        where_sql = " AND ".join(clauses)
        params.append(limit)
        try:
            rows = self.conn.execute(
                f"""
                SELECT e.*, bm25(events_fts) AS raw_bm25
                FROM events_fts
                JOIN events e ON e.id = events_fts.rowid
                WHERE {where_sql}
                ORDER BY raw_bm25 ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"events_fts search failed: {exc}") from exc

        hits: list[PendingEventHit] = []
        for row in rows:
            raw_bm25 = float(row["raw_bm25"])
            raw_pos = max(0.0, -raw_bm25)
            norm = raw_pos / (raw_pos + 2.5)
            hits.append(
                PendingEventHit(
                    event=_row_to_event(row),
                    raw_bm25=raw_bm25,
                    norm_score=norm,
                )
            )
        return hits

    def get_events_fts_term_df(
        self,
        terms: Sequence[str],
        *,
        max_event_id: int | None = None,
    ) -> tuple[int, dict[str, int]]:
        """Read-only L2 background document frequency via native FTS5 index (strictly rowid < max_event_id)."""
        try:
            if max_event_id is not None:
                tot_row = self.conn.execute(
                    "SELECT COUNT(*) AS cnt FROM events_fts WHERE rowid < ?",
                    (max_event_id,),
                ).fetchone()
            else:
                tot_row = self.conn.execute(
                    "SELECT COUNT(*) AS cnt FROM events_fts"
                ).fetchone()
            total_docs = int(tot_row["cnt"]) if tot_row is not None else 0
            if total_docs <= 0:
                return 0, {}

            df_map: dict[str, int] = {}
            seen: set[str] = set()
            for raw_term in terms:
                clean = str(raw_term).replace('"', "").strip()
                if not clean or clean in seen:
                    continue
                seen.add(clean)
                quoted = f'"{clean}"'
                if max_event_id is not None:
                    row = self.conn.execute(
                        "SELECT COUNT(*) AS cnt FROM events_fts WHERE events_fts MATCH ? AND rowid < ?",
                        (quoted, max_event_id),
                    ).fetchone()
                else:
                    row = self.conn.execute(
                        "SELECT COUNT(*) AS cnt FROM events_fts WHERE events_fts MATCH ?",
                        (quoted,),
                    ).fetchone()
                df_map[clean] = int(row["cnt"]) if row is not None else 0
            return total_docs, df_map
        except sqlite3.Error as exc:
            raise StorageError(f"events_fts term DF lookup failed: {exc}") from exc

    def get_trigger_node_df(
        self,
        normalized_phrases: Sequence[str],
    ) -> dict[str, int]:
        """Count distinct active L1 nodes carrying each normalized trigger phrase."""
        unique = [p for p in dict.fromkeys(normalized_phrases) if p]
        if not unique:
            return {}
        out: dict[str, int] = {}
        try:
            for i in range(0, len(unique), 400):
                chunk = unique[i : i + 400]
                ph = ",".join("?" for _ in chunk)
                rows = self.conn.execute(
                    f"""
                    SELECT t.normalized_phrase, COUNT(DISTINCT t.node_id) AS cnt
                    FROM triggers t
                    JOIN nodes n ON n.node_id = t.node_id AND n.status = 'active'
                    WHERE t.normalized_phrase IN ({ph})
                    GROUP BY t.normalized_phrase
                    """,
                    chunk,
                ).fetchall()
                for row in rows:
                    out[str(row["normalized_phrase"])] = int(row["cnt"])
            return out
        except sqlite3.Error as exc:
            raise StorageError(f"Trigger node DF lookup failed: {exc}") from exc

    # ------------------------------------------------------------------
    # L1 / L0 — base CRUD & nodes_fts synchronization
    # ------------------------------------------------------------------

    def _sync_node_fts(self, conn: sqlite3.Connection, node_id: str) -> None:
        """Synchronize derived nodes_fts row (rowid = nodes.id) for one node."""
        node_row = conn.execute(
            "SELECT id, node_id, status, title, n2_summary, n1_full, rationale FROM nodes WHERE node_id = ?",
            (node_id,),
        ).fetchone()
        if node_row is None:
            return
        rowid = int(node_row["id"])
        conn.execute("DELETE FROM nodes_fts WHERE rowid = ?", (rowid,))
        if node_row["status"] != "active":
            return

        trig_rows = conn.execute(
            "SELECT raw_phrase FROM triggers WHERE node_id = ? ORDER BY normalized_phrase ASC",
            (node_id,),
        ).fetchall()
        trig_text = " ".join(str(r["raw_phrase"]) for r in trig_rows)
        body_raw = str(node_row["n1_full"])
        if node_row["rationale"]:
            body_raw = f"{body_raw} {node_row['rationale']}"

        # extra_levels_json is deliberately NOT indexed in nodes_fts (§2.3 / §2.6).
        conn.execute(
            """
            INSERT INTO nodes_fts (rowid, node_id, fts_title, fts_triggers, fts_summary, fts_body)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                rowid,
                node_row["node_id"],
                self._analyzer.build_fts_document(str(node_row["title"])),
                self._analyzer.build_fts_document(trig_text),
                self._analyzer.build_fts_document(str(node_row["n2_summary"])),
                self._analyzer.build_fts_document(body_raw),
            ),
        )

    def rebuild_nodes_fts(self) -> int:
        """Rebuild entire derived nodes_fts table from active nodes + triggers."""
        with self.write_transaction() as conn:
            conn.execute("DELETE FROM nodes_fts")
            rows = conn.execute(
                "SELECT node_id FROM nodes WHERE status = 'active' ORDER BY id ASC"
            ).fetchall()
            for row in rows:
                self._sync_node_fts(conn, str(row["node_id"]))
            return len(rows)

    def create_node(self, node_input: NodeCreateInput) -> Node:
        """Create an L1 node with mandatory sources and triggers, syncing nodes_fts."""
        if not isinstance(node_input.node_id, str) or not node_input.node_id.strip():
            raise ValidationError("node_id must be a non-empty string")
        if not node_input.sources:
            raise ValidationError("Node must have at least one L2 source (anti-orphan invariant)")
        if not node_input.triggers:
            raise ValidationError("Node must have at least one trigger")
        now = _utc_now_iso()
        extra_json = _canonical_json(node_input.extra_levels)
        last_act_seq = (
            node_input.last_activated_event_seq
            if node_input.last_activated_event_seq is not None
            else node_input.created_event_seq
        )
        try:
            with self.write_transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO nodes (
                        node_id, node_type, title, beacon, n2_summary, n1_full,
                        extra_levels_json, compression_profile, rationale,
                        trust_tier, epistemic_status, status, merged_into_node_id,
                        l0_status, l0_candidate_reason, l0_pinned_event_id,
                        is_eviction_protected, cluster_id, activation_count,
                        decay_score, created_event_seq, last_activated_event_seq,
                        sleep_cycles_survived, created_at, updated_at
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?,
                        ?, ?, ?,
                        ?, ?, ?, NULL,
                        ?, ?, ?,
                        ?, ?, 0,
                        1.0, ?, ?,
                        0, ?, ?
                    )
                    """,
                    (
                        node_input.node_id,
                        node_input.node_type,
                        node_input.title,
                        node_input.beacon,
                        node_input.n2_summary,
                        node_input.n1_full,
                        extra_json,
                        node_input.compression_profile,
                        node_input.rationale,
                        node_input.trust_tier,
                        node_input.epistemic_status,
                        node_input.status,
                        node_input.l0_status,
                        node_input.l0_candidate_reason,
                        node_input.l0_pinned_event_id,
                        1 if node_input.is_eviction_protected else 0,
                        node_input.cluster_id,
                        node_input.created_event_seq,
                        last_act_seq,
                        now,
                        now,
                    ),
                )
                for src in node_input.sources:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO node_sources (
                            node_id, event_id, evidence_quote, added_at
                        ) VALUES (?, ?, ?, ?)
                        """,
                        (node_input.node_id, src.event_id, src.evidence_quote, now),
                    )
                for trig in node_input.triggers:
                    norm_phrase = self._analyzer.normalize_phrase(trig.raw_phrase)
                    lemma_phrase = self._analyzer.lemmatize_phrase(trig.raw_phrase)
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO triggers (
                            node_id, raw_phrase, normalized_phrase, lemmatized_phrase,
                            trigger_kind, weight, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            node_input.node_id,
                            trig.raw_phrase,
                            norm_phrase,
                            lemma_phrase,
                            trig.trigger_kind,
                            trig.weight,
                            now,
                        ),
                    )
                self._sync_node_fts(conn, node_input.node_id)
                row = conn.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_input.node_id,)
                ).fetchone()
                assert row is not None
                return _row_to_node(row)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to create node {node_input.node_id!r}: {exc}") from exc

    def get_node(self, node_id: str) -> Node | None:
        row = self.conn.execute(
            "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
        ).fetchone()
        return _row_to_node(row) if row is not None else None

    def get_nodes_by_ids(self, node_ids: Sequence[str]) -> dict[str, Node]:
        if not node_ids:
            return {}
        unique_ids = list(dict.fromkeys(node_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        rows = self.conn.execute(
            f"SELECT * FROM nodes WHERE node_id IN ({placeholders})",
            unique_ids,
        ).fetchall()
        return {str(r["node_id"]): _row_to_node(r) for r in rows}

    def get_active_edges_for_nodes(self, node_ids: Sequence[str]) -> list[Edge]:
        """Return all active edges incident to any node_id where BOTH endpoints are active."""
        if not node_ids:
            return []
        unique_ids = list(dict.fromkeys(node_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        rows = self.conn.execute(
            f"""
            SELECT e.*
            FROM edges e
            JOIN nodes ns ON ns.node_id = e.src_id AND ns.status = 'active'
            JOIN nodes nd ON nd.node_id = e.dst_id AND nd.status = 'active'
            WHERE e.status = 'active'
              AND (e.src_id IN ({placeholders}) OR e.dst_id IN ({placeholders}))
            ORDER BY e.src_id ASC, e.dst_id ASC, e.relation_type ASC
            """,
            [*unique_ids, *unique_ids],
        ).fetchall()
        return [_row_to_edge(r) for r in rows]

    def get_node_activations_for_nodes(
        self, node_ids: Sequence[str]
    ) -> dict[str, list[NodeActivation]]:
        if not node_ids:
            return {}
        unique_ids = list(dict.fromkeys(node_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        rows = self.conn.execute(
            f"""
            SELECT * FROM node_activations
            WHERE node_id IN ({placeholders})
            ORDER BY node_id ASC, event_seq DESC, activation_id DESC
            """,
            unique_ids,
        ).fetchall()
        grouped: dict[str, list[NodeActivation]] = {nid: [] for nid in unique_ids}
        for r in rows:
            grouped[str(r["node_id"])].append(_row_to_node_activation(r))
        return grouped

    def has_pending_outside_window(
        self,
        session_id: str,
        window_start_id: int,
        *,
        max_event_id: int | None = None,
    ) -> bool:
        """Fast-path check (§4.4 п. 1) for pending events outside current session history."""
        if max_event_id is not None:
            row = self.conn.execute(
                """
                SELECT 1 FROM events
                WHERE sleep_status = 'pending'
                  AND (session_id != ? OR id < ?)
                  AND id < ?
                LIMIT 1
                """,
                (session_id, window_start_id, max_event_id),
            ).fetchone()
        else:
            row = self.conn.execute(
                """
                SELECT 1 FROM events
                WHERE sleep_status = 'pending'
                  AND (session_id != ? OR id < ?)
                LIMIT 1
                """,
                (session_id, window_start_id),
            ).fetchone()
        return row is not None

    def get_session_dialogue_events(
        self, session_id: str, *, before_event_id: int | None = None
    ) -> list[Event]:
        """Return clean chronological user/assistant dialogue events for a session (§4.5)."""
        if before_event_id is not None:
            rows = self.conn.execute(
                """
                SELECT * FROM events
                WHERE session_id = ?
                  AND id < ?
                  AND role IN ('user', 'assistant')
                  AND sleep_status != 'skipped'
                ORDER BY id ASC
                """,
                (session_id, before_event_id),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT * FROM events
                WHERE session_id = ?
                  AND role IN ('user', 'assistant')
                  AND sleep_status != 'skipped'
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        return [_row_to_event(r) for r in rows]

    def count_dropped_pending_turns(
        self, session_id: str, window_start_id: int
    ) -> int:
        """Count logical turns among pending events in THIS session dropped before history window.

        Counts logical turn boundaries (starting on role='user' or first dropped pending
        event) so both `--seq-mode turns` and `--seq-mode session` report accurate counts.
        """
        rows = self.conn.execute(
            """
            SELECT role
            FROM events
            WHERE session_id = ?
              AND id < ?
              AND sleep_status = 'pending'
            ORDER BY id ASC
            """,
            (session_id, window_start_id),
        ).fetchall()
        if not rows:
            return 0
        turns = 0
        in_turn = False
        for row in rows:
            if row["role"] == "user" or not in_turn:
                turns += 1
                in_turn = True
        return turns

    def record_online_turn_activations(
        self,
        *,
        event_seq: int,
        assistant_event_id: int,
        expanded_node_ids: Sequence[str],
        cited_node_ids: Sequence[str],
        transition_pairs: Sequence[tuple[str, str]],
    ) -> dict[str, int]:
        """Atomically record online conscious activations, directed transitions, and symmetric
        co-activations strictly per §4.6 п. 1.
        """
        if isinstance(event_seq, bool) or event_seq < 0:
            raise ValidationError(f"event_seq must be a non-negative int, got {event_seq!r}")

        now = _utc_now_iso()
        ordered_candidates: list[tuple[str, ActivationKind]] = []
        seen_cand: set[str] = set()
        for nid in expanded_node_ids:
            if nid not in seen_cand:
                seen_cand.add(nid)
                ordered_candidates.append((nid, "expand_node"))
        for nid in cited_node_ids:
            if nid not in seen_cand:
                seen_cand.add(nid)
                ordered_candidates.append((nid, "used_in_answer"))

        activations_recorded = 0
        transitions_updated = 0
        co_activations_updated = 0

        try:
            with self.write_transaction() as conn:
                # 1. Conscious node activations (strictly active nodes, <= 1 per (node_id, event_seq))
                online_active_ids: list[str] = []
                for nid, kind in ordered_candidates:
                    nrow = conn.execute(
                        "SELECT status FROM nodes WHERE node_id = ?", (nid,)
                    ).fetchone()
                    if nrow is None or nrow["status"] != "active":
                        continue
                    online_active_ids.append(nid)
                    dup = conn.execute(
                        """
                        SELECT 1 FROM node_activations
                        WHERE node_id = ?
                          AND event_seq = ?
                          AND activation_kind IN ('expand_node', 'used_in_answer')
                        LIMIT 1
                        """,
                        (nid, event_seq),
                    ).fetchone()
                    if dup is not None:
                        continue
                    conn.execute(
                        """
                        INSERT INTO node_activations (
                            node_id, event_seq, event_id, activation_kind, created_at
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (nid, event_seq, assistant_event_id, kind, now),
                    )
                    conn.execute(
                        """
                        UPDATE nodes
                        SET activation_count = activation_count + 1,
                            last_activated_event_seq = COALESCE(
                                MAX(last_activated_event_seq, ?),
                                last_activated_event_seq,
                                ?
                            ),
                            updated_at = ?
                        WHERE node_id = ?
                        """,
                        (event_seq, event_seq, now, nid),
                    )
                    activations_recorded += 1

                # 2. Directed transition_count (only src=A -> dst=B, <= 1 per edge per turn;
                #    does NOT increment co_activation_count!)
                updated_tr: set[tuple[str, str, str]] = set()
                for src_id, dst_id in transition_pairs:
                    if src_id == dst_id:
                        continue
                    erows = conn.execute(
                        """
                        SELECT e.src_id, e.dst_id, e.relation_type
                        FROM edges e
                        JOIN nodes ns ON ns.node_id = e.src_id AND ns.status = 'active'
                        JOIN nodes nd ON nd.node_id = e.dst_id AND nd.status = 'active'
                        WHERE e.status = 'active'
                          AND e.src_id = ?
                          AND e.dst_id = ?
                        """,
                        (src_id, dst_id),
                    ).fetchall()
                    for er in erows:
                        ek = (str(er["src_id"]), str(er["dst_id"]), str(er["relation_type"]))
                        if ek in updated_tr:
                            continue
                        updated_tr.add(ek)
                        conn.execute(
                            """
                            UPDATE edges
                            SET transition_count = transition_count + 1,
                                updated_at = ?
                            WHERE src_id = ? AND dst_id = ? AND relation_type = ?
                            """,
                            (now, ek[0], ek[1], ek[2]),
                        )
                        transitions_updated += 1

                # 3. Symmetric co_activation_count strictly between pairs {X, Y} where BOTH
                #    were consciously activated online in this turn (regardless of edge direction)
                pool = sorted(set(online_active_ids))
                updated_co: set[tuple[str, str, str]] = set()
                for i in range(len(pool)):
                    for j in range(i + 1, len(pool)):
                        u, v = pool[i], pool[j]
                        erows = conn.execute(
                            """
                            SELECT src_id, dst_id, relation_type, last_co_activated_seq
                            FROM edges
                            WHERE status = 'active'
                              AND ((src_id = ? AND dst_id = ?) OR (src_id = ? AND dst_id = ?))
                            """,
                            (u, v, v, u),
                        ).fetchall()
                        for er in erows:
                            ek = (
                                str(er["src_id"]),
                                str(er["dst_id"]),
                                str(er["relation_type"]),
                            )
                            if ek in updated_co:
                                continue
                            updated_co.add(ek)
                            new_seq = _null_safe_max(
                                er["last_co_activated_seq"], event_seq
                            )
                            conn.execute(
                                """
                                UPDATE edges
                                SET co_activation_count = co_activation_count + 1,
                                    last_co_activated_seq = ?,
                                    updated_at = ?
                                WHERE src_id = ? AND dst_id = ? AND relation_type = ?
                                """,
                                (new_seq, now, ek[0], ek[1], ek[2]),
                            )
                            co_activations_updated += 1

                return {
                    "activations_recorded": activations_recorded,
                    "transitions_updated": transitions_updated,
                    "co_activations_updated": co_activations_updated,
                }
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to record online turn activations: {exc}") from exc

    def get_node_triggers(self, node_ids: Sequence[str]) -> dict[str, list[Trigger]]:
        if not node_ids:
            return {}
        unique_ids = list(dict.fromkeys(node_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        rows = self.conn.execute(
            f"""
            SELECT * FROM triggers
            WHERE node_id IN ({placeholders})
            ORDER BY node_id ASC, normalized_phrase ASC
            """,
            unique_ids,
        ).fetchall()
        grouped: dict[str, list[Trigger]] = {nid: [] for nid in unique_ids}
        for row in rows:
            grouped[str(row["node_id"])].append(_row_to_trigger(row))
        return grouped

    def search_nodes_fts(
        self,
        fts_query: str,
        *,
        w_title: float = 3.0,
        w_triggers: float = 4.0,
        w_summary: float = 1.5,
        w_body: float = 1.0,
        limit: int = 30,
    ) -> list[FtsNodeRow]:
        """Read-only FTS5 search using 5-weight bm25() + batched triggers fetch (§4.2)."""
        if not fts_query or not fts_query.strip():
            return []
        try:
            rows = self.conn.execute(
                """
                SELECT n.node_id,
                       n.title,
                       bm25(nodes_fts, 0.0, :w_title, :w_triggers, :w_summary, :w_body) AS raw_bm25,
                       nodes_fts.fts_title,
                       nodes_fts.fts_triggers,
                       nodes_fts.fts_summary,
                       nodes_fts.fts_body
                FROM nodes_fts
                JOIN nodes n ON n.id = nodes_fts.rowid
                WHERE nodes_fts MATCH :fts_query
                  AND n.status = 'active'
                ORDER BY raw_bm25 ASC
                LIMIT :limit
                """,
                {
                    "w_title": w_title,
                    "w_triggers": w_triggers,
                    "w_summary": w_summary,
                    "w_body": w_body,
                    "fts_query": fts_query,
                    "limit": limit,
                },
            ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"nodes_fts search failed: {exc}") from exc

        if not rows:
            return []

        candidate_ids = [str(r["node_id"]) for r in rows]
        placeholders = ",".join("?" for _ in candidate_ids)
        trig_rows = self.conn.execute(
            f"""
            SELECT node_id, normalized_phrase, lemmatized_phrase
            FROM triggers
            WHERE node_id IN ({placeholders})
            ORDER BY node_id ASC, normalized_phrase ASC
            """,
            candidate_ids,
        ).fetchall()
        triggers_by_node: dict[str, list[tuple[str, str]]] = {
            nid: [] for nid in candidate_ids
        }
        for tr in trig_rows:
            triggers_by_node[str(tr["node_id"])].append(
                (str(tr["normalized_phrase"]), str(tr["lemmatized_phrase"]))
            )

        return [
            FtsNodeRow(
                node_id=str(r["node_id"]),
                raw_bm25=float(r["raw_bm25"]),
                fts_title=str(r["fts_title"]),
                fts_triggers=str(r["fts_triggers"]),
                fts_summary=str(r["fts_summary"]),
                fts_body=str(r["fts_body"]),
                triggers=tuple(triggers_by_node[str(r["node_id"])]),
                title=str(r["title"]),
            )
            for r in rows
        ]

    def get_l0_nodes(self) -> list[Node]:
        rows = self.conn.execute(
            """
            SELECT * FROM nodes
            WHERE status = 'active' AND l0_status = 'pinned'
            ORDER BY node_id ASC
            """
        ).fetchall()
        return [_row_to_node(r) for r in rows]

    def list_l0_candidates(self) -> list[Node]:
        rows = self.conn.execute(
            """
            SELECT * FROM nodes
            WHERE status = 'active' AND l0_status = 'candidate'
            ORDER BY node_id ASC
            """
        ).fetchall()
        return [_row_to_node(r) for r in rows]

    def get_node_with_neighbors(self, node_id: str) -> NodeWithNeighbors | None:
        node = self.get_node(node_id)
        if node is None:
            return None
        triggers = tuple(self.get_node_triggers([node_id]).get(node_id, ()))
        src_rows = self.conn.execute(
            "SELECT * FROM node_sources WHERE node_id = ? ORDER BY event_id ASC",
            (node_id,),
        ).fetchall()
        sources = tuple(_row_to_node_source(r) for r in src_rows)
        out_rows = self.conn.execute(
            """
            SELECT e.* FROM edges e
            JOIN nodes n ON n.node_id = e.dst_id
            WHERE e.src_id = ? AND e.status = 'active' AND n.status = 'active'
            ORDER BY e.dst_id, e.relation_type
            """,
            (node_id,),
        ).fetchall()
        in_rows = self.conn.execute(
            """
            SELECT e.* FROM edges e
            JOIN nodes n ON n.node_id = e.src_id
            WHERE e.dst_id = ? AND e.status = 'active' AND n.status = 'active'
            ORDER BY e.src_id, e.relation_type
            """,
            (node_id,),
        ).fetchall()
        out_edges = tuple(_row_to_edge(r) for r in out_rows)
        in_edges = tuple(_row_to_edge(r) for r in in_rows)

        neighbor_ids = sorted(
            {e.dst_id for e in out_edges} | {e.src_id for e in in_edges}
        )
        neighbors: list[Node] = []
        if neighbor_ids:
            placeholders = ",".join("?" for _ in neighbor_ids)
            n_rows = self.conn.execute(
                f"""
                SELECT * FROM nodes
                WHERE node_id IN ({placeholders}) AND status = 'active'
                ORDER BY node_id ASC
                """,
                neighbor_ids,
            ).fetchall()
            neighbors = [_row_to_node(r) for r in n_rows]

        return NodeWithNeighbors(
            node=node,
            triggers=triggers,
            sources=sources,
            outgoing_edges=out_edges,
            incoming_edges=in_edges,
            neighbor_nodes=tuple(neighbors),
        )

    def record_activation(
        self,
        node_id: str,
        *,
        event_seq: int,
        event_id: int | None,
        activation_kind: ActivationKind,
    ) -> bool:
        """Record a node activation obeying all 5 activation_kind dedup rules (§2.5 п. 3)."""
        if activation_kind not in _ALL_ACTIVATION_KINDS:
            raise ValidationError(f"Invalid activation_kind: {activation_kind!r}")
        if isinstance(event_seq, bool) or event_seq < 0:
            raise ValidationError(f"event_seq must be a non-negative int, got {event_seq!r}")

        now = _utc_now_iso()
        try:
            with self.write_transaction() as conn:
                exists = conn.execute(
                    "SELECT 1 FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                if exists is None:
                    raise EntityNotFoundError(f"Node not found: {node_id!r}")

                if activation_kind in _CONSCIOUS_ACTIVATION_KINDS:
                    dup = conn.execute(
                        """
                        SELECT 1 FROM node_activations
                        WHERE node_id = ?
                          AND event_seq = ?
                          AND activation_kind IN ('expand_node', 'used_in_answer')
                        LIMIT 1
                        """,
                        (node_id, event_seq),
                    ).fetchone()
                    if dup is not None:
                        return False
                elif activation_kind in _SINGLE_PER_KIND_ACTIVATION_KINDS:
                    dup = conn.execute(
                        """
                        SELECT 1 FROM node_activations
                        WHERE node_id = ?
                          AND event_seq = ?
                          AND activation_kind = ?
                        LIMIT 1
                        """,
                        (node_id, event_seq, activation_kind),
                    ).fetchone()
                    if dup is not None:
                        return False

                conn.execute(
                    """
                    INSERT INTO node_activations (
                        node_id, event_seq, event_id, activation_kind, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (node_id, event_seq, event_id, activation_kind, now),
                )

                if activation_kind in _CONSCIOUS_ACTIVATION_KINDS:
                    conn.execute(
                        """
                        UPDATE nodes
                        SET activation_count = activation_count + 1,
                            last_activated_event_seq = COALESCE(
                                MAX(last_activated_event_seq, ?),
                                last_activated_event_seq,
                                ?
                            ),
                            updated_at = ?
                        WHERE node_id = ?
                        """,
                        (event_seq, event_seq, now, node_id),
                    )
                return True
        except sqlite3.Error as exc:
            raise StorageError(
                f"Failed to record activation for {node_id!r}: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Stage 2: sleep_runs audit helpers
    # ------------------------------------------------------------------

    def create_sleep_run(
        self,
        *,
        pre_snapshot_ref: str | None,
        report_payload: dict[str, Any] | None = None,
    ) -> SleepRun:
        now = _utc_now_iso()
        report_data = dict(report_payload or {})
        report_data.setdefault("l1_committed", False)
        report_str = _canonical_json(report_data)
        try:
            with self.write_transaction() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO sleep_runs (
                        started_at, status, pre_snapshot_ref, report_json
                    ) VALUES (?, 'running', ?, ?)
                    """,
                    (now, pre_snapshot_ref, report_str),
                )
                run_id = int(cur.lastrowid)
                row = conn.execute(
                    "SELECT * FROM sleep_runs WHERE sleep_run_id = ?", (run_id,)
                ).fetchone()
                assert row is not None
                return _row_to_sleep_run(row)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to create sleep_run: {exc}") from exc

    def get_sleep_run(self, sleep_run_id: int) -> SleepRun | None:
        row = self.conn.execute(
            "SELECT * FROM sleep_runs WHERE sleep_run_id = ?", (sleep_run_id,)
        ).fetchone()
        return _row_to_sleep_run(row) if row is not None else None

    def list_sleep_runs(self, limit: int | None = None) -> list[SleepRun]:
        if limit is not None:
            rows = self.conn.execute(
                "SELECT * FROM sleep_runs ORDER BY sleep_run_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM sleep_runs ORDER BY sleep_run_id ASC"
            ).fetchall()
        return [_row_to_sleep_run(r) for r in rows]

    def get_running_sleep_runs(self) -> list[SleepRun]:
        rows = self.conn.execute(
            "SELECT * FROM sleep_runs WHERE status = 'running' ORDER BY sleep_run_id ASC"
        ).fetchall()
        return [_row_to_sleep_run(r) for r in rows]

    def get_active_sleep_runs_above(self, base_run_id: int) -> list[SleepRun]:
        rows = self.conn.execute(
            """
            SELECT * FROM sleep_runs
            WHERE status IN ('committed', 'no_op')
              AND sleep_run_id > ?
            ORDER BY sleep_run_id ASC
            """,
            (base_run_id,),
        ).fetchall()
        return [_row_to_sleep_run(r) for r in rows]

    def get_rolled_back_sleep_runs_above(self, base_run_id: int) -> list[SleepRun]:
        rows = self.conn.execute(
            """
            SELECT * FROM sleep_runs
            WHERE status = 'rolled_back'
              AND sleep_run_id > ?
              AND post_snapshot_ref IS NOT NULL
            ORDER BY sleep_run_id ASC
            """,
            (base_run_id,),
        ).fetchall()
        return [_row_to_sleep_run(r) for r in rows]

    def count_processed_events_for_runs(self, run_ids: Sequence[int]) -> int:
        if not run_ids:
            return 0
        placeholders = ",".join("?" for _ in run_ids)
        row = self.conn.execute(
            f"""
            SELECT COUNT(*) AS cnt FROM events
            WHERE sleep_run_id IN ({placeholders})
              AND sleep_status = 'processed'
            """,
            list(run_ids),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def finalize_sleep_run(
        self,
        sleep_run_id: int,
        *,
        status: SleepRunStatus,
        post_snapshot_ref: str | None = None,
        error_message: str | None = None,
        report_patch: dict[str, Any] | None = None,
    ) -> None:
        now = _utc_now_iso()
        try:
            with self.write_transaction() as conn:
                existing = conn.execute(
                    "SELECT report_json FROM sleep_runs WHERE sleep_run_id = ?",
                    (sleep_run_id,),
                ).fetchone()
                if existing is None:
                    raise EntityNotFoundError(f"sleep_run {sleep_run_id} not found")
                report_str = existing["report_json"]
                if report_patch:
                    base = json.loads(report_str) if report_str else {}
                    if not isinstance(base, dict):
                        base = {}
                    base.update(report_patch)
                    report_str = _canonical_json(base)

                conn.execute(
                    """
                    UPDATE sleep_runs
                    SET status = ?,
                        post_snapshot_ref = COALESCE(?, post_snapshot_ref),
                        error_message = COALESCE(?, error_message),
                        report_json = ?,
                        finished_at = ?
                    WHERE sleep_run_id = ?
                    """,
                    (status, post_snapshot_ref, error_message, report_str, now, sleep_run_id),
                )
        except sqlite3.Error as exc:
            raise StorageError(
                f"Failed to finalize sleep_run {sleep_run_id}: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Stage 2: L1 Snapshot export & atomic restore (§2.5)
    # ------------------------------------------------------------------

    def export_l1_snapshot(self) -> L1SnapshotState:
        """Read canonical sorted snapshot of the 7 versioned L1/L0 tables."""
        nodes = tuple(
            _row_to_node(r)
            for r in self.conn.execute("SELECT * FROM nodes ORDER BY node_id ASC").fetchall()
        )
        node_sources = tuple(
            _row_to_node_source(r)
            for r in self.conn.execute(
                "SELECT * FROM node_sources ORDER BY node_id ASC, event_id ASC"
            ).fetchall()
        )
        triggers = tuple(
            _row_to_trigger(r)
            for r in self.conn.execute(
                "SELECT * FROM triggers ORDER BY node_id ASC, normalized_phrase ASC"
            ).fetchall()
        )
        edges = tuple(
            _row_to_edge(r)
            for r in self.conn.execute(
                "SELECT * FROM edges ORDER BY src_id ASC, dst_id ASC, relation_type ASC"
            ).fetchall()
        )
        distinct_pairs = tuple(
            _row_to_distinct_pair(r)
            for r in self.conn.execute(
                "SELECT * FROM distinct_pairs ORDER BY node_a ASC, node_b ASC"
            ).fetchall()
        )
        node_activations = tuple(
            _row_to_node_activation(r)
            for r in self.conn.execute(
                """
                SELECT * FROM node_activations
                ORDER BY node_id ASC, event_seq ASC,
                         (event_id IS NOT NULL) ASC, COALESCE(event_id, 0) ASC,
                         activation_kind ASC, created_at ASC
                """
            ).fetchall()
        )
        conflicts = tuple(
            _row_to_conflict(r)
            for r in self.conn.execute(
                "SELECT * FROM conflicts ORDER BY fingerprint ASC"
            ).fetchall()
        )
        return L1SnapshotState(
            nodes=nodes,
            node_sources=node_sources,
            triggers=triggers,
            edges=edges,
            distinct_pairs=distinct_pairs,
            node_activations=node_activations,
            conflicts=conflicts,
        )

    def _recompute_all_decay_scores_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        forgetting_cfg: ForgettingConfig,
    ) -> None:
        """Recompute derived nodes.decay_score (freshness_mult) without touching updated_at."""
        seq_row = conn.execute(
            "SELECT value FROM kv_state WHERE key = 'event_seq'"
        ).fetchone()
        s_now = int(seq_row["value"]) if seq_row is not None else 0

        active_nodes = [
            _row_to_node(r)
            for r in conn.execute("SELECT * FROM nodes WHERE status = 'active'").fetchall()
        ]
        if not active_nodes:
            return
        active_edges = [
            _row_to_edge(r)
            for r in conn.execute("SELECT * FROM edges WHERE status = 'active'").fetchall()
        ]
        acts_by_node: dict[str, list[NodeActivation]] = defaultdict(list)
        for r in conn.execute("SELECT * FROM node_activations").fetchall():
            act = _row_to_node_activation(r)
            acts_by_node[act.node_id].append(act)

        report = evaluate_forgetting(
            active_nodes,
            active_edges,
            acts_by_node,
            s_now=s_now,
            cfg=forgetting_cfg,
        )
        conn.executemany(
            "UPDATE nodes SET decay_score = ? WHERE node_id = ?",
            [(score, nid) for nid, score in report.freshness_by_node.items()],
        )

    def restore_l1_snapshot(
        self,
        state: L1SnapshotState,
        *,
        forgetting_cfg: ForgettingConfig | None = None,
        rolled_back_run_ids: Sequence[int] = (),
        requeue_events: bool = True,
        batch_requeue_event_ids: Sequence[int] | None = None,
        restore_sleep_cycle_count: int | None = None,
    ) -> tuple[int, int]:
        """Atomically restore 7 L1 tables, rebuild nodes_fts & decay_score, update sleep_runs/events.

        Never touches L2 event payloads, never moves skipped events to pending,
        and never decrements kv_state.event_seq (§2.5 п. 2).
        """
        cfg = forgetting_cfg or ForgettingConfig()
        now = _utc_now_iso()
        try:
            with self.write_transaction() as conn:
                # Defer FK verification to COMMIT (allows merged_into_node_id self-references)
                conn.execute("PRAGMA defer_foreign_keys = ON")

                # Clear L1 tables (child-first) + derived nodes_fts; L2 untouched!
                for tbl in (
                    "conflicts",
                    "node_activations",
                    "distinct_pairs",
                    "edges",
                    "triggers",
                    "node_sources",
                    "nodes_fts",
                    "nodes",
                ):
                    conn.execute(f"DELETE FROM {tbl}")

                for n in state.nodes:
                    conn.execute(
                        """
                        INSERT INTO nodes (
                            node_id, node_type, title, beacon, n2_summary, n1_full,
                            extra_levels_json, compression_profile, rationale,
                            trust_tier, epistemic_status, status, merged_into_node_id,
                            l0_status, l0_candidate_reason, l0_pinned_event_id,
                            is_eviction_protected, cluster_id, activation_count,
                            decay_score, created_event_seq, last_activated_event_seq,
                            sleep_cycles_survived, created_at, updated_at
                        ) VALUES (
                            ?, ?, ?, ?, ?, ?,
                            ?, ?, ?,
                            ?, ?, ?, ?,
                            ?, ?, ?,
                            ?, ?, ?,
                            1.0, ?, ?,
                            ?, ?, ?
                        )
                        """,
                        (
                            n.node_id,
                            n.node_type,
                            n.title,
                            n.beacon,
                            n.n2_summary,
                            n.n1_full,
                            n.extra_levels_json,
                            n.compression_profile,
                            n.rationale,
                            n.trust_tier,
                            n.epistemic_status,
                            n.status,
                            n.merged_into_node_id,
                            n.l0_status,
                            n.l0_candidate_reason,
                            n.l0_pinned_event_id,
                            1 if n.is_eviction_protected else 0,
                            n.cluster_id,
                            n.activation_count,
                            n.created_event_seq,
                            n.last_activated_event_seq,
                            n.sleep_cycles_survived,
                            n.created_at,
                            n.updated_at,
                        ),
                    )

                for s in state.node_sources:
                    conn.execute(
                        """
                        INSERT INTO node_sources (node_id, event_id, evidence_quote, added_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (s.node_id, s.event_id, s.evidence_quote, s.added_at),
                    )

                for t in state.triggers:
                    conn.execute(
                        """
                        INSERT INTO triggers (
                            node_id, raw_phrase, normalized_phrase, lemmatized_phrase,
                            trigger_kind, weight, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            t.node_id,
                            t.raw_phrase,
                            t.normalized_phrase,
                            t.lemmatized_phrase,
                            t.trigger_kind,
                            t.weight,
                            t.created_at,
                        ),
                    )

                for e in state.edges:
                    conn.execute(
                        """
                        INSERT INTO edges (
                            src_id, dst_id, relation_type, prior_weight,
                            co_activation_count, transition_count, trust_tier,
                            source_event_id, evidence_quote, status,
                            last_co_activated_seq, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            e.src_id,
                            e.dst_id,
                            e.relation_type,
                            e.prior_weight,
                            e.co_activation_count,
                            e.transition_count,
                            e.trust_tier,
                            e.source_event_id,
                            e.evidence_quote,
                            e.status,
                            e.last_co_activated_seq,
                            e.created_at,
                            e.updated_at,
                        ),
                    )

                for dp in state.distinct_pairs:
                    conn.execute(
                        """
                        INSERT INTO distinct_pairs (node_a, node_b, reason, created_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (dp.node_a, dp.node_b, dp.reason, dp.created_at),
                    )

                for a in state.node_activations:
                    conn.execute(
                        """
                        INSERT INTO node_activations (
                            node_id, event_seq, event_id, activation_kind, created_at
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (a.node_id, a.event_seq, a.event_id, a.activation_kind, a.created_at),
                    )

                for c in state.conflicts:
                    conn.execute(
                        """
                        INSERT INTO conflicts (
                            conflict_id, node_a_id, node_b_id, source_event_id,
                            conflict_type, fingerprint, status, description,
                            proposed_payload_json, resolution_note, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            c.conflict_id,
                            c.node_a_id,
                            c.node_b_id,
                            c.source_event_id,
                            c.conflict_type,
                            c.fingerprint,
                            c.status,
                            c.description,
                            c.proposed_payload_json,
                            c.resolution_note,
                            c.created_at,
                            c.updated_at,
                        ),
                    )

                # Rebuild derived nodes_fts for active nodes + recompute decay_score cache
                active_rows = conn.execute(
                    "SELECT node_id FROM nodes WHERE status = 'active' ORDER BY id ASC"
                ).fetchall()
                for row in active_rows:
                    self._sync_node_fts(conn, str(row["node_id"]))
                rebuilt_fts = len(active_rows)

                self._recompute_all_decay_scores_in_tx(conn, forgetting_cfg=cfg)

                # Mark rolled_back sleep_runs (never delete L2 audit rows!)
                requeued_count = 0
                if rolled_back_run_ids:
                    ph = ",".join("?" for _ in rolled_back_run_ids)
                    conn.execute(
                        f"""
                        UPDATE sleep_runs
                        SET status = 'rolled_back'
                        WHERE sleep_run_id IN ({ph})
                          AND status IN ('committed', 'no_op')
                        """,
                        list(rolled_back_run_ids),
                    )
                    if requeue_events:
                        cur = conn.execute(
                            f"""
                            UPDATE events
                            SET sleep_status = 'pending',
                                sleep_run_id = NULL,
                                processed_at = NULL
                            WHERE sleep_run_id IN ({ph})
                              AND sleep_status = 'processed'
                            """,
                            list(rolled_back_run_ids),
                        )
                        requeued_count += int(cur.rowcount)

                if batch_requeue_event_ids:
                    ph_b = ",".join("?" for _ in batch_requeue_event_ids)
                    cur_b = conn.execute(
                        f"""
                        UPDATE events
                        SET sleep_status = 'pending',
                            sleep_run_id = NULL,
                            processed_at = NULL
                        WHERE id IN ({ph_b})
                          AND sleep_status = 'processed'
                        """,
                        list(batch_requeue_event_ids),
                    )
                    requeued_count += int(cur_b.rowcount)

                if restore_sleep_cycle_count is not None:
                    conn.execute(
                        "UPDATE kv_state SET value = ?, updated_at = ? WHERE key = 'sleep_cycle_count'",
                        (str(restore_sleep_cycle_count), now),
                    )

                return rebuilt_fts, requeued_count
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to restore L1 snapshot: {exc}") from exc

    # ------------------------------------------------------------------
    # Stage 2: Manual L0 / node / conflict mutations (under caller's .lock)
    # ------------------------------------------------------------------

    def set_l0_candidate(self, node_id: str, reason: str) -> Node:
        if not isinstance(reason, str) or not reason.strip():
            raise ValidationError("reason must be a non-empty string")
        now = _utc_now_iso()
        try:
            with self.write_transaction() as conn:
                row = conn.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                if row is None:
                    raise EntityNotFoundError(f"Node not found: {node_id!r}")
                if row["status"] != "active":
                    raise ConflictStateError(f"Node {node_id!r} is not active")
                if row["l0_status"] in ("pinned", "dismissed"):
                    return _row_to_node(row)
                conn.execute(
                    """
                    UPDATE nodes
                    SET l0_status = 'candidate',
                        l0_candidate_reason = ?,
                        updated_at = ?
                    WHERE node_id = ?
                    """,
                    (reason.strip(), now, node_id),
                )
                updated = conn.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                assert updated is not None
                return _row_to_node(updated)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to set L0 candidate on {node_id!r}: {exc}") from exc

    def pin_node_l0(
        self,
        node_id: str,
        *,
        session_id: str = "manual_l0",
        reason: str | None = None,
    ) -> Node:
        """Manually pin an active U/T/A node into L0, recording user l0_pin_action in L2 (§2.5)."""
        now = _utc_now_iso()
        try:
            with self.write_transaction() as conn:
                row = conn.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                if row is None:
                    raise EntityNotFoundError(f"Node not found: {node_id!r}")
                if row["status"] != "active":
                    raise ConflictStateError(
                        f"Cannot pin inactive node {node_id!r} (status={row['status']})"
                    )

                seq_row = conn.execute(
                    "SELECT value FROM kv_state WHERE key = 'event_seq'"
                ).fetchone()
                s_now = int(seq_row["value"]) if seq_row is not None else 0

                conn.execute(
                    """
                    INSERT OR IGNORE INTO sessions (
                        session_id, title, source, created_at, updated_at, metadata_json
                    ) VALUES (?, 'Manual L0 Actions', 'manual_l0', ?, ?, '{}')
                    """,
                    (session_id, now, now),
                )
                content = f"l0_pin_action:{node_id}" + (
                    f" ({reason.strip()})" if reason and reason.strip() else ""
                )
                meta_json = _canonical_json({"action": "l0_pin_action", "node_id": node_id})
                cur = conn.execute(
                    """
                    INSERT INTO events (
                        session_id, event_seq, role, trust_tier, content,
                        tool_name, tool_call_id, source, external_id,
                        content_hash, sleep_status, sleep_run_id,
                        processed_at, created_at, metadata_json
                    ) VALUES (
                        ?, ?, 'user', 'U', ?,
                        NULL, NULL, 'l0_pin_action', NULL,
                        ?, 'skipped', NULL,
                        NULL, ?, ?
                    )
                    """,
                    (session_id, s_now, content, _content_hash("user", content), now, meta_json),
                )
                pin_event_id = int(cur.lastrowid)
                # Deliberately NOT indexed in events_fts (sleep_status == 'skipped')!

                conn.execute(
                    """
                    UPDATE nodes
                    SET l0_status = 'pinned',
                        l0_pinned_event_id = ?,
                        l0_candidate_reason = NULL,
                        updated_at = ?
                    WHERE node_id = ?
                    """,
                    (pin_event_id, now, node_id),
                )

                # Deduped user_pinned activation at s_now (does NOT increment activation_count!)
                dup = conn.execute(
                    """
                    SELECT 1 FROM node_activations
                    WHERE node_id = ? AND event_seq = ? AND activation_kind = 'user_pinned'
                    LIMIT 1
                    """,
                    (node_id, s_now),
                ).fetchone()
                if dup is None:
                    conn.execute(
                        """
                        INSERT INTO node_activations (
                            node_id, event_seq, event_id, activation_kind, created_at
                        ) VALUES (?, ?, ?, 'user_pinned', ?)
                        """,
                        (node_id, s_now, pin_event_id, now),
                    )

                updated = conn.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                assert updated is not None
                return _row_to_node(updated)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to pin node {node_id!r} to L0: {exc}") from exc

    def unpin_node_l0(self, node_id: str, *, dismiss: bool = False) -> Node:
        now = _utc_now_iso()
        new_status = "dismissed" if dismiss else "none"
        try:
            with self.write_transaction() as conn:
                row = conn.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                if row is None:
                    raise EntityNotFoundError(f"Node not found: {node_id!r}")
                conn.execute(
                    """
                    UPDATE nodes
                    SET l0_status = ?,
                        l0_pinned_event_id = NULL,
                        l0_candidate_reason = NULL,
                        updated_at = ?
                    WHERE node_id = ?
                    """,
                    (new_status, now, node_id),
                )
                updated = conn.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                assert updated is not None
                return _row_to_node(updated)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to unpin node {node_id!r}: {exc}") from exc

    def dismiss_l0_candidate(self, node_id: str) -> Node:
        now = _utc_now_iso()
        try:
            with self.write_transaction() as conn:
                row = conn.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                if row is None:
                    raise EntityNotFoundError(f"Node not found: {node_id!r}")
                if row["l0_status"] == "pinned":
                    raise ConflictStateError(
                        f"Node {node_id!r} is pinned in L0; use unpin_node_l0(..., dismiss=True)"
                    )
                conn.execute(
                    """
                    UPDATE nodes
                    SET l0_status = 'dismissed',
                        l0_candidate_reason = NULL,
                        updated_at = ?
                    WHERE node_id = ?
                    """,
                    (now, node_id),
                )
                updated = conn.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                assert updated is not None
                return _row_to_node(updated)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to dismiss L0 candidate {node_id!r}: {exc}") from exc

    def set_node_eviction_protected(self, node_id: str, protected: bool) -> Node:
        now = _utc_now_iso()
        try:
            with self.write_transaction() as conn:
                row = conn.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                if row is None:
                    raise EntityNotFoundError(f"Node not found: {node_id!r}")
                conn.execute(
                    "UPDATE nodes SET is_eviction_protected = ?, updated_at = ? WHERE node_id = ?",
                    (1 if protected else 0, now, node_id),
                )
                updated = conn.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                assert updated is not None
                return _row_to_node(updated)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to update protection for {node_id!r}: {exc}") from exc

    def restore_archived_node(
        self,
        node_id: str,
        *,
        forgetting_cfg: ForgettingConfig | None = None,
    ) -> Node:
        """Restore archived -> active, re-index FTS5, log manual_restore, recompute decay_score (§5.3)."""
        cfg = forgetting_cfg or ForgettingConfig()
        now = _utc_now_iso()
        try:
            with self.write_transaction() as conn:
                row = conn.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                if row is None:
                    raise EntityNotFoundError(f"Node not found: {node_id!r}")
                if row["status"] != "archived":
                    raise ConflictStateError(
                        f"Only archived nodes can be restored; {node_id!r} has status={row['status']!r}"
                    )

                seq_row = conn.execute(
                    "SELECT value FROM kv_state WHERE key = 'event_seq'"
                ).fetchone()
                s_now = int(seq_row["value"]) if seq_row is not None else 0

                conn.execute(
                    """
                    UPDATE nodes
                    SET status = 'active',
                        sleep_cycles_survived = 0,
                        updated_at = ?
                    WHERE node_id = ?
                    """,
                    (now, node_id),
                )
                self._sync_node_fts(conn, node_id)

                # Deduped manual_restore at s_now without inflating activation_count!
                dup = conn.execute(
                    """
                    SELECT 1 FROM node_activations
                    WHERE node_id = ? AND event_seq = ? AND activation_kind = 'manual_restore'
                    LIMIT 1
                    """,
                    (node_id, s_now),
                ).fetchone()
                if dup is None:
                    conn.execute(
                        """
                        INSERT INTO node_activations (
                            node_id, event_seq, event_id, activation_kind, created_at
                        ) VALUES (?, ?, NULL, 'manual_restore', ?)
                        """,
                        (node_id, s_now, now),
                    )

                # Recompute nodes.decay_score immediately in the same transaction
                restored_row = conn.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                assert restored_row is not None
                restored_node = _row_to_node(restored_row)
                active_nodes = [
                    _row_to_node(r)
                    for r in conn.execute("SELECT * FROM nodes WHERE status = 'active'").fetchall()
                ]
                active_edges = [
                    _row_to_edge(r)
                    for r in conn.execute("SELECT * FROM edges WHERE status = 'active'").fetchall()
                ]
                bridges = compute_bridge_node_ids(active_nodes, active_edges)
                acts = [
                    _row_to_node_activation(r)
                    for r in conn.execute(
                        "SELECT * FROM node_activations WHERE node_id = ?", (node_id,)
                    ).fetchall()
                ]
                _, freshness = compute_node_freshness(
                    restored_node,
                    acts,
                    s_now=s_now,
                    is_bridge=(node_id in bridges),
                    cfg=cfg,
                )
                conn.execute(
                    "UPDATE nodes SET decay_score = ? WHERE node_id = ?",
                    (freshness, node_id),
                )
                final_row = conn.execute(
                    "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
                ).fetchone()
                assert final_row is not None
                return _row_to_node(final_row)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to restore archived node {node_id!r}: {exc}") from exc

    # ------------------------------------------------------------------
    # Stage 2: Conflicts & atomic merge/upsert primitives (§3.4, §3.5)
    # ------------------------------------------------------------------

    def list_conflicts(self, status: str | None = "open") -> list[Conflict]:
        if status is not None:
            rows = self.conn.execute(
                "SELECT * FROM conflicts WHERE status = ? ORDER BY created_at ASC, conflict_id ASC",
                (status,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM conflicts ORDER BY created_at ASC, conflict_id ASC"
            ).fetchall()
        return [_row_to_conflict(r) for r in rows]

    def get_conflict(self, conflict_id: str) -> Conflict | None:
        row = self.conn.execute(
            "SELECT * FROM conflicts WHERE conflict_id = ?", (conflict_id,)
        ).fetchone()
        return _row_to_conflict(row) if row is not None else None

    def dismiss_conflict(
        self, conflict_id: str, *, note: str | None = None
    ) -> Conflict:
        """Dismiss an open conflict; for ambiguous_merge atomically records distinct_pairs (§3.5)."""
        now = _utc_now_iso()
        try:
            with self.write_transaction() as conn:
                row = conn.execute(
                    "SELECT * FROM conflicts WHERE conflict_id = ?", (conflict_id,)
                ).fetchone()
                if row is None:
                    raise EntityNotFoundError(f"Conflict not found: {conflict_id!r}")
                if row["status"] != "open":
                    raise ConflictStateError(
                        f"Conflict {conflict_id!r} is already {row['status']!r}"
                    )

                conn.execute(
                    """
                    UPDATE conflicts
                    SET status = 'dismissed',
                        resolution_note = ?,
                        updated_at = ?
                    WHERE conflict_id = ?
                    """,
                    (note, now, conflict_id),
                )
                if row["conflict_type"] == "ambiguous_merge" and row["node_b_id"] is not None:
                    a_id = str(row["node_a_id"])
                    b_id = str(row["node_b_id"])
                    ca, cb = (a_id, b_id) if a_id < b_id else (b_id, a_id)
                    reason = (
                        note.strip()
                        if isinstance(note, str) and note.strip()
                        else f"dismissed ambiguous_merge conflict {conflict_id}"
                    )
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO distinct_pairs (node_a, node_b, reason, created_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (ca, cb, reason, now),
                    )
                updated = conn.execute(
                    "SELECT * FROM conflicts WHERE conflict_id = ?", (conflict_id,)
                ).fetchone()
                assert updated is not None
                return _row_to_conflict(updated)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to dismiss conflict {conflict_id!r}: {exc}") from exc

    def _upsert_edge_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        src_id: str,
        dst_id: str,
        relation_type: str,
        prior_weight: float,
        trust_tier: str,
        source_event_id: int | None,
        evidence_quote: str | None,
        now: str,
        force_reactivate: bool = False,
    ) -> bool:
        """Deterministic edge upsert preserving counters and monotonic Trust Ring (H2.4).

        Returns True iff the edges table was actually inserted or updated.
        """
        existing = conn.execute(
            "SELECT * FROM edges WHERE src_id = ? AND dst_id = ? AND relation_type = ?",
            (src_id, dst_id, relation_type),
        ).fetchone()
        if existing is None:
            conn.execute(
                """
                INSERT INTO edges (
                    src_id, dst_id, relation_type, prior_weight,
                    co_activation_count, transition_count, trust_tier,
                    source_event_id, evidence_quote, status,
                    last_co_activated_seq, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 0, 0, ?, ?, ?, 'active', NULL, ?, ?)
                """,
                (
                    src_id,
                    dst_id,
                    relation_type,
                    prior_weight,
                    trust_tier,
                    source_event_id,
                    evidence_quote,
                    now,
                    now,
                ),
            )
            return True

        ex_rank = TRUST_RANK[existing["trust_tier"]]
        op_rank = TRUST_RANK[trust_tier]  # type: ignore[index]
        if existing["status"] == "deprecated":
            if op_rank < ex_rank and not force_reactivate:
                raise StorageError(
                    f"Cannot reactivate deprecated edge ({src_id}, {dst_id}, {relation_type}) "
                    f"of tier {existing['trust_tier']} with lower tier {trust_tier}"
                )
            new_tier = existing["trust_tier"] if ex_rank >= op_rank else trust_tier
            conn.execute(
                """
                UPDATE edges
                SET status = 'active',
                    trust_tier = ?,
                    prior_weight = ?,
                    source_event_id = COALESCE(?, source_event_id),
                    evidence_quote = COALESCE(NULLIF(?, ''), evidence_quote),
                    updated_at = ?
                WHERE src_id = ? AND dst_id = ? AND relation_type = ?
                """,
                (
                    new_tier,
                    prior_weight,
                    source_event_id,
                    evidence_quote,
                    now,
                    src_id,
                    dst_id,
                    relation_type,
                ),
            )
            return True

        # existing["status"] == "active"
        if op_rank < ex_rank:
            return False  # Safe no-op: never downgrade or overwrite higher-rank edge
        if op_rank == ex_rank:
            new_weight = max(float(existing["prior_weight"]), float(prior_weight))
            new_src_eid = (
                existing["source_event_id"]
                if existing["source_event_id"] is not None
                else source_event_id
            )
            new_quote = (
                existing["evidence_quote"]
                if existing["evidence_quote"]
                else evidence_quote
            )
            changed = (
                new_weight != float(existing["prior_weight"])
                or new_src_eid != existing["source_event_id"]
                or new_quote != existing["evidence_quote"]
            )
            if changed:
                conn.execute(
                    """
                    UPDATE edges
                    SET prior_weight = ?,
                        source_event_id = ?,
                        evidence_quote = ?,
                        updated_at = ?
                    WHERE src_id = ? AND dst_id = ? AND relation_type = ?
                    """,
                    (
                        new_weight,
                        new_src_eid,
                        new_quote,
                        now,
                        src_id,
                        dst_id,
                        relation_type,
                    ),
                )
            return changed

        # Strictly higher rank promotes trust_tier while preserving counters & created_at
        conn.execute(
            """
            UPDATE edges
            SET trust_tier = ?,
                prior_weight = ?,
                source_event_id = ?,
                evidence_quote = ?,
                updated_at = ?
            WHERE src_id = ? AND dst_id = ? AND relation_type = ?
            """,
            (
                trust_tier,
                prior_weight,
                source_event_id,
                evidence_quote,
                now,
                src_id,
                dst_id,
                relation_type,
            ),
        )
        return True

    def _execute_merge_nodes_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        keep_id: str,
        drop_id: str,
        merged_title: str | None,
        merged_n1_full: str | None,
        merged_rationale: str | None,
        add_triggers: Sequence[str],
        sources: Sequence[Mapping[str, Any]],
        texts_frozen: bool,
        now: str,
        allow_l0_merge: bool = False,
        exclude_conflict_id: str | None = None,
    ) -> None:
        """Execute merge_nodes(keep_id, drop_id) enforcing ALL §3.4 п. 9 invariants."""
        keep_row = conn.execute(
            "SELECT * FROM nodes WHERE node_id = ?", (keep_id,)
        ).fetchone()
        drop_row = conn.execute(
            "SELECT * FROM nodes WHERE node_id = ?", (drop_id,)
        ).fetchone()
        if keep_row is None or drop_row is None:
            raise EntityNotFoundError(f"merge_nodes missing node ({keep_id!r}, {drop_id!r})")
        if keep_row["status"] != "active" or drop_row["status"] != "active":
            raise ConflictStateError(
                f"Both keep_id={keep_id!r} and drop_id={drop_id!r} must be active"
            )

        # (a) Transfer triggers & node_sources
        drop_trigs = conn.execute(
            "SELECT * FROM triggers WHERE node_id = ?", (drop_id,)
        ).fetchall()
        for tr in drop_trigs:
            conn.execute(
                """
                INSERT OR IGNORE INTO triggers (
                    node_id, raw_phrase, normalized_phrase, lemmatized_phrase,
                    trigger_kind, weight, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    keep_id,
                    tr["raw_phrase"],
                    tr["normalized_phrase"],
                    tr["lemmatized_phrase"],
                    tr["trigger_kind"],
                    tr["weight"],
                    tr["created_at"],
                ),
            )
        for raw_phrase in add_triggers:
            norm = self._analyzer.normalize_phrase(raw_phrase)
            lem = self._analyzer.lemmatize_phrase(raw_phrase)
            conn.execute(
                """
                INSERT OR IGNORE INTO triggers (
                    node_id, raw_phrase, normalized_phrase, lemmatized_phrase,
                    trigger_kind, weight, created_at
                ) VALUES (?, ?, ?, ?, 'alias', 1.0, ?)
                """,
                (keep_id, raw_phrase, norm, lem, now),
            )

        drop_srcs = conn.execute(
            "SELECT * FROM node_sources WHERE node_id = ?", (drop_id,)
        ).fetchall()
        for src in drop_srcs:
            conn.execute(
                """
                INSERT INTO node_sources (node_id, event_id, evidence_quote, added_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(node_id, event_id) DO UPDATE SET
                    evidence_quote = COALESCE(NULLIF(node_sources.evidence_quote, ''), excluded.evidence_quote)
                """,
                (keep_id, src["event_id"], src["evidence_quote"], src["added_at"]),
            )
        for src in sources:
            conn.execute(
                """
                INSERT INTO node_sources (node_id, event_id, evidence_quote, added_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(node_id, event_id) DO UPDATE SET
                    evidence_quote = COALESCE(NULLIF(node_sources.evidence_quote, ''), excluded.evidence_quote)
                """,
                (keep_id, int(src["event_id"]), src.get("quote"), now),
            )

        # (b) Transfer & deduplicate node_activations, recompute activation_count, keep created_event_seq
        keep_acts = conn.execute(
            "SELECT * FROM node_activations WHERE node_id = ?", (keep_id,)
        ).fetchall()
        drop_acts = conn.execute(
            "SELECT * FROM node_activations WHERE node_id = ?", (drop_id,)
        ).fetchall()

        conscious_by_seq: dict[int, sqlite3.Row] = {}
        single_kind_by_key: dict[tuple[int, str], sqlite3.Row] = {}
        other_acts: list[sqlite3.Row] = []

        for act in (*keep_acts, *drop_acts):
            kind = str(act["activation_kind"])
            seq = int(act["event_seq"])
            if kind in _CONSCIOUS_ACTIVATION_KINDS:
                prev = conscious_by_seq.get(seq)
                # Priority: expand_node > used_in_answer
                if prev is None or (
                    prev["activation_kind"] != "expand_node" and kind == "expand_node"
                ):
                    conscious_by_seq[seq] = act
            elif kind in _SINGLE_PER_KIND_ACTIVATION_KINDS:
                if (seq, kind) not in single_kind_by_key:
                    single_kind_by_key[(seq, kind)] = act
            else:
                if act["node_id"] == keep_id:
                    other_acts.append(act)

        conn.execute(
            "DELETE FROM node_activations WHERE node_id IN (?, ?)", (keep_id, drop_id)
        )
        for act in (
            *conscious_by_seq.values(),
            *single_kind_by_key.values(),
            *other_acts,
        ):
            conn.execute(
                """
                INSERT INTO node_activations (
                    node_id, event_seq, event_id, activation_kind, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    keep_id,
                    int(act["event_seq"]),
                    act["event_id"],
                    act["activation_kind"],
                    act["created_at"],
                ),
            )

        recomputed_act_count = len(conscious_by_seq)
        new_last_act_seq = _null_safe_max(
            int(keep_row["last_activated_event_seq"]),
            int(drop_row["last_activated_event_seq"]),
        )
        assert new_last_act_seq is not None

        # (c) Transfer distinct_pairs (re-canonicalized INSERT OR IGNORE + DELETE drop_id rows, H3.2)
        dp_rows = conn.execute(
            "SELECT * FROM distinct_pairs WHERE node_a = ? OR node_b = ?",
            (drop_id, drop_id),
        ).fetchall()
        for dp in dp_rows:
            other = str(dp["node_b"]) if str(dp["node_a"]) == drop_id else str(dp["node_a"])
            if other == keep_id:
                continue
            ca, cb = (keep_id, other) if keep_id < other else (other, keep_id)
            conn.execute(
                """
                INSERT OR IGNORE INTO distinct_pairs (node_a, node_b, reason, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (ca, cb, dp["reason"], dp["created_at"]),
            )
        conn.execute(
            "DELETE FROM distinct_pairs WHERE node_a = ? OR node_b = ?",
            (drop_id, drop_id),
        )

        # (d) Delete direct keep <-> drop edges in BOTH directions BEFORE re-pointing!
        conn.execute(
            """
            DELETE FROM edges
            WHERE (src_id = ? AND dst_id = ?) OR (src_id = ? AND dst_id = ?)
            """,
            (keep_id, drop_id, drop_id, keep_id),
        )
        drop_edges = conn.execute(
            "SELECT * FROM edges WHERE src_id = ? OR dst_id = ?", (drop_id, drop_id)
        ).fetchall()
        conn.execute(
            "DELETE FROM edges WHERE src_id = ? OR dst_id = ?", (drop_id, drop_id)
        )
        for de in drop_edges:
            new_src = keep_id if str(de["src_id"]) == drop_id else str(de["src_id"])
            new_dst = keep_id if str(de["dst_id"]) == drop_id else str(de["dst_id"])
            if new_src == new_dst:
                continue
            rel = str(de["relation_type"])
            existing_e = conn.execute(
                "SELECT * FROM edges WHERE src_id = ? AND dst_id = ? AND relation_type = ?",
                (new_src, new_dst, rel),
            ).fetchone()
            if existing_e is None:
                conn.execute(
                    """
                    INSERT INTO edges (
                        src_id, dst_id, relation_type, prior_weight,
                        co_activation_count, transition_count, trust_tier,
                        source_event_id, evidence_quote, status,
                        last_co_activated_seq, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_src,
                        new_dst,
                        rel,
                        float(de["prior_weight"]),
                        int(de["co_activation_count"]),
                        int(de["transition_count"]),
                        de["trust_tier"],
                        de["source_event_id"],
                        de["evidence_quote"],
                        de["status"],
                        de["last_co_activated_seq"],
                        de["created_at"],
                        now,
                    ),
                )
            else:
                sum_co = int(existing_e["co_activation_count"]) + int(de["co_activation_count"])
                sum_tr = int(existing_e["transition_count"]) + int(de["transition_count"])
                max_pw = max(float(existing_e["prior_weight"]), float(de["prior_weight"]))
                max_seq = _null_safe_max(
                    existing_e["last_co_activated_seq"], de["last_co_activated_seq"]
                )
                ex_active = existing_e["status"] == "active"
                de_active = de["status"] == "active"
                if ex_active and not de_active:
                    final_status = "active"
                    final_tier = existing_e["trust_tier"]
                    final_src_eid = existing_e["source_event_id"]
                    final_quote = existing_e["evidence_quote"]
                elif de_active and not ex_active:
                    final_status = "active"
                    final_tier = de["trust_tier"]
                    final_src_eid = de["source_event_id"]
                    final_quote = de["evidence_quote"]
                else:
                    final_status = "active" if ex_active else "deprecated"
                    if TRUST_RANK[de["trust_tier"]] > TRUST_RANK[existing_e["trust_tier"]]:
                        final_tier = de["trust_tier"]
                        final_src_eid = de["source_event_id"]
                        final_quote = de["evidence_quote"]
                    else:
                        final_tier = existing_e["trust_tier"]
                        final_src_eid = existing_e["source_event_id"] or de["source_event_id"]
                        final_quote = existing_e["evidence_quote"] or de["evidence_quote"]

                conn.execute(
                    """
                    UPDATE edges
                    SET prior_weight = ?,
                        co_activation_count = ?,
                        transition_count = ?,
                        trust_tier = ?,
                        source_event_id = ?,
                        evidence_quote = ?,
                        status = ?,
                        last_co_activated_seq = ?,
                        updated_at = ?
                    WHERE src_id = ? AND dst_id = ? AND relation_type = ?
                    """,
                    (
                        max_pw,
                        sum_co,
                        sum_tr,
                        final_tier,
                        final_src_eid,
                        final_quote,
                        final_status,
                        max_seq,
                        now,
                        new_src,
                        new_dst,
                        rel,
                    ),
                )

        # (e) Update keep_id & mark drop_id as merged (with L0 rules!)
        keep_tier = (
            keep_row["trust_tier"]
            if TRUST_RANK[keep_row["trust_tier"]] >= TRUST_RANK[drop_row["trust_tier"]]
            else drop_row["trust_tier"]
        )
        keep_l0_status = keep_row["l0_status"]
        keep_l0_event_id = keep_row["l0_pinned_event_id"]
        keep_l0_reason = keep_row["l0_candidate_reason"]
        if allow_l0_merge and drop_row["l0_status"] == "pinned" and keep_l0_status != "pinned":
            keep_l0_status = "pinned"
            keep_l0_event_id = drop_row["l0_pinned_event_id"]
            keep_l0_reason = None

        final_title = keep_row["title"]
        final_n1 = keep_row["n1_full"]
        final_rationale = keep_row["rationale"]
        if not texts_frozen:
            if merged_title is not None:
                final_title = merged_title
            if merged_n1_full is not None:
                final_n1 = merged_n1_full
            if merged_rationale is not None:
                final_rationale = merged_rationale

        conn.execute(
            """
            UPDATE nodes
            SET title = ?,
                n1_full = ?,
                rationale = ?,
                trust_tier = ?,
                l0_status = ?,
                l0_pinned_event_id = ?,
                l0_candidate_reason = ?,
                activation_count = ?,
                last_activated_event_seq = ?,
                updated_at = ?
            WHERE node_id = ?
            """,
            (
                final_title,
                final_n1,
                final_rationale,
                keep_tier,
                keep_l0_status,
                keep_l0_event_id,
                keep_l0_reason,
                recomputed_act_count,
                new_last_act_seq,
                now,
                keep_id,
            ),
        )

        # Drop node: status='merged', merged_into_node_id=keep_id, clear L0 fields
        conn.execute(
            """
            UPDATE nodes
            SET status = 'merged',
                merged_into_node_id = ?,
                l0_status = 'none',
                l0_candidate_reason = NULL,
                l0_pinned_event_id = NULL,
                updated_at = ?
            WHERE node_id = ?
            """,
            (keep_id, now, drop_id),
        )

        # Auto-close remaining open conflicts on drop_id WITHOUT writing distinct_pairs!
        close_note = f"auto_closed:merged_into:{keep_id}"
        if exclude_conflict_id is not None:
            conn.execute(
                """
                UPDATE conflicts
                SET status = 'resolved',
                    resolution_note = ?,
                    updated_at = ?
                WHERE status = 'open'
                  AND conflict_id != ?
                  AND (node_a_id = ? OR node_b_id = ?)
                """,
                (close_note, now, exclude_conflict_id, drop_id, drop_id),
            )
        else:
            conn.execute(
                """
                UPDATE conflicts
                SET status = 'resolved',
                    resolution_note = ?,
                    updated_at = ?
                WHERE status = 'open'
                  AND (node_a_id = ? OR node_b_id = ?)
                """,
                (close_note, now, drop_id, drop_id),
            )

        # (f) Remove drop_id from nodes_fts and re-index keep_id
        self._sync_node_fts(conn, drop_id)
        self._sync_node_fts(conn, keep_id)

    def resolve_conflict(
        self,
        conflict_id: str,
        *,
        note: str | None = None,
        compression_cfg: CompressionConfig | None = None,
        forgetting_cfg: ForgettingConfig | None = None,
    ) -> Conflict:
        """Manually approve & apply a deferred BLOCK_BY_TRUST / AMBIGUOUS_MERGE conflict.

        Verifies that ALL target nodes still have status='active' before mutating L1;
        otherwise raises ConflictStateError with a hint to run `dismiss` (§3.4/3.5/7.3).
        """
        comp_cfg = compression_cfg or CompressionConfig()
        now = _utc_now_iso()
        try:
            with self.write_transaction() as conn:
                row = conn.execute(
                    "SELECT * FROM conflicts WHERE conflict_id = ?", (conflict_id,)
                ).fetchone()
                if row is None:
                    raise EntityNotFoundError(f"Conflict not found: {conflict_id!r}")
                if row["status"] != "open":
                    raise ConflictStateError(
                        f"Conflict {conflict_id!r} is already {row['status']!r}"
                    )

                raw_payload = row["proposed_payload_json"]
                if not raw_payload:
                    # Simple contradiction conflict without executable mutation payload
                    conn.execute(
                        """
                        UPDATE conflicts
                        SET status = 'resolved', resolution_note = ?, updated_at = ?
                        WHERE conflict_id = ?
                        """,
                        (note, now, conflict_id),
                    )
                    res_row = conn.execute(
                        "SELECT * FROM conflicts WHERE conflict_id = ?", (conflict_id,)
                    ).fetchone()
                    assert res_row is not None
                    return _row_to_conflict(res_row)

                payload = json.loads(raw_payload)
                op_type = payload.get("op_type")
                op = payload.get("op", {})
                q_draft = payload.get("quarantined_draft")
                q_draft_id = q_draft.get("draft_id") if isinstance(q_draft, dict) else None

                # Collect ALL target node IDs that MUST still be status == 'active'
                target_ids: list[str] = [str(row["node_a_id"])]
                if row["node_b_id"] is not None:
                    target_ids.append(str(row["node_b_id"]))
                for field_name in (
                    "node_id",
                    "old_node_id",
                    "old_rejected_node_id",
                    "keep_id",
                    "drop_id",
                    "src_id",
                    "dst_id",
                ):
                    val = op.get(field_name)
                    if isinstance(val, str) and val != q_draft_id:
                        target_ids.append(val)

                for nid in dict.fromkeys(target_ids):
                    n_row = conn.execute(
                        "SELECT status FROM nodes WHERE node_id = ?", (nid,)
                    ).fetchone()
                    if n_row is None or n_row["status"] != "active":
                        st = n_row["status"] if n_row is not None else "missing"
                        raise ConflictStateError(
                            f"Target node {nid!r} is no longer active (status={st!r}); "
                            f"run 'ai-memory conflicts dismiss {conflict_id}' instead."
                        )

                if op_type == "update_node":
                    nid = str(op["node_id"])
                    cur_node = conn.execute(
                        "SELECT * FROM nodes WHERE node_id = ?", (nid,)
                    ).fetchone()
                    assert cur_node is not None
                    eff_tier = op.get("effective_op_tier", cur_node["trust_tier"])
                    new_tier = (
                        cur_node["trust_tier"]
                        if TRUST_RANK[cur_node["trust_tier"]] >= TRUST_RANK[eff_tier]
                        else eff_tier
                    )
                    conn.execute(
                        """
                        UPDATE nodes
                        SET title = COALESCE(?, title),
                            n1_full = COALESCE(?, n1_full),
                            rationale = COALESCE(?, rationale),
                            epistemic_status = COALESCE(?, epistemic_status),
                            cluster_id = COALESCE(?, cluster_id),
                            trust_tier = ?,
                            updated_at = ?
                        WHERE node_id = ?
                        """,
                        (
                            op.get("title"),
                            op.get("n1_full"),
                            op.get("rationale"),
                            op.get("epistemic_status"),
                            op.get("cluster_id"),
                            new_tier,
                            now,
                            nid,
                        ),
                    )
                    for trig_phrase in op.get("add_triggers", []):
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO triggers (
                                node_id, raw_phrase, normalized_phrase, lemmatized_phrase,
                                trigger_kind, weight, created_at
                            ) VALUES (?, ?, ?, ?, 'alias', 1.0, ?)
                            """,
                            (
                                nid,
                                trig_phrase,
                                self._analyzer.normalize_phrase(trig_phrase),
                                self._analyzer.lemmatize_phrase(trig_phrase),
                                now,
                            ),
                        )
                    for src in op.get("sources", []):
                        conn.execute(
                            """
                            INSERT INTO node_sources (
                                node_id, event_id, evidence_quote, added_at
                            ) VALUES (?, ?, ?, ?)
                            ON CONFLICT(node_id, event_id) DO UPDATE SET
                                evidence_quote = COALESCE(NULLIF(node_sources.evidence_quote, ''), excluded.evidence_quote)
                            """,
                            (nid, int(src["event_id"]), src.get("quote"), now),
                        )
                    self._sync_node_fts(conn, nid)

                elif op_type in ("supersede_node", "reconsider_rejected"):
                    if not isinstance(q_draft, dict):
                        raise ConflictStateError(
                            f"Conflict {conflict_id!r} missing quarantined_draft payload"
                        )
                    old_id = str(
                        op["old_node_id"]
                        if op_type == "supersede_node"
                        else op["old_rejected_node_id"]
                    )
                    new_node_id = _new_node_id()
                    title = str(q_draft["title"])
                    n1_full = str(q_draft["n1_full"])
                    n2_fb, beacon_fb = _deterministic_compression_fallback(
                        title, n1_full, beacon_max_words=comp_cfg.beacon_max_words
                    )
                    created_seq = int(q_draft["created_event_seq"])
                    l0_reason = payload.get("propose_l0_reason") or q_draft.get(
                        "l0_candidate_reason"
                    )
                    l0_st = "candidate" if l0_reason else "none"
                    conn.execute(
                        """
                        INSERT INTO nodes (
                            node_id, node_type, title, beacon, n2_summary, n1_full,
                            extra_levels_json, compression_profile, rationale,
                            trust_tier, epistemic_status, status, merged_into_node_id,
                            l0_status, l0_candidate_reason, l0_pinned_event_id,
                            is_eviction_protected, cluster_id, activation_count,
                            decay_score, created_event_seq, last_activated_event_seq,
                            sleep_cycles_survived, created_at, updated_at
                        ) VALUES (
                            ?, ?, ?, ?, ?, ?,
                            '{}', ?, ?,
                            ?, ?, 'active', NULL,
                            ?, ?, NULL,
                            0, ?, 0,
                            1.0, ?, ?,
                            0, ?, ?
                        )
                        """,
                        (
                            new_node_id,
                            q_draft["node_type"],
                            title,
                            beacon_fb,
                            n2_fb,
                            n1_full,
                            comp_cfg.preset,
                            q_draft.get("rationale"),
                            q_draft["trust_tier"],
                            q_draft.get("epistemic_status", "confirmed"),
                            l0_st,
                            l0_reason,
                            q_draft.get("cluster_id"),
                            created_seq,
                            created_seq,
                            now,
                            now,
                        ),
                    )
                    for src in q_draft.get("sources", []):
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO node_sources (
                                node_id, event_id, evidence_quote, added_at
                            ) VALUES (?, ?, ?, ?)
                            """,
                            (new_node_id, int(src["event_id"]), src.get("quote"), now),
                        )
                    for trig_phrase in q_draft.get("triggers", []):
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO triggers (
                                node_id, raw_phrase, normalized_phrase, lemmatized_phrase,
                                trigger_kind, weight, created_at
                            ) VALUES (?, ?, ?, ?, 'alias', 1.0, ?)
                            """,
                            (
                                new_node_id,
                                trig_phrase,
                                self._analyzer.normalize_phrase(trig_phrase),
                                self._analyzer.lemmatize_phrase(trig_phrase),
                                now,
                            ),
                        )
                    self._sync_node_fts(conn, new_node_id)

                    # Mark old node archived/reconsidered, clearing pinned/candidate (preserving dismissed!)
                    old_row = conn.execute(
                        "SELECT l0_status FROM nodes WHERE node_id = ?", (old_id,)
                    ).fetchone()
                    assert old_row is not None
                    new_old_l0 = "dismissed" if old_row["l0_status"] == "dismissed" else "none"
                    new_old_status = (
                        "archived" if op_type == "supersede_node" else "reconsidered"
                    )
                    conn.execute(
                        """
                        UPDATE nodes
                        SET status = ?,
                            epistemic_status = 'superseded',
                            l0_status = ?,
                            l0_candidate_reason = NULL,
                            l0_pinned_event_id = NULL,
                            updated_at = ?
                        WHERE node_id = ?
                        """,
                        (new_old_status, new_old_l0, now, old_id),
                    )
                    self._sync_node_fts(conn, old_id)

                    op_sources = op.get("sources", [])
                    self._upsert_edge_in_tx(
                        conn,
                        src_id=new_node_id,
                        dst_id=old_id,
                        relation_type="supersedes",
                        prior_weight=0.5,
                        trust_tier="U",
                        source_event_id=int(op_sources[0]["event_id"]) if op_sources else None,
                        evidence_quote=op_sources[0].get("quote") if op_sources else None,
                        now=now,
                        force_reactivate=True,
                    )

                    # Apply dependent edges attached to quarantined draft (skip if other end inactive)
                    for dep_e in payload.get("dependent_edges", []):
                        esrc = new_node_id if dep_e["src_id"] == q_draft_id else dep_e["src_id"]
                        edst = new_node_id if dep_e["dst_id"] == q_draft_id else dep_e["dst_id"]
                        other_end = edst if esrc == new_node_id else esrc
                        other_row = conn.execute(
                            "SELECT status FROM nodes WHERE node_id = ?", (other_end,)
                        ).fetchone()
                        if other_row is None or other_row["status"] != "active":
                            continue
                        self._upsert_edge_in_tx(
                            conn,
                            src_id=esrc,
                            dst_id=edst,
                            relation_type=dep_e["relation_type"],
                            prior_weight=float(dep_e.get("prior_weight", 0.35)),
                            trust_tier=dep_e.get("trust_tier", "U"),
                            source_event_id=dep_e.get("source_event_id"),
                            evidence_quote=dep_e.get("evidence_quote"),
                            now=now,
                            force_reactivate=True,
                        )

                elif op_type == "archive_node":
                    nid = str(op["node_id"])
                    cur_node = conn.execute(
                        "SELECT l0_status FROM nodes WHERE node_id = ?", (nid,)
                    ).fetchone()
                    assert cur_node is not None
                    new_l0 = "dismissed" if cur_node["l0_status"] == "dismissed" else "none"
                    conn.execute(
                        """
                        UPDATE nodes
                        SET status = 'archived',
                            l0_status = ?,
                            l0_candidate_reason = NULL,
                            l0_pinned_event_id = NULL,
                            updated_at = ?
                        WHERE node_id = ?
                        """,
                        (new_l0, now, nid),
                    )
                    self._sync_node_fts(conn, nid)

                elif op_type == "merge_nodes":
                    self._execute_merge_nodes_in_tx(
                        conn,
                        keep_id=str(op["keep_id"]),
                        drop_id=str(op["drop_id"]),
                        merged_title=op.get("merged_title"),
                        merged_n1_full=op.get("merged_n1_full"),
                        merged_rationale=op.get("merged_rationale"),
                        add_triggers=op.get("add_triggers", []),
                        sources=op.get("sources", []),
                        texts_frozen=False,  # Human explicitly approved the merge payload
                        now=now,
                        allow_l0_merge=True,
                        exclude_conflict_id=conflict_id,
                    )

                elif op_type == "add_edge":
                    self._upsert_edge_in_tx(
                        conn,
                        src_id=str(op["src_id"]),
                        dst_id=str(op["dst_id"]),
                        relation_type=str(op["relation_type"]),
                        prior_weight=float(op.get("prior_weight", 0.35)),
                        trust_tier="U",
                        source_event_id=op.get("source_event_id"),
                        evidence_quote=op.get("evidence_quote"),
                        now=now,
                        force_reactivate=True,
                    )

                elif op_type == "deprecate_edge":
                    op_sources = op.get("sources", [])
                    conn.execute(
                        """
                        UPDATE edges
                        SET status = 'deprecated',
                            trust_tier = 'U',
                            source_event_id = COALESCE(?, source_event_id),
                            evidence_quote = COALESCE(NULLIF(?, ''), evidence_quote),
                            updated_at = ?
                        WHERE src_id = ? AND dst_id = ? AND relation_type = ?
                        """,
                        (
                            int(op_sources[0]["event_id"]) if op_sources else None,
                            op_sources[0].get("quote") if op_sources else None,
                            now,
                            str(op["src_id"]),
                            str(op["dst_id"]),
                            str(op["relation_type"]),
                        ),
                    )

                conn.execute(
                    """
                    UPDATE conflicts
                    SET status = 'resolved',
                        resolution_note = ?,
                        updated_at = ?
                    WHERE conflict_id = ?
                    """,
                    (note, now, conflict_id),
                )
                updated = conn.execute(
                    "SELECT * FROM conflicts WHERE conflict_id = ?", (conflict_id,)
                ).fetchone()
                assert updated is not None
                return _row_to_conflict(updated)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to resolve conflict {conflict_id!r}: {exc}") from exc

    # ------------------------------------------------------------------
    # Stage 2: Atomic Phase 4 L1 mutation engine (§6.2)
    # ------------------------------------------------------------------

    def apply_l1_mutations_atomic(
        self,
        *,
        sleep_run_id: int,
        batch_event_ids: Sequence[int],
        phase0_used_items: Sequence[Mapping[str, Any]] = (),
        add_nodes: Sequence[Mapping[str, Any]] = (),
        update_nodes: Sequence[Mapping[str, Any]] = (),
        supersede_nodes: Sequence[Mapping[str, Any]] = (),
        reconsider_rejected: Sequence[Mapping[str, Any]] = (),
        add_edges: Sequence[Mapping[str, Any]] = (),
        deprecate_edges: Sequence[Mapping[str, Any]] = (),
        archive_nodes: Sequence[Mapping[str, Any]] = (),
        propose_l0_candidates: Sequence[Mapping[str, Any]] = (),
        distinct_marks: Sequence[Mapping[str, Any]] = (),
        merge_nodes_ops: Sequence[Mapping[str, Any]] = (),
        compress_by_id: Mapping[str, Mapping[str, Any]] | None = None,
        conflicts: Sequence[ConflictCandidate] = (),
        run_forgetting: bool = False,
        forgetting_cfg: ForgettingConfig | None = None,
        series_created_node_ids: Sequence[str] = (),
        series_l1_changed_before: bool = False,
        ops_rejected_count: int = 0,
        report_extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute Phase 4 SQLite BEGIN IMMEDIATE commit keeping sleep_runs.status='running'."""
        cfg = forgetting_cfg or ForgettingConfig()
        compress_map = compress_by_id or {}
        now = _utc_now_iso()
        l1_changed = False
        draft_to_real: dict[str, str] = {}
        created_real_ids: list[str] = []
        archived_u_nodes: tuple[str, ...] = ()
        conflicts_added = 0

        try:
            with self.write_transaction() as conn:
                # 1. Assign canonical n_<12hex> IDs for all non-quarantined drafts
                for op in add_nodes:
                    did = str(op["draft_id"])
                    real_id = _new_node_id()
                    draft_to_real[did] = real_id
                    created_real_ids.append(real_id)

                def _remap(nid: str) -> str:
                    return draft_to_real.get(nid, nid)

                # 2. Phase 0: record_used_in_answer (BEFORE dedup & forgetting)
                by_turn_seq: dict[int, list[tuple[str, int]]] = defaultdict(list)
                for item in phase0_used_items:
                    by_turn_seq[int(item["event_seq"])].append(
                        (str(item["node_id"]), int(item["assistant_event_id"]))
                    )

                for orig_seq, pairs in sorted(by_turn_seq.items()):
                    online_rows = conn.execute(
                        """
                        SELECT DISTINCT node_id FROM node_activations
                        WHERE event_seq = ?
                          AND activation_kind IN ('expand_node', 'used_in_answer')
                        """,
                        (orig_seq,),
                    ).fetchall()
                    already_active = {str(r["node_id"]) for r in online_rows}
                    newly_recorded: set[str] = set()

                    for nid, asst_eid in pairs:
                        if nid in already_active or nid in newly_recorded:
                            continue
                        n_exists = conn.execute(
                            "SELECT 1 FROM nodes WHERE node_id = ? AND status = 'active'",
                            (nid,),
                        ).fetchone()
                        if n_exists is None:
                            continue
                        conn.execute(
                            """
                            INSERT INTO node_activations (
                                node_id, event_seq, event_id, activation_kind, created_at
                            ) VALUES (?, ?, ?, 'used_in_answer', ?)
                            """,
                            (nid, orig_seq, asst_eid, now),
                        )
                        conn.execute(
                            """
                            UPDATE nodes
                            SET activation_count = activation_count + 1,
                                last_activated_event_seq = COALESCE(
                                    MAX(last_activated_event_seq, ?),
                                    last_activated_event_seq,
                                    ?
                                ),
                                updated_at = ?
                            WHERE node_id = ?
                            """,
                            (orig_seq, orig_seq, now, nid),
                        )
                        newly_recorded.add(nid)
                        l1_changed = True

                    # Update symmetric edges.co_activation_count strictly when >= 1 end is newly recorded!
                    if newly_recorded:
                        pool = sorted(already_active | newly_recorded)
                        updated_edges: set[tuple[str, str, str]] = set()
                        for i in range(len(pool)):
                            for j in range(i + 1, len(pool)):
                                u, v = pool[i], pool[j]
                                if u not in newly_recorded and v not in newly_recorded:
                                    continue
                                edge_rows = conn.execute(
                                    """
                                    SELECT src_id, dst_id, relation_type, last_co_activated_seq
                                    FROM edges
                                    WHERE status = 'active'
                                      AND ((src_id = ? AND dst_id = ?) OR (src_id = ? AND dst_id = ?))
                                    """,
                                    (u, v, v, u),
                                ).fetchall()
                                for er in edge_rows:
                                    ek = (str(er["src_id"]), str(er["dst_id"]), str(er["relation_type"]))
                                    if ek in updated_edges:
                                        continue
                                    updated_edges.add(ek)
                                    new_co_seq = _null_safe_max(
                                        er["last_co_activated_seq"], orig_seq
                                    )
                                    conn.execute(
                                        """
                                        UPDATE edges
                                        SET co_activation_count = co_activation_count + 1,
                                            last_co_activated_seq = ?,
                                            updated_at = ?
                                        WHERE src_id = ? AND dst_id = ? AND relation_type = ?
                                        """,
                                        (new_co_seq, now, ek[0], ek[1], ek[2]),
                                    )

                touched_fts_nodes: set[str] = set()

                # 3. Phase 1: add_nodes (joined with CompressResult; created_event_seq = max(sources))
                for op in add_nodes:
                    did = str(op["draft_id"])
                    real_id = draft_to_real[did]
                    comp = compress_map.get(did)
                    if comp is None:
                        raise StorageError(f"Missing Phase 3 CompressResult for draft_id={did!r}")
                    extra_json = _canonical_json(dict(comp.get("extra_levels") or {}))
                    created_seq = int(op["created_event_seq"])
                    conn.execute(
                        """
                        INSERT INTO nodes (
                            node_id, node_type, title, beacon, n2_summary, n1_full,
                            extra_levels_json, compression_profile, rationale,
                            trust_tier, epistemic_status, status, merged_into_node_id,
                            l0_status, l0_candidate_reason, l0_pinned_event_id,
                            is_eviction_protected, cluster_id, activation_count,
                            decay_score, created_event_seq, last_activated_event_seq,
                            sleep_cycles_survived, created_at, updated_at
                        ) VALUES (
                            ?, ?, ?, ?, ?, ?,
                            ?, ?, ?,
                            ?, ?, 'active', NULL,
                            ?, ?, NULL,
                            0, ?, 0,
                            1.0, ?, ?,
                            0, ?, ?
                        )
                        """,
                        (
                            real_id,
                            op["node_type"],
                            op["title"],
                            comp["beacon"],
                            comp["n2_summary"],
                            op["n1_full"],
                            extra_json,
                            comp.get("compression_profile", "default_k3"),
                            op.get("rationale"),
                            op["trust_tier"],
                            op.get("epistemic_status", "confirmed"),
                            op.get("l0_status", "none"),
                            op.get("l0_candidate_reason"),
                            op.get("cluster_id"),
                            created_seq,
                            created_seq,
                            now,
                            now,
                        ),
                    )
                    for src in op["sources"]:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO node_sources (
                                node_id, event_id, evidence_quote, added_at
                            ) VALUES (?, ?, ?, ?)
                            """,
                            (real_id, int(src["event_id"]), src.get("quote"), now),
                        )
                    for trig_phrase in op["triggers"]:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO triggers (
                                node_id, raw_phrase, normalized_phrase, lemmatized_phrase,
                                trigger_kind, weight, created_at
                            ) VALUES (?, ?, ?, ?, 'alias', 1.0, ?)
                            """,
                            (
                                real_id,
                                trig_phrase,
                                self._analyzer.normalize_phrase(trig_phrase),
                                self._analyzer.lemmatize_phrase(trig_phrase),
                                now,
                            ),
                        )
                    touched_fts_nodes.add(real_id)
                    l1_changed = True

                # 4. Phase 1: update_nodes
                for op in update_nodes:
                    nid = str(op["node_id"])
                    conn.execute(
                        """
                        UPDATE nodes
                        SET title = COALESCE(?, title),
                            n1_full = COALESCE(?, n1_full),
                            rationale = COALESCE(?, rationale),
                            epistemic_status = COALESCE(?, epistemic_status),
                            cluster_id = COALESCE(?, cluster_id),
                            trust_tier = ?,
                            updated_at = ?
                        WHERE node_id = ?
                        """,
                        (
                            op.get("title"),
                            op.get("n1_full"),
                            op.get("rationale"),
                            op.get("epistemic_status"),
                            op.get("cluster_id"),
                            op["new_trust_tier"],
                            now,
                            nid,
                        ),
                    )
                    for trig_phrase in op.get("add_triggers", []):
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO triggers (
                                node_id, raw_phrase, normalized_phrase, lemmatized_phrase,
                                trigger_kind, weight, created_at
                            ) VALUES (?, ?, ?, ?, 'alias', 1.0, ?)
                            """,
                            (
                                nid,
                                trig_phrase,
                                self._analyzer.normalize_phrase(trig_phrase),
                                self._analyzer.lemmatize_phrase(trig_phrase),
                                now,
                            ),
                        )
                    for src in op.get("sources", []):
                        conn.execute(
                            """
                            INSERT INTO node_sources (node_id, event_id, evidence_quote, added_at)
                            VALUES (?, ?, ?, ?)
                            ON CONFLICT(node_id, event_id) DO UPDATE SET
                                evidence_quote = COALESCE(NULLIF(node_sources.evidence_quote, ''), excluded.evidence_quote)
                            """,
                            (nid, int(src["event_id"]), src.get("quote"), now),
                        )
                    touched_fts_nodes.add(nid)
                    l1_changed = True

                # 5. Phase 1: supersede_nodes & reconsider_rejected
                for op_kind, ops_seq in (
                    ("supersede_node", supersede_nodes),
                    ("reconsider_rejected", reconsider_rejected),
                ):
                    for op in ops_seq:
                        old_id = str(
                            op["old_node_id"]
                            if op_kind == "supersede_node"
                            else op["old_rejected_node_id"]
                        )
                        new_id = _remap(str(op["new_node_draft_id"]))
                        old_row = conn.execute(
                            "SELECT l0_status FROM nodes WHERE node_id = ?", (old_id,)
                        ).fetchone()
                        assert old_row is not None
                        new_old_l0 = "dismissed" if old_row["l0_status"] == "dismissed" else "none"
                        new_old_status = (
                            "archived" if op_kind == "supersede_node" else "reconsidered"
                        )
                        conn.execute(
                            """
                            UPDATE nodes
                            SET status = ?,
                                epistemic_status = 'superseded',
                                l0_status = ?,
                                l0_candidate_reason = NULL,
                                l0_pinned_event_id = NULL,
                                updated_at = ?
                            WHERE node_id = ?
                            """,
                            (new_old_status, new_old_l0, now, old_id),
                        )
                        op_sources = op.get("sources", [])
                        self._upsert_edge_in_tx(
                            conn,
                            src_id=new_id,
                            dst_id=old_id,
                            relation_type="supersedes",
                            prior_weight=0.5,
                            trust_tier=op["effective_op_tier"],
                            source_event_id=int(op_sources[0]["event_id"]) if op_sources else None,
                            evidence_quote=op_sources[0].get("quote") if op_sources else None,
                            now=now,
                        )
                        touched_fts_nodes.add(old_id)
                        l1_changed = True

                # 6. Phase 1: add_edges (deterministic upsert)
                for op in add_edges:
                    if self._upsert_edge_in_tx(
                        conn,
                        src_id=_remap(str(op["src_id"])),
                        dst_id=_remap(str(op["dst_id"])),
                        relation_type=str(op["relation_type"]),
                        prior_weight=float(op["prior_weight"]),
                        trust_tier=str(op["trust_tier"]),
                        source_event_id=op.get("source_event_id"),
                        evidence_quote=op.get("evidence_quote"),
                        now=now,
                    ):
                        l1_changed = True

                # 7. Phase 1: deprecate_edges (monotonic trust_tier)
                for op in deprecate_edges:
                    op_sources = op.get("sources", [])
                    conn.execute(
                        """
                        UPDATE edges
                        SET status = 'deprecated',
                            trust_tier = ?,
                            source_event_id = COALESCE(?, source_event_id),
                            evidence_quote = COALESCE(NULLIF(?, ''), evidence_quote),
                            updated_at = ?
                        WHERE src_id = ? AND dst_id = ? AND relation_type = ?
                        """,
                        (
                            op["new_trust_tier"],
                            int(op_sources[0]["event_id"]) if op_sources else None,
                            op_sources[0].get("quote") if op_sources else None,
                            now,
                            str(op["src_id"]),
                            str(op["dst_id"]),
                            str(op["relation_type"]),
                        ),
                    )
                    l1_changed = True

                # 8. Phase 1: archive_nodes (LLM-initiated)
                for op in archive_nodes:
                    nid = str(op["node_id"])
                    row = conn.execute(
                        "SELECT l0_status FROM nodes WHERE node_id = ?", (nid,)
                    ).fetchone()
                    assert row is not None
                    new_l0 = "dismissed" if row["l0_status"] == "dismissed" else "none"
                    conn.execute(
                        """
                        UPDATE nodes
                        SET status = 'archived',
                            l0_status = ?,
                            l0_candidate_reason = NULL,
                            l0_pinned_event_id = NULL,
                            updated_at = ?
                        WHERE node_id = ?
                        """,
                        (new_l0, now, nid),
                    )
                    touched_fts_nodes.add(nid)
                    l1_changed = True

                # 9. Phase 1: propose_l0_candidates
                for op in propose_l0_candidates:
                    nid = _remap(str(op["node_id"]))
                    row = conn.execute(
                        "SELECT status, l0_status FROM nodes WHERE node_id = ?", (nid,)
                    ).fetchone()
                    if row is not None and row["status"] == "active" and row["l0_status"] == "none":
                        conn.execute(
                            """
                            UPDATE nodes
                            SET l0_status = 'candidate',
                                l0_candidate_reason = ?,
                                updated_at = ?
                            WHERE node_id = ?
                            """,
                            (op["reason"], now, nid),
                        )
                        l1_changed = True

                # 10. Phase 2: distinct_marks -> merge_nodes (strict order!)
                for dm in distinct_marks:
                    cur_dm = conn.execute(
                        """
                        INSERT OR IGNORE INTO distinct_pairs (node_a, node_b, reason, created_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (dm["node_a"], dm["node_b"], dm["reason"], now),
                    )
                    if cur_dm.rowcount > 0:
                        l1_changed = True

                merged_into_raw: dict[str, str] = {}
                for m_op in merge_nodes_ops:
                    keep_id = str(m_op["keep_id"])
                    drop_id = str(m_op["drop_id"])
                    self._execute_merge_nodes_in_tx(
                        conn,
                        keep_id=keep_id,
                        drop_id=drop_id,
                        merged_title=m_op.get("merged_title"),
                        merged_n1_full=m_op.get("merged_n1_full"),
                        merged_rationale=m_op.get("merged_rationale"),
                        add_triggers=m_op.get("add_triggers", []),
                        sources=m_op.get("sources", []),
                        texts_frozen=bool(m_op.get("texts_frozen", False)),
                        now=now,
                        allow_l0_merge=False,
                    )
                    merged_into_raw[drop_id] = keep_id
                    touched_fts_nodes.discard(drop_id)
                    touched_fts_nodes.add(keep_id)
                    l1_changed = True

                # Resolve chained merges (e.g. n_c -> n_b -> n_a) to their final keep_id
                merged_into: dict[str, str] = {}
                for d_id in merged_into_raw:
                    cur_nid = d_id
                    seen_chain: set[str] = {cur_nid}
                    while cur_nid in merged_into_raw:
                        nxt = merged_into_raw[cur_nid]
                        if nxt in seen_chain:
                            break
                        seen_chain.add(nxt)
                        cur_nid = nxt
                    merged_into[d_id] = cur_nid

                # 11. Phase 3: apply CompressResult to updated / merged / recompressed existing nodes
                for cid_key, comp in compress_map.items():
                    if cid_key in draft_to_real:
                        continue  # Already inserted with CompressResult in step 3
                    extra_json = _canonical_json(dict(comp.get("extra_levels") or {}))
                    comp_profile = comp.get("compression_profile", "default_k3")
                    cur = conn.execute(
                        """
                        UPDATE nodes
                        SET n2_summary = ?,
                            beacon = ?,
                            extra_levels_json = ?,
                            compression_profile = ?,
                            updated_at = ?
                        WHERE node_id = ?
                          AND status = 'active'
                          AND (
                              n2_summary IS NOT ?
                              OR beacon IS NOT ?
                              OR extra_levels_json IS NOT ?
                              OR compression_profile IS NOT ?
                          )
                        """,
                        (
                            comp["n2_summary"],
                            comp["beacon"],
                            extra_json,
                            comp_profile,
                            now,
                            cid_key,
                            comp["n2_summary"],
                            comp["beacon"],
                            extra_json,
                            comp_profile,
                        ),
                    )
                    if cur.rowcount > 0:
                        touched_fts_nodes.add(cid_key)
                        l1_changed = True

                # 12. Record conflicts (remapping non-quarantined draft_ids in dependent_edges,
                #     and auto-closing conflicts targeting any node_a_id / node_b_id merged in step 10)
                for conf in conflicts:
                    payload_copy = json.loads(json.dumps(conf.proposed_payload))
                    for dep_e in payload_copy.get("dependent_edges", []):
                        dep_e["src_id"] = _remap(str(dep_e["src_id"]))
                        dep_e["dst_id"] = _remap(str(dep_e["dst_id"]))
                    merged_target: str | None = None
                    if conf.node_a_id in merged_into:
                        merged_target = merged_into[conf.node_a_id]
                    elif conf.node_b_id is not None and conf.node_b_id in merged_into:
                        merged_target = merged_into[conf.node_b_id]
                    conf_status = "resolved" if merged_target is not None else "open"
                    res_note = (
                        f"auto_closed:merged_into:{merged_target}"
                        if merged_target is not None
                        else None
                    )
                    cur_c = conn.execute(
                        """
                        INSERT OR IGNORE INTO conflicts (
                            conflict_id, node_a_id, node_b_id, source_event_id,
                            conflict_type, fingerprint, status, description,
                            proposed_payload_json, resolution_note, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            _new_conflict_id(),
                            conf.node_a_id,
                            conf.node_b_id,
                            conf.source_event_id,
                            conf.conflict_type,
                            conf.fingerprint,
                            conf_status,
                            conf.description,
                            _canonical_json(payload_copy),
                            res_note,
                            now,
                            now,
                        ),
                    )
                    if cur_c.rowcount > 0:
                        conflicts_added += 1
                        l1_changed = True

                # Sync touched nodes in nodes_fts before forgetting
                for nid in sorted(touched_fts_nodes):
                    self._sync_node_fts(conn, nid)

                # 13. Mark strictly batch_event_ids as processed (3-column allowlist!)
                events_marked = 0
                if batch_event_ids:
                    ph = ",".join("?" for _ in batch_event_ids)
                    cur_ev = conn.execute(
                        f"""
                        UPDATE events
                        SET sleep_status = 'processed',
                            sleep_run_id = ?,
                            processed_at = ?
                        WHERE id IN ({ph})
                          AND sleep_status = 'pending'
                        """,
                        [sleep_run_id, now, *batch_event_ids],
                    )
                    events_marked = int(cur_ev.rowcount)

                # 14. Deterministic Forgetting (Model 3) & sleep_cycles_survived saturation
                if run_forgetting:
                    seq_row = conn.execute(
                        "SELECT value FROM kv_state WHERE key = 'event_seq'"
                    ).fetchone()
                    s_now = int(seq_row["value"]) if seq_row is not None else 0
                    active_nodes = [
                        _row_to_node(r)
                        for r in conn.execute("SELECT * FROM nodes WHERE status = 'active'").fetchall()
                    ]
                    active_edges = [
                        _row_to_edge(r)
                        for r in conn.execute("SELECT * FROM edges WHERE status = 'active'").fetchall()
                    ]
                    acts_by_node: dict[str, list[NodeActivation]] = defaultdict(list)
                    for ar in conn.execute("SELECT * FROM node_activations").fetchall():
                        act = _row_to_node_activation(ar)
                        acts_by_node[act.node_id].append(act)

                    fgt_report = evaluate_forgetting(
                        active_nodes,
                        active_edges,
                        acts_by_node,
                        s_now=s_now,
                        cfg=cfg,
                    )
                    archived_u_nodes = fgt_report.evicted_u_node_ids

                    for evict_id in fgt_report.evicted_node_ids:
                        erow = conn.execute(
                            "SELECT l0_status FROM nodes WHERE node_id = ?", (evict_id,)
                        ).fetchone()
                        if erow is None:
                            continue
                        new_l0 = "dismissed" if erow["l0_status"] == "dismissed" else "none"
                        conn.execute(
                            """
                            UPDATE nodes
                            SET status = 'archived',
                                l0_status = ?,
                                l0_candidate_reason = NULL,
                                updated_at = ?
                            WHERE node_id = ?
                            """,
                            (new_l0, now, evict_id),
                        )
                        self._sync_node_fts(conn, evict_id)
                        l1_changed = True

                    # Update freshness_mult cache without touching updated_at
                    conn.executemany(
                        "UPDATE nodes SET decay_score = ? WHERE node_id = ?",
                        [
                            (score, nid)
                            for nid, score in fgt_report.freshness_by_node.items()
                            if nid not in fgt_report.evicted_node_ids
                        ],
                    )

                    # Saturate sleep_cycles_survived ONCE on final batch ONLY if series changed L1
                    # and strictly for nodes NOT created during this series!
                    if l1_changed or series_l1_changed_before:
                        all_series_created = set(series_created_node_ids) | set(created_real_ids)
                        if all_series_created:
                            ph_sc = ",".join("?" for _ in all_series_created)
                            cur_sat = conn.execute(
                                f"""
                                UPDATE nodes
                                SET sleep_cycles_survived = sleep_cycles_survived + 1
                                WHERE status = 'active'
                                  AND sleep_cycles_survived < ?
                                  AND node_id NOT IN ({ph_sc})
                                """,
                                [cfg.min_sleep_cycles, *sorted(all_series_created)],
                            )
                        else:
                            cur_sat = conn.execute(
                                """
                                UPDATE nodes
                                SET sleep_cycles_survived = sleep_cycles_survived + 1
                                WHERE status = 'active'
                                  AND sleep_cycles_survived < ?
                                """,
                                (cfg.min_sleep_cycles,),
                            )
                        if cur_sat.rowcount > 0:
                            l1_changed = True

                # 15. Increment kv_state.sleep_cycle_count only if L1 changed
                cyc_row = conn.execute(
                    "SELECT value FROM kv_state WHERE key = 'sleep_cycle_count'"
                ).fetchone()
                pre_sleep_cycle_count = int(cyc_row["value"]) if cyc_row is not None else 0
                if l1_changed:
                    conn.execute(
                        "UPDATE kv_state SET value = ?, updated_at = ? WHERE key = 'sleep_cycle_count'",
                        (str(pre_sleep_cycle_count + 1), now),
                    )

                # 16. Atomically mark report_json["l1_committed"] = True while status stays 'running'!
                sr_row = conn.execute(
                    "SELECT report_json FROM sleep_runs WHERE sleep_run_id = ?",
                    (sleep_run_id,),
                ).fetchone()
                if sr_row is None:
                    raise EntityNotFoundError(f"sleep_run {sleep_run_id} not found")
                existing_report = json.loads(sr_row["report_json"]) if sr_row["report_json"] else {}
                if not isinstance(existing_report, dict):
                    existing_report = {}
                existing_report.setdefault("pre_sleep_cycle_count", pre_sleep_cycle_count)
                existing_report.update(
                    {
                        "l1_committed": True,
                        "l1_changed": l1_changed,
                        "batch_event_ids": list(batch_event_ids),
                        "conflicts_added": conflicts_added,
                        "archived_u_nodes": list(archived_u_nodes),
                        "created_node_ids": created_real_ids,
                    }
                )
                if report_extra:
                    existing_report.update(report_extra)

                ops_applied = (
                    len(phase0_used_items)
                    + len(add_nodes)
                    + len(update_nodes)
                    + len(supersede_nodes)
                    + len(reconsider_rejected)
                    + len(add_edges)
                    + len(deprecate_edges)
                    + len(archive_nodes)
                    + len(propose_l0_candidates)
                    + len(distinct_marks)
                    + len(merge_nodes_ops)
                )
                conn.execute(
                    """
                    UPDATE sleep_runs
                    SET events_processed_count = ?,
                        ops_applied_count = ?,
                        ops_rejected_count = ?,
                        report_json = ?
                    WHERE sleep_run_id = ?
                    """,
                    (
                        events_marked,
                        ops_applied,
                        int(ops_rejected_count),
                        _canonical_json(existing_report),
                        sleep_run_id,
                    ),
                )

                return {
                    "l1_changed": l1_changed,
                    "events_marked": events_marked,
                    "created_node_ids": created_real_ids,
                    "draft_to_real": draft_to_real,
                    "conflicts_added": conflicts_added,
                    "archived_u_nodes": list(archived_u_nodes),
                }
        except sqlite3.Error as exc:
            raise StorageError(f"Phase 4 atomic commit failed: {exc}") from exc
