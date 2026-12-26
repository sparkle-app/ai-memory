"""SQLite storage adapter (Stage 1 base StoragePort: L0/L1/L2, FTS5, RO URI, kv_state)."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_memory.config import (
    RUNTIME_INT_SETTING_MINS,
    MemoryConfig,
    validate_runtime_setting,
)
from ai_memory.core.models import (
    ROLE_TO_TRUST_TIER,
    ActivationKind,
    Edge,
    Event,
    FtsNodeRow,
    Node,
    NodeCreateInput,
    NodeSource,
    NodeWithNeighbors,
    PendingEventHit,
    Role,
    RuntimeSettings,
    SessionRecord,
    SleepStatus,
    Trigger,
)
from ai_memory.core.ports import TextAnalyzer
from ai_memory.errors import (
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

    def set_runtime_setting(self, key: str, value: int | str) -> int | str:
        """Validate and persist a runtime setting under kv_state('setting.<key>')."""
        validated = validate_runtime_setting(key, value)
        self.set_kv(f"setting.{key}", str(validated))
        return validated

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
