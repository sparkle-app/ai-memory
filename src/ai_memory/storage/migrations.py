"""SQLite schema DDL (v1) and idempotent PRAGMA user_version migrations."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

from ai_memory.errors import StorageError, UnsupportedSchemaVersionError

CURRENT_SCHEMA_VERSION = 1

# Exact DDL v1 statements from docs/ARCHITECTURE.md §2.3.
# Stored as an explicit ordered tuple so apply_migrations executes every
# statement inside a single atomic BEGIN IMMEDIATE transaction (avoiding
# sqlite3.Connection.executescript's implicit auto-commit).
DDL_V1_STATEMENTS: tuple[str, ...] = (
    # 0. System state
    """
    CREATE TABLE kv_state (
        key        TEXT PRIMARY KEY,
        value      TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    # 1. Sleep runs audit log (monotonic, never deleted)
    """
    CREATE TABLE sleep_runs (
        sleep_run_id           INTEGER PRIMARY KEY AUTOINCREMENT,
        started_at             TEXT NOT NULL,
        finished_at            TEXT,
        status                 TEXT NOT NULL
            CHECK (status IN ('running', 'committed', 'no_op', 'failed', 'rolled_back')),
        events_processed_count INTEGER NOT NULL DEFAULT 0 CHECK (events_processed_count >= 0),
        ops_applied_count      INTEGER NOT NULL DEFAULT 0 CHECK (ops_applied_count >= 0),
        ops_rejected_count     INTEGER NOT NULL DEFAULT 0 CHECK (ops_rejected_count >= 0),
        pre_snapshot_ref       TEXT,
        post_snapshot_ref      TEXT UNIQUE,
        report_json            TEXT,
        error_message          TEXT
    )
    """,
    # 2. L2 — immutable event log
    """
    CREATE TABLE sessions (
        session_id    TEXT PRIMARY KEY,
        title         TEXT,
        source        TEXT NOT NULL DEFAULT 'cli_chat',
        created_at    TEXT NOT NULL,
        updated_at    TEXT NOT NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}'
            CHECK (json_valid(metadata_json) AND json_type(metadata_json) = 'object')
    )
    """,
    """
    CREATE TABLE events (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id       TEXT NOT NULL REFERENCES sessions(session_id),
        event_seq        INTEGER NOT NULL CHECK (event_seq >= 0),
        role             TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool', 'system')),
        trust_tier       TEXT NOT NULL CHECK (trust_tier IN ('U', 'T', 'A')),
        content          TEXT NOT NULL,
        tool_name        TEXT,
        tool_call_id     TEXT,
        source           TEXT NOT NULL,
        external_id      TEXT,
        content_hash     TEXT NOT NULL,
        sleep_status     TEXT NOT NULL DEFAULT 'pending'
            CHECK (sleep_status IN ('pending', 'processed', 'skipped')),
        sleep_run_id     INTEGER REFERENCES sleep_runs(sleep_run_id),
        processed_at     TEXT,
        created_at       TEXT NOT NULL,
        metadata_json    TEXT NOT NULL DEFAULT '{}'
            CHECK (json_valid(metadata_json) AND json_type(metadata_json) = 'object'),
        CHECK (
            (role = 'user'      AND trust_tier = 'U') OR
            (role = 'tool'      AND trust_tier = 'T') OR
            (role = 'assistant' AND trust_tier = 'A') OR
            (role = 'system'    AND trust_tier = 'U' AND sleep_status = 'skipped')
        )
    )
    """,
    """
    CREATE UNIQUE INDEX idx_events_source_external_id
        ON events(source, external_id)
        WHERE external_id IS NOT NULL
    """,
    """
    CREATE INDEX idx_events_sleep_queue
        ON events(sleep_status, id)
        WHERE sleep_status = 'pending'
    """,
    """
    CREATE INDEX idx_events_sleep_run
        ON events(sleep_run_id)
        WHERE sleep_run_id IS NOT NULL
    """,
    """
    CREATE INDEX idx_events_session_seq
        ON events(session_id, id)
    """,
    """
    CREATE INDEX idx_events_content_hash
        ON events(content_hash)
    """,
    """
    CREATE VIRTUAL TABLE events_fts USING fts5(
        body_fts_norm,
        tokenize='unicode61 remove_diacritics 2'
    )
    """,
    """
    CREATE TRIGGER trg_events_no_delete BEFORE DELETE ON events BEGIN
        SELECT RAISE(ABORT, 'L2 events table is append-only: DELETE is forbidden');
    END
    """,
    """
    CREATE TRIGGER trg_events_immutable_fields
    BEFORE UPDATE OF
        id, session_id, event_seq, role, trust_tier, content,
        tool_name, tool_call_id, source, external_id, content_hash,
        created_at, metadata_json
    ON events
    BEGIN
        SELECT RAISE(ABORT, 'L2 event payload is immutable: only sleep_status, sleep_run_id, processed_at may change');
    END
    """,
    # 3. L1 / L0 — active knowledge graph
    """
    CREATE TABLE nodes (
        id                        INTEGER PRIMARY KEY AUTOINCREMENT,
        node_id                   TEXT NOT NULL UNIQUE,
        node_type                 TEXT NOT NULL
            CHECK (node_type IN ('entity', 'fact', 'decision', 'preference', 'rejected_option', 'procedure')),
        title                     TEXT NOT NULL CHECK (length(trim(title)) > 0),
        beacon                    TEXT NOT NULL CHECK (length(trim(beacon)) > 0),
        n2_summary                TEXT NOT NULL CHECK (length(trim(n2_summary)) > 0),
        n1_full                   TEXT NOT NULL CHECK (length(trim(n1_full)) > 0),
        extra_levels_json         TEXT NOT NULL DEFAULT '{}'
            CHECK (json_valid(extra_levels_json) AND json_type(extra_levels_json) = 'object'),
        compression_profile       TEXT NOT NULL DEFAULT 'default_k3'
            CHECK (length(trim(compression_profile)) > 0),
        rationale                 TEXT,
        trust_tier                TEXT NOT NULL CHECK (trust_tier IN ('U', 'T', 'A')),
        epistemic_status          TEXT NOT NULL DEFAULT 'confirmed'
            CHECK (epistemic_status IN ('confirmed', 'hypothesis', 'contested', 'superseded')),
        status                    TEXT NOT NULL DEFAULT 'active'
            CHECK (status IN ('active', 'archived', 'merged', 'reconsidered')),
        merged_into_node_id       TEXT REFERENCES nodes(node_id),
        l0_status                 TEXT NOT NULL DEFAULT 'none'
            CHECK (l0_status IN ('none', 'candidate', 'pinned', 'dismissed')),
        l0_candidate_reason       TEXT,
        l0_pinned_event_id        INTEGER REFERENCES events(id),
        is_eviction_protected     INTEGER NOT NULL DEFAULT 0 CHECK (is_eviction_protected IN (0, 1)),
        cluster_id                TEXT,
        activation_count          INTEGER NOT NULL DEFAULT 0 CHECK (activation_count >= 0),
        decay_score               REAL NOT NULL DEFAULT 1.0,
        created_event_seq         INTEGER NOT NULL CHECK (created_event_seq >= 0),
        last_activated_event_seq  INTEGER NOT NULL CHECK (last_activated_event_seq >= 0),
        sleep_cycles_survived     INTEGER NOT NULL DEFAULT 0 CHECK (sleep_cycles_survived >= 0),
        created_at                TEXT NOT NULL,
        updated_at                TEXT NOT NULL,
        CHECK (
            node_type != 'rejected_option' OR
            (rationale IS NOT NULL AND length(trim(rationale)) > 0)
        ),
        CHECK (merged_into_node_id IS NULL OR merged_into_node_id != node_id),
        CHECK (
            (status = 'merged' AND merged_into_node_id IS NOT NULL) OR
            (status != 'merged' AND merged_into_node_id IS NULL)
        ),
        CHECK (l0_status != 'pinned' OR l0_pinned_event_id IS NOT NULL),
        CHECK (status = 'active' OR l0_status NOT IN ('pinned', 'candidate'))
    )
    """,
    """
    CREATE TRIGGER trg_nodes_l0_pin_insert
    BEFORE INSERT ON nodes
    WHEN new.l0_status = 'pinned'
    BEGIN
        SELECT CASE
            WHEN new.l0_pinned_event_id IS NULL
              OR NOT EXISTS (
                  SELECT 1 FROM events
                  WHERE id = new.l0_pinned_event_id
                    AND role = 'user'
                    AND trust_tier = 'U'
              )
            THEN RAISE(ABORT, 'l0_status=pinned requires l0_pinned_event_id referencing a user (U) event in L2')
        END;
    END
    """,
    """
    CREATE TRIGGER trg_nodes_l0_pin_update
    BEFORE UPDATE OF l0_status, l0_pinned_event_id ON nodes
    WHEN new.l0_status = 'pinned'
    BEGIN
        SELECT CASE
            WHEN new.l0_pinned_event_id IS NULL
              OR NOT EXISTS (
                  SELECT 1 FROM events
                  WHERE id = new.l0_pinned_event_id
                    AND role = 'user'
                    AND trust_tier = 'U'
              )
            THEN RAISE(ABORT, 'l0_status=pinned requires l0_pinned_event_id referencing a user (U) event in L2')
        END;
    END
    """,
    """
    CREATE INDEX idx_nodes_active_l0
        ON nodes(status, l0_status)
    """,
    """
    CREATE INDEX idx_nodes_cluster_active
        ON nodes(cluster_id, status)
        WHERE status = 'active'
    """,
    """
    CREATE INDEX idx_nodes_type_status
        ON nodes(node_type, status)
    """,
    """
    CREATE VIRTUAL TABLE nodes_fts USING fts5(
        node_id UNINDEXED,
        fts_title,
        fts_triggers,
        fts_summary,
        fts_body,
        tokenize='unicode61 remove_diacritics 2'
    )
    """,
    """
    CREATE TABLE node_sources (
        node_id        TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
        event_id       INTEGER NOT NULL REFERENCES events(id),
        evidence_quote TEXT,
        added_at       TEXT NOT NULL,
        PRIMARY KEY (node_id, event_id)
    )
    """,
    """
    CREATE INDEX idx_node_sources_event
        ON node_sources(event_id)
    """,
    """
    CREATE TABLE triggers (
        trigger_id        INTEGER PRIMARY KEY AUTOINCREMENT,
        node_id           TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
        raw_phrase        TEXT NOT NULL CHECK (length(trim(raw_phrase)) > 0),
        normalized_phrase TEXT NOT NULL CHECK (length(trim(normalized_phrase)) > 0),
        lemmatized_phrase TEXT NOT NULL CHECK (length(trim(lemmatized_phrase)) > 0),
        trigger_kind      TEXT NOT NULL DEFAULT 'alias'
            CHECK (trigger_kind IN ('canonical', 'alias', 'synonym', 'keyword')),
        weight            REAL NOT NULL DEFAULT 1.0 CHECK (weight > 0.0 AND weight <= 2.0),
        created_at        TEXT NOT NULL,
        UNIQUE (node_id, normalized_phrase)
    )
    """,
    """
    CREATE INDEX idx_triggers_norm
        ON triggers(normalized_phrase)
    """,
    """
    CREATE TABLE edges (
        src_id                    TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
        dst_id                    TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
        relation_type             TEXT NOT NULL
            CHECK (relation_type IN (
                'relates_to', 'depends_on', 'part_of',
                'contradicts', 'supersedes', 'caused_by', 'rejected_alternative'
            )),
        prior_weight              REAL NOT NULL DEFAULT 0.35
            CHECK (prior_weight >= 0.0 AND prior_weight <= 1.0),
        co_activation_count       INTEGER NOT NULL DEFAULT 0 CHECK (co_activation_count >= 0),
        transition_count          INTEGER NOT NULL DEFAULT 0 CHECK (transition_count >= 0),
        trust_tier                TEXT NOT NULL CHECK (trust_tier IN ('U', 'T', 'A')),
        source_event_id           INTEGER REFERENCES events(id),
        evidence_quote            TEXT,
        status                    TEXT NOT NULL DEFAULT 'active'
            CHECK (status IN ('active', 'deprecated')),
        last_co_activated_seq     INTEGER,
        created_at                TEXT NOT NULL,
        updated_at                TEXT NOT NULL,
        PRIMARY KEY (src_id, dst_id, relation_type),
        CHECK (src_id != dst_id)
    )
    """,
    """
    CREATE INDEX idx_edges_dst_active
        ON edges(dst_id, status)
    """,
    """
    CREATE INDEX idx_edges_src_active
        ON edges(src_id, status)
    """,
    """
    CREATE TABLE distinct_pairs (
        node_a     TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
        node_b     TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
        reason     TEXT NOT NULL CHECK (length(trim(reason)) > 0),
        created_at TEXT NOT NULL,
        PRIMARY KEY (node_a, node_b),
        CHECK (node_a < node_b)
    )
    """,
    """
    CREATE TABLE node_activations (
        activation_id   INTEGER PRIMARY KEY AUTOINCREMENT,
        node_id         TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
        event_seq       INTEGER NOT NULL CHECK (event_seq >= 0),
        event_id        INTEGER REFERENCES events(id),
        activation_kind TEXT NOT NULL
            CHECK (activation_kind IN ('expand_node', 'used_in_answer', 'sleep_created', 'user_pinned', 'manual_restore')),
        created_at      TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX idx_node_activations_node_seq
        ON node_activations(node_id, event_seq DESC)
    """,
    """
    CREATE TABLE conflicts (
        conflict_id           TEXT PRIMARY KEY,
        node_a_id             TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
        node_b_id             TEXT REFERENCES nodes(node_id) ON DELETE CASCADE,
        source_event_id       INTEGER REFERENCES events(id),
        conflict_type         TEXT NOT NULL
            CHECK (conflict_type IN ('contradiction', 'blocked_by_trust', 'ambiguous_merge')),
        fingerprint           TEXT NOT NULL UNIQUE,
        status                TEXT NOT NULL DEFAULT 'open'
            CHECK (status IN ('open', 'resolved', 'dismissed')),
        description           TEXT NOT NULL,
        proposed_payload_json TEXT,
        resolution_note       TEXT,
        created_at            TEXT NOT NULL,
        updated_at            TEXT NOT NULL,
        CHECK (node_b_id IS NULL OR node_a_id != node_b_id)
    )
    """,
    """
    CREATE INDEX idx_conflicts_status_type
        ON conflicts(status, conflict_type)
    """,
)

REQUIRED_TABLES: frozenset[str] = frozenset(
    {
        "kv_state",
        "sleep_runs",
        "sessions",
        "events",
        "events_fts",
        "nodes",
        "nodes_fts",
        "node_sources",
        "triggers",
        "edges",
        "distinct_pairs",
        "node_activations",
        "conflicts",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def get_schema_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("PRAGMA user_version").fetchone()
    return int(row[0]) if row is not None else 0


def apply_migrations(
    conn: sqlite3.Connection,
    *,
    db_path: Path | None = None,
) -> int:
    """Apply idempotent schema migrations up to CURRENT_SCHEMA_VERSION.

    Requires `conn` opened with `isolation_level=None` (explicit transactions)
    and `PRAGMA foreign_keys = ON`.
    """
    version = get_schema_version(conn)
    if version == CURRENT_SCHEMA_VERSION:
        return version
    if version > CURRENT_SCHEMA_VERSION:
        raise UnsupportedSchemaVersionError(version, CURRENT_SCHEMA_VERSION)

    if version == 0:
        now = _utc_now_iso()
        profile_id = str(uuid.uuid4())
        conn.execute("BEGIN IMMEDIATE")
        try:
            # Re-check inside lock to remain idempotent under concurrent init.
            current = get_schema_version(conn)
            if current == CURRENT_SCHEMA_VERSION:
                conn.execute("ROLLBACK")
                return current
            if current > CURRENT_SCHEMA_VERSION:
                conn.execute("ROLLBACK")
                raise UnsupportedSchemaVersionError(current, CURRENT_SCHEMA_VERSION)

            for stmt in DDL_V1_STATEMENTS:
                conn.execute(stmt)

            conn.executemany(
                "INSERT INTO kv_state (key, value, updated_at) VALUES (?, ?, ?)",
                [
                    ("event_seq", "0", now),
                    ("sleep_cycle_count", "0", now),
                    ("profile_id", profile_id, now),
                    ("snapshot_base_sleep_run_id", "0", now),
                ],
            )
            conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION}")
            conn.execute("COMMIT")
            return CURRENT_SCHEMA_VERSION
        except UnsupportedSchemaVersionError:
            raise
        except Exception as exc:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise StorageError(f"Failed to apply v1 schema migration: {exc}") from exc

    # Future versions (0 < version < CURRENT_SCHEMA_VERSION) would back up via
    # VACUUM INTO before migrating sequentially.
    raise StorageError(
        f"No migration path registered from schema version {version} "
        f"to {CURRENT_SCHEMA_VERSION} (db={db_path})"
    )
