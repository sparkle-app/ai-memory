"""Stage 1 gate tests: SQLite DDL v1, triggers, VACUUM FTS5 stability, RO URI, kv_state."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ai_memory.config import MemoryConfig
from ai_memory.core.models import NodeCreateInput, NodeSourceInput, TriggerInput
from ai_memory.errors import (
    StorageError,
    UnsupportedSchemaVersionError,
    ValidationError,
)
from ai_memory.nlp.analyzer import RuEnTextAnalyzer
from ai_memory.storage.migrations import (
    CURRENT_SCHEMA_VERSION,
    REQUIRED_TABLES,
    get_schema_version,
)
from ai_memory.storage.sqlite_store import SQLiteStore


def _make_node_input(
    node_id: str,
    event_id: int,
    *,
    title: str = "SQLite WAL",
    beacon: str = "SQLite WAL",
    n2_summary: str = "SQLite runs in WAL mode.",
    n1_full: str = "SQLite database runs in WAL mode with foreign_keys=ON.",
    triggers: tuple[TriggerInput, ...] = (TriggerInput("WAL"), TriggerInput("БД")),
    node_type: str = "decision",
    rationale: str | None = None,
    trust_tier: str = "U",
    l0_status: str = "none",
    l0_pinned_event_id: int | None = None,
    status: str = "active",
    created_event_seq: int = 1,
) -> NodeCreateInput:
    return NodeCreateInput(
        node_id=node_id,
        node_type=node_type,  # type: ignore[arg-type]
        title=title,
        beacon=beacon,
        n2_summary=n2_summary,
        n1_full=n1_full,
        trust_tier=trust_tier,  # type: ignore[arg-type]
        created_event_seq=created_event_seq,
        sources=(NodeSourceInput(event_id=event_id, evidence_quote="WAL"),),
        triggers=triggers,
        rationale=rationale,
        l0_status=l0_status,  # type: ignore[arg-type]
        l0_pinned_event_id=l0_pinned_event_id,
        status=status,  # type: ignore[arg-type]
    )


def test_ddl_v1_pragmas_tables_and_idempotent_init(tmp_path: Path) -> None:
    with SQLiteStore(tmp_path) as store:
        assert get_schema_version(store.conn) == CURRENT_SCHEMA_VERSION
        assert store.check_integrity() is True

        # Verify PRAGMAs on RW connection
        assert store.conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert store.conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1

        # Verify all required tables exist
        tables = {
            r[0]
            for r in store.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert REQUIRED_TABLES.issubset(tables)

        # Verify seeded kv_state keys
        assert store.get_event_seq() == 0
        assert store.get_sleep_cycle_count() == 0
        assert store.get_snapshot_base_sleep_run_id() == 0
        profile_id = store.get_kv("profile_id")
        assert profile_id and len(profile_id) >= 32

        meta1 = store.init_profile_metadata()
        meta2 = store.init_profile_metadata()
        assert meta1 == meta2
        assert (tmp_path / "profile.json").is_file()

    # Re-opening is idempotent and preserves profile_id
    with SQLiteStore(tmp_path) as store2:
        assert store2.get_kv("profile_id") == profile_id


def test_unsupported_future_schema_version_rejected(tmp_path: Path) -> None:
    with SQLiteStore(tmp_path) as store:
        store.conn.execute("PRAGMA user_version = 99")

    with pytest.raises(UnsupportedSchemaVersionError) as exc_info:
        SQLiteStore(tmp_path)
    assert exc_info.value.found_version == 99
    assert exc_info.value.supported_version == CURRENT_SCHEMA_VERSION


def test_l2_events_immutability_triggers_and_events_fts_skip_rules(
    tmp_path: Path,
) -> None:
    with SQLiteStore(tmp_path) as store:
        store.ensure_session("s1")
        ev_user, ins1 = store.append_event(
            session_id="s1",
            role="user",
            content="Он шёл в базу данных с ёжиком",
            increment_seq=True,
        )
        assert ins1 is True
        assert ev_user.event_seq == 1
        assert ev_user.trust_tier == "U"
        assert store.get_event_seq() == 1

        # Duplicate external_id ignored via INSERT OR IGNORE without bumping event_seq
        ev_imp1, ins_imp1 = store.append_event(
            session_id="s1",
            role="user",
            content="Импортированная реплика",
            source="import_md",
            external_id="md:1:abc",
            increment_seq=True,
            ignore_duplicate=True,
        )
        ev_imp2, ins_imp2 = store.append_event(
            session_id="s1",
            role="user",
            content="Импортированная реплика",
            source="import_md",
            external_id="md:1:abc",
            increment_seq=True,
            ignore_duplicate=True,
        )
        assert ins_imp1 is True and ins_imp2 is False
        assert ev_imp2.id == ev_imp1.id
        assert store.get_event_seq() == 2

        # Skipped events (expand_node, role='system') are NOT indexed in events_fts
        ev_sys, _ = store.append_event(
            session_id="s1",
            role="system",
            content="Системная уникальнаясекретнаяфраза",
            sleep_status="skipped",
        )
        ev_exp, _ = store.append_event(
            session_id="s1",
            role="tool",
            tool_name="expand_node",
            content="Эхо уникальнаясекретнаяфраза",
            sleep_status="skipped",
        )
        assert ev_sys.sleep_status == "skipped"
        assert ev_exp.sleep_status == "skipped"

        with pytest.raises(ValidationError):
            store.append_event(
                session_id="s1",
                role="system",
                content="bad system pending",
                sleep_status="pending",
            )

        # events_fts finds lemmatized/yo-normalized user event & returns raw content via JOIN
        analyzer = RuEnTextAnalyzer()
        q = analyzer.build_fts_query("идти ежик")
        hits = store.search_events_fts(q, pending_only=True)
        assert len(hits) == 1
        assert hits[0].event.id == ev_user.id
        assert hits[0].event.content == "Он шёл в базу данных с ёжиком"

        # Skipped events must never appear in events_fts
        q_skip = analyzer.build_fts_query("уникальнаясекретнаяфраза")
        assert store.search_events_fts(q_skip) == []

        # Hardware triggers: DELETE forbidden
        with pytest.raises(sqlite3.IntegrityError, match="DELETE is forbidden"):
            store.conn.execute("DELETE FROM events WHERE id = ?", (ev_user.id,))

        # Hardware triggers: UPDATE on immutable fields (content, metadata_json, external_id NULL->NOT NULL) forbidden
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            store.conn.execute(
                "UPDATE events SET content = 'tampered' WHERE id = ?", (ev_user.id,)
            )
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            store.conn.execute(
                "UPDATE events SET metadata_json = '{\"a\":1}' WHERE id = ?",
                (ev_user.id,),
            )
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            store.conn.execute(
                "UPDATE events SET external_id = 'ext1' WHERE id = ?", (ev_user.id,)
            )

        # Allowed 3-column UPDATE works via mark_events_processed
        store.conn.execute(
            "INSERT INTO sleep_runs (started_at, status) VALUES ('2026-12-26T00:00:00Z', 'running')"
        )
        run_id = int(store.conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        updated = store.mark_events_processed([ev_user.id, ev_exp.id], run_id)
        # Only pending event updated; skipped event untouched!
        assert updated == 1
        assert store.get_event(ev_user.id).sleep_status == "processed"
        assert store.get_event(ev_exp.id).sleep_status == "skipped"


def test_nodes_constraints_l0_pin_triggers_and_archived_dismissed(
    tmp_path: Path,
) -> None:
    with SQLiteStore(tmp_path) as store:
        store.ensure_session("s1")
        ev_u, _ = store.append_event(
            session_id="s1", role="user", content="Используем SQLite WAL", increment_seq=True
        )
        ev_a, _ = store.append_event(
            session_id="s1", role="assistant", content="Принял", event_seq=1
        )

        # rejected_option requires non-empty rationale
        with pytest.raises(StorageError):
            store.create_node(
                _make_node_input(
                    "n_rej_bad",
                    ev_u.id,
                    node_type="rejected_option",
                    rationale="   ",
                )
            )

        # L0 pinned MUST reference role='user' & trust_tier='U' event (trigger blocks assistant event)
        with pytest.raises(StorageError):
            store.create_node(
                _make_node_input(
                    "n_pin_bad",
                    ev_u.id,
                    l0_status="pinned",
                    l0_pinned_event_id=ev_a.id,
                )
            )

        # Valid L0 pinned with user event succeeds
        pinned = store.create_node(
            _make_node_input(
                "n_pin_ok",
                ev_u.id,
                trust_tier="T",  # T/A nodes can be pinned with user event (Variant A)
                l0_status="pinned",
                l0_pinned_event_id=ev_u.id,
            )
        )
        assert pinned.l0_status == "pinned"
        assert [n.node_id for n in store.get_l0_nodes()] == ["n_pin_ok"]

        # CHECK forbids archived + pinned or archived + candidate, but allows archived + dismissed
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute(
                "UPDATE nodes SET status = 'archived' WHERE node_id = 'n_pin_ok'"
            )
        store.conn.execute(
            """
            UPDATE nodes
            SET status = 'archived', l0_status = 'dismissed', l0_pinned_event_id = NULL
            WHERE node_id = 'n_pin_ok'
            """
        )
        assert store.get_node("n_pin_ok").l0_status == "dismissed"


def test_nodes_fts_five_weight_bm25_triggers_batch_and_vacuum_rowid_stability(
    tmp_path: Path,
) -> None:
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        store.ensure_session("s1")
        ev, _ = store.append_event(
            session_id="s1", role="user", content="Обсуждение архитектуры БД", increment_seq=True
        )

        # Create 4 nodes where the same rare term hits triggers / title / summary / body
        term = "квантование"
        store.create_node(
            _make_node_input(
                "n_body",
                ev.id,
                title="Общая заметка",
                beacon="Заметка",
                n2_summary="Кратко о системе.",
                n1_full=f"Детальный разбор темы {term} для моделей.",
                triggers=(TriggerInput("общее"),),
            )
        )
        store.create_node(
            _make_node_input(
                "n_sum",
                ev.id,
                title="Общая заметка 2",
                beacon="Заметка 2",
                n2_summary=f"Кратко про {term}.",
                n1_full="Обычное описание модуля.",
                triggers=(TriggerInput("модуль"),),
            )
        )
        store.create_node(
            _make_node_input(
                "n_title",
                ev.id,
                title=f"План {term}",
                beacon="План",
                n2_summary="Обычная выжимка.",
                n1_full="Обычный текст.",
                triggers=(TriggerInput("план"),),
            )
        )
        store.create_node(
            _make_node_input(
                "n_trig",
                ev.id,
                title="Обычный узел",
                beacon="Узел",
                n2_summary="Обычная выжимка.",
                n1_full="Обычный текст.",
                triggers=(TriggerInput(term), TriggerInput("база данных")),
            )
        )

        # Verify 5-weight bm25 ranking: triggers (4.0) > title (3.0) > summary (1.5) > body (1.0)
        q = analyzer.build_fts_query(term)
        hits = store.search_nodes_fts(q)
        assert [h.node_id for h in hits] == ["n_trig", "n_title", "n_sum", "n_body"]
        # Verify batched triggers return individual (normalized_phrase, lemmatized_phrase) tuples
        assert ("база данных", "база данные") in hits[0].triggers
        assert (term, term) in hits[0].triggers

        # Delete first node, run VACUUM, and verify nodes.id == nodes_fts.rowid remains intact!
        store.conn.execute("DELETE FROM nodes WHERE node_id = 'n_body'")
        store.conn.execute("DELETE FROM nodes_fts WHERE node_id = 'n_body'")
        store.conn.execute("VACUUM")

        hits_after_vacuum = store.search_nodes_fts(q)
        assert [h.node_id for h in hits_after_vacuum] == ["n_trig", "n_title", "n_sum"]
        mismatches = store.conn.execute(
            """
            SELECT n.id, f.rowid, n.node_id, f.node_id
            FROM nodes n
            JOIN nodes_fts f ON f.rowid = n.id
            WHERE n.node_id != f.node_id
            """
        ).fetchall()
        assert mismatches == []


def test_windows_ro_uri_with_special_chars_and_typed_kv_state(tmp_path: Path) -> None:
    """S15 RO URI check: #, %, spaces, Cyrillic + query_only=ON + trusted_schema=OFF + FTS5."""
    special_dir = tmp_path / "profile #1 %20 тест"
    cfg = MemoryConfig(data_dir=special_dir)
    analyzer = RuEnTextAnalyzer()

    with SQLiteStore(special_dir, analyzer=analyzer) as store:
        store.ensure_session("s1")
        ev, _ = store.append_event(
            session_id="s1", role="user", content="Он шёл к SQLite WAL", increment_seq=True
        )
        store.create_node(_make_node_input("n_1", ev.id))

        # Typed kv_state runtime settings
        defaults = store.get_runtime_settings(cfg)
        assert defaults.max_history_tokens == 64000
        assert defaults.projection_mode == "gradient"

        store.set_runtime_setting("max_history_tokens", 32000)
        store.set_runtime_setting("total_dynamic_token_budget", 0)
        store.set_runtime_setting("projection_mode", "n2_only")
        updated = store.get_runtime_settings(cfg)
        assert updated.max_history_tokens == 32000
        assert updated.total_dynamic_token_budget == 0
        assert updated.projection_mode == "n2_only"

        with pytest.raises(ValidationError):
            store.set_runtime_setting("max_history_tokens", True)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            store.set_runtime_setting("unknown_setting", 10)

        # Open strictly read-only connection via percent-encoded URI
        ro = store.open_readonly()
        try:
            assert ro.execute("PRAGMA query_only").fetchone()[0] == 1
            assert ro.execute("PRAGMA trusted_schema").fetchone()[0] == 0
            assert ro.execute("PRAGMA foreign_keys").fetchone()[0] == 1

            q = analyzer.build_fts_query("WAL")
            ro_rows = ro.execute(
                """
                SELECT n.node_id
                FROM nodes_fts
                JOIN nodes n ON n.id = nodes_fts.rowid
                WHERE nodes_fts MATCH ? AND n.status = 'active'
                """,
                (q,),
            ).fetchall()
            assert [r[0] for r in ro_rows] == ["n_1"]

            # Writes are rejected by PRAGMA query_only = ON
            with pytest.raises(sqlite3.OperationalError):
                ro.execute("UPDATE kv_state SET value = '999' WHERE key = 'event_seq'")
        finally:
            ro.close()


def test_record_activation_deduplication_semantics(tmp_path: Path) -> None:
    with SQLiteStore(tmp_path) as store:
        store.ensure_session("s1")
        ev, _ = store.append_event(
            session_id="s1", role="user", content="Тест активаций", increment_seq=True
        )
        store.create_node(_make_node_input("n_act", ev.id, created_event_seq=1))

        # user_pinned does NOT increment activation_count and does NOT block used_in_answer
        assert (
            store.record_activation(
                "n_act", event_seq=5, event_id=ev.id, activation_kind="user_pinned"
            )
            is True
        )
        assert (
            store.record_activation(
                "n_act", event_seq=5, event_id=ev.id, activation_kind="user_pinned"
            )
            is False
        )
        assert store.get_node("n_act").activation_count == 0

        # expand_node at same event_seq=5 succeeds and increments activation_count to 1
        assert (
            store.record_activation(
                "n_act", event_seq=5, event_id=ev.id, activation_kind="expand_node"
            )
            is True
        )
        # used_in_answer at same event_seq=5 is deduplicated
        assert (
            store.record_activation(
                "n_act", event_seq=5, event_id=ev.id, activation_kind="used_in_answer"
            )
            is False
        )
        node = store.get_node("n_act")
        assert node.activation_count == 1
        assert node.last_activated_event_seq == 5

        # Out-of-order older activation (event_seq=3) does NOT regress last_activated_event_seq
        assert (
            store.record_activation(
                "n_act", event_seq=3, event_id=ev.id, activation_kind="used_in_answer"
            )
            is True
        )
        node2 = store.get_node("n_act")
        assert node2.activation_count == 2
        assert node2.last_activated_event_seq == 5


def test_minor4_ignore_duplicate_still_fails_on_real_check_or_fk_violation(
    tmp_path: Path,
) -> None:
    """MINOR-4: ON CONFLICT DO NOTHING skips (source, external_id) dupes, never CHECK/FK errors."""
    with SQLiteStore(tmp_path) as store:
        store.ensure_session("s1")
        ev1, ins1 = store.append_event(
            session_id="s1",
            role="user",
            content="first",
            source="import_md",
            external_id="md:1:hash1",
            increment_seq=True,
            ignore_duplicate=True,
        )
        ev2, ins2 = store.append_event(
            session_id="s1",
            role="user",
            content="first",
            source="import_md",
            external_id="md:1:hash1",
            increment_seq=True,
            ignore_duplicate=True,
        )
        assert ins1 is True and ins2 is False
        assert ev2.id == ev1.id
        assert store.get_event_seq() == 1

        # Real FK violation with ignore_duplicate=True MUST raise StorageError!
        with pytest.raises(StorageError):
            store.append_event(
                session_id="nonexistent_session",
                role="user",
                content="bad fk",
                source="import_md",
                external_id="md:2:hash2",
                ignore_duplicate=True,
            )

        # Verify SQLite itself rejects a CHECK violation even with ON CONFLICT(source, external_id) DO NOTHING
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute(
                """
                INSERT INTO events (
                    session_id, event_seq, role, trust_tier, content,
                    source, external_id, content_hash, sleep_status, created_at, metadata_json
                ) VALUES (
                    's1', -5, 'user', 'U', 'bad negative seq',
                    'import_md', 'md:3:hash3', 'h', 'pending', '2026-12-26T00:00:00Z', '{}'
                )
                ON CONFLICT(source, external_id) WHERE external_id IS NOT NULL DO NOTHING
                """
            )


def test_minor3_get_node_with_neighbors_excludes_edges_to_inactive_nodes(
    tmp_path: Path,
) -> None:
    """MINOR-3: edges whose other endpoint is archived/merged are excluded from active neighbors."""
    with SQLiteStore(tmp_path) as store:
        store.ensure_session("s1")
        ev, _ = store.append_event(
            session_id="s1", role="user", content="neighbors test", increment_seq=True
        )
        store.create_node(_make_node_input("n_a", ev.id, title="Node A"))
        store.create_node(_make_node_input("n_b", ev.id, title="Node B"))
        store.create_node(_make_node_input("n_c", ev.id, title="Node C", status="archived"))

        now = "2026-12-26T00:00:00Z"
        store.conn.execute(
            """
            INSERT INTO edges (
                src_id, dst_id, relation_type, prior_weight, trust_tier,
                status, created_at, updated_at
            ) VALUES
                ('n_a', 'n_b', 'relates_to', 0.5, 'U', 'active', ?, ?),
                ('n_a', 'n_c', 'relates_to', 0.5, 'U', 'active', ?, ?),
                ('n_c', 'n_a', 'depends_on', 0.5, 'U', 'active', ?, ?)
            """,
            (now, now, now, now, now, now),
        )

        res = store.get_node_with_neighbors("n_a")
        assert res is not None
        assert [n.node_id for n in res.neighbor_nodes] == ["n_b"]
        assert [(e.src_id, e.dst_id) for e in res.outgoing_edges] == [("n_a", "n_b")]
        assert res.incoming_edges == ()
