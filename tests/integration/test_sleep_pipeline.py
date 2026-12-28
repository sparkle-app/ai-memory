"""Stage 4 integration tests: SleepPipeline (P0-P4, bisect, 3 crash points, no_op,
--recompress at 0 pending, json_object_fallback, drop_invalid_ops cascade, created_event_seq)
and strict JSON Schema invariants.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ai_memory.bench.runner import ScriptedLLMHarness, make_chat_response
from ai_memory.config import LLMProfileConfig, MemoryConfig, SleepConfig
from ai_memory.core.models import NodeCreateInput, NodeSourceInput, TriggerInput
from ai_memory.llm.schemas import (
    ALL_SLEEP_SCHEMAS,
    SLEEP_PHASE1_SCHEMA,
    SLEEP_PHASE3_SCHEMA,
    verify_strict_schema_invariants,
)
from ai_memory.nlp.analyzer import RuEnTextAnalyzer
from ai_memory.pipelines.recovery import recover_interrupted_sleep_runs
from ai_memory.pipelines.sleep import (
    SleepPipeline,
    group_pending_into_logical_turns,
    pack_logical_turns_into_batches,
)
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.sqlite_store import SQLiteStore


def _empty_p1(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "add_nodes": [],
        "update_nodes": [],
        "supersede_nodes": [],
        "reconsider_rejected": [],
        "add_edges": [],
        "deprecate_edges": [],
        "archive_nodes": [],
        "propose_l0_candidates": [],
    }
    base.update(overrides)
    return base


def test_all_four_sleep_schemas_strict_invariants() -> None:
    """Verify every sleep schema has additionalProperties=False, all required, 0 oneOf,
    no 'supersedes' in add_edges, and no 'n1_full'/'rationale' in Phase 3.
    """
    for name, schema in ALL_SLEEP_SCHEMAS.items():
        violations = verify_strict_schema_invariants(schema)
        assert violations == [], f"Schema {name} violations: {violations}"

    add_edge_rels = SLEEP_PHASE1_SCHEMA["properties"]["add_edges"]["items"]["properties"][
        "relation_type"
    ]["enum"]
    assert "supersedes" not in add_edge_rels
    assert len(add_edge_rels) == 6

    p3_props = SLEEP_PHASE3_SCHEMA["properties"]["compressed_nodes"]["items"]["properties"]
    assert "n1_full" not in p3_props
    assert "rationale" not in p3_props
    assert "trust_tier" not in p3_props


def test_sleep_full_cycle_p0_p4_json_object_fallback_and_created_event_seq(
    tmp_path: Path,
) -> None:
    """Verify full P0->P1->P2->P3->P4 cycle in json_object_fallback mode (with fenced JSON
    and schema embedded in system prompt) and created_event_seq = max(source event_seq).
    """
    cfg = MemoryConfig(
        data_dir=tmp_path,
        archivist_llm=LLMProfileConfig(structured_mode="json_object_fallback", temperature=0.0),
    )
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        store.ensure_session("s1")
        e1, _ = store.append_event(
            session_id="s1",
            role="user",
            content="Решили использовать SQLite WAL для проекта.",
            event_seq=10,
        )
        e2, _ = store.append_event(
            session_id="s1",
            role="user",
            content="Также включим FTS5 для быстрого поиска.",
            event_seq=25,
        )
        store.set_kv("event_seq", "30")

        p1_json = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_wal",
                    "node_type": "decision",
                    "title": "SQLite WAL + FTS5",
                    "n1_full": "Для проекта выбраны SQLite WAL и FTS5.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": "storage",
                    "triggers": ["SQLite WAL", "FTS5"],
                    "sources": [
                        {"event_id": e1.id, "quote": "SQLite WAL для проекта"},
                        {"event_id": e2.id, "quote": "включим FTS5 для быстрого поиска"},
                    ],
                    "propose_l0_reason": "Базовый выбор БД",
                }
            ]
        )
        p3_json = {
            "compressed_nodes": [
                {
                    "node_id": "d_wal",
                    "n2_summary": "Проект использует SQLite WAL и FTS5.",
                    "beacon": "SQLite WAL FTS5",
                    "extra_levels": [],
                }
            ]
        }

        with ScriptedLLMHarness(
            [
                make_chat_response(
                    f"<think>extract</think>```json\n{json.dumps(p1_json, ensure_ascii=False)}\n```"
                ),
                make_chat_response(json.dumps(p3_json, ensure_ascii=False)),
            ],
            profile=cfg.archivist_llm,
        ) as harness:
            pipe = SleepPipeline(
                config=cfg,
                storage=store,
                analyzer=analyzer,
                llm_client=harness.client,
                snapshots=snaps,
            )
            series = pipe.run_sleep()

        # Verify json_object_fallback embedded schema in system prompt and never sent tools
        assert harness.requests[0]["response_format"] == {"type": "json_object"}
        assert "tools" not in harness.requests[0]
        assert "json_object_fallback" in harness.requests[0]["messages"][0]["content"]

        assert len(series.runs) == 1
        assert series.runs[0].status == "committed"
        assert series.runs[0].post_snapshot_ref is not None
        assert series.forgetting_ran is True
        assert series.pending_remaining == 0

        nodes = store.export_l1_snapshot().nodes
        assert len(nodes) == 1
        n = nodes[0]
        assert n.trust_tier == "U"
        assert n.l0_status == "candidate"  # Never auto-pinned!
        # created_event_seq MUST equal max(10, 25) == 25 (not current kv_state.event_seq 30!)
        assert n.created_event_seq == 25
        assert n.last_activated_event_seq == 25
        # Node created in this series was NOT saturated during the same series!
        assert n.sleep_cycles_survived == 0


def test_sleep_bisect_on_phase1_only_and_never_on_phase3(tmp_path: Path) -> None:
    """§6.2: Phase 1 failure bisects along logical-turn boundaries down to 1 turn;
    Phase 3 failure NEVER bisects the event batch.
    """
    cfg = MemoryConfig(
        data_dir=tmp_path,
        sleep=SleepConfig(max_phase_retries=1, strict_batch_atomicity=True),
    )
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        store.ensure_session("s1")
        # 2 logical turns sharing event_seq=5 (verifies logical-turn bisect works for --seq-mode session!)
        e1, _ = store.append_event(session_id="s1", role="user", content="Первый валидный факт: порт 8080.", event_seq=5)
        store.append_event(session_id="s1", role="assistant", content="Ок, порт 8080.", event_seq=5)
        e3, _ = store.append_event(session_id="s1", role="user", content="Второй валидный факт: язык Python.", event_seq=5)
        store.append_event(session_id="s1", role="assistant", content="Ок, Python.", event_seq=5)

        # Call 1 (full 2-turn batch): Phase 1 returns invalid quote -> fails & triggers bisect!
        # Call 2 (left turn [e1, e2]): Phase 1 valid -> Call 3 Phase 3 valid -> commits!
        # Call 4 (right turn [e3, e4]): Phase 1 valid -> Call 5 Phase 3 valid -> commits!
        bad_p1 = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_bad",
                    "node_type": "fact",
                    "title": "Bad",
                    "n1_full": "Bad",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["bad"],
                    "sources": [{"event_id": e1.id, "quote": "несуществующая цитата"}],
                    "propose_l0_reason": None,
                }
            ]
        )
        good_left_p1 = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_port",
                    "node_type": "fact",
                    "title": "Порт 8080",
                    "n1_full": "Сервер слушает порт 8080.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["порт 8080"],
                    "sources": [{"event_id": e1.id, "quote": "валидный факт: порт 8080"}],
                    "propose_l0_reason": None,
                }
            ]
        )
        good_left_p3 = {
            "compressed_nodes": [
                {"node_id": "d_port", "n2_summary": "Порт 8080.", "beacon": "Порт 8080", "extra_levels": []}
            ]
        }
        good_right_p1 = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_py",
                    "node_type": "fact",
                    "title": "Язык Python",
                    "n1_full": "Основной язык проекта — Python.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["Python"],
                    "sources": [{"event_id": e3.id, "quote": "валидный факт: язык Python"}],
                    "propose_l0_reason": None,
                }
            ]
        )
        good_right_p3 = {
            "compressed_nodes": [
                {"node_id": "d_py", "n2_summary": "Язык Python.", "beacon": "Язык Python", "extra_levels": []}
            ]
        }

        with ScriptedLLMHarness(
            [
                make_chat_response(json.dumps(bad_p1, ensure_ascii=False)),
                make_chat_response(json.dumps(good_left_p1, ensure_ascii=False)),
                make_chat_response(json.dumps(good_left_p3, ensure_ascii=False)),
                make_chat_response(json.dumps(good_right_p1, ensure_ascii=False)),
                make_chat_response(json.dumps(good_right_p3, ensure_ascii=False)),
            ]
        ) as harness:
            pipe = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=harness.client, snapshots=snaps
            )
            series = pipe.run_sleep()

        assert [r.status for r in series.runs] == ["failed", "committed", "committed"]
        assert series.pending_remaining == 0
        assert len(store.export_l1_snapshot().nodes) == 2

        # Now test Phase 3 failure on a 2-turn batch -> MUST NOT bisect!
        e5, _ = store.append_event(session_id="s1", role="user", content="Факт три: Redis.", increment_seq=True)
        e6, _ = store.append_event(session_id="s1", role="user", content="Факт четыре: Kafka.", increment_seq=True)
        p1_two = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_r",
                    "node_type": "fact",
                    "title": "Redis",
                    "n1_full": "Используем Redis.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["Redis"],
                    "sources": [{"event_id": e5.id, "quote": "Факт три: Redis"}],
                    "propose_l0_reason": None,
                }
            ]
        )
        bad_p3 = {"compressed_nodes": []}  # Missing d_r -> completeness error!

        with ScriptedLLMHarness(
            [
                make_chat_response(json.dumps(p1_two, ensure_ascii=False)),
                make_chat_response(json.dumps(bad_p3, ensure_ascii=False)),
            ]
        ) as h2:
            pipe2 = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=h2.client, snapshots=snaps
            )
            series2 = pipe2.run_sleep()

        # Exactly 1 failed run (NO bisect!) and both events remain pending
        assert len(series2.runs) == 1
        assert series2.runs[0].status == "failed"
        assert series2.pending_remaining == 2
        assert len(h2.requests) == 2


def test_sleep_recompress_at_zero_pending_skips_l0_and_forgetting_and_noop_clean(
    tmp_path: Path,
) -> None:
    """§6.1 п. 4 & §6.2: 0-pending normal sleep -> clean no_op (0 git commits);
    --recompress at 0 pending runs Phase 3 ONLY on non-L0 active nodes, skips forgetting
    and does NOT burn sleep_cycles_survived.
    """
    cfg = MemoryConfig(data_dir=tmp_path)
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        init_ref = snaps.ensure_initialized().ref
        store.ensure_session("s1")
        e1, _ = store.append_event(session_id="s1", role="user", content="seed", sleep_status="processed")
        store.create_node(
            NodeCreateInput(
                node_id="n_l0",
                node_type="preference",
                title="L0 правило",
                beacon="L0",
                n2_summary="Старое L0 N2",
                n1_full="Полное L0 правило.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e1.id, "seed"),),
                triggers=(TriggerInput("L0"),),
            )
        )
        store.pin_node_l0("n_l0")
        store.create_node(
            NodeCreateInput(
                node_id="n_regular",
                node_type="fact",
                title="Обычный узел",
                beacon="Обычный",
                n2_summary="Старое обычное N2.",
                n1_full="Подробный текст обычного узла для пересжатия.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e1.id, "seed"),),
                triggers=(TriggerInput("обычный"),),
            )
        )
        # Checkpoint baseline
        snaps.save("baseline", {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": 1}, store.export_l1_snapshot())
        head_before = snaps.get_head_ref()

        # 1) 0-pending plain sleep -> clean no_op, 0 LLM calls, 0 git commits
        with ScriptedLLMHarness([]) as h_noop:
            pipe = SleepPipeline(config=cfg, storage=store, analyzer=analyzer, llm_client=h_noop.client, snapshots=snaps)
            rep_noop = pipe.run_sleep()
        assert rep_noop.runs[0].status == "no_op"
        assert len(h_noop.requests) == 0
        assert snaps.get_head_ref() == head_before

        # 2) --recompress compact_k3 at 0 pending -> ONLY n_regular compressed (n_l0 skipped!),
        #    forgetting NOT run, sleep_cycles_survived stays 0!
        recomp_p3 = {
            "compressed_nodes": [
                {
                    "node_id": "n_regular",
                    "n2_summary": "Компактное N2.",
                    "beacon": "Обычный факт",
                    "extra_levels": [],
                }
            ]
        }
        with ScriptedLLMHarness([make_chat_response(json.dumps(recomp_p3, ensure_ascii=False))]) as h_rc:
            pipe_rc = SleepPipeline(config=cfg, storage=store, analyzer=analyzer, llm_client=h_rc.client, snapshots=snaps)
            rep_rc = pipe_rc.run_sleep(recompress_preset="compact_k3")

        assert rep_rc.runs[0].status == "committed"
        assert rep_rc.forgetting_ran is False
        assert len(h_rc.requests) == 1
        assert "n_l0" not in h_rc.requests[0]["messages"][1]["content"]
        assert store.get_node("n_regular").n2_summary == "Компактное N2."
        assert store.get_node("n_regular").compression_profile == "compact_k3"
        assert store.get_node("n_regular").sleep_cycles_survived == 0
        assert store.get_node("n_l0").n2_summary == "Старое L0 N2"


def test_sleep_crash_in_snapshot_save_compensates_readonly_and_drop_invalid_ops_cascades(
    tmp_path: Path,
) -> None:
    """Verify: (1) GitSnapshotStore.save failure triggers read-only git show rollback & requeue;
    (2) opt-in drop_invalid_ops_after_max_retries=True cascade-drops broken draft_id + dependents.
    """
    cfg = MemoryConfig(
        data_dir=tmp_path,
        sleep=SleepConfig(
            max_phase_retries=1,
            strict_batch_atomicity=False,
            drop_invalid_ops_after_max_retries=True,
        ),
    )
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        store.ensure_session("s1")
        e1, _ = store.append_event(
            session_id="s1",
            role="user",
            content="Реальный факт: таймаут чтения 180 секунд.",
            increment_seq=True,
        )

        # Phase 1 returns 1 valid draft (d_ok) + 1 broken draft (d_bad with bad quote) + edge d_bad -> d_ok
        mixed_p1 = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_ok",
                    "node_type": "fact",
                    "title": "Таймаут 180с",
                    "n1_full": "Таймаут чтения LM Studio равен 180 секунд.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["таймаут 180"],
                    "sources": [{"event_id": e1.id, "quote": "таймаут чтения 180 секунд"}],
                    "propose_l0_reason": None,
                },
                {
                    "draft_id": "d_bad",
                    "node_type": "fact",
                    "title": "Битый узел",
                    "n1_full": "Битый текст.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["битый"],
                    "sources": [{"event_id": e1.id, "quote": "выдуманная цитата"}],
                    "propose_l0_reason": None,
                },
            ],
            add_edges=[
                {
                    "src_id": "d_bad",
                    "dst_id": "d_ok",
                    "relation_type": "relates_to",
                    "prior_weight": 0.5,
                    "source_event_id": e1.id,
                    "evidence_quote": "таймаут чтения 180 секунд",
                }
            ],
        )
        p3_ok = {
            "compressed_nodes": [
                {"node_id": "d_ok", "n2_summary": "Таймаут 180с.", "beacon": "Таймаут 180с", "extra_levels": []}
            ]
        }

        with ScriptedLLMHarness(
            [
                make_chat_response(json.dumps(mixed_p1, ensure_ascii=False)),
                make_chat_response(json.dumps(p3_ok, ensure_ascii=False)),
            ]
        ) as h_drop:
            pipe = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=h_drop.client, snapshots=snaps
            )
            series = pipe.run_sleep()

        assert series.runs[0].status == "committed"
        assert series.runs[0].ops_rejected_count >= 2  # d_bad + cascaded add_edge!
        nodes = store.export_l1_snapshot().nodes
        assert len(nodes) == 1 and nodes[0].title == "Таймаут 180с"

        # Now simulate GitSnapshotStore.save failing with .git/index.lock present!
        e2, _ = store.append_event(
            session_id="s1",
            role="user",
            content="Ещё один факт для сбоя снапшота.",
            increment_seq=True,
        )
        p1_e2 = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_fail",
                    "node_type": "fact",
                    "title": "Сбой снапшота",
                    "n1_full": "Не должен остаться после сбоя save.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["сбой"],
                    "sources": [{"event_id": e2.id, "quote": "факт для сбоя снапшота"}],
                    "propose_l0_reason": None,
                }
            ]
        )
        p3_e2 = {
            "compressed_nodes": [
                {"node_id": "d_fail", "n2_summary": "Сбой.", "beacon": "Сбой", "extra_levels": []}
            ]
        }

        class _FailingSaveSnapshots:
            def __init__(self, inner: GitSnapshotStore) -> None:
                self._inner = inner

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

            def save(self, label: str, meta: dict[str, Any], state: Any) -> Any:
                if meta.get("snapshot_kind") == "sleep":
                    raise OSError("Simulated antivirus lock during git commit")
                return self._inner.save(label, meta, state)

        pre_cycles = store.get_sleep_cycle_count()
        index_lock = cfg.snapshots_dir / ".git" / "index.lock"
        index_lock.write_text("locked", encoding="utf-8")
        try:
            with ScriptedLLMHarness(
                [
                    make_chat_response(json.dumps(p1_e2, ensure_ascii=False)),
                    make_chat_response(json.dumps(p3_e2, ensure_ascii=False)),
                ]
            ) as h_fail:
                pipe_fail = SleepPipeline(
                    config=cfg,
                    storage=store,
                    analyzer=analyzer,
                    llm_client=h_fail.client,
                    snapshots=_FailingSaveSnapshots(snaps),  # type: ignore[arg-type]
                )
                with pytest.raises(OSError, match="antivirus"):
                    pipe_fail.run_sleep()
        finally:
            if index_lock.exists():
                index_lock.unlink()

        # Compensating read-only rollback restored L1, requeued e2 to pending, restored sleep_cycle_count!
        assert len(store.export_l1_snapshot().nodes) == 1
        assert store.get_event(e2.id).sleep_status == "pending"
        assert store.get_sleep_cycle_count() == pre_cycles
        last_run = store.list_sleep_runs()[-1]
        assert last_run.status == "failed"
        assert "snapshot_save_failed" in (last_run.error_message or "")
        # Recovery sees 0 lingering running sleep_runs
        assert recover_interrupted_sleep_runs(store, snaps).had_interrupted_runs is False


def test_packer_guarantees_at_least_one_oversized_logical_turn(tmp_path: Path) -> None:
    """§6.1 п. 4: single logical turn > batch_max_tokens still packs as 1 batch (no infinite loop)."""
    with SQLiteStore(tmp_path) as store:
        store.ensure_session("s1")
        store.append_event(session_id="s1", role="user", content="x" * 25000, increment_seq=True)
        store.append_event(session_id="s1", role="assistant", content="ok", event_seq=1)
        pending = store.get_unprocessed_events()
        turns = group_pending_into_logical_turns(pending)
        batches = pack_logical_turns_into_batches(turns, max_events=40, max_tokens=6000)
        assert len(batches) == 1
        assert len(batches[0]) == 1
        assert len(batches[0][0]) == 2


def test_major1_and_minor1_drop_mode_preserves_colliding_db_node_and_syncs_phase3_fallback(
    tmp_path: Path,
) -> None:
    """MAJOR-1 regression: DUPLICATE_OR_COLLIDING_DRAFT_ID in drop_invalid_ops_after_max_retries
    drops ONLY the colliding/duplicate add_node without cascade-dropping valid edges/proposals on
    an existing DB node or an earlier valid draft_id.
    MINOR-1 regression: modified existing node whose Phase 3 compression fails gets deterministic
    N2/beacon fallback so n1_full and n2_summary/beacon never desync.
    """
    cfg = MemoryConfig(
        data_dir=tmp_path,
        sleep=SleepConfig(
            max_phase_retries=1,
            strict_batch_atomicity=False,
            drop_invalid_ops_after_max_retries=True,
        ),
    )
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        store.ensure_session("s1")
        e0, _ = store.append_event(session_id="s1", role="user", content="base node", sleep_status="processed")
        store.create_node(
            NodeCreateInput(
                node_id="n_real",
                node_type="fact",
                title="Существующий узел",
                beacon="Существующий",
                n2_summary="Старое N2.",
                n1_full="Старое N1.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "base node"),),
                triggers=(TriggerInput("существующий"),),
            )
        )
        snaps.save("base", {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": 1}, store.export_l1_snapshot())

        e1, _ = store.append_event(
            session_id="s1",
            role="user",
            content="Обновляем существующий узел и добавляем новый узел Кобальт.",
            increment_seq=True,
        )

        # Phase 1:
        # - add_nodes[0]: valid draft 'd_1'
        # - add_nodes[1]: DUPLICATE 'd_1' -> rejected, MUST NOT cascade-drop add_nodes[0] or edge d_1 -> n_real!
        # - add_nodes[2]: COLLIDING 'n_real' -> rejected, MUST NOT cascade-drop edge d_1 -> n_real or L0 proposal on n_real!
        # - update_nodes[0]: modifies n_real.n1_full (and Phase 3 deliberately omits n_real!)
        p1 = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_1",
                    "node_type": "fact",
                    "title": "Узел Кобальт",
                    "n1_full": "Новый факт о модуле Кобальт.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["Кобальт"],
                    "sources": [{"event_id": e1.id, "quote": "добавляем новый узел Кобальт"}],
                    "propose_l0_reason": None,
                },
                {
                    "draft_id": "d_1",
                    "node_type": "fact",
                    "title": "Дубликат d_1",
                    "n1_full": "Дубль.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["дубль"],
                    "sources": [{"event_id": e1.id, "quote": "добавляем новый узел Кобальт"}],
                    "propose_l0_reason": None,
                },
                {
                    "draft_id": "n_real",
                    "node_type": "fact",
                    "title": "Коллизия n_real",
                    "n1_full": "Коллизия с БД.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["коллизия"],
                    "sources": [{"event_id": e1.id, "quote": "Обновляем существующий узел"}],
                    "propose_l0_reason": None,
                },
            ],
            update_nodes=[
                {
                    "node_id": "n_real",
                    "title": None,
                    "n1_full": "Новое обновлённое содержание существующего узла.",
                    "rationale": None,
                    "epistemic_status": None,
                    "cluster_id": None,
                    "add_triggers": [],
                    "sources": [{"event_id": e1.id, "quote": "Обновляем существующий узел"}],
                }
            ],
            add_edges=[
                {
                    "src_id": "d_1",
                    "dst_id": "n_real",
                    "relation_type": "relates_to",
                    "prior_weight": 0.6,
                    "source_event_id": e1.id,
                    "evidence_quote": "добавляем новый узел Кобальт",
                }
            ],
            propose_l0_candidates=[{"node_id": "n_real", "reason": "Важный существующий узел"}],
        )
        # Phase 3 compresses d_1 validly, but deliberately omits n_real -> MINOR-1 deterministic fallback!
        p3 = {
            "compressed_nodes": [
                {"node_id": "d_1", "n2_summary": "Модуль Кобальт.", "beacon": "Кобальт", "extra_levels": []}
            ]
        }

        with ScriptedLLMHarness(
            [
                make_chat_response(json.dumps(p1, ensure_ascii=False)),
                make_chat_response(json.dumps(p3, ensure_ascii=False)),
            ]
        ) as harness:
            pipe = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=harness.client, snapshots=snaps
            )
            series = pipe.run_sleep()

        assert series.runs[0].status == "committed"
        snap = store.export_l1_snapshot()
        by_title = {n.title: n for n in snap.nodes}
        # Valid add_nodes[0] ('Узел Кобальт'), edge d_1 -> n_real, and L0 proposal on n_real ALL survived!
        assert "Узел Кобальт" in by_title
        cobalt_id = by_title["Узел Кобальт"].node_id
        assert any(e.src_id == cobalt_id and e.dst_id == "n_real" for e in snap.edges)
        real_node = store.get_node("n_real")
        assert real_node is not None
        assert real_node.l0_status == "candidate"
        # MINOR-1: n_real.n2_summary was updated via deterministic fallback to stay in sync with new n1_full!
        assert real_node.n1_full == "Новое обновлённое содержание существующего узла."
        assert real_node.n2_summary != "Старое N2."
        assert "Новое обновлённое содержание" in real_node.n2_summary
        assert any("phase3_deterministic_fallback_applied:n_real" in w for w in series.runs[0].warnings)


def test_iter2_minor2_earlier_bad_draft_does_not_cascade_drop_later_valid_same_draft_id(
    tmp_path: Path,
) -> None:
    """Iter-2 MINOR-2 regression: if add_nodes[0] fails quote for draft_id='d_x' while
    add_nodes[1] with same draft_id='d_x' is valid, dropping [0] must NOT cascade-drop [1].
    """
    cfg = MemoryConfig(
        data_dir=tmp_path,
        sleep=SleepConfig(
            max_phase_retries=1,
            strict_batch_atomicity=False,
            drop_invalid_ops_after_max_retries=True,
        ),
    )
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        store.ensure_session("s1")
        e1, _ = store.append_event(
            session_id="s1", role="user", content="Факт: используем порт 9090.", increment_seq=True
        )
        p1 = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_x",
                    "node_type": "fact",
                    "title": "Битый первый",
                    "n1_full": "Битый первый.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["битый"],
                    "sources": [{"event_id": e1.id, "quote": "несуществующая цитата"}],
                    "propose_l0_reason": None,
                },
                {
                    "draft_id": "d_x",
                    "node_type": "fact",
                    "title": "Валидный порт 9090",
                    "n1_full": "Используем порт 9090.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["порт 9090"],
                    "sources": [{"event_id": e1.id, "quote": "используем порт 9090"}],
                    "propose_l0_reason": None,
                },
            ]
        )
        p3 = {
            "compressed_nodes": [
                {"node_id": "d_x", "n2_summary": "Порт 9090.", "beacon": "Порт 9090", "extra_levels": []}
            ]
        }
        with ScriptedLLMHarness(
            [make_chat_response(json.dumps(p1, ensure_ascii=False)), make_chat_response(json.dumps(p3, ensure_ascii=False))]
        ) as harness:
            series = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=harness.client, snapshots=snaps
            ).run_sleep()

        assert series.runs[0].status == "committed"
        nodes = store.export_l1_snapshot().nodes
        assert len(nodes) == 1 and nodes[0].title == "Валидный порт 9090"


def test_iter3_minor1_deterministic_fallback_preserves_rationale_and_body_bounds() -> None:
    """Iter-3 MINOR-1 regression: rejected_option fallback preserves BOTH start of n1_full
    and rationale even when n1_full or rationale (or both) exceed max_n2_chars.
    """
    from ai_memory.config import CompressionConfig
    from ai_memory.pipelines.sleep import _deterministic_compress_fallback

    cfg = CompressionConfig.from_preset("default_k3")  # max_n2_chars = 120
    # 1. Long n1_full + concise rationale -> rationale is NOT truncated away
    res1 = _deterministic_compress_fallback(
        title="Отказ от Redis",
        n1_full="Отвергли использование Redis как основного локального хранилища памяти агента в данном проекте. " * 3,
        rationale="нужен локальный embedded SQLite",
        node_type="rejected_option",
        compression_cfg=cfg,
    )
    assert len(res1["n2_summary"]) <= 120
    assert "Отвергли использование Redis" in res1["n2_summary"]
    assert "нужен локальный embedded SQLite" in res1["n2_summary"]

    # 2. Both n1_full AND rationale are very long -> rationale never eats 100% of n2_summary
    res2 = _deterministic_compress_fallback(
        title="Отказ от микросервисов",
        n1_full="НАЧАЛО_ФАКТА_О_МИКРОСЕРВИСАХ " + ("подробности " * 30),
        rationale="НАЧАЛО_ПРИЧИНЫ_ОТКАЗА " + ("избыточная сложность деплоя " * 20),
        node_type="rejected_option",
        compression_cfg=cfg,
    )
    assert 0 < len(res2["n2_summary"].strip()) <= 120
    assert "НАЧАЛО_ФАКТА_О_МИКРОСЕРВИСАХ" in res2["n2_summary"]
    assert "Причина отказа: НАЧАЛО_ПРИЧИНЫ_ОТКАЗА" in res2["n2_summary"]


def test_iter3_minor2_phase4_storage_error_marks_run_failed_and_never_masks_original(
    tmp_path: Path,
) -> None:
    """Iter-3 MINOR-2 regression: StorageError from apply_l1_mutations_atomic transitions
    sleep_run from 'running' to 'failed' (so read-only profile export isn't blocked),
    and a secondary StorageError in finalize_sleep_run never masks the original exception.
    """
    from ai_memory.errors import StorageError

    cfg = MemoryConfig(data_dir=tmp_path)
    analyzer = RuEnTextAnalyzer()

    # Subcase A: finalize_sleep_run succeeds -> 0 stuck 'running' sleep_runs
    with SQLiteStore(tmp_path / "case_a", analyzer=analyzer) as store:
        snaps = GitSnapshotStore(tmp_path / "case_a" / "snapshots")
        snaps.ensure_initialized()
        store.ensure_session("s1")
        e1, _ = store.append_event(
            session_id="s1", role="user", content="Факт про сбой SQLite.", increment_seq=True
        )
        p1 = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_err",
                    "node_type": "fact",
                    "title": "Сбой записи",
                    "n1_full": "Факт про сбой SQLite.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["сбой sqlite"],
                    "sources": [{"event_id": e1.id, "quote": "Факт про сбой SQLite"}],
                    "propose_l0_reason": None,
                }
            ]
        )
        p3 = {
            "compressed_nodes": [
                {"node_id": "d_err", "n2_summary": "Сбой.", "beacon": "Сбой", "extra_levels": []}
            ]
        }

        class _FailingApplyStorage:
            def __init__(self, inner: SQLiteStore, *, fail_finalize: bool = False) -> None:
                self._inner = inner
                self._fail_finalize = fail_finalize

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

            def apply_l1_mutations_atomic(self, **kwargs: Any) -> dict[str, Any]:
                raise StorageError("primary_disk_full_error")

            def finalize_sleep_run(self, *args: Any, **kwargs: Any) -> None:
                if self._fail_finalize:
                    raise StorageError("secondary_finalize_error")
                return self._inner.finalize_sleep_run(*args, **kwargs)

        cfg_a = MemoryConfig(data_dir=tmp_path / "case_a")
        with ScriptedLLMHarness(
            [make_chat_response(json.dumps(p1, ensure_ascii=False)), make_chat_response(json.dumps(p3, ensure_ascii=False))]
        ) as h_a:
            with pytest.raises(StorageError, match="primary_disk_full_error"):
                SleepPipeline(
                    config=cfg_a,
                    storage=_FailingApplyStorage(store, fail_finalize=False),  # type: ignore[arg-type]
                    analyzer=analyzer,
                    llm_client=h_a.client,
                    snapshots=snaps,
                ).run_sleep()

        assert store.get_running_sleep_runs() == []
        last_a = store.list_sleep_runs()[-1]
        assert last_a.status == "failed"
        assert "phase4_db_commit_failed" in (last_a.error_message or "")

        # Subcase B: secondary StorageError inside finalize_sleep_run NEVER masks original!
        with ScriptedLLMHarness(
            [make_chat_response(json.dumps(p1, ensure_ascii=False)), make_chat_response(json.dumps(p3, ensure_ascii=False))]
        ) as h_b:
            with pytest.raises(StorageError, match="primary_disk_full_error"):
                SleepPipeline(
                    config=cfg_a,
                    storage=_FailingApplyStorage(store, fail_finalize=True),  # type: ignore[arg-type]
                    analyzer=analyzer,
                    llm_client=h_b.client,
                    snapshots=snaps,
                ).run_sleep()


def test_step2_phase1_pre_retrieval_hard_token_budget_and_n2_tail() -> None:
    """Step 2: build_phase1_messages renders top-N in N1, tail in N2, and strictly obeys max_tokens."""
    from ai_memory.core.models import Event, Node, estimate_tokens
    from ai_memory.llm.prompts import build_phase1_messages

    nodes: list[Node] = []
    triggers: dict[str, list[str]] = {}
    for i in range(15):
        nid = f"n_{i:012d}"
        nodes.append(
            Node(
                node_id=nid,
                node_type="fact",
                title=f"Узел {i}",
                beacon=f"Маяк {i}",
                n2_summary=f"Компактная сводка узла {i}.",
                n1_full=f"Очень подробный полный текст узла {i}. " * 18,
                trust_tier="U",
                created_event_seq=1,
                last_activated_event_seq=1,
                created_at="2026-12-28T00:00:00Z",
                updated_at="2026-12-28T00:00:00Z",
            )
        )
        triggers[nid] = [f"триггер_{i}_{k}" for k in range(10)]

    ev = Event(
        id=1,
        session_id="s1",
        event_seq=1,
        role="user",
        trust_tier="U",
        content="Обсуждаем узлы 0..14.",
        tool_name=None,
        tool_call_id=None,
        source="cli_chat",
        external_id=None,
        content_hash="h",
        sleep_status="pending",
        sleep_run_id=None,
        processed_at=None,
        created_at="2026-12-28T00:00:00Z",
    )
    msgs = build_phase1_messages(
        batch_events=[ev],
        existing_l1_nodes=nodes,
        triggers_by_node=triggers,
        l0_nodes=(),
        open_conflicts=(),
        pre_retrieval_max_tokens=900,
        pre_retrieval_n1_limit=2,
    )
    user_body = msgs[1]["content"]
    pre_section = user_body.split("\n\n=== События батча")[0]
    assert estimate_tokens(pre_section) <= 900
    # Top-2 rendered in N1, tail rendered in N2, and excess truncated with note
    assert "n1_full: Очень подробный полный текст узла 0." in pre_section
    assert "n1_full: Очень подробный полный текст узла 1." in pre_section
    assert "n2_summary: Компактная сводка узла 2." in pre_section
    assert "n1_full: Очень подробный полный текст узла 2." not in pre_section
    # Tail triggers capped at 6
    assert "триггер_2_5" in pre_section
    assert "триггер_2_6" not in pre_section


def test_step2_phase1_context_overflow_shrinks_pre_retrieval_and_bisects_without_escalation(
    tmp_path: Path,
) -> None:
    """Step 2: HTTP 400 context overflow in Phase 1 first shrinks pre-retrieval (N2-only / empty),
    NEVER appends broken JSON, and if still overflowing on multi-turn batch goes straight to bisect
    without wasting escalation retries.
    """
    from ai_memory.llm.client import OpenAICompatClient

    cfg = MemoryConfig(
        data_dir=tmp_path,
        sleep=SleepConfig(
            max_phase_retries=3,
            escalation_retries=2,
            strict_batch_atomicity=True,
            pre_retrieval_n1_limit=4,
            pre_retrieval_max_tokens=1500,
        ),
    )
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        store.ensure_session("s1")
        e0, _ = store.append_event(session_id="s1", role="user", content="seed", sleep_status="processed")
        store.create_node(
            NodeCreateInput(
                node_id="n_exist",
                node_type="fact",
                title="Сервис Альфа",
                beacon="Сервис Альфа",
                n2_summary="Компактная сводка Альфа.",
                n1_full="Полное описание сервиса Альфа. " * 20,
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "seed"),),
                triggers=(TriggerInput("Альфа"),),
            )
        )
        snaps.save("base", {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": 1}, store.export_l1_snapshot())

        e1, _ = store.append_event(session_id="s1", role="user", content="Сервис Альфа переехал на порт 7001.", increment_seq=True)
        store.append_event(session_id="s1", role="assistant", content="Понял, 7001.", event_seq=1)
        e3, _ = store.append_event(session_id="s1", role="user", content="Сервис Альфа использует протокол gRPC.", increment_seq=True)
        store.append_event(session_id="s1", role="assistant", content="Понял, gRPC.", event_seq=2)

        seen_bodies: list[dict[str, Any]] = []
        call_idx = {"i": 0}

        def handler(body: dict[str, Any], _headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
            seen_bodies.append(body)
            i = call_idx["i"]
            call_idx["i"] += 1
            # Call 0 (stage 0, full N1 pre-retrieval): HTTP 400 context length overflow!
            if i == 0:
                return 400, {"error": "This model's maximum context length is 24586 tokens"}
            # Call 1 (stage 1, compact N2 pre-retrieval): HTTP 400 again!
            if i == 1:
                return 400, {"error": "Prompt exceeds n_ctx context window"}
            # Call 2 (stage 2, omitted pre-retrieval): STILL HTTP 400 -> must go straight to bisect (0 escalation)!
            if i == 2:
                return 400, {"error": "context_length_exceeded"}
            # Calls 3 & 4: bisected left & right 1-turn halves succeed with empty no-op extract!
            return 200, make_chat_response(json.dumps(_empty_p1(), ensure_ascii=False))

        with OpenAICompatClient.from_mock_handler(cfg.archivist_llm, handler) as client:
            series = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=client, snapshots=snaps
            ).run_sleep()

        # Parent failed + 2 bisected halves succeeded
        assert len(series.runs) == 3
        assert series.runs[0].status == "failed"
        assert series.pending_remaining == 0
        # Verify stage 0 had n1_full, stage 1 downgraded to n2_summary, stage 2 omitted pre-retrieval!
        assert "n1_full: Полное описание сервиса Альфа." in seen_bodies[0]["messages"][1]["content"]
        assert "n2_summary: Компактная сводка Альфа." in seen_bodies[1]["messages"][1]["content"]
        assert "n1_full: Полное описание сервиса Альфа." not in seen_bodies[1]["messages"][1]["content"]
        assert "pre-retrieval" not in seen_bodies[2]["messages"][1]["content"]
        # ZERO escalation calls (all 5 calls stayed at base temperature 0.0!)
        assert [b["temperature"] for b in seen_bodies] == [0.0, 0.0, 0.0, 0.0, 0.0]


def test_step2_split_retry_truncation_never_appends_broken_raw_and_compact_excerpt_on_tight_ctx(
    tmp_path: Path,
) -> None:
    """Step 2: (1) Truncated JSON (finish_reason='length' / Unterminated string) resets messages
    cleanly without appending broken raw_text; (2) Tier-2 error exceeding max_retry_context_tokens
    sends a compact targeted excerpt instead of full raw_text.
    """
    from ai_memory.llm.client import OpenAICompatClient

    cfg = MemoryConfig(
        data_dir=tmp_path,
        sleep=SleepConfig(
            max_phase_retries=3,
            escalation_retries=0,
            max_retry_context_tokens=2048,
        ),
    )
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        store.ensure_session("s1")
        e1, _ = store.append_event(
            session_id="s1",
            role="user",
            content="Решили выбрать протокол HTTP/3 для шлюза.",
            increment_seq=True,
        )

        # Giant Tier-2 invalid payload (> 2048 tokens) with 1 bad quote on add_nodes[0]
        giant_bad_p1 = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_big",
                    "node_type": "fact",
                    "title": "Протокол шлюза",
                    "n1_full": "Подробное описание протокола HTTP/3. " * 250,
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["HTTP/3"],
                    "sources": [{"event_id": e1.id, "quote": "несуществующая цитата"}],
                    "propose_l0_reason": None,
                }
            ]
        )
        good_p1 = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_ok",
                    "node_type": "fact",
                    "title": "Протокол HTTP/3",
                    "n1_full": "Выбран протокол HTTP/3 для шлюза.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["HTTP/3"],
                    "sources": [{"event_id": e1.id, "quote": "выбрать протокол HTTP/3 для шлюза"}],
                    "propose_l0_reason": None,
                }
            ]
        )
        good_p3 = {
            "compressed_nodes": [
                {"node_id": "d_ok", "n2_summary": "Выбран HTTP/3.", "beacon": "HTTP/3 шлюз", "extra_levels": []}
            ]
        }

        seen: list[dict[str, Any]] = []
        raw_responses = [
            # Attempt 1 (Phase 1): truncated JSON with finish_reason="length"
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": '{"add_nodes": [{"draft_id": "d_trunc'},
                    }
                ]
            },
            # Attempt 2 (Phase 1): huge valid JSON failing Tier-2 quote check (> max_retry_context_tokens)
            make_chat_response(json.dumps(giant_bad_p1, ensure_ascii=False)),
            # Attempt 3 (Phase 1): clean corrected response
            make_chat_response(json.dumps(good_p1, ensure_ascii=False)),
            # Phase 3: valid compression
            make_chat_response(json.dumps(good_p3, ensure_ascii=False)),
        ]
        idx = {"i": 0}

        def handler(body: dict[str, Any], _headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
            seen.append(body)
            res = raw_responses[idx["i"]]
            idx["i"] += 1
            return 200, res

        with OpenAICompatClient.from_mock_handler(cfg.archivist_llm, handler) as client:
            series = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=client, snapshots=snaps
            ).run_sleep()

        assert series.runs[0].status == "committed"
        # Retry after truncation (call 1) MUST NOT contain broken raw_text or an assistant message!
        call1_roles = [m["role"] for m in seen[1]["messages"]]
        assert "assistant" not in call1_roles
        assert "d_trunc" not in json.dumps(seen[1]["messages"], ensure_ascii=False)
        # Retry after huge Tier-2 failure (call 2) exceeded 2048 tok -> sent targeted excerpt, NOT full assistant raw_text!
        call2_roles = [m["role"] for m in seen[2]["messages"]]
        assert "assistant" not in call2_roles
        assert "Проблемные фрагменты" in seen[2]["messages"][-1]["content"]
        assert "d_big" in seen[2]["messages"][-1]["content"]


def test_step2_stuck_escalation_temperature_and_early_loop_break(tmp_path: Path) -> None:
    """Step 2: identical repeated Tier-2 error at temp 0.0 triggers early loop-break into
    escalation (0.25 -> 0.45) and commits cleanly when 0.45 succeeds.
    """
    cfg = MemoryConfig(
        data_dir=tmp_path,
        sleep=SleepConfig(max_phase_retries=3, escalation_retries=2),
    )
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        store.ensure_session("s1")
        e1, _ = store.append_event(
            session_id="s1",
            role="user",
            content="Релизная ветка называется Меркурий-9.",
            increment_seq=True,
        )
        bad_p1 = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_m",
                    "node_type": "fact",
                    "title": "Ветка",
                    "n1_full": "Ветка Меркурий-9.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["Меркурий-9"],
                    "sources": [{"event_id": e1.id, "quote": "выдуманная цитата"}],
                    "propose_l0_reason": None,
                }
            ]
        )
        good_p1 = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_m",
                    "node_type": "fact",
                    "title": "Ветка Меркурий-9",
                    "n1_full": "Релизная ветка называется Меркурий-9.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["Меркурий-9"],
                    "sources": [{"event_id": e1.id, "quote": "ветка называется Меркурий-9"}],
                    "propose_l0_reason": None,
                }
            ]
        )
        good_p3 = {
            "compressed_nodes": [
                {"node_id": "d_m", "n2_summary": "Ветка Меркурий-9.", "beacon": "Меркурий-9", "extra_levels": []}
            ]
        }

        with ScriptedLLMHarness(
            [
                # Attempt 1 (temp 0.0): bad quote
                make_chat_response(json.dumps(bad_p1, ensure_ascii=False)),
                # Attempt 2 (temp 0.0): IDENTICAL bad quote -> early break (skips 3rd 0.0 attempt!)
                make_chat_response(json.dumps(bad_p1, ensure_ascii=False)),
                # Escalation 1 (temp 0.25): still bad quote
                make_chat_response(json.dumps(bad_p1, ensure_ascii=False)),
                # Escalation 2 (temp 0.45): succeeds!
                make_chat_response(json.dumps(good_p1, ensure_ascii=False)),
                # Phase 3 (temp 0.0): succeeds on 1st try
                make_chat_response(json.dumps(good_p3, ensure_ascii=False)),
            ]
        ) as harness:
            series = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=harness.client, snapshots=snaps
            ).run_sleep()

        assert series.runs[0].status == "committed"
        assert series.pending_remaining == 0
        # Phase 1 temps: [0.0, 0.0, 0.25, 0.45], Phase 3 temp: [0.0]
        assert [r["temperature"] for r in harness.requests] == [0.0, 0.0, 0.25, 0.45, 0.0]
        assert series.runs[0].phase_retries["phase1"] == 3
        assert series.runs[0].phase_retries["phase3"] == 0


def test_step2_phase3_per_node_fallback_rescues_missing_and_forbidden_items(
    tmp_path: Path,
) -> None:
    """Step 2: when Phase 3 fails batch retries + escalation, per-node fallback keeps ONLY
    cleanly validated items (never items with forbidden fields like n1_full), compresses each
    remaining node 1-by-1 (with 0.0 -> 0.25 escalation if needed), and commits atomically.
    """
    cfg = MemoryConfig(
        data_dir=tmp_path,
        sleep=SleepConfig(max_phase_retries=2, escalation_retries=1),
    )
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        store.ensure_session("s1")
        e1, _ = store.append_event(
            session_id="s1",
            role="user",
            content="Фиксируем три модуля: Гамма-1, Дельта-2 и Эпсилон-3.",
            increment_seq=True,
        )
        p1 = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_1",
                    "node_type": "fact",
                    "title": "Гамма-1",
                    "n1_full": "Модуль Гамма-1 отвечает за сеть.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["Гамма-1"],
                    "sources": [{"event_id": e1.id, "quote": "три модуля: Гамма-1"}],
                    "propose_l0_reason": None,
                },
                {
                    "draft_id": "d_2",
                    "node_type": "fact",
                    "title": "Дельта-2",
                    "n1_full": "Модуль Дельта-2 отвечает за диск.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["Дельта-2"],
                    "sources": [{"event_id": e1.id, "quote": "Гамма-1, Дельта-2 и Эпсилон-3"}],
                    "propose_l0_reason": None,
                },
                {
                    "draft_id": "d_3",
                    "node_type": "fact",
                    "title": "Эпсилон-3",
                    "n1_full": "Модуль Эпсилон-3 отвечает за кэш.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["Эпсилон-3"],
                    "sources": [{"event_id": e1.id, "quote": "Дельта-2 и Эпсилон-3"}],
                    "propose_l0_reason": None,
                },
            ]
        )
        # Batch P3 attempts always return:
        # - d_1 VALID (should be preserved!)
        # - d_2 DIRTY (includes forbidden field n1_full -> MUST NOT be cached as valid!)
        # - d_3 MISSING
        bad_batch_p3 = {
            "compressed_nodes": [
                {"node_id": "d_1", "n2_summary": "Модуль Гамма-1.", "beacon": "Гамма-1", "extra_levels": []},
                {
                    "node_id": "d_2",
                    "n2_summary": "Модуль Дельта-2.",
                    "beacon": "Дельта-2",
                    "n1_full": "FORBIDDEN!",
                    "extra_levels": [],
                },
            ]
        }
        good_single_d2 = {
            "compressed_nodes": [
                {"node_id": "d_2", "n2_summary": "Модуль Дельта-2 (диск).", "beacon": "Дельта-2", "extra_levels": []}
            ]
        }
        bad_single_d3 = {
            "compressed_nodes": [
                {
                    "node_id": "d_3",
                    "n2_summary": "Модуль Эпсилон-3.",
                    "beacon": "Слишком длинный маяк из семи лишних слов",
                    "extra_levels": [],
                }
            ]
        }
        good_single_d3 = {
            "compressed_nodes": [
                {"node_id": "d_3", "n2_summary": "Модуль Эпсилон-3 (кэш).", "beacon": "Эпсилон-3", "extra_levels": []}
            ]
        }

        with ScriptedLLMHarness(
            [
                make_chat_response(json.dumps(p1, ensure_ascii=False)),
                # Batch P3: attempt 1 (0.0), attempt 2 (0.0), escalation 1 (0.25) -> all fail
                make_chat_response(json.dumps(bad_batch_p3, ensure_ascii=False)),
                make_chat_response(json.dumps(bad_batch_p3, ensure_ascii=False)),
                make_chat_response(json.dumps(bad_batch_p3, ensure_ascii=False)),
                # Per-node fallback: skips d_1! Compresses d_2 (0.0 succeeds) and d_3 (0.0 fails -> 0.25 succeeds)
                make_chat_response(json.dumps(good_single_d2, ensure_ascii=False)),
                make_chat_response(json.dumps(bad_single_d3, ensure_ascii=False)),
                make_chat_response(json.dumps(good_single_d3, ensure_ascii=False)),
            ]
        ) as harness:
            series = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=harness.client, snapshots=snaps
            ).run_sleep()

        assert len(series.runs) == 1
        assert series.runs[0].status == "committed"
        assert series.pending_remaining == 0
        # Verify temperatures: P1(0.0), P3 batch(0.0, 0.0, 0.25), P3 single d_2(0.0), d_3(0.0, 0.25)
        assert [r["temperature"] for r in harness.requests] == [0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.25]
        # Verify d_1 was NOT re-requested in per-node fallback calls (requests[4..6])
        assert "d_1" not in harness.requests[4]["messages"][1]["content"]
        assert "d_2" in harness.requests[4]["messages"][1]["content"]
        assert "d_3" in harness.requests[5]["messages"][1]["content"]
        # All 3 nodes committed atomically with clean N2 summaries
        by_title = {n.title: n for n in store.export_l1_snapshot().nodes}
        assert set(by_title) == {"Гамма-1", "Дельта-2", "Эпсилон-3"}
        assert by_title["Дельта-2"].n2_summary == "Модуль Дельта-2 (диск)."
        assert by_title["Эпсилон-3"].n2_summary == "Модуль Эпсилон-3 (кэш)."


def test_step2_phase3_context_overflow_jumps_straight_to_per_node_fallback(
    tmp_path: Path,
) -> None:
    """Step 2: HTTP 400 context overflow in batch Phase 3 skips batch retries/escalation and
    immediately rescues all nodes via 1-by-1 per-node fallback.
    """
    from ai_memory.llm.client import OpenAICompatClient

    cfg = MemoryConfig(
        data_dir=tmp_path,
        sleep=SleepConfig(max_phase_retries=3, escalation_retries=2),
    )
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        store.ensure_session("s1")
        e1, _ = store.append_event(
            session_id="s1", role="user", content="Факты: Омега-1 и Сигма-2.", increment_seq=True
        )
        p1 = _empty_p1(
            add_nodes=[
                {
                    "draft_id": "d_a",
                    "node_type": "fact",
                    "title": "Омега-1",
                    "n1_full": "Модуль Омега-1.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["Омега-1"],
                    "sources": [{"event_id": e1.id, "quote": "Факты: Омега-1"}],
                    "propose_l0_reason": None,
                },
                {
                    "draft_id": "d_b",
                    "node_type": "fact",
                    "title": "Сигма-2",
                    "n1_full": "Модуль Сигма-2.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["Сигма-2"],
                    "sources": [{"event_id": e1.id, "quote": "Омега-1 и Сигма-2"}],
                    "propose_l0_reason": None,
                },
            ]
        )
        seen_temps: list[float] = []
        step = {"i": 0}

        def handler(body: dict[str, Any], _headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
            seen_temps.append(body["temperature"])
            i = step["i"]
            step["i"] += 1
            if i == 0:
                return 200, make_chat_response(json.dumps(p1, ensure_ascii=False))
            if i == 1:
                return 400, {"error": "maximum context length exceeded"}
            if i == 2:
                return 200, make_chat_response(
                    json.dumps(
                        {"compressed_nodes": [{"node_id": "d_a", "n2_summary": "Омега-1.", "beacon": "Омега-1", "extra_levels": []}]},
                        ensure_ascii=False,
                    )
                )
            return 200, make_chat_response(
                json.dumps(
                    {"compressed_nodes": [{"node_id": "d_b", "n2_summary": "Сигма-2.", "beacon": "Сигма-2", "extra_levels": []}]},
                    ensure_ascii=False,
                )
            )

        with OpenAICompatClient.from_mock_handler(cfg.archivist_llm, handler) as client:
            series = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=client, snapshots=snaps
            ).run_sleep()

        assert series.runs[0].status == "committed"
        # Exactly 4 calls total: P1(0.0), batch P3 overflow(0.0), single d_a(0.0), single d_b(0.0)
        assert seen_temps == [0.0, 0.0, 0.0, 0.0]
        assert len(store.export_l1_snapshot().nodes) == 2


def test_step2_minor1_and_minor2_retry_budget_plain_fb_and_stage0_to_stage2_skip(
    tmp_path: Path,
) -> None:
    """Step 2 MINOR-1..2 regressions:
    1) _build_retry_messages returns compact plain_fb (never appends targeted excerpt past budget)
       when base + fb already exhaust max_retry_context_tokens;
    2) minimal pre-retrieval config (max_tokens=256, n1_limit=0) jumps stage 0 -> stage 2
       directly on overflow instead of re-sending an identical stage 1 prompt.
    """
    from ai_memory.core.models import ValidationErrorDetail
    from ai_memory.llm.client import OpenAICompatClient
    from ai_memory.pipelines.sleep import _build_retry_messages

    # 1) MINOR-1: tight remaining budget -> compact plain_fb without targeted excerpt
    big_base = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Длинный текст батча. " * 400},
    ]
    err = ValidationErrorDetail("add_node", 0, "sources", "QUOTE_NOT_FOUND", "bad quote")
    msgs = _build_retry_messages(
        base_messages=big_base,
        phase="phase1",
        last_payload=_empty_p1(add_nodes=[{"draft_id": "d_1", "title": "T"}]),
        last_raw_text='{"add_nodes": [{"draft_id": "d_1"}]}',
        errors=(err,),
        max_retry_context_tokens=2048,
    )
    assert [m["role"] for m in msgs] == ["system", "user", "user"]
    assert "Проблемные фрагменты" not in msgs[-1]["content"]
    assert "QUOTE_NOT_FOUND" in msgs[-1]["content"]

    # 2) MINOR-2: minimal pre-retrieval (256 tok, n1_limit=0) jumps straight from stage 0 to stage 2!
    cfg = MemoryConfig(
        data_dir=tmp_path,
        sleep=SleepConfig(
            max_phase_retries=2,
            escalation_retries=0,
            pre_retrieval_max_tokens=256,
            pre_retrieval_n1_limit=0,
        ),
    )
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        store.ensure_session("s1")
        e0, _ = store.append_event(session_id="s1", role="user", content="seed", sleep_status="processed")
        store.create_node(
            NodeCreateInput(
                node_id="n_min",
                node_type="fact",
                title="Модуль Бета",
                beacon="Модуль Бета",
                n2_summary="Кратко о модуле Бета.",
                n1_full="Полный текст модуля Бета.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "seed"),),
                triggers=(TriggerInput("Бета"),),
            )
        )
        snaps.save("base", {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": 1}, store.export_l1_snapshot())
        store.append_event(session_id="s1", role="user", content="Обновляем модуль Бета.", increment_seq=True)

        seen_user_prompts: list[str] = []

        def handler(body: dict[str, Any], _headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
            seen_user_prompts.append(body["messages"][1]["content"])
            if len(seen_user_prompts) == 1:
                return 400, {"error": "maximum context length exceeded"}
            return 200, make_chat_response(json.dumps(_empty_p1(), ensure_ascii=False))

        with OpenAICompatClient.from_mock_handler(cfg.archivist_llm, handler) as client:
            series = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=client, snapshots=snaps
            ).run_sleep()

        assert series.pending_remaining == 0
        assert len(seen_user_prompts) == 2
        # Call 0 had N2 pre-retrieval; Call 1 skipped identical stage 1 and jumped directly to stage 2 (no pre-retrieval)!
        assert "pre-retrieval" in seen_user_prompts[0]
        assert "pre-retrieval" not in seen_user_prompts[1]
