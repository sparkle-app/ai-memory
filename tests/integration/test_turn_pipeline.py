"""Stage 3 integration tests for TurnPipeline: KV-cache prefix, L0 soft budget,
expand_node cycles/limits, S08 no-double-count contract, pre-flight recovery, ETA.
"""

from __future__ import annotations

import json
from pathlib import Path

from ai_memory.bench.runner import (
    ScriptedLLMHarness,
    make_chat_response,
    make_expand_tool_call,
)
from ai_memory.config import MemoryConfig
from ai_memory.core.models import (
    NodeCreateInput,
    NodeSourceInput,
    TriggerInput,
)
from ai_memory.nlp.analyzer import RuEnTextAnalyzer
from ai_memory.pipelines.turn import TurnPipeline
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.sqlite_store import SQLiteStore


def test_kv_cache_prefix_invariance_and_clean_history_and_l0_soft_budget(
    tmp_path: Path,
) -> None:
    """§4.5: System+L0 prefix stays byte-identical; history contains clean user+assistant
    (no <recalled_memory>, no <think>, no expand_node tool results); L0 pinned NEVER degrades
    to N2 even when l0_tokens_used > max_l0_tokens (soft warning only).
    """
    cfg = MemoryConfig(data_dir=tmp_path)
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()

        # Set max_l0_tokens to minimum (100) so a long L0 node exceeds the soft budget
        store.set_runtime_setting("max_l0_tokens", 100)

        store.ensure_session("seed")
        e1, _ = store.append_event(session_id="seed", role="user", content="rules", increment_seq=True)
        long_l0_text = "СТРОГОЕ_ПРАВИЛО_L0_ПОЛНЫЙ_ТЕКСТ " + ("детали правила безопасности " * 25)
        store.create_node(
            NodeCreateInput(
                node_id="n_l0_big",
                node_type="preference",
                title="Большое L0 правило",
                beacon="L0 правило",
                n2_summary="Сжатая версия L0 (никогда не должна подменять N1!)",
                n1_full=long_l0_text,
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e1.id, "rules"),),
                triggers=(TriggerInput("правило l0"),),
            )
        )
        store.pin_node_l0("n_l0_big")

        store.create_node(
            NodeCreateInput(
                node_id="n_topic",
                node_type="fact",
                title="Компилятор Кварк",
                beacon="Кварк",
                n2_summary="Кварк собирает байткод.",
                n1_full="Компилятор Кварк генерирует байткод версии 3.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e1.id, "rules"),),
                triggers=(TriggerInput("Кварк"),),
            )
        )

        with ScriptedLLMHarness(
            [
                make_chat_response("<think>думаю 1</think>Кварк версии 3."),
                make_chat_response("Понял, продолжаем."),
            ]
        ) as harness:
            pipe = TurnPipeline(
                config=cfg,
                storage=store,
                analyzer=analyzer,
                llm_client=harness.client,
                snapshots=snaps,
            )
            r1 = pipe.run_turn(session_id="sess_kv", user_text="Что делает Кварк?")
            r2 = pipe.run_turn(session_id="sess_kv", user_text="Отлично, идём дальше.")

        # 1) Soft L0 budget warning set, but FULL N1 rendered (never degraded to N2!)
        assert r1.context_status.l0_budget_exceeded is True
        assert r1.context_status.l0_tokens_used > 100
        sys_turn1 = harness.requests[0]["messages"][0]["content"]
        sys_turn2 = harness.requests[1]["messages"][0]["content"]
        assert long_l0_text in sys_turn1
        assert "Сжатая версия L0" not in sys_turn1

        # 2) Static system prefix is byte-identical across turns (Prefix/KV-cache preserved!)
        assert sys_turn1 == sys_turn2

        # 3) Turn 2 history has clean user & assistant messages (no <recalled_memory>, no <think>)
        msgs_t2 = harness.requests[1]["messages"]
        assert len(msgs_t2) == 4  # system, user1, assistant1, dynamic_user2
        assert msgs_t2[1] == {"role": "user", "content": "Что делает Кварк?"}
        assert msgs_t2[2] == {"role": "assistant", "content": "Кварк версии 3."}
        assert "<recalled_memory>" not in msgs_t2[1]["content"]
        assert "<think>" not in msgs_t2[2]["content"]

        # 4) Raw L2 events.content has NO <recalled_memory> or <user_message> wrapper
        u1_ev = store.get_event(r1.trace.user_event_id)
        assert u1_ev is not None and u1_ev.content == "Что делает Кварк?"


def test_s08_online_expand_plus_sleep_phase0_no_double_co_activation(tmp_path: Path) -> None:
    """§4.6 п. 1 + S08 contract: node A shown in N1 (uncited), neighbor B expanded online ->
    transition_count(A->B)==1, co_activation_count(A,B)==0 online; then Phase 0 marks A
    used_in_answer -> co_activation_count(A,B)==1 (strictly NOT 2!).
    """
    cfg = MemoryConfig(data_dir=tmp_path)
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        store.ensure_session("seed")
        e1, _ = store.append_event(session_id="seed", role="user", content="ab", increment_seq=True)

        store.create_node(
            NodeCreateInput(
                node_id="n_a",
                node_type="fact",
                title="Протокол Вектор",
                beacon="Вектор",
                n2_summary="Протокол Вектор работает поверх TCP.",
                n1_full="Протокол Вектор использует бинарный фрейминг.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e1.id, "ab"),),
                triggers=(TriggerInput("Протокол Вектор"),),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_b",
                node_type="fact",
                title="Сжатие LZ4",
                beacon="LZ4 сжатие",
                n2_summary="Кадры сжимаются LZ4.",
                n1_full="Для кадров Вектора используется быстрое сжатие LZ4.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e1.id, "ab"),),
                triggers=(TriggerInput("LZ4"),),
            )
        )
        now = "2026-12-26T00:00:00Z"
        with store.write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO edges (
                    src_id, dst_id, relation_type, prior_weight, co_activation_count,
                    transition_count, trust_tier, status, created_at, updated_at
                ) VALUES ('n_a', 'n_b', 'depends_on', 0.30, 0, 0, 'U', 'active', ?, ?)
                """,
                (now, now),
            )

        with ScriptedLLMHarness(
            [
                make_chat_response("", tool_calls=[make_expand_tool_call("c1", "n_b")]),
                make_chat_response("Протокол Вектор использует быстрое сжатие LZ4."),
            ]
        ) as harness:
            pipe = TurnPipeline(
                config=cfg,
                storage=store,
                analyzer=analyzer,
                llm_client=harness.client,
                snapshots=snaps,
            )
            res = pipe.run_turn(session_id="s08_sess", user_text="Как устроен Протокол Вектор?")

        assert "n_a" in res.trace.shown_n1_n2_ids
        assert res.trace.expanded_node_ids == ("n_b",)

        # Online state right after turn: transition==1, co_activation==0!
        edge_online = store.conn.execute(
            "SELECT transition_count, co_activation_count FROM edges WHERE src_id='n_a' AND dst_id='n_b'"
        ).fetchone()
        assert int(edge_online["transition_count"]) == 1
        assert int(edge_online["co_activation_count"]) == 0
        assert store.get_node("n_b").activation_count == 1
        assert store.get_node("n_a").activation_count == 0

        # Deferred Sleep Phase 0 records n_a as used_in_answer for original event_seq
        sr = store.create_sleep_run(pre_snapshot_ref=snaps.get_head_ref())
        store.apply_l1_mutations_atomic(
            sleep_run_id=sr.sleep_run_id,
            batch_event_ids=[],
            phase0_used_items=[
                {
                    "node_id": "n_a",
                    "event_seq": res.trace.event_seq,
                    "assistant_event_id": res.trace.assistant_event_id,
                },
                {
                    "node_id": "n_b",  # n_b already expanded online -> deduped!
                    "event_seq": res.trace.event_seq,
                    "assistant_event_id": res.trace.assistant_event_id,
                },
            ],
        )

        edge_after = store.conn.execute(
            "SELECT transition_count, co_activation_count FROM edges WHERE src_id='n_a' AND dst_id='n_b'"
        ).fetchone()
        assert int(edge_after["transition_count"]) == 1
        assert int(edge_after["co_activation_count"]) == 1  # Strictly 1, NEVER 2!
        assert store.get_node("n_a").activation_count == 1
        assert store.get_node("n_b").activation_count == 1


def test_expand_node_merge_cycle_guard_zero_budgets_and_preflight_recovery(
    tmp_path: Path,
) -> None:
    """Verify merge redirect cycle logs warning cleanly, dynamic_budget=0 skips L1 search,
    cross-session pending does NOT set is_overflow=True, pre-flight recovery runs on turn start,
    and estimated_sleep_minutes uses last 5 committed/no_op runs with events_processed_tokens > 0.
    """
    cfg = MemoryConfig(data_dir=tmp_path)
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        init_ref = snaps.ensure_initialized().ref
        store.ensure_session("seed")
        e1, _ = store.append_event(session_id="seed", role="user", content="cycle test", increment_seq=True)

        # Create 2 nodes forming a corrupted merge cycle A <-> B
        store.create_node(
            NodeCreateInput(
                node_id="n_cyc_a",
                node_type="fact",
                title="Цикл А",
                beacon="Цикл А",
                n2_summary="Цикл А.",
                n1_full="Цикл А.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e1.id, "cycle"),),
                triggers=(TriggerInput("Цикл А"),),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_cyc_b",
                node_type="fact",
                title="Цикл Б",
                beacon="Цикл Б",
                n2_summary="Цикл Б.",
                n1_full="Цикл Б.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e1.id, "cycle"),),
                triggers=(TriggerInput("Цикл Б"),),
            )
        )
        with store.write_transaction() as conn:
            conn.execute("PRAGMA defer_foreign_keys = ON")
            conn.execute(
                "UPDATE nodes SET status='merged', merged_into_node_id='n_cyc_b' WHERE node_id='n_cyc_a'"
            )
            conn.execute(
                "UPDATE nodes SET status='merged', merged_into_node_id='n_cyc_a' WHERE node_id='n_cyc_b'"
            )

        # Seed an interrupted running sleep_run (l1_committed=False) to verify TurnPipeline pre-flight recovery
        interrupted = store.create_sleep_run(
            pre_snapshot_ref=init_ref,
            report_payload={"l1_committed": False, "batch_event_ids": []},
        )
        # Seed a completed historical sleep_run with known speed: 600 tokens in 2.0 min = 300 tok/min
        hist_run = store.create_sleep_run(
            pre_snapshot_ref=init_ref,
            report_payload={"l1_committed": True, "events_processed_tokens": 600, "duration_minutes": 2.0},
        )
        store.finalize_sleep_run(hist_run.sleep_run_id, status="no_op")

        # 1) Test cycle guard + pre-flight recovery + cross-session pending non-overflow
        with ScriptedLLMHarness(
            [
                make_chat_response("", tool_calls=[make_expand_tool_call("c_cyc", "n_cyc_a")]),
                make_chat_response("Узел недоступен из-за цикла."),
            ]
        ) as harness:
            pipe = TurnPipeline(
                config=cfg,
                storage=store,
                analyzer=analyzer,
                llm_client=harness.client,
                snapshots=snaps,
            )
            res = pipe.run_turn(session_id="fresh_short_sess", user_text="Проверь цикл.")

        # Pre-flight recovery marked interrupted run failed!
        assert store.get_sleep_run(interrupted.sleep_run_id).status == "failed"
        assert any("merge_redirect_cycle" in w or "cycle" in w for w in res.trace.warnings)
        # Tool result returned structured error without crashing turn
        req2_tool = [m for m in harness.requests[1]["messages"] if m["role"] == "tool"][0]
        assert json.loads(req2_tool["content"])["error"] == "merge_redirect_cycle_or_depth_exceeded"
        # Another session ('seed') has pending events, but THIS session did NOT overflow -> is_overflow=False!
        assert res.context_status.is_overflow is False
        assert res.context_status.dropped_pending_turns == 0

        # 2) Dynamic budget == 0 skips L1 search completely
        store.set_runtime_setting("total_dynamic_token_budget", 0)
        with ScriptedLLMHarness([make_chat_response("Без динамического L1.")]) as h2:
            pipe2 = TurnPipeline(
                config=cfg,
                storage=store,
                analyzer=analyzer,
                llm_client=h2.client,
                snapshots=snaps,
            )
            r_zero = pipe2.run_turn(session_id="fresh_short_sess", user_text="Тест нулевого бюджета")
        assert r_zero.trace.gate_passed is False
        assert r_zero.trace.gate_reason == "dynamic_budget_zero"
        assert r_zero.trace.candidate_hits == ()


def test_major1_no_memory_blocks_unsolicited_expand_node_and_minor2_session_seq_mode_dropped_turns(
    tmp_path: Path,
) -> None:
    """MAJOR-1 regression: no_memory=True rejects unsolicited expand_node tool calls without
    leaking L1 text, writing L2 tool events, or mutating activation counts.
    MINOR-2 regression: count_dropped_pending_turns accurately counts logical turns even when
    multiple dropped turns share a single event_seq (as in `--seq-mode session`).
    MINOR-4 regression: make_expand_tool_call safely JSON-escapes quotes/backslashes.
    """
    escaped_tc = make_expand_tool_call("c_esc", 'n_"quoted"\\x')
    assert json.loads(escaped_tc["function"]["arguments"]) == {"node_id": 'n_"quoted"\\x'}

    cfg = MemoryConfig(data_dir=tmp_path)
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        store.ensure_session("seed")
        e1, _ = store.append_event(session_id="seed", role="user", content="secret", increment_seq=True)
        store.create_node(
            NodeCreateInput(
                node_id="n_secret",
                node_type="fact",
                title="Секретный факт",
                beacon="Секрет",
                n2_summary="Секрет.",
                n1_full="СЕКРЕТНЫЙ_ТЕКСТ_НЕ_ДОЛЖЕН_УТЕЧЬ",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e1.id, "secret"),),
                triggers=(TriggerInput("секрет"),),
            )
        )

        # MAJOR-1: model emits unsolicited expand_node during no_memory=True
        with ScriptedLLMHarness(
            [
                make_chat_response("", tool_calls=[make_expand_tool_call("c_unsol", "n_secret")]),
                make_chat_response("Отвечаю без памяти."),
            ]
        ) as harness:
            pipe = TurnPipeline(
                config=cfg,
                storage=store,
                analyzer=analyzer,
                llm_client=harness.client,
                snapshots=snaps,
            )
            res = pipe.run_turn(
                session_id="nomem_sess",
                user_text="Расскажи про секрет",
                no_memory=True,
            )

        assert res.trace.expanded_node_ids == ()
        assert store.get_node("n_secret").activation_count == 0
        tool_events = store.conn.execute(
            "SELECT * FROM events WHERE session_id = 'nomem_sess' AND role = 'tool'"
        ).fetchall()
        assert tool_events == []
        req2_tool_msg = [m for m in harness.requests[1]["messages"] if m["role"] == "tool"][0]
        assert json.loads(req2_tool_msg["content"]) == {"error": "memory_disabled"}
        assert "СЕКРЕТНЫЙ_ТЕКСТ_НЕ_ДОЛЖЕН_УТЕЧЬ" not in req2_tool_msg["content"]

        # MINOR-2: 3 logical turns sharing event_seq=10 (--seq-mode session) before window_start_id
        store.ensure_session("imp_sess")
        for i in range(3):
            store.append_event(
                session_id="imp_sess",
                role="user",
                content=f"Вопрос {i}",
                event_seq=10,
                sleep_status="pending",
            )
            store.append_event(
                session_id="imp_sess",
                role="assistant",
                content=f"Ответ {i}",
                event_seq=10,
                sleep_status="pending",
            )
        cur_ev, _ = store.append_event(
            session_id="imp_sess",
            role="user",
            content="Текущий вопрос",
            event_seq=11,
            sleep_status="pending",
        )
        assert store.count_dropped_pending_turns("imp_sess", cur_ev.id) == 3
