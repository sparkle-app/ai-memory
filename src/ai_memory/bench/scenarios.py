"""Acceptance scenarios registry for `ai-memory bench`.

Incremental rollout per docs/ROADMAP_MVP.md:
- Stage 3: S02, S03, S07, S09 (online pipeline + retrieval + Zero-Inject + expand_node + pending fallback)
- Stage 4: S01, S04-S06, S08, S10-S14
- Stage 5: S15 (full 15/15 deterministic PASS)
- Stage 6: live mode on LM Studio
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

DeterministicFn = Callable[[Path], tuple[dict[str, bool], dict[str, Any]]]


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    """Registration metadata and deterministic runner for one S01-S15 scenario."""

    scenario_id: str
    name: str
    run_deterministic: DeterministicFn


def _init_env(
    data_dir: Path,
) -> tuple[MemoryConfig, SQLiteStore, GitSnapshotStore, RuEnTextAnalyzer]:
    cfg = MemoryConfig(data_dir=data_dir)
    analyzer = RuEnTextAnalyzer()
    store = SQLiteStore(data_dir, analyzer=analyzer)
    snaps = GitSnapshotStore(cfg.snapshots_dir)
    snaps.ensure_initialized()
    return cfg, store, snaps, analyzer


def _run_s02_deterministic(work_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """S02: Zero-Inject Gate on small (2-node) and medium (12-node) corpora."""
    cfg, store, snaps, analyzer = _init_env(work_dir)
    try:
        store.ensure_session("seed_sess")
        e1, _ = store.append_event(
            session_id="seed_sess",
            role="user",
            content="Мы выбрали SQLite в режиме WAL для локальной памяти.",
            increment_seq=True,
        )
        e2, _ = store.append_event(
            session_id="seed_sess",
            role="user",
            content="Контейнеризацию в продакшене ведём через Docker.",
            increment_seq=True,
        )
        e_l0, _ = store.append_event(
            session_id="seed_sess",
            role="user",
            content="Всегда отвечай кратко и по делу.",
            increment_seq=True,
        )

        # Small corpus: 2 dynamic nodes + 1 L0 pinned rule
        store.create_node(
            NodeCreateInput(
                node_id="n_sqlite",
                node_type="decision",
                title="SQLite WAL хранилище",
                beacon="SQLite WAL",
                n2_summary="Для локальной памяти выбран SQLite в режиме WAL.",
                n1_full="Основное хранилище памяти — SQLite 3 в режиме WAL с FTS5.",
                trust_tier="U",
                created_event_seq=e1.event_seq,
                sources=(NodeSourceInput(e1.id, "SQLite в режиме WAL"),),
                triggers=(TriggerInput("SQLite WAL"), TriggerInput("база данных")),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_docker",
                node_type="fact",
                title="Docker деплой",
                beacon="Docker контейнеры",
                n2_summary="Продакшен упакован в Docker-контейнеры.",
                n1_full="Контейнеризация сервисов выполняется через Docker Compose.",
                trust_tier="U",
                created_event_seq=e2.event_seq,
                sources=(NodeSourceInput(e2.id, "через Docker"),),
                triggers=(TriggerInput("Docker"), TriggerInput("докр")),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_l0_style",
                node_type="preference",
                title="Стиль ответов",
                beacon="Краткий стиль",
                n2_summary="Отвечать кратко.",
                n1_full="Всегда отвечай максимально кратко и без воды.",
                trust_tier="U",
                created_event_seq=e_l0.event_seq,
                sources=(NodeSourceInput(e_l0.id, "отвечай кратко"),),
                triggers=(TriggerInput("стиль ответов"),),
            )
        )
        store.pin_node_l0("n_l0_style")

        with ScriptedLLMHarness(
            [
                make_chat_response("В Солнечной системе 8 планет."),
                make_chat_response("Привет! Чем помочь?"),
                make_chat_response("Мы используем SQLite в режиме WAL."),
                make_chat_response("В Солнечной системе 8 планет."),
                make_chat_response("Для контейнеризации используется Docker."),
            ]
        ) as harness:
            pipe = TurnPipeline(
                config=cfg,
                storage=store,
                analyzer=analyzer,
                llm_client=harness.client,
                snapshots=snaps,
            )

            # 1) Small corpus: off-topic question -> ZERO_INJECT, L0 still present
            r_planets = pipe.run_turn(
                session_id="chat_s02",
                user_text="Сколько планет в Солнечной системе?",
            )
            req0_sys = harness.requests[0]["messages"][0]["content"]
            req0_user = harness.requests[0]["messages"][-1]["content"]

            # 2) Small corpus: greeting -> ZERO_INJECT
            r_hi = pipe.run_turn(session_id="chat_s02", user_text="Привет")

            # 3) Small corpus: direct query on 2-node base -> lexical_floor passes gate!
            r_sql = pipe.run_turn(
                session_id="chat_s02",
                user_text="Какую базу данных мы выбрали: SQLite WAL?",
            )
            req2_user = harness.requests[2]["messages"][-1]["content"]

            # Expand to medium corpus (+10 unrelated nodes -> 13 active nodes total)
            for idx in range(10):
                ei, _ = store.append_event(
                    session_id="seed_sess",
                    role="user",
                    content=f"Архивный проект номер {idx} использует библиотеку модуль{idx}.",
                    increment_seq=True,
                )
                store.create_node(
                    NodeCreateInput(
                        node_id=f"n_med_{idx}",
                        node_type="fact",
                        title=f"Проект номер {idx}",
                        beacon=f"Модуль {idx}",
                        n2_summary=f"Сводка по проекту {idx}.",
                        n1_full=f"Полное описание проекта {idx} и библиотеки модуль{idx}.",
                        trust_tier="U",
                        created_event_seq=ei.event_seq,
                        sources=(NodeSourceInput(ei.id, f"проект номер {idx}"),),
                        triggers=(TriggerInput(f"модуль{idx}"),),
                    )
                )

            # 4) Medium corpus: off-topic -> still ZERO_INJECT
            r_med_off = pipe.run_turn(
                session_id="chat_s02_med",
                user_text="Сколько планет в Солнечной системе?",
            )
            # 5) Medium corpus: relevant query with cross-alphabet trigger "докр" -> passes!
            r_med_hit = pipe.run_turn(
                session_id="chat_s02_med",
                user_text="Как у нас настроен докр?",
            )

        checks = {
            "small_offtopic_zero_inject": (
                not r_planets.trace.gate_passed
                and r_planets.trace.gate_score < cfg.retrieval.tau_gate
                and len(r_planets.trace.shown_n1_n2_ids) == 0
                and "<recalled_memory>" not in req0_user
            ),
            "small_offtopic_keeps_l0_in_system": (
                "<l0_pinned_memory>" in req0_sys and "n_l0_style" in req0_sys
            ),
            "small_greeting_zero_inject": (
                not r_hi.trace.gate_passed and len(r_hi.trace.shown_n1_n2_ids) == 0
            ),
            "small_direct_breaks_gate_via_lexical_floor": (
                r_sql.trace.gate_passed
                and "n_sqlite" in r_sql.trace.shown_n1_n2_ids
                and "<recalled_memory>" in req2_user
            ),
            "medium_offtopic_zero_inject": (
                not r_med_off.trace.gate_passed
                and len(r_med_off.trace.shown_n1_n2_ids) == 0
            ),
            "medium_relevant_alias_passes_gate": (
                r_med_hit.trace.gate_passed
                and "n_docker" in r_med_hit.trace.shown_n1_n2_ids
            ),
        }
        metrics = {
            "small_offtopic_gate_score": r_planets.trace.gate_score,
            "small_direct_gate_score": r_sql.trace.gate_score,
            "medium_offtopic_gate_score": r_med_off.trace.gate_score,
            "medium_alias_gate_score": r_med_hit.trace.gate_score,
        }
        return checks, metrics
    finally:
        store.close()


def _run_s03_deterministic(work_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """S03: FTS5 sanitizer against hostile operators/punctuation and stopwords-only input."""
    cfg, store, snaps, analyzer = _init_env(work_dir)
    try:
        store.ensure_session("seed_sess")
        e1, _ = store.append_event(
            session_id="seed_sess",
            role="user",
            content="Режим SQLite WAL обязателен для конкурентного чтения.",
            increment_seq=True,
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_wal_rule",
                node_type="decision",
                title="SQLite WAL режим",
                beacon="SQLite WAL",
                n2_summary="SQLite работает строго в WAL режиме.",
                n1_full="Режим SQLite WAL включён для надёжного конкурентного чтения.",
                trust_tier="U",
                created_event_seq=e1.event_seq,
                sources=(NodeSourceInput(e1.id, "SQLite WAL"),),
                triggers=(TriggerInput("SQLite WAL"),),
            )
        )

        with ScriptedLLMHarness(
            [
                make_chat_response("Да, SQLite WAL настроен."),
                make_chat_response("Уточните вопрос, пожалуйста."),
            ]
        ) as harness:
            pipe = TurnPipeline(
                config=cfg,
                storage=store,
                analyzer=analyzer,
                llm_client=harness.client,
                snapshots=snaps,
            )
            hostile_query = 'AND OR NOT NEAR "кавычки" (скобки): * ^ SQLite WAL'
            r_hostile = pipe.run_turn(session_id="chat_s03", user_text=hostile_query)

            stopword_query = 'и в на для the and or not ??? *** "" ()'
            r_stop = pipe.run_turn(session_id="chat_s03", user_text=stopword_query)

        checks = {
            "hostile_query_zero_sqlite_errors_and_matches": (
                r_hostile.trace.gate_passed
                and "n_wal_rule" in r_hostile.trace.shown_n1_n2_ids
            ),
            "stopwords_only_zero_inject_no_meaningful_tokens": (
                not r_stop.trace.gate_passed
                and r_stop.trace.gate_reason == "no_meaningful_tokens"
                and r_stop.trace.fts_query == ""
            ),
        }
        metrics = {
            "hostile_fts_query": r_hostile.trace.fts_query,
            "hostile_gate_score": r_hostile.trace.gate_score,
            "stopword_gate_reason": r_stop.trace.gate_reason,
        }
        return checks, metrics
    finally:
        store.close()


def _run_s07_deterministic(work_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """S07: Gradient N1/N2/beacon, expand_node anti-echo, directed transition_count,
    transparent merged redirect, and <=1 conscious activation dedup per turn.
    """
    cfg, store, snaps, analyzer = _init_env(work_dir)
    try:
        store.ensure_session("seed_sess")
        e1, _ = store.append_event(
            session_id="seed_sess",
            role="user",
            content="Архитектура микросервиса Орион.",
            increment_seq=True,
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_seed_orion",
                node_type="decision",
                title="Микросервис Орион",
                beacon="Сервис Орион",
                n2_summary="Орион использует асинхронную очередь задач.",
                n1_full="Микросервис Орион обрабатывает задачи через брокер сообщений.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e1.id, "микросервиса Орион"),),
                triggers=(TriggerInput("Орион"),),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_mid_broker",
                node_type="fact",
                title="Брокер сообщений",
                beacon="Брокер очередей",
                n2_summary="Брокер очередей настроен с ретраями.",
                n1_full="Брокер очередей хранит сообщения с экспоненциальным backoff.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e1.id, "Орион"),),
                triggers=(TriggerInput("брокер очередей"),),
            )
        )
        unique_echo_marker = "КВАНТОВЫЙ_МАРКЕР_АНТИЭХО_9917"
        store.create_node(
            NodeCreateInput(
                node_id="n_periph_dlq",
                node_type="procedure",
                title="Обработка DLQ",
                beacon="Разбор DLQ очереди",
                n2_summary="Процедура разбора мёртвых писем DLQ.",
                n1_full=f"Секретная процедура DLQ ({unique_echo_marker}): переложить сообщения в replay-топик.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e1.id, "Орион"),),
                triggers=(TriggerInput("DLQ replay"),),
            )
        )
        # Create a merged alias pointing to n_periph_dlq
        store.create_node(
            NodeCreateInput(
                node_id="n_old_dlq_alias",
                node_type="procedure",
                title="Старый DLQ алиас",
                beacon="Старый DLQ",
                n2_summary="Старая запись DLQ.",
                n1_full="Устаревшая запись DLQ.",
                trust_tier="A",
                created_event_seq=1,
                sources=(NodeSourceInput(e1.id, "Орион"),),
                triggers=(TriggerInput("старый dlq"),),
            )
        )
        now = "2026-12-26T00:00:00Z"
        with store.write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO edges (
                    src_id, dst_id, relation_type, prior_weight, co_activation_count,
                    transition_count, trust_tier, status, created_at, updated_at
                ) VALUES
                    ('n_seed_orion', 'n_mid_broker', 'depends_on', 1.0, 0, 0, 'U', 'active', ?, ?),
                    ('n_mid_broker', 'n_periph_dlq', 'depends_on', 1.0, 0, 0, 'U', 'active', ?, ?)
                """,
                (now, now, now, now),
            )
            conn.execute(
                """
                UPDATE nodes
                SET status = 'merged', merged_into_node_id = 'n_periph_dlq'
                WHERE node_id = 'n_old_dlq_alias'
                """
            )
        store.rebuild_nodes_fts()

        # Scripted solver calls expand_node("n_periph_dlq") AND expand_node("n_old_dlq_alias")
        # in two rounds of the SAME turn to verify merged redirect + <=1 dedup!
        with ScriptedLLMHarness(
            [
                make_chat_response(
                    "<think>Раскрою маяк DLQ.</think>",
                    tool_calls=[make_expand_tool_call("call_1", "n_periph_dlq")],
                ),
                make_chat_response(
                    "",
                    tool_calls=[make_expand_tool_call("call_2", "n_old_dlq_alias")],
                ),
                make_chat_response(
                    "<think>Готов ответ.</think>Для разбора DLQ в Орионе переложите сообщения в replay-топик.",
                    reasoning_content="скрытые рассуждения",
                ),
            ]
        ) as harness:
            pipe = TurnPipeline(
                config=cfg,
                storage=store,
                analyzer=analyzer,
                llm_client=harness.client,
                snapshots=snaps,
            )
            seq_before = store.get_event_seq()
            result = pipe.run_turn(
                session_id="chat_s07",
                user_text="Расскажи про архитектуру Орион",
            )
            seq_after = store.get_event_seq()

        # Inspect captured tool messages returned to LLM
        req2_msgs = harness.requests[2]["messages"]
        tool_msgs = [m for m in req2_msgs if m.get("role") == "tool"]
        tool_payload_1 = json.loads(tool_msgs[0]["content"])
        tool_payload_2 = json.loads(tool_msgs[1]["content"])

        # Inspect L2 tool events & events_fts anti-echo
        tool_rows = store.conn.execute(
            "SELECT * FROM events WHERE session_id = 'chat_s07' AND role = 'tool' ORDER BY id ASC"
        ).fetchall()
        fts_echo_hits = store.search_events_fts(
            analyzer.build_fts_query(unique_echo_marker)
        )

        # Inspect node activation count and edge counters
        dlq_node = store.get_node("n_periph_dlq")
        assert dlq_node is not None
        edge_mid_dlq = store.conn.execute(
            "SELECT transition_count, co_activation_count FROM edges WHERE src_id = 'n_mid_broker' AND dst_id = 'n_periph_dlq'"
        ).fetchone()
        asst_ev = store.get_event(result.trace.assistant_event_id or -1)
        assert asst_ev is not None

        checks = {
            "gradient_has_n1_n2_and_beacon": (
                "n_seed_orion" in result.trace.shown_n1_n2_ids
                and "n_mid_broker" in result.trace.shown_n1_n2_ids
                and "n_periph_dlq" in result.trace.shown_beacon_ids
            ),
            "expand_returns_n1_and_neighbors": (
                tool_payload_1.get("node_id") == "n_periph_dlq"
                and unique_echo_marker in tool_payload_1.get("n1_full", "")
                and len(tool_payload_1.get("neighbors", [])) >= 1
            ),
            "merged_id_transparently_redirects": (
                tool_payload_2.get("node_id") == "n_periph_dlq"
                and tool_payload_2.get("merged_from") == "n_old_dlq_alias"
                and tool_payload_2.get("resolved_node_id") == "n_periph_dlq"
            ),
            "anti_echo_tool_events_skipped_same_seq_absent_from_fts": (
                len(tool_rows) == 2
                and all(r["sleep_status"] == "skipped" for r in tool_rows)
                and all(int(r["event_seq"]) == seq_after for r in tool_rows)
                and seq_after == seq_before + 1
                and len(fts_echo_hits) == 0
            ),
            "dedup_conscious_activation_once_per_turn": (
                dlq_node.activation_count == 1
                and result.trace.expanded_node_ids == ("n_periph_dlq",)
            ),
            "directed_transition_without_premature_co_activation": (
                int(edge_mid_dlq["transition_count"]) == 1
                and int(edge_mid_dlq["co_activation_count"]) == 0
            ),
            "assistant_reply_stripped_think_and_saved_shown_ids": (
                "<think>" not in asst_ev.content
                and "скрытые рассуждения" not in asst_ev.content
                and set(asst_ev.metadata.get("shown_n1_n2_ids", []))
                == set(result.trace.shown_n1_n2_ids)
            ),
        }
        metrics = {
            "shown_n1_n2_ids": list(result.trace.shown_n1_n2_ids),
            "shown_beacon_ids": list(result.trace.shown_beacon_ids),
            "dlq_activation_count": dlq_node.activation_count,
            "transition_count": int(edge_mid_dlq["transition_count"]),
            "co_activation_count": int(edge_mid_dlq["co_activation_count"]),
        }
        return checks, metrics
    finally:
        store.close()


def _run_s09_deterministic(work_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """S09: Blind-spot pending fallback via events_fts + ContextStatus overflow telemetry."""
    cfg, store, snaps, analyzer = _init_env(work_dir)
    try:
        # Lower max_history_tokens to minimum allowed (1024) so early pending turns drop out
        store.set_runtime_setting("max_history_tokens", 1024)

        filler = "подробный технический контекст обсуждения модулей " * 32  # ~1536 chars -> ~512 tokens
        scripted_replies = [
            make_chat_response("Запомнил кодовое слово Гиперион-42."),
            make_chat_response("Принял первый блок логов. " + filler),
            make_chat_response("Принял второй блок логов. " + filler),
            make_chat_response("Кодовое слово из ранней реплики: Гиперион-42."),
        ]

        with ScriptedLLMHarness(scripted_replies) as harness:
            pipe = TurnPipeline(
                config=cfg,
                storage=store,
                analyzer=analyzer,
                llm_client=harness.client,
                snapshots=snaps,
            )
            r1 = pipe.run_turn(
                session_id="chat_s09",
                user_text="Кодовое слово нашего секретного релиза — Гиперион-42.",
            )
            pipe.run_turn(
                session_id="chat_s09",
                user_text="Первый большой отчёт: " + filler,
            )
            pipe.run_turn(
                session_id="chat_s09",
                user_text="Второй большой отчёт: " + filler,
            )
            # Now turn 1 has been pushed outside the 1024-token history window (and no sleep ran!)
            r4 = pipe.run_turn(
                session_id="chat_s09",
                user_text="Напомни кодовое слово Гиперион?",
            )

        req4_messages = harness.requests[3]["messages"]
        req4_user_tail = req4_messages[-1]["content"]
        history_texts = [m["content"] for m in req4_messages[1:-1]]
        cs = r4.context_status

        checks = {
            "overflow_telemetry_set": (
                cs.is_overflow is True
                and cs.dropped_pending_turns >= 1
                and cs.estimated_sleep_minutes > 0.0
                and cs.overflow_warning is not None
                and "мин" in cs.overflow_warning
            ),
            "early_turn_dropped_from_history": all(
                "Гиперион-42" not in h for h in history_texts
            ),
            "pending_fallback_retrieved_dropped_event_readonly": (
                r1.trace.user_event_id in r4.trace.pending_fallback_event_ids
                and "<recent_unconsolidated_events>" in req4_user_tail
                and "Гиперион-42" in req4_user_tail
                and "НЕТ node_id" in req4_user_tail
            ),
            "strictly_readonly_zero_l1_nodes_created": (
                len(store.export_l1_snapshot().nodes) == 0
            ),
        }
        metrics = {
            "history_tokens_used": cs.history_tokens_used,
            "fill_percent": cs.fill_percent,
            "dropped_pending_turns": cs.dropped_pending_turns,
            "estimated_sleep_minutes": cs.estimated_sleep_minutes,
            "pending_fallback_event_ids": list(r4.trace.pending_fallback_event_ids),
        }
        return checks, metrics
    finally:
        store.close()


SCENARIOS: dict[str, ScenarioSpec] = {
    "S02": ScenarioSpec(
        scenario_id="S02",
        name="Zero-Inject Gate (small & medium corpus)",
        run_deterministic=_run_s02_deterministic,
    ),
    "S03": ScenarioSpec(
        scenario_id="S03",
        name="Adversarial FTS5 sanitizer & stopwords-only query",
        run_deterministic=_run_s03_deterministic,
    ),
    "S07": ScenarioSpec(
        scenario_id="S07",
        name="Gradient N1/N2/beacon, expand_node anti-echo & merged redirect",
        run_deterministic=_run_s07_deterministic,
    ),
    "S09": ScenarioSpec(
        scenario_id="S09",
        name="Pending blind-spot fallback via events_fts & ContextStatus telemetry",
        run_deterministic=_run_s09_deterministic,
    ),
}
