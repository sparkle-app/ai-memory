"""Acceptance scenarios registry for `ai-memory bench`.

Incremental rollout per docs/ROADMAP_MVP.md:
- Stage 3: S02, S03, S07, S09 (online pipeline + retrieval + Zero-Inject + expand_node + pending fallback)
- Stage 4: S01, S04-S06, S08, S10-S14
- Stage 5: S15 (full 15/15 deterministic PASS)
- Stage 6: live mode on LM Studio
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai_memory.bench.live_scenarios import LIVE_SCENARIOS
from ai_memory.bench.runner import (
    LiveBenchConfig,
    ScriptedLLMHarness,
    make_chat_response,
    make_expand_tool_call,
)
from ai_memory.config import (
    ForgettingConfig,
    LLMProfileConfig,
    MemoryConfig,
    SleepConfig,
)
from ai_memory.core.locks import DataDirLock
from ai_memory.core.models import (
    NodeCreateInput,
    NodeSourceInput,
    TriggerInput,
)
from ai_memory.nlp.analyzer import RuEnTextAnalyzer
from ai_memory.pipelines.importer import ImportPipeline
from ai_memory.pipelines.recovery import execute_rollback
from ai_memory.pipelines.sleep import SleepPipeline
from ai_memory.pipelines.turn import TurnPipeline
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.profile_io import (
    attach_profile,
    export_profile,
    verify_profile,
)
from ai_memory.storage.sqlite_store import SQLiteStore, open_readonly_connection


def _p1_payload(**overrides: Any) -> dict[str, Any]:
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

DeterministicFn = Callable[[Path], tuple[dict[str, bool], dict[str, Any]]]
LiveFn = Callable[[Path, LiveBenchConfig], tuple[dict[str, bool], dict[str, Any]]]


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    """Registration metadata and deterministic/live runners for one S01-S15 scenario."""

    scenario_id: str
    name: str
    run_deterministic: DeterministicFn
    run_live: LiveFn | None = None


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


def _run_s01_deterministic(work_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """S01: Full online->sleep->new-session cycle + RU/EN morphology (шёл/идти, ё/е) + WAL/БД."""
    cfg, store, snaps, analyzer = _init_env(work_dir)
    try:
        # 1) Online turn in session 1
        with ScriptedLLMHarness(
            [make_chat_response("Понял, фиксируем WAL и ёжика-маршрутизатора.")]
        ) as h_turn1:
            tpipe = TurnPipeline(
                config=cfg,
                storage=store,
                analyzer=analyzer,
                llm_client=h_turn1.client,
                snapshots=snaps,
            )
            r1 = tpipe.run_turn(
                session_id="s01_sess1",
                user_text="Наш курьер шёл к серверу БД с режимом WAL и сервисом Ёжик.",
            )

        # 2) Sleep extracts U-node with sources & triggers
        p1 = _p1_payload(
            add_nodes=[
                {
                    "draft_id": "d_s01",
                    "node_type": "fact",
                    "title": "Сервер БД WAL и сервис Ёжик",
                    "n1_full": "Сервер БД работает в режиме WAL и обслуживает маршрут, куда идти курьеру к сервису Ёжик.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": "infra",
                    "triggers": ["WAL", "БД", "ёжик", "идти к серверу"],
                    "sources": [
                        {
                            "event_id": r1.trace.user_event_id,
                            "quote": "шёл к серверу БД с режимом WAL и сервисом Ёжик",
                        }
                    ],
                    "propose_l0_reason": None,
                }
            ]
        )
        p3 = {
            "compressed_nodes": [
                {
                    "node_id": "d_s01",
                    "n2_summary": "Сервер БД использует WAL и сервис Ёжик.",
                    "beacon": "БД WAL Ёжик",
                    "extra_levels": [],
                }
            ]
        }
        with ScriptedLLMHarness(
            [
                make_chat_response(json.dumps(p1, ensure_ascii=False)),
                make_chat_response(json.dumps(p3, ensure_ascii=False)),
            ]
        ) as h_sleep:
            spipe = SleepPipeline(
                config=cfg,
                storage=store,
                analyzer=analyzer,
                llm_client=h_sleep.client,
                snapshots=snaps,
            )
            sleep_rep = spipe.run_sleep()

        nodes = store.export_l1_snapshot().nodes
        created_node = nodes[0]

        # 3) New session query using inflected morphology (идти vs шёл, ежика vs Ёжик) + БД/WAL
        with ScriptedLLMHarness(
            [make_chat_response("Сервер БД работает в режиме WAL и обслуживает Ёжик.")]
        ) as h_turn2:
            tpipe2 = TurnPipeline(
                config=cfg,
                storage=store,
                analyzer=analyzer,
                llm_client=h_turn2.client,
                snapshots=snaps,
            )
            r2 = tpipe2.run_turn(
                session_id="s01_sess2",
                user_text="Куда идти по настройкам БД WAL для ежика?",
            )
            req2_user = h_turn2.requests[0]["messages"][-1]["content"]

        checks = {
            "sleep_committed_u_node": (
                sleep_rep.runs[0].status == "committed"
                and len(nodes) == 1
                and created_node.trust_tier == "U"
            ),
            "new_session_morphology_and_abbr_retrieve_n1": (
                r2.trace.gate_passed
                and created_node.node_id in r2.trace.shown_n1_n2_ids
                and "<recalled_memory>" in req2_user
                and "[N1" in req2_user
            ),
        }
        return checks, {"created_node_id": created_node.node_id, "gate_score": r2.trace.gate_score}
    finally:
        store.close()


def _run_s04_deterministic(work_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """S04: Trust Ring (U > T > A), evidence_quote, draft_id quarantine, fingerprint dedup,
    manual resolve fallback, and A -> T promotion with valid role='tool' quote.
    """
    cfg, store, snaps, analyzer = _init_env(work_dir)
    try:
        store.ensure_session("s04")
        e_u, _ = store.append_event(
            session_id="s04", role="user", content="Утверждаю стандарт: Python 3.12.", increment_seq=True
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_u_std",
                node_type="decision",
                title="Стандарт Python 3.12",
                beacon="Python 3.12",
                n2_summary="Стандарт проекта — Python 3.12.",
                n1_full="Утверждённый стандарт проекта: Python 3.12.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e_u.id, "стандарт: Python 3.12"),),
                triggers=(TriggerInput("Python 3.12"),),
            )
        )
        e_a_init, _ = store.append_event(
            session_id="s04", role="assistant", content="Гипотеза: тест работает 2 сек.", event_seq=1
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_a_hyp",
                node_type="fact",
                title="Гипотеза скорости теста",
                beacon="Скорость теста",
                n2_summary="Тест предположительно идёт 2 сек.",
                n1_full="Предполагаем, что тест выполняется за 2 секунды.",
                trust_tier="A",
                epistemic_status="hypothesis",
                created_event_seq=1,
                sources=(NodeSourceInput(e_a_init.id, None),),
                triggers=(TriggerInput("скорость теста"),),
            )
        )
        store.mark_events_processed([e_u.id, e_a_init.id], sleep_run_id=store.create_sleep_run(pre_snapshot_ref=snaps.get_head_ref()).sleep_run_id)
        store.finalize_sleep_run(1, status="no_op")
        snaps.save("s04-base", {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": 1}, store.export_l1_snapshot())

        # Event A tries to update + supersede U-node; Event T confirms A-hypothesis
        e_a_try, _ = store.append_event(
            session_id="s04",
            role="assistant",
            content="Давайте перейдём на Python 3.9 вместо 3.12.",
            increment_seq=True,
        )
        e_tool, _ = store.append_event(
            session_id="s04",
            role="tool",
            tool_name="pytest",
            content="benchmark result: duration 1.8 seconds passed",
            event_seq=2,
        )

        # Sleep 1: A tries update_node & supersede_node(d_py39) on n_u_std -> BLOCK_BY_TRUST + quarantine!
        # Also promotes n_a_hyp A -> T via e_tool with verbatim quote!
        p1_s1 = _p1_payload(
            add_nodes=[
                {
                    "draft_id": "d_py39",
                    "node_type": "decision",
                    "title": "Переход на Python 3.9",
                    "n1_full": "Предложение перейти на Python 3.9.",
                    "rationale": None,
                    "epistemic_status": "hypothesis",
                    "cluster_id": None,
                    "triggers": ["Python 3.9"],
                    "sources": [{"event_id": e_a_try.id, "quote": "перейдём на Python 3.9"}],
                    "propose_l0_reason": None,
                }
            ],
            update_nodes=[
                {
                    "node_id": "n_u_std",
                    "title": None,
                    "n1_full": "Нелегитимная правка от ассистента.",
                    "rationale": None,
                    "epistemic_status": None,
                    "cluster_id": None,
                    "add_triggers": [],
                    "sources": [{"event_id": e_a_try.id, "quote": "перейдём на Python 3.9"}],
                },
                {
                    "node_id": "n_a_hyp",
                    "title": None,
                    "n1_full": "Бенчмарк подтвердил длительность 1.8 секунды.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "add_triggers": ["benchmark 1.8s"],
                    "sources": [{"event_id": e_tool.id, "quote": "duration 1.8 seconds passed"}],
                },
            ],
            supersede_nodes=[
                {
                    "old_node_id": "n_u_std",
                    "new_node_draft_id": "d_py39",
                    "sources": [{"event_id": e_a_try.id, "quote": "перейдём на Python 3.9"}],
                }
            ],
        )
        # Note: d_py39 is quarantined so Phase 3 expects ONLY n_a_hyp!
        p3_s1 = {
            "compressed_nodes": [
                {
                    "node_id": "n_a_hyp",
                    "n2_summary": "Тест подтверждён инструментом: 1.8 сек.",
                    "beacon": "Бенчмарк 1.8с",
                    "extra_levels": [],
                }
            ]
        }
        with ScriptedLLMHarness(
            [
                make_chat_response(json.dumps(p1_s1, ensure_ascii=False)),
                make_chat_response(json.dumps(p3_s1, ensure_ascii=False)),
            ]
        ) as h1:
            sp1 = SleepPipeline(config=cfg, storage=store, analyzer=analyzer, llm_client=h1.client, snapshots=snaps)
            rep1 = sp1.run_sleep()

        u_after = store.get_node("n_u_std")
        hyp_after = store.get_node("n_a_hyp")
        open_conflicts_1 = store.list_conflicts("open")
        quarantine_conf = next(
            (c for c in open_conflicts_1 if c.proposed_payload_json and '"supersede_node"' in c.proposed_payload_json),
            None,
        )

        # Sleep 2: re-attempting same blocked supersede on same event_id does NOT duplicate conflict (fingerprint!)
        e_ping, _ = store.append_event(session_id="s04", role="assistant", content="Повтор", increment_seq=True)
        p1_dup = _p1_payload(
            add_nodes=[
                {
                    "draft_id": "d_py39_dup",
                    "node_type": "decision",
                    "title": "Переход на Python 3.9",
                    "n1_full": "Повтор предложения.",
                    "rationale": None,
                    "epistemic_status": "hypothesis",
                    "cluster_id": None,
                    "triggers": ["Python 3.9"],
                    "sources": [{"event_id": e_a_try.id, "quote": "перейдём на Python 3.9"}],
                    "propose_l0_reason": None,
                }
            ],
            supersede_nodes=[
                {
                    "old_node_id": "n_u_std",
                    "new_node_draft_id": "d_py39_dup",
                    "sources": [{"event_id": e_a_try.id, "quote": "перейдём на Python 3.9"}],
                }
            ],
        )
        with ScriptedLLMHarness([make_chat_response(json.dumps(p1_dup, ensure_ascii=False))]) as h2:
            sp2 = SleepPipeline(config=cfg, storage=store, analyzer=analyzer, llm_client=h2.client, snapshots=snaps)
            sp2.run_sleep()
        open_conflicts_2 = store.list_conflicts("open")

        # Manual resolve_conflict on quarantined draft succeeds with deterministic n2/beacon fallback!
        assert quarantine_conf is not None
        resolved = store.resolve_conflict(quarantine_conf.conflict_id, note="manual approve")
        new_py39_nodes = [n for n in store.export_l1_snapshot().nodes if n.title == "Переход на Python 3.9"]

        checks = {
            "u_node_untouched_during_sleep": (
                rep1.runs[0].status == "committed"
                and u_after is not None
                and u_after.status == "active"
                and "Python 3.12" in u_after.n1_full
            ),
            "quarantined_draft_not_inserted_into_active_nodes": (
                quarantine_conf is not None
                and all(n.title != "Переход на Python 3.9" for n in [u_after, hyp_after] if n)
            ),
            "a_to_t_promoted_with_tool_quote": (
                hyp_after is not None
                and hyp_after.trust_tier == "T"
                and hyp_after.epistemic_status == "confirmed"
            ),
            "fingerprint_prevents_duplicate_conflict": len(open_conflicts_2) == len(open_conflicts_1),
            "manual_resolve_quarantined_draft_fallback_works": (
                resolved.status == "resolved"
                and len(new_py39_nodes) == 1
                and bool(new_py39_nodes[0].n2_summary)
                and bool(new_py39_nodes[0].beacon)
            ),
        }
        return checks, {"conflicts_after_sleep1": len(open_conflicts_1)}
    finally:
        store.close()


def _run_s05_deterministic(work_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """S05: Short user confirmation ('да, фиксируем') creates U-node with 0 Tier-2 retries."""
    cfg, store, snaps, analyzer = _init_env(work_dir)
    try:
        store.ensure_session("s05")
        store.append_event(
            session_id="s05",
            role="assistant",
            content="Предлагаю использовать чистый stdlib argparse для CLI.",
            increment_seq=True,
        )
        e_user, _ = store.append_event(
            session_id="s05",
            role="user",
            content="да, фиксируем",
            increment_seq=True,
        )

        p1 = _p1_payload(
            add_nodes=[
                {
                    "draft_id": "d_cli",
                    "node_type": "decision",
                    "title": "CLI на stdlib argparse",
                    "n1_full": "Пользователь утвердил использование stdlib argparse для CLI.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": "cli",
                    "triggers": ["argparse", "CLI"],
                    # Strictly role='user' event_id and verbatim quote from user reply!
                    "sources": [{"event_id": e_user.id, "quote": "да, фиксируем"}],
                    "propose_l0_reason": None,
                }
            ]
        )
        p3 = {
            "compressed_nodes": [
                {
                    "node_id": "d_cli",
                    "n2_summary": "CLI реализуем на stdlib argparse.",
                    "beacon": "CLI argparse",
                    "extra_levels": [],
                }
            ]
        }
        with ScriptedLLMHarness(
            [
                make_chat_response(json.dumps(p1, ensure_ascii=False)),
                make_chat_response(json.dumps(p3, ensure_ascii=False)),
            ]
        ) as harness:
            sp = SleepPipeline(config=cfg, storage=store, analyzer=analyzer, llm_client=harness.client, snapshots=snaps)
            rep = sp.run_sleep()

        nodes = store.export_l1_snapshot().nodes
        srcs = store.export_l1_snapshot().node_sources
        checks = {
            "created_u_node_zero_retries": (
                rep.runs[0].status == "committed"
                and rep.runs[0].phase_retries.get("phase1", 0) == 0
                and len(nodes) == 1
                and nodes[0].trust_tier == "U"
            ),
            "source_strictly_user_event": (
                len(srcs) == 1 and srcs[0].event_id == e_user.id
            ),
        }
        return checks, {"retries": rep.runs[0].phase_retries}
    finally:
        store.close()


def _run_s06_deterministic(work_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """S06: rejected_option vs Groundhog Day (min N2 + forced rationale, A blocked, U reconsiders)."""
    cfg, store, snaps, analyzer = _init_env(work_dir)
    try:
        store.ensure_session("s06")
        e1, _ = store.append_event(
            session_id="s06",
            role="user",
            content="Выбираем SQLite. От Postgres отказываемся: тяжело разворачивать локально на Windows.",
            increment_seq=True,
        )
        # Sleep 1: create decision + rejected_option + rejected_alternative edge
        p1_s1 = _p1_payload(
            add_nodes=[
                {
                    "draft_id": "d_sql",
                    "node_type": "decision",
                    "title": "Хранилище SQLite",
                    "n1_full": "Для локальной памяти выбран SQLite.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": "db",
                    "triggers": ["SQLite", "хранилище"],
                    "sources": [{"event_id": e1.id, "quote": "Выбираем SQLite"}],
                    "propose_l0_reason": None,
                },
                {
                    "draft_id": "d_pg",
                    "node_type": "rejected_option",
                    "title": "Отказ от Postgres",
                    "n1_full": "Вариант использования Postgres для MVP отклонён.",
                    "rationale": "Тяжело разворачивать локально на Windows.",
                    "epistemic_status": "confirmed",
                    "cluster_id": "db",
                    "triggers": ["Postgres"],
                    "sources": [{"event_id": e1.id, "quote": "От Postgres отказываемся"}],
                    "propose_l0_reason": None,
                },
            ],
            add_edges=[
                {
                    "src_id": "d_pg",
                    "dst_id": "d_sql",
                    "relation_type": "rejected_alternative",
                    "prior_weight": 0.20,
                    "source_event_id": e1.id,
                    "evidence_quote": "От Postgres отказываемся",
                }
            ],
        )
        p3_s1 = {
            "compressed_nodes": [
                {"node_id": "d_sql", "n2_summary": "Выбран SQLite.", "beacon": "SQLite", "extra_levels": []},
                {"node_id": "d_pg", "n2_summary": "Postgres отклонён.", "beacon": "Отказ Postgres", "extra_levels": []},
            ]
        }
        with ScriptedLLMHarness(
            [
                make_chat_response(json.dumps(p1_s1, ensure_ascii=False)),
                make_chat_response(json.dumps(p3_s1, ensure_ascii=False)),
            ]
        ) as h_s1:
            SleepPipeline(config=cfg, storage=store, analyzer=analyzer, llm_client=h_s1.client, snapshots=snaps).run_sleep()

        nodes_map = {n.title: n for n in store.export_l1_snapshot().nodes}
        pg_node = nodes_map["Отказ от Postgres"]

        # Online query about SQLite -> rejected_option MUST surface at >= N2 with forced rationale!
        with ScriptedLLMHarness([make_chat_response("Используем SQLite; Postgres был отклонён.")]) as h_turn:
            r_turn = TurnPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=h_turn.client, snapshots=snaps
            ).run_turn(session_id="s06_q", user_text="Какое хранилище SQLite мы выбрали?")
            req_tail = h_turn.requests[0]["messages"][-1]["content"]

        # Sleep 2: Assistant (A) tries to reconsider_rejected -> BLOCK_BY_TRUST!
        e_a, _ = store.append_event(
            session_id="s06", role="assistant", content="А давайте всё-таки вернём Postgres.", increment_seq=True
        )
        p1_a = _p1_payload(
            add_nodes=[
                {
                    "draft_id": "d_pg_a",
                    "node_type": "decision",
                    "title": "Вернуть Postgres (A)",
                    "n1_full": "Ассистент предлагает вернуть Postgres.",
                    "rationale": None,
                    "epistemic_status": "hypothesis",
                    "cluster_id": "db",
                    "triggers": ["Postgres"],
                    "sources": [{"event_id": e_a.id, "quote": "вернём Postgres"}],
                    "propose_l0_reason": None,
                }
            ],
            reconsider_rejected=[
                {
                    "old_rejected_node_id": pg_node.node_id,
                    "new_node_draft_id": "d_pg_a",
                    "sources": [{"event_id": e_a.id, "quote": "вернём Postgres"}],
                }
            ],
        )
        p0_s2 = {
            "turns": [
                {"assistant_event_id": r_turn.trace.assistant_event_id, "used_node_ids": []}
            ]
        }
        with ScriptedLLMHarness(
            [
                make_chat_response(json.dumps(p0_s2)),
                make_chat_response(json.dumps(p1_a, ensure_ascii=False)),
            ]
        ) as h_s2:
            SleepPipeline(config=cfg, storage=store, analyzer=analyzer, llm_client=h_s2.client, snapshots=snaps).run_sleep()
        pg_after_a = store.get_node(pg_node.node_id)
        blocked_by_a = any(c.node_a_id == pg_node.node_id and c.conflict_type == "blocked_by_trust" for c in store.list_conflicts("open"))

        # Sleep 3: Explicit User (U) reconsiders rejected_option -> status='reconsidered', epistemic='superseded', rationale kept!
        e_u2, _ = store.append_event(
            session_id="s06", role="user", content="Пересматриваю решение: для облака берём Postgres.", increment_seq=True
        )
        p1_u = _p1_payload(
            add_nodes=[
                {
                    "draft_id": "d_pg_u",
                    "node_type": "decision",
                    "title": "Облачный Postgres",
                    "n1_full": "Пользователь пересмотрел отказ и выбрал Postgres для облака.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": "db",
                    "triggers": ["облачный Postgres"],
                    "sources": [{"event_id": e_u2.id, "quote": "Пересматриваю решение: для облака берём Postgres"}],
                    "propose_l0_reason": None,
                }
            ],
            reconsider_rejected=[
                {
                    "old_rejected_node_id": pg_node.node_id,
                    "new_node_draft_id": "d_pg_u",
                    "sources": [{"event_id": e_u2.id, "quote": "Пересматриваю решение: для облака берём Postgres"}],
                }
            ],
        )
        p3_u = {
            "compressed_nodes": [
                {"node_id": "d_pg_u", "n2_summary": "Для облака выбран Postgres.", "beacon": "Облачный Postgres", "extra_levels": []}
            ]
        }
        with ScriptedLLMHarness(
            [
                make_chat_response(json.dumps(p1_u, ensure_ascii=False)),
                make_chat_response(json.dumps(p3_u, ensure_ascii=False)),
            ]
        ) as h_s3:
            SleepPipeline(config=cfg, storage=store, analyzer=analyzer, llm_client=h_s3.client, snapshots=snaps).run_sleep()

        pg_final = store.get_node(pg_node.node_id)
        sup_edge = store.conn.execute(
            "SELECT * FROM edges WHERE dst_id = ? AND relation_type = 'supersedes'", (pg_node.node_id,)
        ).fetchone()

        checks = {
            "rejected_option_surfaces_min_n2_with_forced_rationale": (
                pg_node.node_id in r_turn.trace.shown_n1_n2_ids
                and "Причина отказа (rationale): Тяжело разворачивать локально на Windows." in req_tail
            ),
            "assistant_reconsider_blocked_by_trust": (
                blocked_by_a and pg_after_a is not None and pg_after_a.status == "active"
            ),
            "user_reconsider_succeeds_and_preserves_rationale": (
                pg_final is not None
                and pg_final.status == "reconsidered"
                and pg_final.epistemic_status == "superseded"
                and pg_final.rationale == "Тяжело разворачивать локально на Windows."
                and sup_edge is not None
            ),
        }
        return checks, {"rejected_node_id": pg_node.node_id}
    finally:
        store.close()


def _run_s08_deterministic(work_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """S08: Deferred used_in_answer in Sleep Phase 0 without double co_activation_count + whitelist retry."""
    cfg, store, snaps, analyzer = _init_env(work_dir)
    try:
        store.ensure_session("seed")
        e0, _ = store.append_event(session_id="seed", role="user", content="base", sleep_status="processed")
        store.create_node(
            NodeCreateInput(
                node_id="n_a",
                node_type="fact",
                title="Движок Квазар",
                beacon="Квазар",
                n2_summary="Квазар — основной движок.",
                n1_full="Движок Квазар отвечает за конвейер рендеринга.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "base"),),
                triggers=(TriggerInput("Квазар"),),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_b",
                node_type="fact",
                title="Шейдеры Vulkan",
                beacon="Шейдеры Vulkan",
                n2_summary="Квазар компилирует шейдеры Vulkan.",
                n1_full="Движок Квазар использует шейдеры Vulkan SPIR-V.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "base"),),
                triggers=(TriggerInput("Vulkan"),),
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
        snaps.save("s08-base", {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": 1}, store.export_l1_snapshot())

        # Online turn: n_a shown in N1 (not cited), n_b expanded via expand_node
        with ScriptedLLMHarness(
            [
                make_chat_response("", tool_calls=[make_expand_tool_call("c1", "n_b")]),
                make_chat_response("Движок Квазар компилирует шейдеры SPIR-V."),
            ]
        ) as h_turn:
            r_turn = TurnPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=h_turn.client, snapshots=snaps
            ).run_turn(session_id="s08_chat", user_text="Как работает Квазар?")

        asst_id = r_turn.trace.assistant_event_id
        orig_seq = r_turn.trace.event_seq
        assert asst_id is not None

        # Sleep Phase 0: attempt 1 returns unauthorized node_id 'n_fake' -> REJECT_RETRY;
        # attempt 2 returns valid ['n_a']! Phase 1 returns empty arrays.
        p0_bad = {"turns": [{"assistant_event_id": asst_id, "used_node_ids": ["n_a", "n_fake"]}]}
        p0_ok = {"turns": [{"assistant_event_id": asst_id, "used_node_ids": ["n_a"]}]}
        with ScriptedLLMHarness(
            [
                make_chat_response(json.dumps(p0_bad)),
                make_chat_response(json.dumps(p0_ok)),
                make_chat_response(json.dumps(_p1_payload())),
            ]
        ) as h_sleep:
            srep = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=h_sleep.client, snapshots=snaps
            ).run_sleep()

        act_a = store.conn.execute(
            "SELECT event_seq, activation_kind FROM node_activations WHERE node_id = 'n_a'"
        ).fetchall()
        edge_row = store.conn.execute(
            "SELECT transition_count, co_activation_count FROM edges WHERE src_id='n_a' AND dst_id='n_b'"
        ).fetchone()

        checks = {
            "phase0_retried_on_non_whitelist_id": srep.runs[0].phase_retries.get("phase0") == 1,
            "used_in_answer_recorded_with_orig_event_seq": (
                len(act_a) == 1
                and int(act_a[0]["event_seq"]) == orig_seq
                and act_a[0]["activation_kind"] == "used_in_answer"
            ),
            "co_activation_strictly_one_not_two": (
                int(edge_row["transition_count"]) == 1
                and int(edge_row["co_activation_count"]) == 1
            ),
        }
        return checks, {"phase0_retries": srep.runs[0].phase_retries.get("phase0")}
    finally:
        store.close()


def _run_s10_deterministic(work_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """S10: Managed L0 (candidate -> dismiss no-reopen, pin on T preserves tier + skipped event,
    full N1 render + soft max_l0_tokens warning, protected from U-level update/supersede in sleep).
    """
    cfg, store, snaps, analyzer = _init_env(work_dir)
    try:
        store.set_runtime_setting("max_l0_tokens", 100)
        store.ensure_session("s10")
        e_t, _ = store.append_event(
            session_id="s10",
            role="tool",
            tool_name="probe",
            content="GPU detected: RTX 4090 24GB VRAM local",
            increment_seq=True,
        )
        e_u, _ = store.append_event(
            session_id="s10",
            role="user",
            content="Отдельное правило: писать логи в JSON.",
            increment_seq=True,
        )

        # Sleep 1: Archivist proposes both as L0 candidates (never pinned!)
        long_n1 = (
            "Обнаружена локальная видеокарта RTX 4090 24GB VRAM. "
            + ("Подробные параметры CUDA и памяти. " * 12)
        ).strip()
        p1 = _p1_payload(
            add_nodes=[
                {
                    "draft_id": "d_gpu",
                    "node_type": "fact",
                    "title": "Железо GPU",
                    "n1_full": long_n1,
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": "hw",
                    "triggers": ["RTX 4090", "GPU"],
                    "sources": [{"event_id": e_t.id, "quote": "RTX 4090 24GB VRAM local"}],
                    "propose_l0_reason": "Важная конфигурация железа",
                },
                {
                    "draft_id": "d_log",
                    "node_type": "preference",
                    "title": "Логи в JSON",
                    "n1_full": "Писать структурированные логи в формате JSON.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": "ops",
                    "triggers": ["логи JSON"],
                    "sources": [{"event_id": e_u.id, "quote": "писать логи в JSON"}],
                    "propose_l0_reason": "Общее предпочтение",
                },
            ]
        )
        p3 = {
            "compressed_nodes": [
                {"node_id": "d_gpu", "n2_summary": "Сжатое GPU N2 (не для L0).", "beacon": "RTX 4090", "extra_levels": []},
                {"node_id": "d_log", "n2_summary": "Логи в JSON.", "beacon": "Логи JSON", "extra_levels": []},
            ]
        }
        with ScriptedLLMHarness(
            [make_chat_response(json.dumps(p1, ensure_ascii=False)), make_chat_response(json.dumps(p3, ensure_ascii=False))]
        ) as h1:
            SleepPipeline(config=cfg, storage=store, analyzer=analyzer, llm_client=h1.client, snapshots=snaps).run_sleep()

        by_title = {n.title: n for n in store.export_l1_snapshot().nodes}
        gpu_n = by_title["Железо GPU"]
        log_n = by_title["Логи в JSON"]
        never_auto_pinned = gpu_n.l0_status == "candidate" and log_n.l0_status == "candidate"

        # Dismiss log_n, pin T-node gpu_n
        store.dismiss_l0_candidate(log_n.node_id)
        pinned_gpu = store.pin_node_l0(gpu_n.node_id)
        pin_ev = store.get_event(pinned_gpu.l0_pinned_event_id or -1)

        # Online turn: L0 pinned renders FULL N1, exceeds soft max_l0_tokens=100, does NOT compress to N2!
        with ScriptedLLMHarness([make_chat_response("Использую RTX 4090.")]) as ht:
            rt = TurnPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=ht.client, snapshots=snaps
            ).run_turn(session_id="s10_chat", user_text="Какая у меня GPU RTX 4090?")
            sys_msg = ht.requests[0]["messages"][0]["content"]

        # Sleep 2: U-event tries to update pinned_gpu AND re-propose dismissed log_n ->
        # update_node on pinned_gpu goes to BLOCK_BY_TRUST, log_n stays dismissed!
        e_u2, _ = store.append_event(
            session_id="s10",
            role="user",
            content="Замени железо GPU на старую карту и снова предложи логи.",
            increment_seq=True,
        )
        p1_s2 = _p1_payload(
            update_nodes=[
                {
                    "node_id": gpu_n.node_id,
                    "title": None,
                    "n1_full": "Перезаписанная карта.",
                    "rationale": None,
                    "epistemic_status": None,
                    "cluster_id": None,
                    "add_triggers": [],
                    "sources": [{"event_id": e_u2.id, "quote": "Замени железо GPU на старую карту"}],
                }
            ],
            propose_l0_candidates=[
                {"node_id": log_n.node_id, "reason": "Повторное предложение"}
            ],
        )
        with ScriptedLLMHarness([make_chat_response(json.dumps(p1_s2, ensure_ascii=False))]) as h2:
            SleepPipeline(config=cfg, storage=store, analyzer=analyzer, llm_client=h2.client, snapshots=snaps).run_sleep()

        gpu_final = store.get_node(gpu_n.node_id)
        log_final = store.get_node(log_n.node_id)
        blocked_l0_upd = any(
            c.node_a_id == gpu_n.node_id and c.conflict_type == "blocked_by_trust"
            for c in store.list_conflicts("open")
        )

        checks = {
            "sleep_never_auto_pins": never_auto_pinned,
            "pin_t_preserves_tier_and_logs_skipped_user_event": (
                pinned_gpu.trust_tier == "T"
                and pinned_gpu.l0_status == "pinned"
                and pin_ev is not None
                and pin_ev.role == "user"
                and pin_ev.sleep_status == "skipped"
            ),
            "l0_full_n1_and_soft_budget_warning_without_degrading": (
                rt.context_status.l0_budget_exceeded is True
                and long_n1 in sys_msg
                and "Сжатое GPU N2" not in sys_msg
                and gpu_n.node_id not in rt.trace.shown_n1_n2_ids
            ),
            "dismissed_not_reopened_and_l0_protected_from_u_update": (
                log_final is not None
                and log_final.l0_status == "dismissed"
                and gpu_final is not None
                and gpu_final.n1_full == long_n1
                and blocked_l0_upd
            ),
        }
        return checks, {"l0_tokens_used": rt.context_status.l0_tokens_used}
    finally:
        store.close()


def _run_s11_deterministic(work_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """S11: 2-channel dedup (Jaccard + rare trigger), full n1_full in Phase 2,
    U <- A text freeze, U + U -> AMBIGUOUS_MERGE, dismiss -> distinct_pairs exclusion.
    """
    cfg, store, snaps, analyzer = _init_env(work_dir)
    try:
        store.ensure_session("s11")
        e_u, _ = store.append_event(session_id="s11", role="user", content="u fact", sleep_status="processed")
        e_a, _ = store.append_event(session_id="s11", role="assistant", content="a fact", sleep_status="processed")

        # Pair 1 (Channel B rare trigger): U <- A
        store.create_node(
            NodeCreateInput(
                node_id="n_u_keep",
                node_type="fact",
                title="Канонический узел Кэш",
                beacon="Кэш U",
                n2_summary="Каноническое N2 кэша.",
                n1_full="Уникальный эталонный текст U-узла кэширования.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e_u.id, "u fact"),),
                triggers=(TriggerInput("редкий_триггер_кэш"), TriggerInput("кэш_u")),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_a_drop",
                node_type="fact",
                title="Дубль Кэш (A)",
                beacon="Кэш A",
                n2_summary="Черновик кэша.",
                n1_full="Черновой пересказ кэширования от ассистента.",
                trust_tier="A",
                created_event_seq=1,
                sources=(NodeSourceInput(e_a.id, None),),
                triggers=(TriggerInput("редкий_триггер_кэш"), TriggerInput("алиас_от_a")),
            )
        )
        # Pair 2 (Channel A smoothed Jaccard co=4, a=4, b=4 -> 4/(4+4-4+1)=0.80 >= 0.72): U + U
        store.create_node(
            NodeCreateInput(
                node_id="n_u1",
                node_type="decision",
                title="Решение U1",
                beacon="Решение U1",
                n2_summary="Решение U1.",
                n1_full="Полный текст первого решения U1.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e_u.id, "u fact"),),
                triggers=(TriggerInput("уникальный_u1"),),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_u2",
                node_type="decision",
                title="Решение U2",
                beacon="Решение U2",
                n2_summary="Решение U2.",
                n1_full="Полный текст второго решения U2.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e_u.id, "u fact"),),
                triggers=(TriggerInput("уникальный_u2"),),
            )
        )
        now = "2026-12-26T00:00:00Z"
        with store.write_transaction() as conn:
            conn.execute("UPDATE nodes SET activation_count = 4 WHERE node_id IN ('n_u1', 'n_u2')")
            conn.execute(
                """
                INSERT INTO edges (
                    src_id, dst_id, relation_type, prior_weight, co_activation_count,
                    transition_count, trust_tier, status, created_at, updated_at
                ) VALUES ('n_u1', 'n_u2', 'relates_to', 0.6, 4, 0, 'U', 'active', ?, ?)
                """,
                (now, now),
            )
        snaps.save("s11-base", {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": 1}, store.export_l1_snapshot())

        store.append_event(session_id="s11", role="user", content="Проверка консолидации", increment_seq=True)

        p2_resp = {
            "merges": [
                {
                    "keep_id": "n_u_keep",
                    "drop_id": "n_a_drop",
                    "merged_title": None,
                    "merged_n1_full": None,
                    "merged_rationale": None,
                    "add_triggers": [],
                },
                {
                    "keep_id": "n_u1",
                    "drop_id": "n_u2",
                    "merged_title": None,
                    "merged_n1_full": None,
                    "merged_rationale": None,
                    "add_triggers": [],
                },
            ],
            "distinct_marks": [],
            "keep_separate": [],
        }
        with ScriptedLLMHarness(
            [
                make_chat_response(json.dumps(_p1_payload())),
                make_chat_response(json.dumps(p2_resp)),
            ]
        ) as h1:
            SleepPipeline(config=cfg, storage=store, analyzer=analyzer, llm_client=h1.client, snapshots=snaps).run_sleep()
            p2_prompt = h1.requests[1]["messages"][1]["content"]

        u_keep = store.get_node("n_u_keep")
        a_drop = store.get_node("n_a_drop")
        keep_trigs = {t.normalized_phrase for t in store.get_node_triggers(["n_u_keep"])["n_u_keep"]}
        amb_confs = [c for c in store.list_conflicts("open") if c.conflict_type == "ambiguous_merge"]
        assert len(amb_confs) == 1

        # Dismiss U+U conflict -> writes distinct_pairs and excludes pair in next sleep (Phase 2 fast-path!)
        store.dismiss_conflict(amb_confs[0].conflict_id, note="keep separate")
        store.append_event(session_id="s11", role="user", content="Следующий ход", increment_seq=True)
        with ScriptedLLMHarness([make_chat_response(json.dumps(_p1_payload()))]) as h2:
            SleepPipeline(config=cfg, storage=store, analyzer=analyzer, llm_client=h2.client, snapshots=snaps).run_sleep()
            phase2_skipped_after_dismiss = len(h2.requests) == 1  # Strictly Phase 1 only (Phase 2 fast-path)!

        checks = {
            "phase2_received_full_n1_bodies": (
                "Уникальный эталонный текст U-узла кэширования." in p2_prompt
                and "Полный текст второго решения U2." in p2_prompt
            ),
            "u_absorbs_a_with_frozen_texts_and_transferred_triggers": (
                u_keep is not None
                and u_keep.n1_full == "Уникальный эталонный текст U-узла кэширования."
                and u_keep.n2_summary == "Каноническое N2 кэша."
                and a_drop is not None
                and a_drop.status == "merged"
                and a_drop.merged_into_node_id == "n_u_keep"
                and "алиас_от_a" in keep_trigs
            ),
            "u_plus_u_routed_to_ambiguous_merge": (
                store.get_node("n_u1").status == "active"
                and store.get_node("n_u2").status == "active"
            ),
            "dismiss_writes_distinct_pairs_and_excludes_future_dedup": (
                phase2_skipped_after_dismiss
                and store.conn.execute(
                    "SELECT 1 FROM distinct_pairs WHERE node_a = 'n_u1' AND node_b = 'n_u2'"
                ).fetchone()
                is not None
            ),
        }
        return checks, {"ambiguous_conflicts_created": len(amb_confs)}
    finally:
        store.close()


def _run_s12_deterministic(work_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """S12: Model 3 forgetting via SleepPipeline (18-node U-cluster -> 15 survive & 3 evicted,
    A-noise evicted, L0/U-rejected/bridges survive, restore_archived_node restores cleanly).
    """
    cfg, store, snaps, analyzer = _init_env(work_dir)
    try:
        store.ensure_session("s12")
        e0, _ = store.append_event(session_id="s12", role="user", content="old", sleep_status="processed")
        e_a, _ = store.append_event(session_id="s12", role="assistant", content="old a", sleep_status="processed")

        # 18 old U-nodes in cluster 'core' (different recent activation strengths so ranking is clear)
        for i in range(18):
            nid = f"n_u_c_{i:02d}"
            store.create_node(
                NodeCreateInput(
                    node_id=nid,
                    node_type="fact",
                    title=f"Кластерный факт {i}",
                    beacon=f"Факт {i}",
                    n2_summary=f"Сводка {i}.",
                    n1_full=f"Полный текст кластерного факта {i}.",
                    trust_tier="U",
                    cluster_id="core",
                    created_event_seq=1,
                    sources=(NodeSourceInput(e0.id, "old"),),
                    triggers=(TriggerInput(f"кластерфакт{i}"),),
                )
            )
            # Top 15 (i >= 3) get a small activation at seq=500 -> stay stronger than i=0,1,2
            if i >= 3:
                store.record_activation(nid, event_seq=500, event_id=e0.id, activation_kind="used_in_answer")

        # Old A-noise (unclustered), L0 pinned, U-rejected_option, U-bridge between c_alpha & c_beta
        store.create_node(
            NodeCreateInput(
                node_id="n_a_noise",
                node_type="fact",
                title="Шумовая гипотеза",
                beacon="Шум A",
                n2_summary="Шум.",
                n1_full="Старая неподтверждённая гипотеза.",
                trust_tier="A",
                epistemic_status="hypothesis",
                created_event_seq=1,
                sources=(NodeSourceInput(e_a.id, None),),
                triggers=(TriggerInput("шумовая_гипотеза"),),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_l0_guard",
                node_type="preference",
                title="L0 якорь",
                beacon="L0 якорь",
                n2_summary="Якорь.",
                n1_full="Закреплённый L0 якорь.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "old"),),
                triggers=(TriggerInput("l0_якорь"),),
            )
        )
        store.pin_node_l0("n_l0_guard")
        store.create_node(
            NodeCreateInput(
                node_id="n_u_rej",
                node_type="rejected_option",
                title="Вечный отказ U",
                beacon="Отказ U",
                n2_summary="Отклонено навсегда.",
                n1_full="Отклонённый вариант U.",
                rationale="Критическая причина U.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "old"),),
                triggers=(TriggerInput("вечный_отказ"),),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_br_c1",
                node_type="fact",
                title="Кластер Альфа",
                beacon="Альфа",
                n2_summary="Альфа.",
                n1_full="Кластер Альфа.",
                trust_tier="U",
                cluster_id="c_alpha",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "old"),),
                triggers=(TriggerInput("альфа_кл"),),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_br_c2",
                node_type="fact",
                title="Кластер Бета",
                beacon="Бета",
                n2_summary="Бета.",
                n1_full="Кластер Бета.",
                trust_tier="U",
                cluster_id="c_beta",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "old"),),
                triggers=(TriggerInput("бета_кл"),),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_u_bridge",
                node_type="fact",
                title="Мост U",
                beacon="Мост U",
                n2_summary="Мост между Альфа и Бета.",
                n1_full="Межкластерный мост U.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "old"),),
                triggers=(TriggerInput("мост_u"),),
            )
        )
        now = "2026-12-26T00:00:00Z"
        with store.write_transaction() as conn:
            conn.execute("UPDATE nodes SET sleep_cycles_survived = 1")
            conn.execute(
                """
                INSERT INTO edges (
                    src_id, dst_id, relation_type, prior_weight, co_activation_count,
                    transition_count, trust_tier, status, created_at, updated_at
                ) VALUES
                    ('n_u_bridge', 'n_br_c1', 'relates_to', 0.5, 0, 0, 'U', 'active', ?, ?),
                    ('n_u_bridge', 'n_br_c2', 'relates_to', 0.5, 0, 0, 'U', 'active', ?, ?)
                """,
                (now, now, now, now),
            )
        # Age event_seq well beyond B_evict=-2.20 for 1-shot U (e.g. 2000 ticks -> ln(2000^-0.35) = -2.66 < -2.20)
        store.set_kv("event_seq", "2000")
        snaps.save("s12-base", {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": 2000}, store.export_l1_snapshot())

        with ScriptedLLMHarness([]) as h:
            srep = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=h.client, snapshots=snaps
            ).run_sleep(force_forgetting=True)

        evicted_u = set(srep.runs[0].archived_u_nodes)
        surviving_core = [
            f"n_u_c_{i:02d}"
            for i in range(18)
            if store.get_node(f"n_u_c_{i:02d}").status == "active"
        ]
        # Verify n_a_noise removed from nodes_fts!
        fts_noise = store.search_nodes_fts(analyzer.build_fts_query("шумовая_гипотеза"))

        # Restore one archived U node -> back to active + nodes_fts + fresh decay_score + cycles=0
        restored = store.restore_archived_node("n_u_c_00", forgetting_cfg=ForgettingConfig())
        fts_restored = store.search_nodes_fts(analyzer.build_fts_query("кластерфакт0"))

        checks = {
            "a_noise_evicted_and_removed_from_fts": (
                store.get_node("n_a_noise").status == "archived" and len(fts_noise) == 0
            ),
            "absolute_guards_survived": (
                store.get_node("n_l0_guard").status == "active"
                and store.get_node("n_u_rej").status == "active"
                and store.get_node("n_u_bridge").status == "active"
            ),
            "cluster_retention_floor_kept_15_evicted_3_weakest": (
                len(surviving_core) == 15
                and evicted_u == {"n_u_c_00", "n_u_c_01", "n_u_c_02"}
            ),
            "restore_archived_node_restores_active_fts_and_freshness": (
                restored.status == "active"
                and restored.sleep_cycles_survived == 0
                and restored.decay_score > 0.99
                and any(r.node_id == "n_u_c_00" for r in fts_restored)
            ),
        }
        return checks, {"evicted_u_nodes": sorted(evicted_u), "surviving_core": len(surviving_core)}
    finally:
        store.close()


def _run_s13_deterministic(work_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """S13: Clean chitchat no_op, lazy manual checkpoint before sleep, non-destructive rollback
    to pre_snapshot_ref preserving manual pin & requeuing processed (never skipped),
    and simulated GitSnapshotStore.save failure read-only recovery.
    """
    cfg, store, snaps, analyzer = _init_env(work_dir)
    try:
        store.ensure_session("s13")
        e_base, _ = store.append_event(session_id="s13", role="user", content="База знаний", sleep_status="processed")
        store.create_node(
            NodeCreateInput(
                node_id="n_base",
                node_type="fact",
                title="Базовый факт",
                beacon="Базовый",
                n2_summary="Базовый.",
                n1_full="Базовый факт.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e_base.id, "База знаний"),),
                triggers=(TriggerInput("базовый"),),
            )
        )
        snaps.save("base", {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": 1}, store.export_l1_snapshot())
        head_before_chitchat = snaps.get_head_ref()

        # 1) Chitchat sleep -> clean no_op, 0 git commits, sleep_cycles_survived NOT burned!
        store.append_event(session_id="s13", role="user", content="привет", increment_seq=True)
        store.append_event(session_id="s13", role="assistant", content="ок", event_seq=1)
        with ScriptedLLMHarness([make_chat_response(json.dumps(_p1_payload()))]) as h_noop:
            rep_noop = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=h_noop.client, snapshots=snaps
            ).run_sleep()
        chitchat_clean_noop = (
            rep_noop.runs[0].status == "no_op"
            and snaps.get_head_ref() == head_before_chitchat
            and store.get_node("n_base").sleep_cycles_survived == 0
        )

        # 2) Manual pin (unsaved) + new event + skipped tool event -> sleep #N creates lazy pre-sleep checkpoint!
        store.pin_node_l0("n_base")
        e_bad, _ = store.append_event(
            session_id="s13", role="user", content="Ошибочный факт для отката.", increment_seq=True
        )
        e_skip, _ = store.append_event(
            session_id="s13",
            role="tool",
            tool_name="expand_node",
            content="{}",
            sleep_status="skipped",
            event_seq=e_bad.event_seq,
        )
        p1_bad = _p1_payload(
            add_nodes=[
                {
                    "draft_id": "d_bad",
                    "node_type": "fact",
                    "title": "Ошибочный узел",
                    "n1_full": "Будет откачен.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": None,
                    "triggers": ["ошибочный"],
                    "sources": [{"event_id": e_bad.id, "quote": "Ошибочный факт для отката"}],
                    "propose_l0_reason": None,
                }
            ]
        )
        p3_bad = {
            "compressed_nodes": [
                {"node_id": "d_bad", "n2_summary": "Ошибочный.", "beacon": "Ошибочный", "extra_levels": []}
            ]
        }
        with ScriptedLLMHarness(
            [make_chat_response(json.dumps(p1_bad, ensure_ascii=False)), make_chat_response(json.dumps(p3_bad, ensure_ascii=False))]
        ) as h_n:
            rep_n = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=h_n.client, snapshots=snaps
            ).run_sleep()
        pre_ref_n = rep_n.runs[0].pre_snapshot_ref
        assert pre_ref_n is not None and pre_ref_n != head_before_chitchat  # Lazy checkpoint happened!

        # 3) Rollback to pre_snapshot_ref: preserves manual pin, rolls back sleep #N, requeues e_bad, keeps e_skip skipped!
        rb = execute_rollback(work_dir, store, snaps, pre_ref_n, requeue_events=True)
        rollback_ok = (
            store.get_node("n_base").l0_status == "pinned"
            and len(store.export_l1_snapshot().nodes) == 1
            and store.get_sleep_run(rep_n.runs[0].sleep_run_id).status == "rolled_back"
            and store.get_event(e_bad.id).sleep_status == "pending"
            and store.get_event(e_skip.id).sleep_status == "skipped"
            and bool(rb.rollback_commit_ref)
        )

        # 4) Simulated GitSnapshotStore.save failure triggers read-only git show rollback (NO git commit!)
        class _FailSave:
            def __init__(self, inner: GitSnapshotStore) -> None:
                self._inner = inner

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

            def save(self, label: str, meta: dict[str, Any], state: Any) -> Any:
                if meta.get("snapshot_kind") == "sleep":
                    raise OSError("disk full")
                return self._inner.save(label, meta, state)

        head_before_fail = snaps.get_head_ref()
        save_failed_and_compensated = False
        try:
            with ScriptedLLMHarness(
                [make_chat_response(json.dumps(p1_bad, ensure_ascii=False)), make_chat_response(json.dumps(p3_bad, ensure_ascii=False))]
            ) as h_fail:
                SleepPipeline(
                    config=cfg,
                    storage=store,
                    analyzer=analyzer,
                    llm_client=h_fail.client,
                    snapshots=_FailSave(snaps),  # type: ignore[arg-type]
                ).run_sleep()
        except OSError:
            save_failed_and_compensated = (
                snaps.get_head_ref() == head_before_fail
                and len(store.export_l1_snapshot().nodes) == 1
                and store.get_event(e_bad.id).sleep_status == "pending"
                and store.list_sleep_runs()[-1].status == "failed"
            )

        checks = {
            "chitchat_clean_noop_preserves_immunity": chitchat_clean_noop,
            "rollback_to_pre_snapshot_preserves_pin_and_requeues_only_processed": rollback_ok,
            "save_failure_triggers_readonly_compensating_rollback": save_failed_and_compensated,
        }
        return checks, {"rollback_commit": rb.rollback_commit_ref}
    finally:
        store.close()


def _run_s14_deterministic(work_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """S14: Idempotent .md (Google Docs) + .json import (80+ msgs) -> multi-batch sleep
    (forgetting strictly once at end without evicting series_created_node_ids) -> v2 re-import tail.
    """
    cfg = MemoryConfig(
        data_dir=work_dir / "data",
        sleep=SleepConfig(batch_max_events=40, batch_max_tokens=6000, max_batches_per_call=10),
    )
    analyzer = RuEnTextAnalyzer()
    store = SQLiteStore(cfg.data_dir, analyzer=analyzer)
    snaps = GitSnapshotStore(cfg.snapshots_dir)
    snaps.ensure_initialized()

    try:
        # Build 42 user+assistant pairs (84 messages -> 3 batches at batch_max_events=40!),
        # including fenced code block, Google Docs escapes, and repeated "ок".
        lines = ["\ufeff"]
        lines.append("**Пользователь:** Настраиваем модуль \\_Альфа\\_:\n```python\nUser: внутри кода\n```")
        lines.append("**Ассистент:** Принято.")
        for i in range(1, 42):
            u_txt = "ок" if i in (5, 15, 25) else f"Факт импорта номер {i}: параметр P{i} включён."
            lines.append(f"**Пользователь:** {u_txt}")
            lines.append(f"**Ассистент:** Записал шаг {i}.")

        md_v1 = "\r\n\r\n".join(lines) + "\r\n"
        f_v1 = work_dir / "gdoc_v1.md"
        f_v1.write_bytes(md_v1.encode("utf-8"))

        # Dynamic handler: creates 1 U-node on batch 1, empty on batches 2-3 (and compresses batch 1 draft)
        batch_counter = {"p1": 0}

        def _archivist_handler(body: dict[str, Any]) -> dict[str, Any]:
            schema_name = body.get("response_format", {}).get("json_schema", {}).get("name", "")
            if schema_name == "sleep_phase1_extract_v1":
                batch_counter["p1"] += 1
                if batch_counter["p1"] == 1:
                    # Extract event_id of first user message from `[<id> | user | U]`
                    user_prompt = body["messages"][-1]["content"]
                    m_id = re.search(r"\[(\d+)\s*\|\s*user\s*\|\s*U\]", user_prompt)
                    assert m_id is not None
                    first_id = int(m_id.group(1))
                    return make_chat_response(
                        json.dumps(
                            _p1_payload(
                                add_nodes=[
                                    {
                                        "draft_id": "d_imp1",
                                        "node_type": "fact",
                                        "title": "Модуль Альфа",
                                        "n1_full": "Импортированный модуль Альфа из архива.",
                                        "rationale": None,
                                        "epistemic_status": "confirmed",
                                        "cluster_id": "import",
                                        "triggers": ["модуль Альфа"],
                                        "sources": [{"event_id": first_id, "quote": "Настраиваем модуль _Альфа_"}],
                                        "propose_l0_reason": None,
                                    }
                                ]
                            ),
                            ensure_ascii=False,
                        )
                    )
                return make_chat_response(json.dumps(_p1_payload()))
            if schema_name == "sleep_phase3_compress_v1":
                return make_chat_response(
                    json.dumps(
                        {
                            "compressed_nodes": [
                                {
                                    "node_id": "d_imp1",
                                    "n2_summary": "Модуль Альфа настроен.",
                                    "beacon": "Модуль Альфа",
                                    "extra_levels": [],
                                }
                            ]
                        },
                        ensure_ascii=False,
                    )
                )
            return make_chat_response(json.dumps(_p1_payload()))

        with ScriptedLLMHarness([_archivist_handler] * 10) as harness:
            spipe = SleepPipeline(
                config=cfg, storage=store, analyzer=analyzer, llm_client=harness.client, snapshots=snaps
            )
            imp = ImportPipeline(config=cfg, storage=store, snapshots=snaps, sleep_pipeline=spipe)

            rep_v1 = imp.import_file(f_v1, seq_mode="turns", run_sleep=True)

            # Re-import expanded v2 under new filename (+2 new messages)
            md_v2 = md_v1 + "\r\n**Пользователь:** Финальный хвост v2.\r\n\r\n**Ассистент:** Хвост принят.\r\n"
            f_v2 = work_dir / "gdoc_v2_renamed.md"
            f_v2.write_bytes(md_v2.encode("utf-8"))
            rep_v2 = imp.import_file(f_v2, seq_mode="turns", run_sleep=False)

        assert rep_v1.sleep_report is not None
        forgetting_runs = [r for r in rep_v1.sleep_report.runs if r.forgetting_ran]
        created_nodes = store.export_l1_snapshot().nodes

        checks = {
            "v1_imported_84_messages_and_multi_batch_sleep_exhausted_queue": (
                rep_v1.inserted_count == 84
                and rep_v1.sleep_report.batches_executed == 3
                and rep_v1.sleep_report.pending_remaining == 0
                and rep_v1.sleep_report.total_events_processed == 84
            ),
            "forgetting_ran_strictly_once_protecting_series_created_nodes": (
                len(forgetting_runs) == 1
                and forgetting_runs[0] == rep_v1.sleep_report.runs[-1]
                and len(created_nodes) == 1
                and created_nodes[0].status == "active"
                and created_nodes[0].sleep_cycles_survived == 0
            ),
            "v2_reimport_zero_duplicates_only_tail_added": (
                rep_v2.total_parsed == 86
                and rep_v2.duplicate_count == 84
                and rep_v2.inserted_count == 2
            ),
        }
        return checks, {
            "v1_batches": rep_v1.sleep_report.batches_executed,
            "v2_inserted": rep_v2.inserted_count,
            "v2_duplicates": rep_v2.duplicate_count,
        }
    finally:
        store.close()


def _run_s15_deterministic(work_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """S15: Portability (VACUUM INTO / attach), Windows special-char paths (#, %, space),
    cross-process .lock contention, and sleep in json_object_fallback mode (§7.4).
    """
    src_dir = work_dir / "src_profile"
    analyzer = RuEnTextAnalyzer()

    # 1. Seed source profile with 1 committed sleep_run + 1 U-node
    src_cfg = MemoryConfig(data_dir=src_dir)
    with SQLiteStore(src_dir, analyzer=analyzer) as src_store:
        src_store.init_profile_metadata()
        src_snaps = GitSnapshotStore(src_cfg.snapshots_dir)
        src_snaps.ensure_initialized()
        src_store.ensure_session("s15_src")
        e1, _ = src_store.append_event(
            session_id="s15_src",
            role="user",
            content="Портативный факт: проект использует SQLite WAL.",
            increment_seq=True,
        )
        p1_src = _p1_payload(
            add_nodes=[
                {
                    "draft_id": "d_port",
                    "node_type": "fact",
                    "title": "SQLite WAL",
                    "n1_full": "Проект использует SQLite WAL.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": "storage",
                    "triggers": ["SQLite WAL"],
                    "sources": [{"event_id": e1.id, "quote": "проект использует SQLite WAL"}],
                    "propose_l0_reason": None,
                }
            ]
        )
        p3_src = {
            "compressed_nodes": [
                {
                    "node_id": "d_port",
                    "n2_summary": "Хранилище на SQLite WAL.",
                    "beacon": "SQLite WAL",
                    "extra_levels": [],
                }
            ]
        }
        with ScriptedLLMHarness(
            [
                make_chat_response(json.dumps(p1_src, ensure_ascii=False)),
                make_chat_response(json.dumps(p3_src, ensure_ascii=False)),
            ]
        ) as h_src:
            SleepPipeline(
                config=src_cfg,
                storage=src_store,
                analyzer=analyzer,
                llm_client=h_src.client,
                snapshots=src_snaps,
            ).run_sleep()

    # 2. Export via parameterized VACUUM INTO ? to path containing #, %, and spaces
    export_db = work_dir / "dir #1 %20 space" / "portable #profile %1.db"
    exp_res = export_profile(src_dir, export_db)

    # Verify Windows-safe RO URI on path with #, %, spaces
    ro_conn = open_readonly_connection(export_db)
    try:
        ic_row = ro_conn.execute("PRAGMA integrity_check").fetchone()
        ro_integrity_ok = ic_row is not None and str(ic_row[0]).lower() == "ok"
        ro_nodes_count = int(ro_conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
    finally:
        ro_conn.close()

    # 3. Attach into clean target directory (also containing #, %, spaces)
    dst_dir = work_dir / "attached #2 %25 dir"
    att_res = attach_profile(export_db, dst_dir)
    ver_res = verify_profile(dst_dir)

    # 4. Cross-process .lock contention -> second process gets LockAcquisitionError!
    lock_probe_code = (
        "import sys; from pathlib import Path; "
        "from ai_memory.core.locks import DataDirLock; "
        "from ai_memory.errors import LockAcquisitionError\n"
        "try:\n"
        "    with DataDirLock(Path(sys.argv[1]), op_name='s15_probe', timeout_sec=0.15):\n"
        "        print('ACQUIRED_UNEXPECTEDLY')\n"
        "except LockAcquisitionError:\n"
        "    print('LOCK_ACQUISITION_ERROR')\n"
    )
    with DataDirLock(dst_dir, op_name="s15_holder", timeout_sec=2.0):
        proc = subprocess.run(
            [sys.executable, "-c", lock_probe_code, str(dst_dir)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            shell=False,
        )
    second_proc_blocked = (
        proc.returncode == 0 and "LOCK_ACQUISITION_ERROR" in proc.stdout
    )

    # 5. Sleep in json_object_fallback mode with <think>...</think> wrapper + Tier-2
    fb_profile = LLMProfileConfig(
        base_url="http://127.0.0.1:1234/v1",
        model="mock-fallback-7b",
        temperature=0.0,
        structured_mode="json_object_fallback",
    )
    dst_cfg = MemoryConfig(data_dir=dst_dir, archivist_llm=fb_profile)
    with SQLiteStore(dst_dir, analyzer=analyzer) as dst_store:
        dst_snaps = GitSnapshotStore(dst_cfg.snapshots_dir)
        dst_store.ensure_session("s15_fb")
        e2, _ = dst_store.append_event(
            session_id="s15_fb",
            role="user",
            content="Режим json_object_fallback: порт сервиса 8443.",
            increment_seq=True,
        )
        p1_fb = _p1_payload(
            add_nodes=[
                {
                    "draft_id": "d_fb",
                    "node_type": "fact",
                    "title": "Порт сервиса 8443",
                    "n1_full": "Сервис слушает порт 8443.",
                    "rationale": None,
                    "epistemic_status": "confirmed",
                    "cluster_id": "net",
                    "triggers": ["порт 8443"],
                    "sources": [{"event_id": e2.id, "quote": "порт сервиса 8443"}],
                    "propose_l0_reason": None,
                }
            ]
        )
        p3_fb = {
            "compressed_nodes": [
                {
                    "node_id": "d_fb",
                    "n2_summary": "Порт сервиса — 8443.",
                    "beacon": "Порт 8443",
                    "extra_levels": [],
                }
            ]
        }
        with ScriptedLLMHarness(
            [
                make_chat_response(
                    f"<think>checking fallback schema</think>\n{json.dumps(p1_fb, ensure_ascii=False)}"
                ),
                make_chat_response(
                    f"<think>compressing</think>\n{json.dumps(p3_fb, ensure_ascii=False)}"
                ),
            ],
            profile=fb_profile,
        ) as h_fb:
            fb_series = SleepPipeline(
                config=dst_cfg,
                storage=dst_store,
                analyzer=analyzer,
                llm_client=h_fb.client,
                snapshots=dst_snaps,
            ).run_sleep()
            fb_requests = list(h_fb.requests)

        final_nodes = dst_store.export_l1_snapshot().nodes

    fallback_ok = (
        len(fb_series.runs) == 1
        and fb_series.runs[0].status == "committed"
        and len(fb_requests) == 2
        and all(
            req.get("response_format", {}).get("type") == "json_object"
            for req in fb_requests
        )
        and len(final_nodes) == 2
        and any(n.title == "Порт сервиса 8443" for n in final_nodes)
    )

    checks = {
        "vacuum_export_special_chars_integrity_and_ro_uri_ok": (
            exp_res.integrity_ok and ro_integrity_ok and ro_nodes_count == 1
        ),
        "attach_initializes_snapshots_base_run_id_and_verifies_ok": (
            ver_res.ok
            and (dst_dir / "snapshots" / ".git").is_dir()
            and len(att_res.head_ref) == 40
            and att_res.snapshot_base_sleep_run_id == 1
        ),
        "cross_process_lock_contention_raises_lock_acquisition_error": second_proc_blocked,
        "sleep_json_object_fallback_passes_tier2_and_commits": fallback_ok,
    }
    return checks, {
        "exported_bytes": exp_res.size_bytes,
        "attached_head": att_res.head_ref,
        "snapshot_base_sleep_run_id": att_res.snapshot_base_sleep_run_id,
        "final_nodes_count": len(final_nodes),
    }


SCENARIOS: dict[str, ScenarioSpec] = {
    "S01": ScenarioSpec(
        scenario_id="S01",
        name="Full cycle + RU/EN morphology (шёл/идти, ё/е) & abbreviations (WAL/БД)",
        run_deterministic=_run_s01_deterministic,
    ),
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
    "S04": ScenarioSpec(
        scenario_id="S04",
        name="Trust Ring (U > T > A), evidence_quote, draft quarantine & A->T promotion",
        run_deterministic=_run_s04_deterministic,
    ),
    "S05": ScenarioSpec(
        scenario_id="S05",
        name="Short user confirmation ('да, фиксируем') with 0 Tier-2 retries",
        run_deterministic=_run_s05_deterministic,
    ),
    "S06": ScenarioSpec(
        scenario_id="S06",
        name="Negative knowledge (rejected_option) against Groundhog Day",
        run_deterministic=_run_s06_deterministic,
    ),
    "S07": ScenarioSpec(
        scenario_id="S07",
        name="Gradient N1/N2/beacon, expand_node anti-echo & merged redirect",
        run_deterministic=_run_s07_deterministic,
    ),
    "S08": ScenarioSpec(
        scenario_id="S08",
        name="Deferred used_in_answer in Phase 0 without double co_activation_count",
        run_deterministic=_run_s08_deterministic,
    ),
    "S09": ScenarioSpec(
        scenario_id="S09",
        name="Pending blind-spot fallback via events_fts & ContextStatus telemetry",
        run_deterministic=_run_s09_deterministic,
    ),
    "S10": ScenarioSpec(
        scenario_id="S10",
        name="Managed L0 (candidate/dismiss/pin, full N1 soft threshold, sleep protection)",
        run_deterministic=_run_s10_deterministic,
    ),
    "S11": ScenarioSpec(
        scenario_id="S11",
        name="Two-channel dedup, frozen texts on U<-A, U+U ambiguous_merge & distinct_pairs",
        run_deterministic=_run_s11_deterministic,
    ),
    "S12": ScenarioSpec(
        scenario_id="S12",
        name="Model 3 forgetting (ACT-R, cluster retention floor 15, bridges & restore)",
        run_deterministic=_run_s12_deterministic,
    ),
    "S13": ScenarioSpec(
        scenario_id="S13",
        name="Clean no_op, lazy checkpoints, non-destructive rollback & save failure recovery",
        run_deterministic=_run_s13_deterministic,
    ),
    "S14": ScenarioSpec(
        scenario_id="S14",
        name="Idempotent .md/.json import (v1->v2) & multi-batch sleep with single forgetting",
        run_deterministic=_run_s14_deterministic,
    ),
    "S15": ScenarioSpec(
        scenario_id="S15",
        name="Portability (VACUUM INTO/attach), Windows #/% paths, .lock & json_object_fallback",
        run_deterministic=_run_s15_deterministic,
    ),
}

# Attach live scenario runners to every registered ScenarioSpec (S01-S15)
SCENARIOS = {
    sid: ScenarioSpec(
        scenario_id=spec.scenario_id,
        name=spec.name,
        run_deterministic=spec.run_deterministic,
        run_live=LIVE_SCENARIOS.get(sid),
    )
    for sid, spec in SCENARIOS.items()
}
