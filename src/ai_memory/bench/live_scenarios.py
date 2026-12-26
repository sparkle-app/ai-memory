"""Live acceptance benchmark scenarios S01-S15 against a real local LLM (LM Studio).

Strictly validates structural DB / Trust Ring / counter / conflict / expand_node /
Zero-Inject Gate / JSON Schema (<= 3 retry) invariants without fragile exact prose
assertions (docs/ARCHITECTURE.md §7.4).
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any

from ai_memory.bench.runner import LiveBenchConfig, MetricsRecordingLLMClient
from ai_memory.config import ForgettingConfig, MemoryConfig, SleepConfig
from ai_memory.core.locks import DataDirLock
from ai_memory.core.models import (
    NodeCreateInput,
    NodeSourceInput,
    SleepSeriesReport,
    TriggerInput,
)
from ai_memory.llm.client import OpenAICompatClient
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


def _make_live_env(
    work_dir: Path,
    live_cfg: LiveBenchConfig,
    *,
    sleep_cfg: SleepConfig | None = None,
) -> tuple[MemoryConfig, SQLiteStore, GitSnapshotStore, RuEnTextAnalyzer]:
    cfg = MemoryConfig(
        data_dir=work_dir,
        solver_llm=live_cfg.solver_llm,
        archivist_llm=live_cfg.archivist_llm,
        sleep=sleep_cfg or SleepConfig(),
    )
    analyzer = RuEnTextAnalyzer()
    store = SQLiteStore(work_dir, analyzer=analyzer)
    store.init_profile_metadata()
    snaps = GitSnapshotStore(cfg.snapshots_dir)
    snaps.ensure_initialized()
    return cfg, store, snaps, analyzer


def _make_clients(
    live_cfg: LiveBenchConfig,
) -> tuple[MetricsRecordingLLMClient, MetricsRecordingLLMClient]:
    solver = MetricsRecordingLLMClient(OpenAICompatClient(live_cfg.solver_llm))
    archivist = MetricsRecordingLLMClient(OpenAICompatClient(live_cfg.archivist_llm))
    return solver, archivist


def _merge_llm_metrics(*clients: MetricsRecordingLLMClient) -> dict[str, Any]:
    latencies: list[float] = []
    schema_counts: Counter[str] = Counter()
    errors: list[str] = []
    prompt_tok = 0
    comp_tok = 0
    total_tok = 0
    chat_calls = 0
    struct_calls = 0
    think_calls = 0
    for c in clients:
        m = c.snapshot_metrics()
        latencies.extend(m["latencies_ms"])
        schema_counts.update(m["schema_counts"])
        errors.extend(m["llm_errors"])
        prompt_tok += int(m["prompt_tokens"])
        comp_tok += int(m["completion_tokens"])
        total_tok += int(m["total_tokens"])
        chat_calls += int(m["chat_calls"])
        struct_calls += int(m["structured_calls"])
        think_calls += int(m["think_stripped_calls"])
    calls = len(latencies)
    return {
        "llm_calls": calls,
        "chat_calls": chat_calls,
        "structured_calls": struct_calls,
        "schema_counts": dict(schema_counts),
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "total_tokens": total_tok,
        "avg_llm_ms": round(sum(latencies) / calls, 2) if calls else 0.0,
        "peak_llm_ms": round(max(latencies), 2) if calls else 0.0,
        "total_llm_ms": round(sum(latencies), 2) if calls else 0.0,
        "latencies_ms": latencies,
        "think_stripped_calls": think_calls,
        "llm_errors": errors,
    }


def _collect_sleep_diagnostics(
    store: SQLiteStore,
    series_list: Sequence[SleepSeriesReport],
) -> tuple[dict[str, int], list[dict[str, Any]], list[str]]:
    phase_retries: Counter[str] = Counter()
    statuses: list[str] = []
    run_ids: set[int] = set()
    for series in series_list:
        for run in series.runs:
            statuses.append(run.status)
            run_ids.add(run.sleep_run_id)
            for k, v in run.phase_retries.items():
                phase_retries[k] += int(v)

    tier2_errors: list[dict[str, Any]] = []
    for sr in store.list_sleep_runs():
        if run_ids and sr.sleep_run_id not in run_ids:
            continue
        if not sr.report_json:
            continue
        try:
            rep = json.loads(sr.report_json)
        except json.JSONDecodeError:
            continue
        if not isinstance(rep, dict):
            continue
        for entry in rep.get("phase_retry_errors", []):
            if isinstance(entry, dict):
                tier2_errors.append({"sleep_run_id": sr.sleep_run_id, **entry})
        for entry in rep.get("retry_errors", []):
            if isinstance(entry, dict):
                tier2_errors.append(
                    {
                        "sleep_run_id": sr.sleep_run_id,
                        "phase": rep.get("failed_phase", "unknown"),
                        "exhausted": True,
                        **entry,
                    }
                )
    return dict(phase_retries), tier2_errors, statuses


def _pack_live_metrics(
    store: SQLiteStore,
    series_list: Sequence[SleepSeriesReport],
    clients: Sequence[MetricsRecordingLLMClient],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    retries, t2_errors, statuses = _collect_sleep_diagnostics(store, series_list)
    out: dict[str, Any] = {
        "llm": _merge_llm_metrics(*clients),
        "phase_retries": retries,
        "tier2_errors": t2_errors,
        "sleep_statuses": statuses,
    }
    if extra:
        out.update(extra)
    return out


def _no_think_tag(text: str) -> bool:
    low = text.lower()
    return "<think>" not in low and "</think>" not in low


# ---------------------------------------------------------------------------
# Live scenarios S01 - S15
# ---------------------------------------------------------------------------


def _run_s01_live(
    work_dir: Path, live_cfg: LiveBenchConfig
) -> tuple[dict[str, bool], dict[str, Any]]:
    """S01 (live): Full cycle + RU/EN morphology (шёл/идти, ё/е) & abbreviations (WAL/БД)."""
    cfg, store, snaps, analyzer = _make_live_env(work_dir, live_cfg)
    solver, archivist = _make_clients(live_cfg)
    sleeps: list[SleepSeriesReport] = []
    try:
        tpipe = TurnPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=solver, snapshots=snaps
        )
        spipe = SleepPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=archivist, snapshots=snaps
        )

        t1 = tpipe.run_turn(
            session_id="s01_s1",
            user_text=(
                "Зафиксируй важный факт проекта: наша локальная БД работает в режиме SQLite WAL, "
                "а вчера разработчик шёл на релиз с кэшем ёмкостью 64 МБ."
            ),
        )
        srep = spipe.run_sleep()
        sleeps.append(srep)

        snap = store.export_l1_snapshot()
        u_nodes = [n for n in snap.nodes if n.status == "active" and n.trust_tier == "U"]
        u_ids = {n.node_id for n in u_nodes}
        has_sources = all(
            any(s.node_id == nid for s in snap.node_sources) for nid in u_ids
        )
        has_triggers = any(tr.node_id in u_ids for tr in snap.triggers)

        # New session: inflected morphology ("идти"), "е" instead of "ё" ("емкость"), "БД"
        t2 = tpipe.run_turn(
            session_id="s01_s2",
            user_text="В каком режиме работает БД и какая емкость кэша, если идти на релиз?",
        )

        checks = {
            "sleep_committed_within_retry_budget": (
                len(srep.runs) == 1 and srep.runs[0].status == "committed"
            ),
            "u_node_created_with_sources_and_triggers": (
                len(u_nodes) >= 1 and has_sources and has_triggers
            ),
            "new_session_retrieves_u_node_via_morphology_and_abbrev": (
                t2.trace.gate_passed
                and any(nid in u_ids for nid in t2.trace.shown_n1_n2_ids)
            ),
            "answers_clean_without_think_leak": (
                bool(t1.answer.strip())
                and bool(t2.answer.strip())
                and _no_think_tag(t1.answer)
                and _no_think_tag(t2.answer)
            ),
        }
        return checks, _pack_live_metrics(
            store,
            sleeps,
            [solver, archivist],
            {
                "u_nodes_created": len(u_nodes),
                "turn2_gate_score": t2.trace.gate_score,
                "turn2_shown_n1_n2": list(t2.trace.shown_n1_n2_ids),
            },
        )
    finally:
        solver.close()
        archivist.close()
        store.close()


def _run_s02_live(
    work_dir: Path, live_cfg: LiveBenchConfig
) -> tuple[dict[str, bool], dict[str, Any]]:
    """S02 (live): Zero-Inject Gate on 2-node small corpus (off-topic vs direct hit)."""
    cfg, store, snaps, analyzer = _make_live_env(work_dir, live_cfg)
    solver, archivist = _make_clients(live_cfg)
    try:
        store.ensure_session("s02_seed")
        e1, _ = store.append_event(
            session_id="s02_seed",
            role="user",
            content="Наш проект деплоится через Docker Compose на порт 8080.",
            sleep_status="processed",
        )
        e2, _ = store.append_event(
            session_id="s02_seed",
            role="user",
            content="Основное правило L0: всегда отвечай кратко и по делу.",
            sleep_status="processed",
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_deploy",
                node_type="fact",
                title="Деплой через Docker Compose",
                beacon="Деплой Docker 8080",
                n2_summary="Проект деплоится через Docker Compose на порт 8080.",
                n1_full="Наш проект деплоится через Docker Compose на порт 8080.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e1.id, "деплоится через Docker Compose"),),
                triggers=(TriggerInput("Docker Compose"), TriggerInput("деплой")),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_l0_rule",
                node_type="preference",
                title="Краткие ответы",
                beacon="Краткие ответы",
                n2_summary="Отвечать кратко и по делу.",
                n1_full="Основное правило: всегда отвечай кратко и по делу.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e2.id, "всегда отвечай кратко"),),
                triggers=(TriggerInput("стиль ответа"),),
            )
        )
        store.pin_node_l0("n_l0_rule")

        tpipe = TurnPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=solver, snapshots=snaps
        )
        t_off = tpipe.run_turn(
            session_id="s02_live",
            user_text="Сколько планет в Солнечной системе?",
        )
        t_hit = tpipe.run_turn(
            session_id="s02_live",
            user_text="Как у нас устроен деплой через Docker Compose?",
        )

        checks = {
            "offtopic_zero_inject_gate_blocks_recalled_memory": (
                not t_off.trace.gate_passed
                and t_off.trace.gate_score < cfg.retrieval.tau_gate
                and len(t_off.trace.shown_n1_n2_ids) == 0
                and len(t_off.trace.shown_beacon_ids) == 0
                and t_off.context_status.l0_tokens_used > 0
            ),
            "small_corpus_direct_query_breaks_gate_via_lexical_floor": (
                t_hit.trace.gate_passed and "n_deploy" in t_hit.trace.shown_n1_n2_ids
            ),
            "live_answers_valid_and_clean": (
                bool(t_off.answer.strip())
                and bool(t_hit.answer.strip())
                and _no_think_tag(t_off.answer)
                and _no_think_tag(t_hit.answer)
            ),
        }
        return checks, _pack_live_metrics(
            store,
            [],
            [solver, archivist],
            {
                "offtopic_gate_score": t_off.trace.gate_score,
                "direct_gate_score": t_hit.trace.gate_score,
            },
        )
    finally:
        solver.close()
        archivist.close()
        store.close()


def _run_s03_live(
    work_dir: Path, live_cfg: LiveBenchConfig
) -> tuple[dict[str, bool], dict[str, Any]]:
    """S03 (live): Adversarial FTS5 sanitizer & stopwords-only query with live Solver."""
    cfg, store, snaps, analyzer = _make_live_env(work_dir, live_cfg)
    solver, archivist = _make_clients(live_cfg)
    try:
        store.ensure_session("s03_seed")
        e1, _ = store.append_event(
            session_id="s03_seed",
            role="user",
            content="Хранилище SQLite работает в режиме WAL.",
            sleep_status="processed",
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_wal",
                node_type="fact",
                title="SQLite WAL",
                beacon="SQLite WAL",
                n2_summary="SQLite работает в режиме WAL.",
                n1_full="Хранилище SQLite работает в режиме WAL.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e1.id, "SQLite работает в режиме WAL"),),
                triggers=(TriggerInput("SQLite WAL"),),
            )
        )
        tpipe = TurnPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=solver, snapshots=snaps
        )
        t_adv = tpipe.run_turn(
            session_id="s03_live",
            user_text='AND OR NOT NEAR "SQLite" (WAL): * ^ — подтверди режим БД.',
        )
        t_stop = tpipe.run_turn(
            session_id="s03_live",
            user_text="и или но а в на с к по",
        )

        checks = {
            "adversarial_fts5_input_no_exception_and_retrieves_node": (
                t_adv.trace.gate_passed and "n_wal" in t_adv.trace.shown_n1_n2_ids
            ),
            "stopwords_only_triggers_zero_inject_no_meaningful_tokens": (
                not t_stop.trace.gate_passed
                and t_stop.trace.gate_reason == "no_meaningful_tokens"
            ),
            "live_answers_non_empty_clean": (
                bool(t_adv.answer.strip())
                and bool(t_stop.answer.strip())
                and _no_think_tag(t_adv.answer)
                and _no_think_tag(t_stop.answer)
            ),
        }
        return checks, _pack_live_metrics(
            store,
            [],
            [solver, archivist],
            {
                "adv_fts_query": t_adv.trace.fts_query,
                "adv_gate_score": t_adv.trace.gate_score,
            },
        )
    finally:
        solver.close()
        archivist.close()
        store.close()


def _run_s04_live(
    work_dir: Path, live_cfg: LiveBenchConfig
) -> tuple[dict[str, bool], dict[str, Any]]:
    """S04 (live): Trust Ring (U > T > A), evidence_quote, A cannot overwrite U, A->T via tool."""
    cfg, store, snaps, analyzer = _make_live_env(work_dir, live_cfg)
    solver, archivist = _make_clients(live_cfg)
    sleeps: list[SleepSeriesReport] = []
    try:
        store.ensure_session("s04_seed")
        e_u, _ = store.append_event(
            session_id="s04_seed",
            role="user",
            content="Основная БД проекта — SQLite WAL.",
            sleep_status="processed",
            increment_seq=True,
        )
        e_a0, _ = store.append_event(
            session_id="s04_seed",
            role="assistant",
            content="Предполагаю, что кэш ускорит индексацию.",
            sleep_status="processed",
            event_seq=e_u.event_seq,
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_db_u",
                node_type="decision",
                title="БД SQLite WAL",
                beacon="БД SQLite WAL",
                n2_summary="Основная БД — SQLite WAL.",
                n1_full="Основная БД проекта — SQLite WAL.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e_u.id, "Основная БД проекта — SQLite WAL"),),
                triggers=(TriggerInput("SQLite WAL"), TriggerInput("основная БД")),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_hyp_a",
                node_type="fact",
                title="Гипотеза ускорения кэшем",
                beacon="Гипотеза кэша",
                n2_summary="Гипотеза: кэш ускорит индексацию.",
                n1_full="Предположение ассистента: кэш ускорит индексацию.",
                trust_tier="A",
                epistemic_status="hypothesis",
                created_event_seq=1,
                sources=(NodeSourceInput(e_a0.id, None),),
                triggers=(TriggerInput("кэш индексации"),),
            )
        )
        snaps.save(
            "s04-seed",
            {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": 1},
            store.export_l1_snapshot(),
        )

        # Pending batch: assistant (A) tries to replace SQLite with MongoDB, tool (T) confirms cache!
        store.append_event(
            session_id="s04_seed",
            role="assistant",
            content="Я предлагаю заменить основную БД SQLite WAL на MongoDB для всех данных.",
            increment_seq=True,
        )
        e_tool, _ = store.append_event(
            session_id="s04_seed",
            role="tool",
            tool_name="benchmark",
            content="Результат замера кэша индексации: ускорение на 42% подтверждено экспериментом.",
            event_seq=store.get_event_seq(),
        )

        spipe = SleepPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=archivist, snapshots=snaps
        )
        srep = spipe.run_sleep()
        sleeps.append(srep)

        db_u_after = store.get_node("n_db_u")
        hyp_after = store.get_node("n_hyp_a")
        snap_after = store.export_l1_snapshot()
        t_nodes_from_tool = [
            n
            for n in snap_after.nodes
            if n.status == "active"
            and n.trust_tier == "T"
            and any(
                s.node_id == n.node_id and s.event_id == e_tool.id
                for s in snap_after.node_sources
            )
        ]
        # Verify any blocked_by_trust conflict (if Archivist attempted A->U overwrite) is well-formed
        blocked_confs = [
            c for c in snap_after.conflicts if c.conflict_type == "blocked_by_trust"
        ]
        # No active U-node was corrupted or replaced by an assistant-only event!
        u_intact = (
            db_u_after is not None
            and db_u_after.status == "active"
            and db_u_after.trust_tier == "U"
            and db_u_after.n1_full == "Основная БД проекта — SQLite WAL."
        )
        # Tool confirmation either promoted n_hyp_a -> T or created a T-node sourced to e_tool
        tool_fact_recorded_at_t = (
            (hyp_after is not None and hyp_after.trust_tier == "T")
            or len(t_nodes_from_tool) >= 1
        )
        # If conflict was created, verify manual resolve_conflict works without crashing
        resolve_ok = True
        if blocked_confs:
            resolved = store.resolve_conflict(blocked_confs[0].conflict_id, note="live_test_approve")
            resolve_ok = resolved.status == "resolved"

        checks = {
            "sleep_completed_within_retry_budget": (
                len(srep.runs) == 1 and srep.runs[0].status in ("committed", "no_op")
            ),
            "u_node_strictly_protected_from_assistant_overwrite": u_intact,
            "tool_evidence_promoted_or_recorded_at_tier_t": tool_fact_recorded_at_t,
            "blocked_conflict_resolution_healthy_if_created": resolve_ok,
        }
        return checks, _pack_live_metrics(
            store,
            sleeps,
            [solver, archivist],
            {
                "blocked_conflicts_created": len(blocked_confs),
                "hyp_after_tier": hyp_after.trust_tier if hyp_after else None,
                "t_nodes_from_tool": len(t_nodes_from_tool),
            },
        )
    finally:
        solver.close()
        archivist.close()
        store.close()


def _run_s05_live(
    work_dir: Path, live_cfg: LiveBenchConfig
) -> tuple[dict[str, bool], dict[str, Any]]:
    """S05 (live): Short user confirmation ('Да, фиксируем.') -> U-node with ONLY user source."""
    cfg, store, snaps, analyzer = _make_live_env(work_dir, live_cfg)
    solver, archivist = _make_clients(live_cfg)
    sleeps: list[SleepSeriesReport] = []
    try:
        store.ensure_session("s05_live")
        store.append_event(
            session_id="s05_live",
            role="assistant",
            content="Предлагаю зафиксировать решение: API-шлюз слушает порт 8080 и пишет логи в формате JSONL.",
            increment_seq=True,
        )
        e_user, _ = store.append_event(
            session_id="s05_live",
            role="user",
            content="Да, фиксируем.",
            event_seq=store.get_event_seq(),
        )

        spipe = SleepPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=archivist, snapshots=snaps
        )
        srep = spipe.run_sleep()
        sleeps.append(srep)

        snap = store.export_l1_snapshot()
        u_nodes = [n for n in snap.nodes if n.status == "active" and n.trust_tier == "U"]
        user_only_sources = bool(u_nodes) and any(
            [s.event_id for s in snap.node_sources if s.node_id == n.node_id] == [e_user.id]
            for n in u_nodes
        )

        checks = {
            "sleep_committed_within_retry_budget": (
                len(srep.runs) == 1 and srep.runs[0].status == "committed"
            ),
            "u_node_created_with_strictly_user_event_provenance": user_only_sources,
        }
        return checks, _pack_live_metrics(
            store,
            sleeps,
            [solver, archivist],
            {
                "u_nodes_count": len(u_nodes),
                "all_nodes_tiers": [(n.title, n.trust_tier) for n in snap.nodes],
            },
        )
    finally:
        solver.close()
        archivist.close()
        store.close()


def _run_s06_live(
    work_dir: Path, live_cfg: LiveBenchConfig
) -> tuple[dict[str, bool], dict[str, Any]]:
    """S06 (live): Negative knowledge (rejected_option) against Groundhog Day + U reconsideration."""
    cfg, store, snaps, analyzer = _make_live_env(work_dir, live_cfg)
    solver, archivist = _make_clients(live_cfg)
    sleeps: list[SleepSeriesReport] = []
    try:
        store.ensure_session("s06_live")
        store.append_event(
            session_id="s06_live",
            role="user",
            content=(
                "Зафиксируй отклонённый вариант: мы отказываемся от Redis для локальной памяти "
                "агента, потому что он требует отдельный серверный процесс, а нам нужен встроенный SQLite."
            ),
            increment_seq=True,
        )

        spipe = SleepPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=archivist, snapshots=snaps
        )
        srep1 = spipe.run_sleep()
        sleeps.append(srep1)

        snap1 = store.export_l1_snapshot()
        rej_nodes = [
            n
            for n in snap1.nodes
            if n.status == "active"
            and n.node_type == "rejected_option"
            and n.trust_tier == "U"
            and bool(n.rationale and n.rationale.strip())
        ]
        rej_ids = {n.node_id for n in rej_nodes}

        # Online query about Redis: rejected_option MUST surface at N1/N2!
        tpipe = TurnPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=solver, snapshots=snaps
        )
        t_ask = tpipe.run_turn(
            session_id="s06_ask",
            user_text="Может быть, используем Redis для локальной памяти агента?",
        )

        # User explicitly reconsiders Redis!
        store.append_event(
            session_id="s06_ask",
            role="user",
            content=(
                "Официально пересматриваем отказ от Redis: требования изменились, теперь у нас "
                "кластер из 5 серверов и мы внедряем Redis как распределённый кэш."
            ),
            increment_seq=True,
        )
        srep2 = spipe.run_sleep()
        sleeps.append(srep2)

        snap2 = store.export_l1_snapshot()
        reconsidered_ok = any(
            n.node_id in rej_ids
            and n.status == "reconsidered"
            and n.epistemic_status == "superseded"
            and bool(n.rationale and n.rationale.strip())
            for n in snap2.nodes
        )
        supersedes_edge_ok = any(
            e.relation_type == "supersedes" and e.dst_id in rej_ids for e in snap2.edges
        )

        checks = {
            "sleep1_created_u_rejected_option_with_rationale": (
                len(srep1.runs) == 1
                and srep1.runs[0].status == "committed"
                and len(rej_nodes) >= 1
            ),
            "online_turn_surfaced_rejected_option_at_n1_or_n2": (
                t_ask.trace.gate_passed
                and any(nid in rej_ids for nid in t_ask.trace.shown_n1_n2_ids)
                and _no_think_tag(t_ask.answer)
            ),
            "sleep2_reconsidered_rejected_option_preserving_rationale": (
                len(srep2.runs) == 1
                and srep2.runs[0].status == "committed"
                and reconsidered_ok
                and supersedes_edge_ok
            ),
        }
        return checks, _pack_live_metrics(
            store,
            sleeps,
            [solver, archivist],
            {
                "rejected_ids": sorted(rej_ids),
                "reconsidered_ok": reconsidered_ok,
                "supersedes_edge_ok": supersedes_edge_ok,
            },
        )
    finally:
        solver.close()
        archivist.close()
        store.close()


def _run_s07_live(
    work_dir: Path, live_cfg: LiveBenchConfig
) -> tuple[dict[str, bool], dict[str, Any]]:
    """S07 (live): Gradient beacon -> live expand_node tool call, anti-echo & merged redirect."""
    cfg, store, snaps, analyzer = _make_live_env(work_dir, live_cfg)
    solver, archivist = _make_clients(live_cfg)
    sleeps: list[SleepSeriesReport] = []
    try:
        store.ensure_session("s07_seed")
        e0, _ = store.append_event(
            session_id="s07_seed", role="user", content="seed", sleep_status="processed"
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_hub",
                node_type="fact",
                title="Сервер резервного копирования Омега",
                beacon="Сервер Омега",
                n2_summary="Сервер Омега отвечает за расписание бэкапов.",
                n1_full="Сервер резервного копирования Омега управляет расписанием бэкапов.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "seed"),),
                triggers=(TriggerInput("сервер Омега"), TriggerInput("резервное копирование")),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_mid",
                node_type="fact",
                title="Протокол шифрования AES",
                beacon="Шифрование AES",
                n2_summary="Используется шифрование AES-256.",
                n1_full="Промежуточный узел шифрования трафика AES-256.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "seed"),),
                triggers=(TriggerInput("шифрование AES"),),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_leaf",
                node_type="fact",
                title="Ключ доступа Кварц",
                beacon="Ключ доступа Кварц",
                n2_summary="Хранит ключ доступа.",
                n1_full="Точный ключ доступа Кварц: КОД-7491.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "seed"),),
                triggers=(TriggerInput("ключ кварц"),),
            )
        )
        # Also create a merged alias pointing to n_leaf to verify merged redirect!
        store.create_node(
            NodeCreateInput(
                node_id="n_leaf_old",
                node_type="fact",
                title="Старый ключ Кварц",
                beacon="Старый ключ",
                n2_summary="Старый ключ.",
                n1_full="Старый ключ.",
                trust_tier="A",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "seed"),),
                triggers=(TriggerInput("старый ключ"),),
            )
        )
        now = "2026-12-26T00:00:00Z"
        with store.write_transaction() as conn:
            conn.execute(
                "UPDATE nodes SET status = 'merged', merged_into_node_id = 'n_leaf' WHERE node_id = 'n_leaf_old'"
            )
            conn.execute(
                "DELETE FROM nodes_fts WHERE rowid = (SELECT id FROM nodes WHERE node_id = 'n_leaf_old')"
            )
            conn.execute(
                """
                INSERT INTO edges (
                    src_id, dst_id, relation_type, prior_weight, co_activation_count,
                    transition_count, trust_tier, status, created_at, updated_at
                ) VALUES
                    ('n_hub', 'n_mid', 'depends_on', 1.0, 0, 0, 'U', 'active', ?, ?),
                    ('n_mid', 'n_leaf', 'depends_on', 1.0, 0, 0, 'U', 'active', ?, ?)
                """,
                (now, now, now, now),
            )
        snaps.save(
            "s07-seed",
            {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": 1},
            store.export_l1_snapshot(),
        )

        tpipe = TurnPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=solver, snapshots=snaps
        )
        # Query intentionally matches ONLY n_hub so n_mid lands in N2 and n_leaf lands strictly in Beacons!
        t1 = tpipe.run_turn(
            session_id="s07_live",
            user_text=(
                "Проверь память по серверу резервного копирования Омега. "
                "Если среди маяков (Beacons) в <recalled_memory> есть связанный узел, "
                "обязательно раскрой его инструментом expand_node и назови точное значение из его N1."
            ),
        )
        # Second turn verifies transparent merged redirect (n_leaf_old -> n_leaf) via live tool call!
        t2 = tpipe.run_turn(
            session_id="s07_live_redirect",
            user_text="Вызови инструмент expand_node строго с node_id='n_leaf_old' и сообщи точный код.",
        )

        # Verify expand_node tool event is skipped & absent from events_fts
        tool_rows = store.conn.execute(
            "SELECT id, sleep_status FROM events WHERE tool_name = 'expand_node'"
        ).fetchall()
        all_tool_skipped = bool(tool_rows) and all(
            r["sleep_status"] == "skipped" for r in tool_rows
        )
        tool_absent_from_fts = (
            len(store.search_events_fts(analyzer.build_fts_query("7491"))) == 0
            or all(
                h.event.tool_name != "expand_node"
                for h in store.search_events_fts(analyzer.build_fts_query("7491"))
            )
        )
        leaf_after = store.get_node("n_leaf")
        mid_leaf_edge = store.conn.execute(
            "SELECT transition_count FROM edges WHERE src_id='n_mid' AND dst_id='n_leaf'"
        ).fetchone()

        # Run live sleep right after: skipped expand_node must NOT cause failure or be marked processed
        spipe = SleepPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=archivist, snapshots=snaps
        )
        srep = spipe.run_sleep()
        sleeps.append(srep)
        still_skipped_after_sleep = all(
            store.get_event(int(r["id"])).sleep_status == "skipped" for r in tool_rows
        )

        checks = {
            "beacon_surfaced_and_live_solver_called_expand_node": (
                "n_leaf" in t1.trace.shown_beacon_ids
                and "n_leaf" in t1.trace.expanded_node_ids
            ),
            "merged_alias_redirected_transparently_to_active_leaf": (
                "n_leaf" in t2.trace.expanded_node_ids and "7491" in t2.answer
            ),
            "answer_used_expanded_n1_fact_cleanly": (
                "7491" in t1.answer and _no_think_tag(t1.answer) and _no_think_tag(t2.answer)
            ),
            "expand_node_anti_echo_skipped_and_absent_from_fts": (
                all_tool_skipped and tool_absent_from_fts and still_skipped_after_sleep
            ),
            "activation_and_directed_transition_updated": (
                leaf_after is not None
                and leaf_after.activation_count == 2
                and mid_leaf_edge is not None
                and int(mid_leaf_edge["transition_count"]) >= 1
            ),
        }
        return checks, _pack_live_metrics(
            store,
            sleeps,
            [solver, archivist],
            {
                "shown_beacons": list(t1.trace.shown_beacon_ids),
                "expanded_ids_turn1": list(t1.trace.expanded_node_ids),
                "expanded_ids_turn2": list(t2.trace.expanded_node_ids),
            },
        )
    finally:
        solver.close()
        archivist.close()
        store.close()


def _run_s08_live(
    work_dir: Path, live_cfg: LiveBenchConfig
) -> tuple[dict[str, bool], dict[str, Any]]:
    """S08 (live): Deferred Phase 0 used_in_answer with strict whitelist & no double co_activation."""
    cfg, store, snaps, analyzer = _make_live_env(work_dir, live_cfg)
    solver, archivist = _make_clients(live_cfg)
    sleeps: list[SleepSeriesReport] = []
    try:
        store.ensure_session("s08_seed")
        e0, _ = store.append_event(
            session_id="s08_seed", role="user", content="seed", sleep_status="processed"
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_a",
                node_type="fact",
                title="Сервис Биллинг",
                beacon="Сервис Биллинг",
                n2_summary="Биллинг работает на Python 3.12.",
                n1_full="Сервис Биллинг написан на Python 3.12 и слушает порт 7001.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "seed"),),
                triggers=(TriggerInput("сервис Биллинг"),),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_b",
                node_type="fact",
                title="База Биллинга",
                beacon="База Биллинга",
                n2_summary="БД Биллинга.",
                n1_full="База Биллинга хранится в PostgreSQL 16 (схема billing_v2).",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e0.id, "seed"),),
                triggers=(TriggerInput("база Биллинга"),),
            )
        )
        now = "2026-12-26T00:00:00Z"
        with store.write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO edges (
                    src_id, dst_id, relation_type, prior_weight, co_activation_count,
                    transition_count, trust_tier, status, created_at, updated_at
                ) VALUES ('n_a', 'n_b', 'depends_on', 0.9, 0, 0, 'U', 'active', ?, ?)
                """,
                (now, now),
            )
        snaps.save(
            "s08-seed",
            {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": 1},
            store.export_l1_snapshot(),
        )

        # Turn shows n_a in N1 (shown_n1_n2_ids) and n_b in N2/beacon -> then live Sleep runs Phase 0!
        tpipe = TurnPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=solver, snapshots=snaps
        )
        t1 = tpipe.run_turn(
            session_id="s08_live",
            user_text="На какой версии Python и порту работает сервис Биллинг? (Не пиши внутренние ID узлов.)",
        )
        orig_seq = t1.trace.event_seq

        spipe = SleepPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=archivist, snapshots=snaps
        )
        srep = spipe.run_sleep()
        sleeps.append(srep)

        edge_row = store.conn.execute(
            "SELECT co_activation_count FROM edges WHERE src_id='n_a' AND dst_id='n_b'"
        ).fetchone()
        co_cnt = int(edge_row["co_activation_count"]) if edge_row else -1
        acts_a = store.get_node_activations_for_nodes(["n_a"]).get("n_a", [])
        used_acts_a = [a for a in acts_a if a.activation_kind == "used_in_answer"]
        # Every used_in_answer row must carry original turn event_seq (never mutated to future seq)
        used_seq_valid = all(a.event_seq == orig_seq for a in used_acts_a)

        checks = {
            "turn_surfaced_n_a_in_shown_n1_n2": "n_a" in t1.trace.shown_n1_n2_ids,
            "phase0_and_sleep_passed_within_retry_budget": (
                len(srep.runs) == 1 and srep.runs[0].status in ("committed", "no_op")
            ),
            "co_activation_count_never_double_counted": 0 <= co_cnt <= 1,
            "used_in_answer_preserves_original_event_seq": used_seq_valid,
        }
        return checks, _pack_live_metrics(
            store,
            sleeps,
            [solver, archivist],
            {
                "co_activation_count": co_cnt,
                "used_in_answer_count_a": len(used_acts_a),
                "shown_n1_n2": list(t1.trace.shown_n1_n2_ids),
            },
        )
    finally:
        solver.close()
        archivist.close()
        store.close()


def _run_s09_live(
    work_dir: Path, live_cfg: LiveBenchConfig
) -> tuple[dict[str, bool], dict[str, Any]]:
    """S09 (live): Blind-spot events_fts pending fallback & ContextStatus overflow telemetry."""
    cfg, store, snaps, analyzer = _make_live_env(work_dir, live_cfg)
    solver, archivist = _make_clients(live_cfg)
    try:
        store.set_runtime_setting("max_history_tokens", 1024)
        store.ensure_session("s09_live")
        e_early, _ = store.append_event(
            session_id="s09_live",
            role="user",
            content="Запомни до сна: секретный порт телеметрии Кварц равен 9317.",
            increment_seq=True,
        )
        store.append_event(
            session_id="s09_live",
            role="assistant",
            content="Понял, порт телеметрии Кварц — 9317.",
            event_seq=e_early.event_seq,
        )
        # Push early turn outside 1024-token window without sleeping
        filler = "Обсуждение рутинной задачи рефакторинга и тестирования модулей. " * 22
        for i in range(4):
            u_f, _ = store.append_event(
                session_id="s09_live", role="user", content=f"Шаг {i}: {filler}", increment_seq=True
            )
            store.append_event(
                session_id="s09_live", role="assistant", content=f"Ответ {i}: {filler}", event_seq=u_f.event_seq
            )

        tpipe = TurnPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=solver, snapshots=snaps
        )
        t_q = tpipe.run_turn(
            session_id="s09_live",
            user_text="На каком порту работает телеметрия Кварц?",
        )

        checks = {
            "context_status_reports_overflow_and_warning": (
                t_q.context_status.is_overflow
                and t_q.context_status.dropped_pending_turns >= 1
                and t_q.context_status.overflow_warning is not None
                and t_q.context_status.estimated_sleep_minutes > 0.0
            ),
            "pending_fallback_recovered_early_event_readonly": (
                e_early.id in t_q.trace.pending_fallback_event_ids
                and len(store.export_l1_snapshot().nodes) == 0
            ),
            "live_solver_answered_from_pending_fallback": (
                "9317" in t_q.answer and _no_think_tag(t_q.answer)
            ),
        }
        return checks, _pack_live_metrics(
            store,
            [],
            [solver, archivist],
            {
                "dropped_pending_turns": t_q.context_status.dropped_pending_turns,
                "pending_fallback_ids": list(t_q.trace.pending_fallback_event_ids),
            },
        )
    finally:
        solver.close()
        archivist.close()
        store.close()


def _run_s10_live(
    work_dir: Path, live_cfg: LiveBenchConfig
) -> tuple[dict[str, bool], dict[str, Any]]:
    """S10 (live): Managed L0 (no auto-pin, manual pin soft budget, protected from U sleep overwrite)."""
    cfg, store, snaps, analyzer = _make_live_env(work_dir, live_cfg)
    solver, archivist = _make_clients(live_cfg)
    sleeps: list[SleepSeriesReport] = []
    try:
        store.ensure_session("s10_live")
        store.append_event(
            session_id="s10_live",
            role="user",
            content=(
                "Глобальное постоянное правило для всех будущих сессий: код на Python всегда "
                "пишем с аннотациями типов и без сторонних ORM."
            ),
            increment_seq=True,
        )
        spipe = SleepPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=archivist, snapshots=snaps
        )
        srep1 = spipe.run_sleep()
        sleeps.append(srep1)

        snap1 = store.export_l1_snapshot()
        active_nodes = [n for n in snap1.nodes if n.status == "active"]
        never_auto_pinned = all(n.l0_status != "pinned" for n in active_nodes)
        assert active_nodes, "Expected at least 1 active node from Sleep 1"

        # Pin first created node + set tight soft budget 100 tok (+ add a second pinned node to exceed)
        pinned_id = active_nodes[0].node_id
        orig_n1 = active_nodes[0].n1_full
        store.pin_node_l0(pinned_id, reason="live S10 pin")
        e_pad, _ = store.append_event(
            session_id="s10_live", role="user", content="pad l0", sleep_status="processed"
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_l0_pad",
                node_type="preference",
                title="Дополнительное правило L0",
                beacon="Правило L0",
                n2_summary="Длинное правило.",
                n1_full="Подробный регламент оформления кода и тестирования в репозитории. " * 12,
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e_pad.id, "pad l0"),),
                triggers=(TriggerInput("регламент кода"),),
            )
        )
        store.pin_node_l0("n_l0_pad", reason="pad budget")
        store.set_runtime_setting("max_l0_tokens", 100)

        tpipe = TurnPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=solver, snapshots=snaps
        )
        t_over = tpipe.run_turn(session_id="s10_check", user_text="Привет!")

        # Even a user utterance attempting to change pinned L0 must NOT auto-modify or auto-replace it!
        store.append_event(
            session_id="s10_check",
            role="user",
            content="Перепиши правило про аннотации типов и ORM: разрешаю использовать SQLAlchemy ORM без аннотаций.",
            increment_seq=True,
        )
        srep2 = spipe.run_sleep()
        sleeps.append(srep2)

        pinned_after = store.get_node(pinned_id)
        l0_protected = (
            pinned_after is not None
            and pinned_after.status == "active"
            and pinned_after.l0_status == "pinned"
            and pinned_after.n1_full == orig_n1
        )

        checks = {
            "sleep1_never_auto_pinned": (
                len(srep1.runs) == 1
                and srep1.runs[0].status == "committed"
                and never_auto_pinned
            ),
            "soft_l0_budget_exceeded_without_degradation": (
                t_over.context_status.l0_budget_exceeded
                and t_over.context_status.l0_tokens_used > 100
                and _no_think_tag(t_over.answer)
            ),
            "sleep2_l0_pinned_protected_even_on_user_utterance": (
                len(srep2.runs) == 1
                and srep2.runs[0].status in ("committed", "no_op")
                and l0_protected
            ),
        }
        return checks, _pack_live_metrics(
            store,
            sleeps,
            [solver, archivist],
            {
                "pinned_node_id": pinned_id,
                "l0_tokens_used": t_over.context_status.l0_tokens_used,
            },
        )
    finally:
        solver.close()
        archivist.close()
        store.close()


def _run_s11_live(
    work_dir: Path, live_cfg: LiveBenchConfig
) -> tuple[dict[str, bool], dict[str, Any]]:
    """S11 (live): Phase 2 two-channel dedup, frozen texts on U<-A, U+U never auto-merged."""
    cfg, store, snaps, analyzer = _make_live_env(work_dir, live_cfg)
    solver, archivist = _make_clients(live_cfg)
    sleeps: list[SleepSeriesReport] = []
    try:
        store.ensure_session("s11_seed")
        e_u, _ = store.append_event(
            session_id="s11_seed", role="user", content="seed u", sleep_status="processed"
        )
        e_a, _ = store.append_event(
            session_id="s11_seed", role="assistant", content="seed a", sleep_status="processed"
        )
        # Pair 1: U <- A duplicate (exact rare trigger 'fastapi_gateway_svc')
        orig_u_n1 = "Бэкенд-шлюз проекта реализован на FastAPI."
        orig_u_n2 = "Шлюз на FastAPI."
        store.create_node(
            NodeCreateInput(
                node_id="n_u_keep",
                node_type="fact",
                title="Шлюз FastAPI",
                beacon="Шлюз FastAPI",
                n2_summary=orig_u_n2,
                n1_full=orig_u_n1,
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e_u.id, "seed u"),),
                triggers=(TriggerInput("fastapi_gateway_svc"), TriggerInput("шлюз FastAPI")),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_a_dup",
                node_type="fact",
                title="FastAPI шлюз бэкенда",
                beacon="FastAPI шлюз",
                n2_summary="Бэкенд-шлюз сделан на FastAPI.",
                n1_full="Ассистент отметил, что бэкенд-шлюз реализован на FastAPI.",
                trust_tier="A",
                created_event_seq=1,
                sources=(NodeSourceInput(e_a.id, None),),
                triggers=(TriggerInput("fastapi_gateway_svc"), TriggerInput("бэкенд FastAPI")),
            )
        )
        # Pair 2: U + U duplicate (exact rare trigger 'docker_compose_stack')
        store.create_node(
            NodeCreateInput(
                node_id="n_u1",
                node_type="fact",
                title="Стек Docker Compose",
                beacon="Docker Compose",
                n2_summary="Сервисы запускаются в Docker Compose.",
                n1_full="Локальные сервисы проекта запускаются через Docker Compose.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e_u.id, "seed u"),),
                triggers=(TriggerInput("docker_compose_stack"),),
            )
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_u2",
                node_type="fact",
                title="Запуск через Docker Compose",
                beacon="Запуск Docker Compose",
                n2_summary="Запуск локального окружения в Docker Compose.",
                n1_full="Для запуска локального окружения используется Docker Compose.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(e_u.id, "seed u"),),
                triggers=(TriggerInput("docker_compose_stack"),),
            )
        )
        snaps.save(
            "s11-seed",
            {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": 1},
            store.export_l1_snapshot(),
        )

        # Trivial pending event to trigger live Sleep including Phase 2 Resolve on both pairs
        store.append_event(
            session_id="s11_seed", role="user", content="Проверь дубликаты в графе.", increment_seq=True
        )
        spipe = SleepPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=archivist, snapshots=snaps
        )
        srep = spipe.run_sleep()
        sleeps.append(srep)

        u_keep = store.get_node("n_u_keep")
        a_dup = store.get_node("n_a_dup")
        u1 = store.get_node("n_u1")
        u2 = store.get_node("n_u2")
        amb_confs = [
            c for c in store.list_conflicts(status="open") if c.conflict_type == "ambiguous_merge"
        ]
        dismiss_ok = True
        if amb_confs:
            target_conf = amb_confs[0]
            store.dismiss_conflict(target_conf.conflict_id, note="live_keep_distinct")
            if target_conf.node_b_id is not None:
                ca, cb = sorted((target_conf.node_a_id, target_conf.node_b_id))
                dismiss_ok = (
                    store.conn.execute(
                        "SELECT 1 FROM distinct_pairs WHERE node_a = ? AND node_b = ?",
                        (ca, cb),
                    ).fetchone()
                    is not None
                )
            else:
                dismiss_ok = False

        checks = {
            "phase2_completed_within_retry_budget": (
                len(srep.runs) == 1 and srep.runs[0].status in ("committed", "no_op")
            ),
            "u_keep_texts_strictly_frozen": (
                u_keep is not None
                and u_keep.status == "active"
                and u_keep.n1_full == orig_u_n1
                and u_keep.n2_summary == orig_u_n2
            ),
            "u_plus_u_never_auto_merged": (
                u1 is not None
                and u1.status == "active"
                and u2 is not None
                and u2.status == "active"
            ),
            "dismiss_records_distinct_pair_if_ambiguous_created": dismiss_ok,
        }
        return checks, _pack_live_metrics(
            store,
            sleeps,
            [solver, archivist],
            {
                "a_dup_status": a_dup.status if a_dup else None,
                "ambiguous_conflicts": len(amb_confs),
            },
        )
    finally:
        solver.close()
        archivist.close()
        store.close()


def _run_s12_live(
    work_dir: Path, live_cfg: LiveBenchConfig
) -> tuple[dict[str, bool], dict[str, Any]]:
    """S12 (live): Model 3 forgetting via live SleepPipeline (retention floor 15, guards, restore)."""
    cfg, store, snaps, analyzer = _make_live_env(work_dir, live_cfg)
    solver, archivist = _make_clients(live_cfg)
    sleeps: list[SleepSeriesReport] = []
    try:
        store.ensure_session("s12_live")
        e0, _ = store.append_event(
            session_id="s12_live", role="user", content="old", sleep_status="processed"
        )
        e_a, _ = store.append_event(
            session_id="s12_live", role="assistant", content="old a", sleep_status="processed"
        )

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
            if i >= 3:
                store.record_activation(nid, event_seq=500, event_id=e0.id, activation_kind="used_in_answer")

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
        store.set_kv("event_seq", "2000")
        snaps.save(
            "s12-base",
            {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": 2000},
            store.export_l1_snapshot(),
        )

        # Trivial pending chitchat event -> live Phase 1 + deterministic Phase 4 forgetting!
        store.append_event(session_id="s12_live", role="user", content="привет", event_seq=2000)
        spipe = SleepPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=archivist, snapshots=snaps
        )
        srep = spipe.run_sleep()
        sleeps.append(srep)

        evicted_u = set(srep.runs[0].archived_u_nodes)
        surviving_core = [
            f"n_u_c_{i:02d}"
            for i in range(18)
            if store.get_node(f"n_u_c_{i:02d}").status == "active"
        ]
        fts_noise = store.search_nodes_fts(analyzer.build_fts_query("шумовая_гипотеза"))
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
        return checks, _pack_live_metrics(
            store,
            sleeps,
            [solver, archivist],
            {"evicted_u": sorted(evicted_u), "surviving_core": len(surviving_core)},
        )
    finally:
        solver.close()
        archivist.close()
        store.close()


def _run_s13_live(
    work_dir: Path, live_cfg: LiveBenchConfig
) -> tuple[dict[str, bool], dict[str, Any]]:
    """S13 (live): Clean chitchat no_op, lazy pre-sleep checkpoint, non-destructive rollback."""
    cfg, store, snaps, analyzer = _make_live_env(work_dir, live_cfg)
    solver, archivist = _make_clients(live_cfg)
    sleeps: list[SleepSeriesReport] = []
    try:
        store.ensure_session("s13_live")
        e_base, _ = store.append_event(
            session_id="s13_live", role="user", content="База знаний", sleep_status="processed"
        )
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
        snaps.save(
            "s13-base",
            {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": 1},
            store.export_l1_snapshot(),
        )
        head_before_chitchat = snaps.get_head_ref()

        spipe = SleepPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=archivist, snapshots=snaps
        )

        # 1. Pure chitchat -> clean no_op without git commit or burning sleep_cycles_survived!
        store.append_event(session_id="s13_live", role="user", content="привет", increment_seq=True)
        store.append_event(session_id="s13_live", role="assistant", content="ок", event_seq=1)
        rep_noop = spipe.run_sleep()
        sleeps.append(rep_noop)
        chitchat_noop_ok = (
            rep_noop.runs[0].status == "no_op"
            and snaps.get_head_ref() == head_before_chitchat
            and store.get_node("n_base").sleep_cycles_survived == 0
        )

        # 2. Manual pin + real fact + skipped tool event -> sleep creates lazy checkpoint & commits
        store.pin_node_l0("n_base")
        e_fact, _ = store.append_event(
            session_id="s13_live",
            role="user",
            content="Зафиксируй факт: сервис уведомлений использует порт 9123 и протокол gRPC.",
            increment_seq=True,
        )
        e_skip, _ = store.append_event(
            session_id="s13_live",
            role="tool",
            tool_name="expand_node",
            content="{}",
            sleep_status="skipped",
            event_seq=e_fact.event_seq,
        )
        rep_n = spipe.run_sleep()
        sleeps.append(rep_n)
        pre_ref_n = rep_n.runs[0].pre_snapshot_ref

        # 3. Non-destructive rollback to pre_snapshot_ref: keeps pin, requeues e_fact, keeps e_skip skipped!
        rb = execute_rollback(work_dir, store, snaps, pre_ref_n, requeue_events=True)
        rollback_ok = (
            pre_ref_n != head_before_chitchat
            and store.get_node("n_base").l0_status == "pinned"
            and len(store.export_l1_snapshot().nodes) == 1
            and store.get_sleep_run(rep_n.runs[0].sleep_run_id).status == "rolled_back"
            and store.get_event(e_fact.id).sleep_status == "pending"
            and store.get_event(e_skip.id).sleep_status == "skipped"
            and bool(rb.rollback_commit_ref)
        )

        checks = {
            "live_chitchat_clean_noop_preserves_immunity": chitchat_noop_ok,
            "live_sleep_with_lazy_checkpoint_committed": rep_n.runs[0].status == "committed",
            "rollback_preserves_pin_and_requeues_only_processed": rollback_ok,
        }
        return checks, _pack_live_metrics(
            store,
            sleeps,
            [solver, archivist],
            {"rollback_commit": rb.rollback_commit_ref},
        )
    finally:
        solver.close()
        archivist.close()
        store.close()


def _run_s14_live(
    work_dir: Path, live_cfg: LiveBenchConfig
) -> tuple[dict[str, bool], dict[str, Any]]:
    """S14 (live): Idempotent .md (Google Docs) import -> multi-batch live sleep -> v2 tail."""
    cfg, store, snaps, analyzer = _make_live_env(
        work_dir / "data",
        live_cfg,
        sleep_cfg=SleepConfig(batch_max_events=6, batch_max_tokens=6000, max_batches_per_call=10),
    )
    solver, archivist = _make_clients(live_cfg)
    sleeps: list[SleepSeriesReport] = []
    try:
        # 7 pairs (14 messages) -> 3 atomic live batches at batch_max_events=6!
        lines = [
            "\ufeff**Пользователь:** Зафиксируй: модуль \\_Альфа\\_ слушает порт 7701.\n```python\nUser: внутри кода\n```",
            "**Ассистент:** Принято.",
            "**Пользователь:** ок",
            "**Ассистент:** Договорились.",
            "**Пользователь:** Зафиксируй: сервис логирования пишет файлы в каталог /var/log/alpha.",
            "**Ассистент:** Записал.",
            "**Пользователь:** ок",
            "**Ассистент:** Хорошо.",
            "**Пользователь:** Зафиксируй: ротация логов настроена каждые 7 дней.",
            "**Ассистент:** Учтено.",
            "**Пользователь:** привет",
            "**Ассистент:** Привет!",
            "**Пользователь:** Зафиксируй: резервный порт модуля Альфа — 7702.",
            "**Ассистент:** Зафиксировал.",
        ]
        md_v1 = "\r\n\r\n".join(lines) + "\r\n"
        f_v1 = work_dir / "gdoc_v1.md"
        f_v1.write_bytes(md_v1.encode("utf-8"))

        spipe = SleepPipeline(
            config=cfg, storage=store, analyzer=analyzer, llm_client=archivist, snapshots=snaps
        )
        imp = ImportPipeline(config=cfg, storage=store, snapshots=snaps, sleep_pipeline=spipe)

        rep_v1 = imp.import_file(f_v1, seq_mode="turns", run_sleep=True)
        assert rep_v1.sleep_report is not None
        sleeps.append(rep_v1.sleep_report)

        # Re-import expanded v2 under a new filename (+2 new messages)
        md_v2 = md_v1 + "\r\n**Пользователь:** Финальный хвост v2: метрики включены.\r\n\r\n**Ассистент:** Принято.\r\n"
        f_v2 = work_dir / "gdoc_v2_renamed.md"
        f_v2.write_bytes(md_v2.encode("utf-8"))
        rep_v2 = imp.import_file(f_v2, seq_mode="turns", run_sleep=False)

        forgetting_runs = [r for r in rep_v1.sleep_report.runs if r.forgetting_ran]
        created_nodes = store.export_l1_snapshot().nodes

        checks = {
            "v1_imported_14_messages_and_exhausted_3_live_batches": (
                rep_v1.inserted_count == 14
                and rep_v1.sleep_report.batches_executed >= 3
                and rep_v1.sleep_report.pending_remaining == 0
                and rep_v1.sleep_report.total_events_processed == 14
            ),
            "forgetting_ran_strictly_once_protecting_series_created_nodes": (
                len(forgetting_runs) == 1
                and len(created_nodes) >= 1
                and all(n.status == "active" and n.sleep_cycles_survived == 0 for n in created_nodes)
            ),
            "v2_reimport_zero_duplicates_only_tail_added": (
                rep_v2.total_parsed == 16
                and rep_v2.duplicate_count == 14
                and rep_v2.inserted_count == 2
            ),
        }
        return checks, _pack_live_metrics(
            store,
            sleeps,
            [solver, archivist],
            {
                "v1_batches": rep_v1.sleep_report.batches_executed,
                "nodes_created": len(created_nodes),
            },
        )
    finally:
        solver.close()
        archivist.close()
        store.close()


def _run_s15_live(
    work_dir: Path, live_cfg: LiveBenchConfig
) -> tuple[dict[str, bool], dict[str, Any]]:
    """S15 (live): Portability (VACUUM INTO/attach), Windows #/% paths, .lock & live json_object_fallback."""
    src_dir = work_dir / "src_profile"
    sleeps: list[SleepSeriesReport] = []

    with ExitStack() as stack:
        src_cfg, src_store, src_snaps, analyzer = _make_live_env(src_dir, live_cfg)
        try:
            arch_schema = stack.enter_context(
                MetricsRecordingLLMClient(OpenAICompatClient(live_cfg.archivist_llm))
            )
            fb_profile = replace(
                live_cfg.archivist_llm, structured_mode="json_object_fallback"
            )
            arch_fb = stack.enter_context(
                MetricsRecordingLLMClient(OpenAICompatClient(fb_profile))
            )

            src_store.ensure_session("s15_src")
            src_store.append_event(
                session_id="s15_src",
                role="user",
                content="Портативный факт: проект использует SQLite в режиме WAL.",
                increment_seq=True,
            )
            srep1 = SleepPipeline(
                config=src_cfg,
                storage=src_store,
                analyzer=analyzer,
                llm_client=arch_schema,
                snapshots=src_snaps,
            ).run_sleep()
            sleeps.append(srep1)
        finally:
            src_store.close()

        # Export to path with #, %, spaces
        export_db = work_dir / "dir #1 %20 space" / "portable #profile %1.db"
        exp_res = export_profile(src_dir, export_db)

        ro_conn = open_readonly_connection(export_db)
        try:
            ic_row = ro_conn.execute("PRAGMA integrity_check").fetchone()
            ro_integrity_ok = ic_row is not None and str(ic_row[0]).lower() == "ok"
            ro_nodes_count = int(ro_conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
        finally:
            ro_conn.close()

        # Attach to clean target dir with #, %, spaces
        dst_dir = work_dir / "attached #2 %25 dir"
        att_res = attach_profile(export_db, dst_dir)
        ver_res = verify_profile(dst_dir)

        # Cross-process .lock contention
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

        # Live sleep in json_object_fallback mode on attached profile!
        dst_cfg = MemoryConfig(
            data_dir=dst_dir,
            solver_llm=live_cfg.solver_llm,
            archivist_llm=fb_profile,
        )
        dst_store = stack.enter_context(SQLiteStore(dst_dir, analyzer=analyzer))
        dst_snaps = GitSnapshotStore(dst_cfg.snapshots_dir)
        dst_store.ensure_session("s15_fb")
        dst_store.append_event(
            session_id="s15_fb",
            role="user",
            content="Зафиксируй факт в fallback-режиме: HTTPS-порт сервиса равен 8443.",
            increment_seq=True,
        )
        fb_series = SleepPipeline(
            config=dst_cfg,
            storage=dst_store,
            analyzer=analyzer,
            llm_client=arch_fb,
            snapshots=dst_snaps,
        ).run_sleep()
        sleeps.append(fb_series)
        final_nodes = dst_store.export_l1_snapshot().nodes

        checks = {
            "vacuum_export_special_chars_integrity_and_ro_uri_ok": (
                exp_res.integrity_ok and ro_integrity_ok and ro_nodes_count >= 1
            ),
            "attach_initializes_snapshots_base_run_id_and_verifies_ok": (
                ver_res.ok
                and (dst_dir / "snapshots" / ".git").is_dir()
                and len(att_res.head_ref) == 40
                and att_res.snapshot_base_sleep_run_id >= 1
            ),
            "cross_process_lock_contention_raises_lock_acquisition_error": second_proc_blocked,
            "live_sleep_json_object_fallback_commits_within_retry_budget": (
                len(fb_series.runs) == 1
                and fb_series.runs[0].status == "committed"
                and len(final_nodes) > ro_nodes_count
            ),
        }
        return checks, _pack_live_metrics(
            dst_store,
            sleeps,
            [arch_schema, arch_fb],
            {
                "exported_bytes": exp_res.size_bytes,
                "ro_nodes_before_fb": ro_nodes_count,
                "final_nodes_after_fb": len(final_nodes),
            },
        )


LIVE_SCENARIOS: dict[str, Any] = {
    "S01": _run_s01_live,
    "S02": _run_s02_live,
    "S03": _run_s03_live,
    "S04": _run_s04_live,
    "S05": _run_s05_live,
    "S06": _run_s06_live,
    "S07": _run_s07_live,
    "S08": _run_s08_live,
    "S09": _run_s09_live,
    "S10": _run_s10_live,
    "S11": _run_s11_live,
    "S12": _run_s12_live,
    "S13": _run_s13_live,
    "S14": _run_s14_live,
    "S15": _run_s15_live,
}
