"""Minimal stdlib CLI harness (`ai-memory`, 13 commands, docs/ARCHITECTURE.md §7.3).

Single module owning console I/O. Every command delegates strictly to core
pipelines and storage/snapshot adapters without duplicating domain logic:
  1. init
  2. chat       (single-turn `--message` or interactive REPL `/sleep`, `/trace`, `/status`, `/exit`)
  3. sleep
  4. diff
  5. history
  6. rollback
  7. import
  8. l0         (list | candidates | pin | unpin | dismiss)
  9. conflicts  (list | show | resolve | dismiss)
 10. node       (show | restore | protect)
 11. config     (show | set)
 12. profile    (export | attach | verify)
 13. bench      (direct call to `ai_memory.bench.run_bench`, never importing `tests/`)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import uuid
import webbrowser
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, TextIO

from ai_memory.bench.runner import LiveBenchConfig, run_bench
from ai_memory.config import (
    ALLOWED_COMPRESSION_PRESETS,
    ALLOWED_PROJECTION_MODES,
    ALLOWED_STRUCTURED_MODES,
    CompressionConfig,
    LLMProfileConfig,
    MemoryConfig,
    load_config,
    parse_runtime_setting_str,
)
from ai_memory.core.locks import DataDirLock
from ai_memory.core.models import (
    Conflict,
    ContextStatus,
    Node,
    Role,
    RollbackPlan,
    SleepReport,
    SleepSeriesReport,
    SnapshotDiff,
    TurnResult,
    TurnTrace,
)
from ai_memory.core.ports import LLMClient
from ai_memory.errors import (
    AIMemoryError,
    ConfigError,
    EntityNotFoundError,
    InvalidSnapshotRefError,
    StorageError,
    ValidationError,
)
from ai_memory.eval.checkpoints import (
    DEFAULT_FORGETTING_INTERVAL_TURNS,
    build_checkpoints,
)
from ai_memory.eval.dataset import generate_cuts, load_dataset
from ai_memory.eval.paths import (
    get_default_benchmarks_dir,
    list_suite_runs,
    list_suites,
    resolve_suite_dir,
    resolve_within,
    validate_eval_id,
)
from ai_memory.eval.runner import run_eval
from ai_memory.eval.scoring import compare_runs
from ai_memory.llm.client import OpenAICompatClient
from ai_memory.llm.prompts import build_solver_system_prompt
from ai_memory.nlp.analyzer import RuEnTextAnalyzer
from ai_memory.pipelines.importer import ImportPipeline
from ai_memory.pipelines.recovery import (
    execute_rollback,
    plan_rollback,
    recover_interrupted_sleep_runs,
)
from ai_memory.pipelines.sleep import SleepPipeline
from ai_memory.pipelines.turn import TurnPipeline
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.profile_io import (
    attach_profile,
    export_profile,
    verify_profile,
)
from ai_memory.storage.sqlite_store import SQLiteStore
from ai_memory.ui.server import AIMemoryUIServer, validate_ui_host, validate_ui_port

LLMFactory = Callable[[LLMProfileConfig], LLMClient]

_VALID_ROLES: frozenset[str] = frozenset({"user", "assistant", "tool", "system"})


def _default_llm_factory(profile: LLMProfileConfig) -> LLMClient:
    return OpenAICompatClient(profile)


def _json_dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)


def _write_line(stream: TextIO, text: str = "") -> None:
    stream.write(text + "\n")
    stream.flush()


def _emit(
    data: Any,
    text_lines: Sequence[str],
    *,
    as_json: bool,
    stdout: TextIO,
) -> None:
    if as_json:
        _write_line(stdout, _json_dumps(data))
    else:
        for line in text_lines:
            _write_line(stdout, line)


def _resolve_config(args: argparse.Namespace) -> MemoryConfig:
    raw_data_dir: str | None = getattr(args, "data_dir", None)
    if not raw_data_dir:
        env_dir = os.environ.get("AI_MEMORY_DATA_DIR", "").strip()
        if env_dir:
            raw_data_dir = env_dir
    raw_cfg_path: str | None = getattr(args, "config", None)
    return load_config(raw_cfg_path, data_dir=raw_data_dir)


def _require_initialized_profile(cfg: MemoryConfig) -> None:
    if not cfg.db_path.is_file():
        raise StorageError(
            f"Profile is not initialized at {cfg.data_dir} "
            "(missing memory.db; run `ai-memory init --data-dir ...` first)"
        )


def _node_to_dict(node: Node) -> dict[str, Any]:
    return {
        "node_id": node.node_id,
        "node_type": node.node_type,
        "title": node.title,
        "beacon": node.beacon,
        "n2_summary": node.n2_summary,
        "n1_full": node.n1_full,
        "extra_levels_json": node.extra_levels_json,
        "compression_profile": node.compression_profile,
        "rationale": node.rationale,
        "trust_tier": node.trust_tier,
        "epistemic_status": node.epistemic_status,
        "status": node.status,
        "merged_into_node_id": node.merged_into_node_id,
        "l0_status": node.l0_status,
        "l0_candidate_reason": node.l0_candidate_reason,
        "l0_pinned_event_id": node.l0_pinned_event_id,
        "is_eviction_protected": node.is_eviction_protected,
        "cluster_id": node.cluster_id,
        "activation_count": node.activation_count,
        "decay_score": round(node.decay_score, 4),
        "created_event_seq": node.created_event_seq,
        "last_activated_event_seq": node.last_activated_event_seq,
        "sleep_cycles_survived": node.sleep_cycles_survived,
        "created_at": node.created_at,
        "updated_at": node.updated_at,
    }


def _conflict_to_dict(conf: Conflict) -> dict[str, Any]:
    payload: Any = None
    if conf.proposed_payload_json:
        try:
            payload = json.loads(conf.proposed_payload_json)
        except json.JSONDecodeError:
            payload = conf.proposed_payload_json
    return {
        "conflict_id": conf.conflict_id,
        "node_a_id": conf.node_a_id,
        "node_b_id": conf.node_b_id,
        "source_event_id": conf.source_event_id,
        "conflict_type": conf.conflict_type,
        "fingerprint": conf.fingerprint,
        "status": conf.status,
        "description": conf.description,
        "proposed_payload": payload,
        "resolution_note": conf.resolution_note,
        "created_at": conf.created_at,
        "updated_at": conf.updated_at,
    }


def _sleep_report_to_dict(rep: SleepReport) -> dict[str, Any]:
    return {
        "sleep_run_id": rep.sleep_run_id,
        "status": rep.status,
        "events_processed_count": rep.events_processed_count,
        "events_processed_tokens": rep.events_processed_tokens,
        "ops_applied_count": rep.ops_applied_count,
        "ops_rejected_count": rep.ops_rejected_count,
        "pre_snapshot_ref": rep.pre_snapshot_ref,
        "post_snapshot_ref": rep.post_snapshot_ref,
        "conflicts_added": rep.conflicts_added,
        "archived_u_nodes": list(rep.archived_u_nodes),
        "warnings": list(rep.warnings),
        "error_message": rep.error_message,
        "phase_retries": dict(rep.phase_retries),
        "ops_by_type": dict(rep.ops_by_type),
        "dropped_ops": list(rep.dropped_ops),
        "forgetting_ran": rep.forgetting_ran,
    }


def _sleep_series_to_dict(series: SleepSeriesReport) -> dict[str, Any]:
    return {
        "batches_executed": series.batches_executed,
        "pending_remaining": series.pending_remaining,
        "total_events_processed": series.total_events_processed,
        "total_events_tokens": series.total_events_tokens,
        "forgetting_ran": series.forgetting_ran,
        "dry_run": series.dry_run,
        "warnings": list(series.warnings),
        "runs": [_sleep_report_to_dict(r) for r in series.runs],
    }


def _context_status_to_dict(cs: ContextStatus) -> dict[str, Any]:
    return asdict(cs)


def _turn_trace_to_dict(trace: TurnTrace) -> dict[str, Any]:
    return {
        "session_id": trace.session_id,
        "event_seq": trace.event_seq,
        "user_event_id": trace.user_event_id,
        "assistant_event_id": trace.assistant_event_id,
        "fts_query": trace.fts_query,
        "gate_score": trace.gate_score,
        "gate_passed": trace.gate_passed,
        "gate_reason": trace.gate_reason,
        "candidate_hits": [
            {
                "node_id": h.node_id,
                "channel": h.channel,
                "raw_score": round(h.raw_score, 4),
                "norm_score": round(h.norm_score, 4),
                "matched_terms": list(h.matched_terms),
                "matched_triggers": list(h.matched_triggers),
            }
            for h in trace.candidate_hits
        ],
        "shown_n1_n2_ids": list(trace.shown_n1_n2_ids),
        "shown_beacon_ids": list(trace.shown_beacon_ids),
        "pending_fallback_event_ids": list(trace.pending_fallback_event_ids),
        "expanded_node_ids": list(trace.expanded_node_ids),
        "context_status": _context_status_to_dict(trace.context_status),
        "warnings": list(trace.warnings),
        "timings_ms": dict(trace.timings_ms),
    }


def _diff_to_dict(diff: SnapshotDiff, *, include_raw: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "from_ref": diff.from_ref,
        "to_ref": diff.to_ref,
        "is_empty": diff.is_empty,
        "changed_files": list(diff.changed_files),
        "nodes_added": list(diff.nodes_added),
        "nodes_updated": [
            {"node_id": nid, "fields": list(flds)} for nid, flds in diff.nodes_updated
        ],
        "nodes_archived": list(diff.nodes_archived),
        "nodes_merged": list(diff.nodes_merged),
        "edges_changed": [
            {"src_id": s, "dst_id": d, "relation_type": r}
            for s, d, r in diff.edges_changed
        ],
        "triggers_added": [
            {"node_id": nid, "normalized_phrase": p} for nid, p in diff.triggers_added
        ],
        "conflicts_added": list(diff.conflicts_added),
        "distinct_pairs_added": [
            {"node_a": a, "node_b": b} for a, b in diff.distinct_pairs_added
        ],
    }
    if include_raw:
        payload["raw_diff"] = diff.raw_diff
    return payload


def _rollback_plan_to_dict(plan: RollbackPlan) -> dict[str, Any]:
    return {
        "target_ref": plan.target_ref,
        "target_sha": plan.target_sha,
        "matched_rule": plan.matched_rule,
        "sleep_run_ids_to_rollback": list(plan.sleep_run_ids_to_rollback),
        "events_to_requeue_count": plan.events_to_requeue_count,
        "has_manual_changes": plan.has_manual_changes,
        "warnings": list(plan.warnings),
        "requires_confirmation": plan.requires_confirmation,
    }


def _format_context_status_line(cs: ContextStatus) -> str:
    l0_flag = " [L0 OVER BUDGET]" if cs.l0_budget_exceeded else ""
    parts = [
        f"history={cs.history_tokens_used}/{cs.history_token_budget} tok ({cs.fill_percent:.1f}%)",
        f"L0={cs.l0_tokens_used} tok{l0_flag}",
    ]
    if cs.dropped_pending_turns > 0:
        parts.append(
            f"dropped_pending_turns={cs.dropped_pending_turns} (~sleep {cs.estimated_sleep_minutes:.1f}m)"
        )
    line = "[status] " + " | ".join(parts)
    if cs.overflow_warning:
        line += f"\n[warning] {cs.overflow_warning}"
    return line


def _format_trace_lines(trace: TurnTrace) -> list[str]:
    lines = [
        f"[trace] session={trace.session_id} seq={trace.event_seq} "
        f"user_ev={trace.user_event_id} asst_ev={trace.assistant_event_id}",
        f"  fts_query: {trace.fts_query or '(empty)'}",
        f"  gate: passed={trace.gate_passed} score={trace.gate_score:.4f} reason={trace.gate_reason}",
        f"  candidates ({len(trace.candidate_hits)}): "
        + (
            ", ".join(f"{h.node_id}({h.norm_score:.2f})" for h in trace.candidate_hits[:10])
            or "none"
        ),
        f"  shown N1/N2: {list(trace.shown_n1_n2_ids)} | beacons: {list(trace.shown_beacon_ids)}",
        f"  pending_fallback_events: {list(trace.pending_fallback_event_ids)}",
        f"  expanded_nodes: {list(trace.expanded_node_ids)}",
        f"  timings_ms: {trace.timings_ms}",
    ]
    if trace.warnings:
        lines.append(f"  warnings: {list(trace.warnings)}")
    return lines


def _format_sleep_series_lines(series: SleepSeriesReport) -> list[str]:
    if series.dry_run:
        return [
            f"Sleep dry-run: pending_events={series.pending_remaining}, "
            f"est_tokens={series.total_events_tokens}, planned_batches={series.batches_executed}"
        ]
    lines = [
        f"Sleep finished: batches={series.batches_executed}, "
        f"events_processed={series.total_events_processed} ({series.total_events_tokens} tok), "
        f"pending_remaining={series.pending_remaining}, forgetting_ran={series.forgetting_ran}"
    ]
    for r in series.runs:
        post = r.post_snapshot_ref[:12] if r.post_snapshot_ref else "-"
        pre = r.pre_snapshot_ref[:12] if r.pre_snapshot_ref else "-"
        lines.append(
            f"  run #{r.sleep_run_id}: status={r.status} events={r.events_processed_count} "
            f"ops_applied={r.ops_applied_count} ops_rejected={r.ops_rejected_count} "
            f"conflicts={r.conflicts_added} pre={pre} post={post}"
        )
        if r.archived_u_nodes:
            lines.append(f"    archived_u_nodes: {list(r.archived_u_nodes)}")
        if r.error_message:
            lines.append(f"    error: {r.error_message}")
        for w in r.warnings:
            lines.append(f"    warning: {w}")
    for w in series.warnings:
        lines.append(f"  warning: {w}")
    return lines


def _parse_speaker_map(items: Sequence[str] | None) -> dict[str, Role] | None:
    if not items:
        return None
    result: dict[str, Role] = {}
    for item in items:
        if "=" not in item:
            raise ValidationError(
                f"Invalid --speaker-map entry {item!r}; expected NAME=ROLE"
            )
        name, role = item.split("=", 1)
        name_clean = name.strip()
        role_clean = role.strip().lower()
        if not name_clean:
            raise ValidationError(f"Empty speaker name in --speaker-map {item!r}")
        if role_clean not in _VALID_ROLES:
            raise ValidationError(
                f"Invalid role {role_clean!r} in --speaker-map {item!r}; "
                f"expected one of {sorted(_VALID_ROLES)}"
            )
        result[name_clean] = role_clean  # type: ignore[assignment]
    return result


# ---------------------------------------------------------------------------
# Command handlers (13 commands per §7.3)
# ---------------------------------------------------------------------------


def _cmd_init(args: argparse.Namespace, *, stdout: TextIO) -> int:
    cfg = _resolve_config(args)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    with DataDirLock(
        cfg.data_dir, op_name="init", timeout_sec=cfg.sleep.lock_timeout_sec
    ):
        with SQLiteStore(cfg.data_dir) as store:
            meta = store.init_profile_metadata()
            snaps = GitSnapshotStore(cfg.snapshots_dir)
            snap_info = snaps.ensure_initialized()

    data = {
        "data_dir": str(cfg.data_dir),
        "db_path": str(cfg.db_path),
        "profile_id": meta["profile_id"],
        "schema_version": meta["schema_version"],
        "head_ref": snap_info.ref,
        "initialized_new_snapshot": snap_info.committed,
    }
    _emit(
        data,
        [
            f"Initialized ai-memory profile at {cfg.data_dir}",
            f"  profile_id:     {meta['profile_id']}",
            f"  schema_version: {meta['schema_version']}",
            f"  snapshots HEAD: {snap_info.ref}",
        ],
        as_json=bool(args.json),
        stdout=stdout,
    )
    return 0


def _cmd_chat(
    args: argparse.Namespace,
    *,
    llm_factory: LLMFactory,
    stdin: TextIO,
    stdout: TextIO,
) -> int:
    cfg = _resolve_config(args)
    _require_initialized_profile(cfg)

    session_id = args.session or f"cli_{uuid.uuid4().hex[:8]}"
    analyzer = RuEnTextAnalyzer()
    solver_llm = llm_factory(cfg.solver_llm)
    archivist_llm: LLMClient | None = None

    try:
        with SQLiteStore(cfg.data_dir, analyzer=analyzer) as store:
            snaps = GitSnapshotStore(cfg.snapshots_dir)
            turn_pipe = TurnPipeline(
                config=cfg,
                storage=store,
                analyzer=analyzer,
                llm_client=solver_llm,
                snapshots=snaps,
            )

            # Single-turn mode (--message)
            if args.message is not None:
                res: TurnResult = turn_pipe.run_turn(
                    session_id=session_id,
                    user_text=args.message,
                    no_memory=bool(args.no_memory),
                    projection_mode_override=args.projection,
                )
                payload: dict[str, Any] = {
                    "session_id": session_id,
                    "answer": res.answer,
                    "context_status": _context_status_to_dict(res.context_status),
                }
                if args.trace:
                    payload["trace"] = _turn_trace_to_dict(res.trace)
                lines = [res.answer, _format_context_status_line(res.context_status)]
                if args.trace:
                    lines.extend(_format_trace_lines(res.trace))
                _emit(payload, lines, as_json=bool(args.json), stdout=stdout)
                return 0

            # Interactive REPL mode (/sleep, /trace, /status, /exit)
            show_trace = bool(args.trace)
            last_result: TurnResult | None = None
            repl_turns: list[dict[str, Any]] = []
            if not args.json:
                _write_line(
                    stdout,
                    f"ai-memory chat REPL (session={session_id}). "
                    "Commands: /sleep, /trace, /status, /exit",
                )

            while True:
                if not args.json and stdin.isatty():
                    stdout.write("you> ")
                    stdout.flush()
                raw_line = stdin.readline()
                if raw_line == "":
                    break
                line = raw_line.strip()
                if not line:
                    continue

                cmd_lower = line.lower()
                if cmd_lower in ("/exit", "/quit"):
                    break

                if cmd_lower == "/status":
                    settings = store.get_runtime_settings(cfg)
                    l0_nodes = store.get_l0_nodes()
                    _, l0_tok = build_solver_system_prompt(l0_nodes)
                    pending_cnt = len(store.get_unprocessed_events())
                    status_payload: dict[str, Any] = {
                        "session_id": session_id,
                        "event_seq": store.get_event_seq(),
                        "sleep_cycle_count": store.get_sleep_cycle_count(),
                        "pending_events": pending_cnt,
                        "l0_nodes_count": len(l0_nodes),
                        "l0_tokens_used": l0_tok,
                        "max_l0_tokens": settings.max_l0_tokens,
                        "l0_budget_exceeded": l0_tok > settings.max_l0_tokens,
                        "projection_mode": args.projection or settings.projection_mode,
                        "last_context_status": (
                            _context_status_to_dict(last_result.context_status)
                            if last_result is not None
                            else None
                        ),
                    }
                    if args.json:
                        repl_turns.append({"command": "/status", "status": status_payload})
                    else:
                        _write_line(
                            stdout,
                            f"[status] session={session_id} seq={status_payload['event_seq']} "
                            f"pending={pending_cnt} L0={len(l0_nodes)} nodes ({l0_tok}/{settings.max_l0_tokens} tok)",
                        )
                        if last_result is not None:
                            _write_line(
                                stdout,
                                _format_context_status_line(last_result.context_status),
                            )
                    continue

                if cmd_lower == "/trace" or cmd_lower.startswith("/trace "):
                    arg = cmd_lower[len("/trace") :].strip()
                    if arg == "on":
                        show_trace = True
                    elif arg == "off":
                        show_trace = False
                    else:
                        show_trace = not show_trace
                    if args.json:
                        repl_turns.append(
                            {
                                "command": "/trace",
                                "trace_enabled": show_trace,
                                "last_trace": (
                                    _turn_trace_to_dict(last_result.trace)
                                    if last_result is not None
                                    else None
                                ),
                            }
                        )
                    else:
                        _write_line(stdout, f"[trace] mode={'ON' if show_trace else 'OFF'}")
                        if last_result is not None:
                            for tl in _format_trace_lines(last_result.trace):
                                _write_line(stdout, tl)
                    continue

                if cmd_lower == "/sleep":
                    if archivist_llm is None:
                        archivist_llm = llm_factory(cfg.archivist_llm)
                    spipe = SleepPipeline(
                        config=cfg,
                        storage=store,
                        analyzer=analyzer,
                        llm_client=archivist_llm,
                        snapshots=snaps,
                    )
                    srep = spipe.run_sleep()
                    if args.json:
                        repl_turns.append(
                            {"command": "/sleep", "sleep": _sleep_series_to_dict(srep)}
                        )
                    else:
                        for sl in _format_sleep_series_lines(srep):
                            _write_line(stdout, sl)
                    continue

                # Regular chat turn (per-turn .lock inside TurnPipeline!)
                res = turn_pipe.run_turn(
                    session_id=session_id,
                    user_text=line,
                    no_memory=bool(args.no_memory),
                    projection_mode_override=args.projection,
                )
                last_result = res
                if args.json:
                    t_item: dict[str, Any] = {
                        "user": line,
                        "answer": res.answer,
                        "context_status": _context_status_to_dict(res.context_status),
                    }
                    if show_trace:
                        t_item["trace"] = _turn_trace_to_dict(res.trace)
                    repl_turns.append(t_item)
                else:
                    _write_line(stdout, f"ai> {res.answer}")
                    _write_line(stdout, _format_context_status_line(res.context_status))
                    if show_trace:
                        for tl in _format_trace_lines(res.trace):
                            _write_line(stdout, tl)

            if args.json:
                _write_line(
                    stdout,
                    _json_dumps({"session_id": session_id, "events": repl_turns}),
                )
            return 0
    finally:
        solver_llm.close()
        if archivist_llm is not None:
            archivist_llm.close()


def _cmd_sleep(
    args: argparse.Namespace,
    *,
    llm_factory: LLMFactory,
    stdout: TextIO,
) -> int:
    cfg = _resolve_config(args)
    _require_initialized_profile(cfg)

    analyzer = RuEnTextAnalyzer()
    llm_client: LLMClient | None = None
    try:
        with SQLiteStore(cfg.data_dir, analyzer=analyzer) as store:
            snaps = GitSnapshotStore(cfg.snapshots_dir)
            llm_client = llm_factory(cfg.archivist_llm)
            spipe = SleepPipeline(
                config=cfg,
                storage=store,
                analyzer=analyzer,
                llm_client=llm_client,
                snapshots=snaps,
            )
            series = spipe.run_sleep(
                max_batches=args.max_batches,
                force_forgetting=bool(args.force_forgetting or args.maintenance),
                recompress_preset=args.recompress,
                dry_run=bool(args.dry_run),
            )

        data = _sleep_series_to_dict(series)
        _emit(
            data,
            _format_sleep_series_lines(series),
            as_json=bool(args.json),
            stdout=stdout,
        )
        # Non-zero exit only if all executed runs failed
        if series.runs and all(r.status == "failed" for r in series.runs):
            return 1
        return 0
    finally:
        if llm_client is not None:
            llm_client.close()


def _cmd_diff(args: argparse.Namespace, *, stdout: TextIO) -> int:
    cfg = _resolve_config(args)
    _require_initialized_profile(cfg)

    with DataDirLock(
        cfg.data_dir, op_name="diff", timeout_sec=cfg.sleep.lock_timeout_sec
    ):
        with SQLiteStore(cfg.data_dir) as store:
            snaps = GitSnapshotStore(cfg.snapshots_dir)
            snaps.ensure_initialized()
            live_l1 = store.export_l1_snapshot()

            from_ref: str | None = args.from_ref
            to_ref: str | None = args.to_ref

            if from_ref is None and to_ref is None:
                if snaps.has_uncommitted_diff(live_l1):
                    from_ref, to_ref = "HEAD", "WORKING"
                elif snaps.ref_exists("HEAD~1"):
                    from_ref, to_ref = "HEAD~1", "HEAD"
                else:
                    from_ref, to_ref = "HEAD", "WORKING"
            elif from_ref is not None and to_ref is None:
                to_ref = "WORKING" if from_ref == "HEAD" else "HEAD"

            assert from_ref is not None and to_ref is not None
            diff_res = snaps.diff(
                from_ref,
                to_ref,
                working_state=live_l1 if to_ref == "WORKING" else None,
            )

    data = _diff_to_dict(diff_res, include_raw=bool(args.raw))
    lines = [
        f"Diff {diff_res.from_ref[:12]}..{diff_res.to_ref[:12] if diff_res.to_ref != 'WORKING' else 'WORKING'} "
        f"(empty={diff_res.is_empty})",
        f"  changed_files:        {list(diff_res.changed_files)}",
        f"  nodes_added:          {list(diff_res.nodes_added)}",
        f"  nodes_updated:        {[(n, list(f)) for n, f in diff_res.nodes_updated]}",
        f"  nodes_archived:       {list(diff_res.nodes_archived)}",
        f"  nodes_merged:         {list(diff_res.nodes_merged)}",
        f"  edges_changed:        {len(diff_res.edges_changed)}",
        f"  triggers_added:       {len(diff_res.triggers_added)}",
        f"  conflicts_added:      {len(diff_res.conflicts_added)}",
        f"  distinct_pairs_added: {len(diff_res.distinct_pairs_added)}",
    ]
    if args.raw and diff_res.raw_diff:
        lines.append("")
        lines.append(diff_res.raw_diff.rstrip("\n"))

    _emit(data, lines, as_json=bool(args.json), stdout=stdout)
    return 0


def _cmd_history(args: argparse.Namespace, *, stdout: TextIO) -> int:
    cfg = _resolve_config(args)
    _require_initialized_profile(cfg)
    if args.limit < 1:
        raise ValidationError("--limit must be >= 1")

    with SQLiteStore(cfg.data_dir) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps_initialized = (cfg.snapshots_dir / ".git").is_dir()
        head_ref = snaps.get_head_ref() if snaps_initialized else None
        base_run_id = store.get_snapshot_base_sleep_run_id()
        runs = store.list_sleep_runs(limit=args.limit)

        entries: list[dict[str, Any]] = []
        for r in runs:
            pre_ok = bool(
                snaps_initialized
                and r.pre_snapshot_ref
                and snaps.ref_exists(r.pre_snapshot_ref)
            )
            post_ok = bool(
                snaps_initialized
                and r.post_snapshot_ref
                and snaps.ref_exists(r.post_snapshot_ref)
            )
            is_pre_attach = r.sleep_run_id <= base_run_id
            rollback_available = (not is_pre_attach) and (post_ok or pre_ok)
            entries.append(
                {
                    "sleep_run_id": r.sleep_run_id,
                    "started_at": r.started_at,
                    "finished_at": r.finished_at,
                    "status": r.status,
                    "events_processed_count": r.events_processed_count,
                    "ops_applied_count": r.ops_applied_count,
                    "ops_rejected_count": r.ops_rejected_count,
                    "pre_snapshot_ref": r.pre_snapshot_ref,
                    "post_snapshot_ref": r.post_snapshot_ref,
                    "pre_ref_in_git": pre_ok,
                    "post_ref_in_git": post_ok,
                    "is_pre_attach": is_pre_attach,
                    "rollback_available": rollback_available,
                    "error_message": r.error_message,
                }
            )

    data = {
        "head_ref": head_ref,
        "snapshot_base_sleep_run_id": base_run_id,
        "runs": entries,
    }
    lines = [
        f"Sleep history (HEAD={head_ref[:12] if head_ref else 'none'}, "
        f"snapshot_base_sleep_run_id={base_run_id}):"
    ]
    if not entries:
        lines.append("  (no sleep runs recorded)")
    else:
        for e in entries:
            pre_s = e["pre_snapshot_ref"][:10] if e["pre_snapshot_ref"] else "-"
            post_s = e["post_snapshot_ref"][:10] if e["post_snapshot_ref"] else "-"
            if e["is_pre_attach"]:
                avail_tag = " [unavailable: pre-attach]"
            elif not e["rollback_available"]:
                avail_tag = " [unavailable: ref missing in git]"
            else:
                avail_tag = ""
            lines.append(
                f"  #{e['sleep_run_id']:<4} {e['status']:<11} "
                f"ev={e['events_processed_count']:<4} ops={e['ops_applied_count']:<4} "
                f"pre={pre_s:<10} post={post_s:<10}{avail_tag}"
            )
    _emit(data, lines, as_json=bool(args.json), stdout=stdout)
    return 0


def _cmd_rollback(
    args: argparse.Namespace,
    *,
    stdin: TextIO,
    stdout: TextIO,
) -> int:
    cfg = _resolve_config(args)
    _require_initialized_profile(cfg)
    requeue = not bool(args.no_requeue)

    with SQLiteStore(cfg.data_dir) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)

        # Validate & canonicalize ref and compute plan under .lock before prompting (§7.3)
        with DataDirLock(
            cfg.data_dir,
            op_name="rollback_plan",
            timeout_sec=cfg.sleep.lock_timeout_sec,
        ):
            snaps.ensure_initialized()
            recover_interrupted_sleep_runs(
                store, snaps, forgetting_cfg=cfg.forgetting
            )
            try:
                plan = plan_rollback(
                    store, snaps, args.ref, requeue_events=requeue
                )
            except InvalidSnapshotRefError as exc:
                base_id = store.get_snapshot_base_sleep_run_id()
                hint = (
                    f" (note: snapshot_base_sleep_run_id={base_id}; pre-attach refs "
                    "from single-.db attach are not available for rollback)"
                    if base_id > 0
                    else ""
                )
                raise InvalidSnapshotRefError(f"{exc}{hint}") from exc

        if not args.yes:
            if not args.json:
                _write_line(
                    stdout,
                    f"Rollback plan -> {plan.target_sha[:12]} (rule {plan.matched_rule}):",
                )
                _write_line(
                    stdout,
                    f"  sleep_runs -> rolled_back: {list(plan.sleep_run_ids_to_rollback)}",
                )
                _write_line(
                    stdout,
                    f"  events -> pending:         {plan.events_to_requeue_count}",
                )
                _write_line(
                    stdout,
                    f"  manual checkpoint needed:  {plan.has_manual_changes}",
                )
                for w in plan.warnings:
                    _write_line(stdout, f"  WARNING: {w}")
                stdout.write("Proceed with rollback? [y/N]: ")
                stdout.flush()

            answer = stdin.readline().strip().lower()
            if answer not in ("y", "yes"):
                cancel_data = {
                    "confirmed": False,
                    "executed": False,
                    "plan": _rollback_plan_to_dict(plan),
                }
                _emit(
                    cancel_data,
                    ["Rollback cancelled."],
                    as_json=bool(args.json),
                    stdout=stdout,
                )
                return 1

        # Execute full crash-safe non-destructive rollback using canonicalized target_sha!
        result = execute_rollback(
            cfg.data_dir,
            store,
            snaps,
            plan.target_sha,
            requeue_events=requeue,
            lock_timeout_sec=cfg.sleep.lock_timeout_sec,
            forgetting_cfg=cfg.forgetting,
        )

    data = {
        "confirmed": True,
        "executed": True,
        "plan": _rollback_plan_to_dict(result.plan),
        "checkpoint_ref": result.checkpoint_ref,
        "rollback_commit_ref": result.rollback_commit_ref,
        "rolled_back_run_ids": list(result.rolled_back_run_ids),
        "requeued_events_count": result.requeued_events_count,
        "rebuilt_fts_count": result.rebuilt_fts_count,
    }
    lines = [
        f"Rollback committed: {result.rollback_commit_ref[:12]} "
        f"(restored from {result.plan.target_sha[:12]})",
        f"  manual_checkpoint: {result.checkpoint_ref[:12] if result.checkpoint_ref else 'none'}",
        f"  rolled_back_runs:  {list(result.rolled_back_run_ids)}",
        f"  requeued_events:   {result.requeued_events_count}",
        f"  rebuilt_fts_nodes: {result.rebuilt_fts_count}",
    ]
    for w in result.plan.warnings:
        lines.append(f"  warning: {w}")
    _emit(data, lines, as_json=bool(args.json), stdout=stdout)
    return 0


def _cmd_import(
    args: argparse.Namespace,
    *,
    llm_factory: LLMFactory,
    stdout: TextIO,
) -> int:
    cfg = _resolve_config(args)
    _require_initialized_profile(cfg)
    if args.max_batches is not None and (
        isinstance(args.max_batches, bool) or args.max_batches < 1
    ):
        raise ValidationError("--max-batches must be a positive integer (>= 1)")

    speaker_map = _parse_speaker_map(args.speaker_map)
    need_sleep = (not args.no_sleep) and (not args.dry_run)
    analyzer = RuEnTextAnalyzer()
    llm_client: LLMClient | None = None

    try:
        with SQLiteStore(cfg.data_dir, analyzer=analyzer) as store:
            snaps = GitSnapshotStore(cfg.snapshots_dir)
            sleep_pipe: SleepPipeline | None = None
            if need_sleep:
                llm_client = llm_factory(cfg.archivist_llm)
                sleep_pipe = SleepPipeline(
                    config=cfg,
                    storage=store,
                    analyzer=analyzer,
                    llm_client=llm_client,
                    snapshots=snaps,
                )
            imp = ImportPipeline(
                config=cfg,
                storage=store,
                snapshots=snaps,
                sleep_pipeline=sleep_pipe,
            )
            rep = imp.import_file(
                args.file,
                fmt=args.format,
                seq_mode=args.seq_mode,
                dry_run=bool(args.dry_run),
                run_sleep=need_sleep,
                max_batches=args.max_batches,
                speaker_map=speaker_map,
            )

        data = {
            "source_path": rep.source_path,
            "detected_format": rep.detected_format,
            "session_ids": list(rep.session_ids),
            "seq_mode": rep.seq_mode,
            "dry_run": rep.dry_run,
            "total_parsed": rep.total_parsed,
            "inserted_count": rep.inserted_count,
            "duplicate_count": rep.duplicate_count,
            "skipped_system_count": rep.skipped_system_count,
            "logical_turns_parsed": rep.logical_turns_parsed,
            "event_seq_ticks_added": rep.event_seq_ticks_added,
            "estimated_tokens": rep.estimated_tokens,
            "estimated_sleep_batches": rep.estimated_sleep_batches,
            "roles_breakdown": dict(rep.roles_breakdown),
            "warnings": list(rep.warnings),
            "sleep_report": (
                _sleep_series_to_dict(rep.sleep_report)
                if rep.sleep_report is not None
                else None
            ),
        }
        lines = [
            f"Import {'dry-run' if rep.dry_run else 'complete'} ({rep.detected_format}): {rep.source_path}",
            f"  parsed={rep.total_parsed} inserted={rep.inserted_count} "
            f"duplicates={rep.duplicate_count} skipped_system={rep.skipped_system_count}",
            f"  logical_turns={rep.logical_turns_parsed} seq_mode={rep.seq_mode} "
            f"seq_ticks_added={rep.event_seq_ticks_added} est_tokens={rep.estimated_tokens} "
            f"est_batches={rep.estimated_sleep_batches}",
            f"  roles={rep.roles_breakdown}",
        ]
        for w in rep.warnings:
            lines.append(f"  WARNING: {w}")
        if rep.sleep_report is not None:
            lines.extend(_format_sleep_series_lines(rep.sleep_report))
        _emit(data, lines, as_json=bool(args.json), stdout=stdout)
        return 0
    finally:
        if llm_client is not None:
            llm_client.close()


def _cmd_l0(args: argparse.Namespace, *, stdout: TextIO) -> int:
    cfg = _resolve_config(args)
    _require_initialized_profile(cfg)
    sub = args.l0_cmd

    if sub == "list":
        with SQLiteStore(cfg.data_dir) as store:
            settings = store.get_runtime_settings(cfg)
            nodes = store.get_l0_nodes()
            _, l0_tokens = build_solver_system_prompt(nodes)
        exceeded = l0_tokens > settings.max_l0_tokens
        data = {
            "count": len(nodes),
            "l0_tokens_used": l0_tokens,
            "max_l0_tokens": settings.max_l0_tokens,
            "l0_budget_exceeded": exceeded,
            "nodes": [_node_to_dict(n) for n in nodes],
        }
        lines = [
            f"L0 pinned nodes ({len(nodes)}), tokens={l0_tokens}/{settings.max_l0_tokens}"
            + (" [OVER SOFT BUDGET]" if exceeded else "")
        ]
        for n in nodes:
            lines.append(f"  {n.node_id} [{n.trust_tier}] {n.title}: {n.n1_full}")
        _emit(data, lines, as_json=bool(args.json), stdout=stdout)
        return 0

    if sub == "candidates":
        with SQLiteStore(cfg.data_dir) as store:
            nodes = store.list_l0_candidates()
        data = {
            "count": len(nodes),
            "candidates": [_node_to_dict(n) for n in nodes],
        }
        lines = [f"L0 candidate nodes ({len(nodes)}):"]
        for n in nodes:
            lines.append(
                f"  {n.node_id} [{n.trust_tier}] {n.title} | reason={n.l0_candidate_reason}"
            )
        _emit(data, lines, as_json=bool(args.json), stdout=stdout)
        return 0

    # Mutating L0 commands: acquire .lock + pre-flight crash recovery (§6.1, §7.3)
    with DataDirLock(
        cfg.data_dir, op_name=f"l0_{sub}", timeout_sec=cfg.sleep.lock_timeout_sec
    ):
        with SQLiteStore(cfg.data_dir) as store:
            snaps = GitSnapshotStore(cfg.snapshots_dir)
            snaps.ensure_initialized()
            recover_interrupted_sleep_runs(
                store, snaps, forgetting_cfg=cfg.forgetting
            )
            settings = store.get_runtime_settings(cfg)
            warnings: list[str] = []

            if sub == "pin":
                node = store.pin_node_l0(args.node_id, reason=args.reason)
                l0_nodes = store.get_l0_nodes()
                _, l0_tokens = build_solver_system_prompt(l0_nodes)
                if l0_tokens > settings.max_l0_tokens:
                    warnings.append(
                        f"L0 soft budget exceeded ({l0_tokens} > {settings.max_l0_tokens} tokens); "
                        "all L0 pinned nodes are still rendered in full N1."
                    )
            elif sub == "unpin":
                node = store.unpin_node_l0(args.node_id, dismiss=bool(args.dismiss))
                l0_nodes = store.get_l0_nodes()
                _, l0_tokens = build_solver_system_prompt(l0_nodes)
            elif sub == "dismiss":
                node = store.dismiss_l0_candidate(args.node_id)
                l0_nodes = store.get_l0_nodes()
                _, l0_tokens = build_solver_system_prompt(l0_nodes)
            else:  # pragma: no cover
                raise ValidationError(f"Unknown l0 subcommand: {sub!r}")

    data = {
        "action": sub,
        "node": _node_to_dict(node),
        "l0_tokens_used": l0_tokens,
        "max_l0_tokens": settings.max_l0_tokens,
        "l0_budget_exceeded": l0_tokens > settings.max_l0_tokens,
        "warnings": warnings,
    }
    lines = [
        f"l0 {sub}: {node.node_id} -> l0_status={node.l0_status} "
        f"(L0 tokens={l0_tokens}/{settings.max_l0_tokens})"
    ]
    for w in warnings:
        lines.append(f"  WARNING: {w}")
    _emit(data, lines, as_json=bool(args.json), stdout=stdout)
    return 0


def _cmd_conflicts(args: argparse.Namespace, *, stdout: TextIO) -> int:
    cfg = _resolve_config(args)
    _require_initialized_profile(cfg)
    sub = args.conflicts_cmd

    if sub == "list":
        status_filter = None if args.status == "all" else args.status
        with SQLiteStore(cfg.data_dir) as store:
            confs = store.list_conflicts(status=status_filter)
        data = {
            "count": len(confs),
            "status_filter": args.status,
            "conflicts": [_conflict_to_dict(c) for c in confs],
        }
        lines = [f"Conflicts ({len(confs)}, filter={args.status}):"]
        for c in confs:
            pair = f"{c.node_a_id} <-> {c.node_b_id}" if c.node_b_id else c.node_a_id
            lines.append(
                f"  {c.conflict_id} [{c.status}] ({c.conflict_type}) {pair}: {c.description}"
            )
        _emit(data, lines, as_json=bool(args.json), stdout=stdout)
        return 0

    if sub == "show":
        with SQLiteStore(cfg.data_dir) as store:
            conf = store.get_conflict(args.conflict_id)
        if conf is None:
            raise EntityNotFoundError(f"Conflict not found: {args.conflict_id!r}")
        data = _conflict_to_dict(conf)
        lines = [
            f"Conflict {conf.conflict_id} [{conf.status}] ({conf.conflict_type})",
            f"  node_a_id:       {conf.node_a_id}",
            f"  node_b_id:       {conf.node_b_id}",
            f"  source_event_id: {conf.source_event_id}",
            f"  fingerprint:     {conf.fingerprint}",
            f"  description:     {conf.description}",
            f"  resolution_note: {conf.resolution_note}",
            f"  payload:         {conf.proposed_payload_json}",
        ]
        _emit(data, lines, as_json=bool(args.json), stdout=stdout)
        return 0

    # Mutating conflict commands: acquire .lock + pre-flight recovery (§6.1, §7.3)
    with DataDirLock(
        cfg.data_dir,
        op_name=f"conflicts_{sub}",
        timeout_sec=cfg.sleep.lock_timeout_sec,
    ):
        with SQLiteStore(cfg.data_dir) as store:
            snaps = GitSnapshotStore(cfg.snapshots_dir)
            snaps.ensure_initialized()
            recover_interrupted_sleep_runs(
                store, snaps, forgetting_cfg=cfg.forgetting
            )
            if sub == "resolve":
                settings = store.get_runtime_settings(cfg)
                comp_cfg = (
                    cfg.compression
                    if settings.compression_profile == cfg.compression.preset
                    else CompressionConfig.from_preset(settings.compression_profile)
                )
                conf = store.resolve_conflict(
                    args.conflict_id,
                    note=args.note,
                    compression_cfg=comp_cfg,
                    forgetting_cfg=cfg.forgetting,
                )
            elif sub == "dismiss":
                conf = store.dismiss_conflict(args.conflict_id, note=args.note)
            else:  # pragma: no cover
                raise ValidationError(f"Unknown conflicts subcommand: {sub!r}")

    data = {"action": sub, "conflict": _conflict_to_dict(conf)}
    _emit(
        data,
        [f"conflicts {sub}: {conf.conflict_id} -> status={conf.status}"],
        as_json=bool(args.json),
        stdout=stdout,
    )
    return 0


def _cmd_node(args: argparse.Namespace, *, stdout: TextIO) -> int:
    cfg = _resolve_config(args)
    _require_initialized_profile(cfg)
    sub = args.node_cmd

    if sub == "show":
        with SQLiteStore(cfg.data_dir) as store:
            nwn = store.get_node_with_neighbors(args.node_id)
            if nwn is None:
                raise EntityNotFoundError(f"Node not found: {args.node_id!r}")
            acts = store.get_node_activations_for_nodes([args.node_id]).get(
                args.node_id, []
            )
        n = nwn.node
        data = {
            "node": _node_to_dict(n),
            "triggers": [
                {
                    "raw_phrase": t.raw_phrase,
                    "normalized_phrase": t.normalized_phrase,
                    "lemmatized_phrase": t.lemmatized_phrase,
                    "trigger_kind": t.trigger_kind,
                    "weight": t.weight,
                }
                for t in nwn.triggers
            ],
            "sources": [
                {
                    "event_id": s.event_id,
                    "evidence_quote": s.evidence_quote,
                    "added_at": s.added_at,
                }
                for s in nwn.sources
            ],
            "outgoing_edges": [
                {
                    "src_id": e.src_id,
                    "dst_id": e.dst_id,
                    "relation_type": e.relation_type,
                    "trust_tier": e.trust_tier,
                    "prior_weight": e.prior_weight,
                    "co_activation_count": e.co_activation_count,
                    "transition_count": e.transition_count,
                    "status": e.status,
                }
                for e in nwn.outgoing_edges
            ],
            "incoming_edges": [
                {
                    "src_id": e.src_id,
                    "dst_id": e.dst_id,
                    "relation_type": e.relation_type,
                    "trust_tier": e.trust_tier,
                    "prior_weight": e.prior_weight,
                    "co_activation_count": e.co_activation_count,
                    "transition_count": e.transition_count,
                    "status": e.status,
                }
                for e in nwn.incoming_edges
            ],
            "activations": [
                {
                    "event_seq": a.event_seq,
                    "event_id": a.event_id,
                    "activation_kind": a.activation_kind,
                    "created_at": a.created_at,
                }
                for a in acts
            ],
        }
        lines = [
            f"Node {n.node_id} [{n.trust_tier}] ({n.node_type}, status={n.status}, l0={n.l0_status})",
            f"  title:      {n.title}",
            f"  beacon:     {n.beacon}",
            f"  n2_summary: {n.n2_summary}",
            f"  n1_full:    {n.n1_full}",
            f"  rationale:  {n.rationale}",
            f"  cluster:    {n.cluster_id} | protected={n.is_eviction_protected} | "
            f"act={n.activation_count} | decay={n.decay_score:.4f} | cycles={n.sleep_cycles_survived}",
            f"  triggers:   {[t.raw_phrase for t in nwn.triggers]}",
            f"  sources:    {[(s.event_id, s.evidence_quote) for s in nwn.sources]}",
            f"  edges:      out={len(nwn.outgoing_edges)}, in={len(nwn.incoming_edges)}",
            f"  activations:{len(acts)}",
        ]
        _emit(data, lines, as_json=bool(args.json), stdout=stdout)
        return 0

    # Mutating node commands: acquire .lock + pre-flight recovery (§6.1, §7.3)
    with DataDirLock(
        cfg.data_dir, op_name=f"node_{sub}", timeout_sec=cfg.sleep.lock_timeout_sec
    ):
        with SQLiteStore(cfg.data_dir) as store:
            snaps = GitSnapshotStore(cfg.snapshots_dir)
            snaps.ensure_initialized()
            recover_interrupted_sleep_runs(
                store, snaps, forgetting_cfg=cfg.forgetting
            )
            if sub == "restore":
                node = store.restore_archived_node(
                    args.node_id, forgetting_cfg=cfg.forgetting
                )
            elif sub == "protect":
                node = store.set_node_eviction_protected(
                    args.node_id, bool(args.on)
                )
            else:  # pragma: no cover
                raise ValidationError(f"Unknown node subcommand: {sub!r}")

    data = {"action": sub, "node": _node_to_dict(node)}
    _emit(
        data,
        [
            f"node {sub}: {node.node_id} -> status={node.status}, "
            f"protected={node.is_eviction_protected}, decay_score={node.decay_score:.4f}"
        ],
        as_json=bool(args.json),
        stdout=stdout,
    )
    return 0


def _cmd_config(args: argparse.Namespace, *, stdout: TextIO) -> int:
    cfg = _resolve_config(args)
    _require_initialized_profile(cfg)
    sub = args.config_cmd

    if sub == "show":
        with SQLiteStore(cfg.data_dir) as store:
            settings = store.get_runtime_settings(cfg)
            event_seq = store.get_event_seq()
            sleep_cycles = store.get_sleep_cycle_count()
        data = {
            "data_dir": str(cfg.data_dir),
            "runtime_settings": {
                "max_history_tokens": settings.max_history_tokens,
                "max_l0_tokens": settings.max_l0_tokens,
                "total_dynamic_token_budget": settings.total_dynamic_token_budget,
                "max_pending_fallback_tokens": settings.max_pending_fallback_tokens,
                "projection_mode": settings.projection_mode,
                "compression_profile": settings.compression_profile,
            },
            "llm": {
                "solver_base_url": cfg.solver_llm.base_url,
                "solver_model": cfg.solver_llm.model,
                "archivist_base_url": cfg.archivist_llm.base_url,
                "archivist_model": cfg.archivist_llm.model,
                "archivist_structured_mode": cfg.archivist_llm.structured_mode,
            },
            "counters": {
                "event_seq": event_seq,
                "sleep_cycle_count": sleep_cycles,
            },
        }
        lines = [f"Configuration (data_dir={cfg.data_dir}):"]
        for k, v in data["runtime_settings"].items():
            lines.append(f"  {k} = {v}")
        lines.append(
            f"  solver={cfg.solver_llm.model} @ {cfg.solver_llm.base_url}"
        )
        lines.append(
            f"  archivist={cfg.archivist_llm.model} ({cfg.archivist_llm.structured_mode})"
        )
        _emit(data, lines, as_json=bool(args.json), stdout=stdout)
        return 0

    if sub == "set":
        parsed_val = parse_runtime_setting_str(args.key, args.value)
        with DataDirLock(
            cfg.data_dir,
            op_name="config_set",
            timeout_sec=cfg.sleep.lock_timeout_sec,
        ):
            with SQLiteStore(cfg.data_dir) as store:
                snaps = GitSnapshotStore(cfg.snapshots_dir)
                snaps.ensure_initialized()
                recover_interrupted_sleep_runs(
                    store, snaps, forgetting_cfg=cfg.forgetting
                )
                saved = store.set_runtime_setting(args.key, parsed_val)
        data = {"key": args.key, "value": saved}
        _emit(
            data,
            [f"Set {args.key} = {saved}"],
            as_json=bool(args.json),
            stdout=stdout,
        )
        return 0

    raise ValidationError(f"Unknown config subcommand: {sub!r}")  # pragma: no cover


def _cmd_profile(args: argparse.Namespace, *, stdout: TextIO) -> int:
    sub = args.profile_cmd
    cfg = _resolve_config(args)

    if sub == "export":
        res = export_profile(
            cfg.data_dir,
            args.dest,
            overwrite=bool(args.overwrite),
            bundle=bool(args.bundle),
            lock_timeout_sec=cfg.sleep.lock_timeout_sec,
        )
        _emit(
            res.to_dict(),
            [
                f"Exported profile ({'bundle .zip' if res.bundle else 'single .db'}): {res.dest_path}",
                f"  profile_id={res.profile_id} schema_version={res.schema_version} "
                f"size_bytes={res.size_bytes} integrity_ok={res.integrity_ok}",
            ],
            as_json=bool(args.json),
            stdout=stdout,
        )
        return 0

    if sub == "attach":
        res = attach_profile(
            args.src,
            cfg.data_dir,
            force=bool(args.force),
            lock_timeout_sec=cfg.sleep.lock_timeout_sec,
        )
        lines = [
            f"Attached profile ({'bundle .zip' if res.bundle else 'single .db'}) into {res.data_dir}",
            f"  profile_id={res.profile_id} schema_version={res.schema_version} "
            f"snapshot_base_sleep_run_id={res.snapshot_base_sleep_run_id} HEAD={res.head_ref[:12]}",
        ]
        for w in res.warnings:
            lines.append(f"  warning: {w}")
        _emit(res.to_dict(), lines, as_json=bool(args.json), stdout=stdout)
        return 0

    if sub == "verify":
        res = verify_profile(cfg.data_dir)
        lines = [
            f"Profile verify ({res.data_dir}): {'OK' if res.ok else 'FAILED'}",
            f"  db_integrity_ok={res.db_integrity_ok} schema_version={res.schema_version} "
            f"profile_id={res.profile_id} running_sleep_runs={res.running_sleep_runs}",
            f"  snapshots_ok={res.snapshots_ok} HEAD={res.head_ref[:12] if res.head_ref else 'none'}",
        ]
        for w in res.warnings:
            lines.append(f"  warning: {w}")
        for e in res.errors:
            lines.append(f"  ERROR: {e}")
        _emit(res.to_dict(), lines, as_json=bool(args.json), stdout=stdout)
        return 0 if res.ok else 1

    raise ValidationError(f"Unknown profile subcommand: {sub!r}")  # pragma: no cover


def _build_live_bench_config(args: argparse.Namespace) -> LiveBenchConfig:
    """Resolve LiveBenchConfig from optional --config plus explicit CLI overrides."""
    raw_cfg_path: str | None = getattr(args, "config", None)
    if raw_cfg_path:
        placeholder_dir = Path(tempfile.gettempdir()) / "ai_memory_bench_cfg_placeholder"
        mem_cfg = load_config(raw_cfg_path, data_dir=placeholder_dir)
        solver = mem_cfg.solver_llm
        archivist = mem_cfg.archivist_llm
    else:
        solver = LLMProfileConfig(temperature=0.2, read_timeout_sec=360.0)
        archivist = LLMProfileConfig(temperature=0.0, read_timeout_sec=360.0)

    overrides: dict[str, Any] = {}
    if getattr(args, "base_url", None):
        overrides["base_url"] = args.base_url
    if getattr(args, "model", None):
        overrides["model"] = args.model
    if getattr(args, "read_timeout", None) is not None:
        overrides["read_timeout_sec"] = float(args.read_timeout)
    if getattr(args, "structured_mode", None):
        overrides["structured_mode"] = args.structured_mode
    if getattr(args, "max_tokens", None) is not None:
        overrides["max_tokens"] = int(args.max_tokens)

    if overrides:
        solver = replace(solver, **overrides)
        archivist = replace(archivist, **overrides)

    return LiveBenchConfig(solver_llm=solver, archivist_llm=archivist)


def _cmd_bench(args: argparse.Namespace, *, stdout: TextIO) -> int:
    rep_path: Path | None = None
    if args.report:
        rep_path = Path(args.report)
        if rep_path.exists() and rep_path.is_dir():
            raise ValidationError(
                f"Benchmark --report path is a directory, not a file: {rep_path}"
            )

    selected: list[str] | None = None
    if args.scenario:
        selected = []
        for item in args.scenario:
            for part in item.split(","):
                tok = part.strip().upper()
                if tok:
                    selected.append(tok)

    live_cfg = _build_live_bench_config(args) if args.mode == "live" else None
    report = run_bench(mode=args.mode, scenarios=selected, live_config=live_cfg)
    payload = report.to_dict()

    if rep_path is not None:
        if rep_path.exists() and rep_path.is_dir():
            raise ValidationError(
                f"Benchmark --report path is a directory, not a file: {rep_path}"
            )
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = (
            rep_path.parent
            / f".{rep_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        )
        try:
            tmp_path.write_text(_json_dumps(payload) + "\n", encoding="utf-8")
            os.replace(tmp_path, rep_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    lines = [
        f"Benchmark ({report.mode}): {report.passed_count}/{report.total_count} PASSED "
        f"({report.duration_ms:.1f} ms)"
    ]
    for r in report.results:
        badge = "PASS" if r.passed else "FAIL"
        line = f"  [{badge}] {r.scenario_id} — {r.name} ({r.duration_ms:.1f} ms)"
        if r.error:
            line += f" :: {r.error}"
        lines.append(line)
    if report.summary:
        s = report.summary
        lines.append(
            f"  live summary: model={s.get('archivist_model')} calls={s.get('total_llm_calls')} "
            f"avg_llm={s.get('avg_llm_latency_ms')}ms peak_llm={s.get('peak_llm_latency_ms')}ms "
            f"retries={s.get('phase_retries_total')} tier2_errors={s.get('tier2_errors_count')}"
        )
    if args.report:
        lines.append(f"  report written to: {args.report}")

    _emit(payload, lines, as_json=bool(args.json), stdout=stdout)
    return 0 if report.all_passed else 1


def _resolve_ui_config_and_path(
    args: argparse.Namespace,
) -> tuple[MemoryConfig, Path]:
    """Resolve active MemoryConfig and target ai-memory.toml path for `ai-memory ui`."""
    raw_data_dir: str | None = getattr(args, "data_dir", None)
    if not raw_data_dir:
        env_dir = os.environ.get("AI_MEMORY_DATA_DIR", "").strip()
        if env_dir:
            raw_data_dir = env_dir
    raw_cfg_path: str | None = getattr(args, "config", None)

    if raw_cfg_path:
        cfg_path = Path(raw_cfg_path).resolve()
        cfg = load_config(cfg_path, data_dir=raw_data_dir)
        return cfg, cfg_path

    if not raw_data_dir:
        raise ConfigError(
            "Specify --data-dir (or AI_MEMORY_DATA_DIR) or --config to start `ai-memory ui`"
        )

    data_path = Path(raw_data_dir)
    default_toml = (data_path / "ai-memory.toml").resolve()
    if default_toml.is_file():
        cfg = load_config(default_toml, data_dir=data_path)
    else:
        cfg = MemoryConfig(data_dir=data_path)
    return cfg, default_toml


def _resolve_eval_benchmarks_dir(args: argparse.Namespace) -> Path:
    raw = getattr(args, "benchmarks_dir", None)
    if isinstance(raw, str) and raw.strip():
        return Path(raw.strip()).expanduser()
    return get_default_benchmarks_dir()


def _resolve_eval_config(args: argparse.Namespace) -> MemoryConfig:
    """Resolve MemoryConfig for `ai-memory eval` without ever touching `<data_dir>/memory.db`."""
    raw_cfg_path: str | None = getattr(args, "config", None)
    raw_data_dir: str | None = getattr(args, "data_dir", None)
    if not raw_data_dir:
        env_dir = os.environ.get("AI_MEMORY_DATA_DIR", "").strip()
        if env_dir:
            raw_data_dir = env_dir

    placeholder_dir = Path(tempfile.gettempdir()) / "ai_memory_eval_cfg_placeholder"
    if raw_cfg_path:
        return load_config(raw_cfg_path, data_dir=raw_data_dir or placeholder_dir)
    if raw_data_dir:
        toml_path = Path(raw_data_dir) / "ai-memory.toml"
        if toml_path.is_file():
            return load_config(toml_path, data_dir=raw_data_dir)
        return MemoryConfig(data_dir=Path(raw_data_dir))
    return MemoryConfig(data_dir=placeholder_dir)


def _format_eta(eta_sec: float | None) -> str:
    if eta_sec is None:
        return "ETA --"
    sec = max(0, int(round(eta_sec)))
    if sec < 60:
        return f"ETA {sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"ETA {mins}m{rem:02d}s"
    hrs, rem_m = divmod(mins, 60)
    return f"ETA {hrs}h{rem_m:02d}m"


def _cmd_eval(
    args: argparse.Namespace,
    *,
    llm_factory: LLMFactory,
    stdout: TextIO,
) -> int:
    as_json = bool(args.json)
    benchmarks_dir = _resolve_eval_benchmarks_dir(args)
    sub = args.eval_cmd

    if sub == "list":
        suite_arg: str | None = getattr(args, "suite", None)
        if suite_arg:
            suite_dir = resolve_suite_dir(benchmarks_dir, suite_arg)
            if not (suite_dir / "dataset.json").is_file():
                raise EntityNotFoundError(f"Eval suite not found: {suite_arg!r} in {benchmarks_dir}")
            runs = list_suite_runs(suite_dir)
            lines = [f"Eval suite '{suite_arg}' ({len(runs)} run(s)) in {suite_dir}:"]
            for r in runs:
                rel = (r.get("release") or {}).get("release_key") or "?"
                lbl = f" [{r['label']}]" if r.get("label") else ""
                profs = ",".join(r.get("profiles") or [])
                lines.append(f"  {r['run_id']}  {rel}{lbl}  mode={r.get('mode')}  profiles={profs}")
            _emit(
                {"suite_id": suite_arg, "benchmarks_dir": str(benchmarks_dir), "runs": runs},
                lines,
                as_json=as_json,
                stdout=stdout,
            )
            return 0

        suites = list_suites(benchmarks_dir)
        lines = [f"Eval suites ({len(suites)}) in {benchmarks_dir}:"]
        for s in suites:
            cc = s["category_counts"]
            cps = len(s["checkpoints"])
            lines.append(
                f"  {s['suite_id']} ({s['dataset_version']})  cases={s['cases_total']} "
                f"(recall={cc['recall']}, absent={cc['absent']}, external={cc['external']})  "
                f"checkpoints={cps}  runs={s['runs_count']}"
            )
        _emit(
            {"benchmarks_dir": str(benchmarks_dir), "suites": suites},
            lines,
            as_json=as_json,
            stdout=stdout,
        )
        return 0

    suite_dir = resolve_suite_dir(benchmarks_dir, args.suite)
    dataset = load_dataset(suite_dir)

    if sub == "cut":
        rep = generate_cuts(
            suite_dir,
            dataset,
            include_external=bool(args.include_external),
        )
        lines = [
            f"Validated suite '{dataset.suite_id}' ({dataset.dataset_version}): "
            f"{rep['cases_total']} case(s), wrote {rep['cuts_written']} cut file(s).",
            f"sources_sha256: {rep['sources_sha256'][:16]}  "
            f"parsed_messages_sha256: {rep['parsed_messages_sha256'][:16]}",
        ]
        if rep["long_turn_warnings"]:
            lines.append(
                f"WARNING: {len(rep['long_turn_warnings'])} logical turn(s) exceed 10,000 tokens:"
            )
            for w in rep["long_turn_warnings"]:
                lines.append(
                    f"  {w['source_id']}[{w['start_msg_index']}..{w['end_msg_index']}]: {w['tokens']} tok"
                )
        else:
            lines.append("Long turns (>10,000 tok): 0")
        _emit(rep, lines, as_json=as_json, stdout=stdout)
        return 0

    if sub == "build-checkpoints":
        cfg = _resolve_eval_config(args)
        analyzer = RuEnTextAnalyzer()
        last_line_tag = [""]

        def _on_cp_progress(ev: dict[str, Any]) -> None:
            if as_json:
                return
            pct = int(ev.get("percent", 0))
            b_done = int(ev.get("batches_done", 0))
            b_tot = int(ev.get("batches_total", 0))
            c_done = int(ev.get("cases_done", 0))
            c_tot = int(ev.get("cases_total", 0))
            ph = str(ev.get("phase") or "")
            cid = str(ev.get("case_id") or "")
            el = float(ev.get("elapsed_sec") or 0.0)
            eta = _format_eta(ev.get("eta_sec"))
            tag = f"{pct}:{b_done}:{ph}:{c_done}"
            if tag == last_line_tag[0]:
                return
            last_line_tag[0] = tag
            _write_line(
                stdout,
                f"[eval checkpoints {pct:3d}%] batch {b_done}/{b_tot} ({ph}) | "
                f"case {c_done}/{c_tot} ({cid}) | elapsed {el:.1f}s | {eta}",
            )

        archivist = llm_factory(cfg.archivist_llm)
        try:
            rep = build_checkpoints(
                suite_dir=suite_dir,
                dataset=dataset,
                config=cfg,
                analyzer=analyzer,
                archivist_llm=archivist,
                seq_mode=args.seq_mode,
                forgetting_interval_turns=args.forgetting_interval,
                include_external=bool(args.include_external),
                resume=bool(args.resume),
                limit_batches=args.limit_batches,
                limit_cases=args.limit_cases,
                progress_callback=_on_cp_progress,
            )
        finally:
            archivist.close()

        lines = [
            f"Checkpoints for '{dataset.suite_id}' (fp={rep['fingerprint']}): "
            f"complete={rep['complete']} ({rep['cases_done']}/{rep['cases_total']} cases, "
            f"{rep['batches_done']}/{rep['batches_total']} batches, "
            f"elapsed={rep['elapsed_sec_this_call']}s)",
        ]
        if rep.get("stopped_reason"):
            lines.append(f"Stopped reason: {rep['stopped_reason']} (resume with --resume)")
        _emit(rep, lines, as_json=as_json, stdout=stdout)
        stopped_r = str(rep.get("stopped_reason") or "")
        return 1 if stopped_r.startswith("sleep_batch_failed_at_") else 0

    if sub == "run":
        cfg = _resolve_eval_config(args)
        analyzer = RuEnTextAnalyzer()
        cases_filter: list[str] | None = None
        if args.cases is not None:
            cases_filter = [c.strip() for c in str(args.cases).split(",") if c.strip()]
            if not cases_filter:
                raise ValidationError("--cases must contain at least one case_id")

        def _on_run_progress(ev: dict[str, Any]) -> None:
            if as_json or args.mode != "retrieval_and_solver":
                return
            pct = int(ev.get("percent", 0))
            c_done = int(ev.get("cases_done", 0))
            c_tot = int(ev.get("cases_total", 0))
            cid = str(ev.get("case_id") or "")
            prof = str(ev.get("profile") or "")
            el = float(ev.get("elapsed_sec") or 0.0)
            eta = _format_eta(ev.get("eta_sec"))
            _write_line(
                stdout,
                f"[eval solver {pct:3d}%] {prof} {c_done}/{c_tot} ({cid}) | "
                f"elapsed {el:.1f}s | {eta}",
            )

        solver: LLMClient | None = None
        if args.mode == "retrieval_and_solver":
            solver = llm_factory(cfg.solver_llm)
        try:
            rep = run_eval(
                suite_dir=suite_dir,
                dataset=dataset,
                config=cfg,
                analyzer=analyzer,
                profile=args.profile,
                mode=args.mode,
                solver_llm=solver,
                cases_filter=cases_filter,
                include_external=bool(args.include_external),
                checkpoint_fp=args.checkpoint_fp,
                seq_mode=args.seq_mode,
                forgetting_interval_turns=args.forgetting_interval,
                label=args.label or "",
                note=args.note or "",
                progress_callback=_on_run_progress,
            )
        finally:
            if solver is not None:
                solver.close()

        rel_key = (rep.get("release") or {}).get("release_key") or "?"
        lines = [
            f"Eval run saved: {rep['run_id']} ({rel_key}, mode={rep['mode']}, {rep['duration_sec']}s)",
        ]
        for prof, psum in (rep.get("profile_summaries") or {}).items():
            comp = psum.get("composite_score")
            comp_str = f"{comp:.2f}" if isinstance(comp, (int, float)) else "n/a (partial)"
            lines.append(
                f"  [{prof}] cases={psum['cases_evaluated']} composite={comp_str} "
                f"l0_candidates={psum['l0_candidates_total']}"
            )
            for bname, bstats in (psum.get("buckets") or {}).items():
                if bname == "absent":
                    lines.append(
                        f"    {bname}: count={bstats['count']} "
                        f"zero_inject={bstats.get('zero_inject_rate')} "
                        f"noise_tok={bstats.get('mean_noise_tokens')}"
                    )
                    for sub_k, sub_v in (bstats.get("by_subtype") or {}).items():
                        lines.append(
                            f"      - {sub_k}: count={sub_v['count']} "
                            f"zero_inject={sub_v.get('zero_inject_rate')} "
                            f"noise_tok={sub_v.get('mean_noise_tokens')}"
                        )
                elif bname in ("recall-long", "recall-short", "recall-bs"):
                    lines.append(
                        f"    {bname}: count={bstats['count']} "
                        f"pass@prompt={bstats.get('pass_prompt_rate')} "
                        f"pass@expand={bstats.get('pass_expandable_rate')} "
                        f"fact_cov={bstats.get('mean_fact_coverage_direct')} "
                        f"snr={bstats.get('mean_snr')}"
                    )
            if psum.get("failure_counts"):
                lines.append(f"    failures: {psum['failure_counts']}")
        _emit(rep, lines, as_json=as_json, stdout=stdout)
        return 0

    if sub == "compare":
        base_id = validate_eval_id(args.base, field_name="base_run_id")
        target_id = validate_eval_id(args.target, field_name="target_run_id")
        runs_dir = suite_dir / "runs"
        base_path = resolve_within(runs_dir, f"{base_id}.json", field_name="base_run")
        target_path = resolve_within(runs_dir, f"{target_id}.json", field_name="target_run")
        if not base_path.is_file():
            raise EntityNotFoundError(f"Base run not found: {base_id!r}")
        if not target_path.is_file():
            raise EntityNotFoundError(f"Target run not found: {target_id!r}")
        base_run = json.loads(base_path.read_text(encoding="utf-8"))
        target_run = json.loads(target_path.read_text(encoding="utf-8"))
        diff = compare_runs(base_run, target_run)

        lines = [
            f"Compare {diff['base_run_id']} -> {diff['target_run_id']}",
        ]
        for w in diff["warnings"]:
            lines.append(f"WARNING: {w}")
        for prof, pdata in (diff.get("profiles") or {}).items():
            lines.append(
                f"  [{prof}] improved=+{pdata['improved_count']} "
                f"regressed=-{pdata['regressed_count']} "
                f"unchanged={pdata['unchanged_count']} "
                f"deltas={pdata['summary_deltas']}"
            )
            for tr in pdata["transitions"]:
                if tr.get("direction") in ("improved", "regressed"):
                    lines.append(
                        f"    {tr['direction'].upper():9s} {tr['case_id']}: "
                        f"{tr['base_outcome']} -> {tr['target_outcome']}"
                    )
        _emit(diff, lines, as_json=as_json, stdout=stdout)
        return 0

    raise ValidationError(f"Unknown eval subcommand: {sub!r}")  # pragma: no cover


def _cmd_ui(
    args: argparse.Namespace,
    *,
    llm_factory: LLMFactory,
    stdout: TextIO,
) -> int:
    cfg, config_path = _resolve_ui_config_and_path(args)
    benchmarks_dir = _resolve_eval_benchmarks_dir(args)
    host = validate_ui_host(args.host)
    port = validate_ui_port(args.port)

    server = AIMemoryUIServer(
        cfg,
        config_path=config_path,
        benchmarks_dir=benchmarks_dir,
        host=host,
        port=port,
        llm_client_factory=llm_factory,
    )
    try:
        _write_line(
            stdout,
            f"ai-memory UI listening on {server.url} "
            f"(data_dir={cfg.data_dir}, config={config_path}) — press Ctrl+C to stop",
        )
        if not args.no_browser:
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    finally:
        server.shutdown()
        server.close()


# ---------------------------------------------------------------------------
# Parser construction & entry points
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build pure-stdlib argparse CLI covering all 13 commands (§7.3)."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data-dir",
        default=argparse.SUPPRESS,
        help="Profile data directory (or set AI_MEMORY_DATA_DIR)",
    )
    common.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help="Optional path to .toml or .json config file",
    )
    common.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit machine-readable JSON output",
    )

    parser = argparse.ArgumentParser(
        prog="ai-memory",
        description="Active graph memory system (L0/L1/L2) for local AI agents.",
    )
    parser.add_argument("--data-dir", default=None, help="Profile data directory")
    parser.add_argument("--config", default=None, help="Path to .toml or .json config")
    parser.add_argument(
        "--json", action="store_true", default=False, help="Emit JSON output"
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # 1. init
    sub.add_parser("init", parents=[common], help="Initialize memory profile directory")

    # 2. chat
    p_chat = sub.add_parser(
        "chat", parents=[common], help="Run interactive REPL or single-turn chat"
    )
    p_chat.add_argument("--session", default=None, help="Session ID")
    p_chat.add_argument("--message", default=None, help="Single-turn message text")
    p_chat.add_argument("--trace", action="store_true", help="Print TurnTrace details")
    p_chat.add_argument(
        "--no-memory", action="store_true", help="Disable L0/L1/pending memory injection"
    )
    p_chat.add_argument(
        "--projection",
        choices=sorted(ALLOWED_PROJECTION_MODES),
        default=None,
        help="Override L1 projection mode for this turn/session",
    )

    # 3. sleep
    p_sleep = sub.add_parser(
        "sleep", parents=[common], help="Run offline Archivist consolidation"
    )
    p_sleep.add_argument(
        "--max-batches", type=int, default=None, help="Max batches in this call"
    )
    p_sleep.add_argument(
        "--force-forgetting",
        action="store_true",
        help="Run Model 3 forgetting even at 0 pending or partial drain",
    )
    p_sleep.add_argument(
        "--maintenance",
        action="store_true",
        help="Alias for --force-forgetting maintenance run",
    )
    p_sleep.add_argument(
        "--recompress",
        choices=sorted(ALLOWED_COMPRESSION_PRESETS),
        default=None,
        help="Recompress active non-L0 nodes under given preset",
    )
    p_sleep.add_argument(
        "--dry-run", action="store_true", help="Read-only plan of pending batches"
    )

    # 4. diff
    p_diff = sub.add_parser(
        "diff", parents=[common], help="Show structured diff between L1 snapshots"
    )
    p_diff.add_argument("from_ref", nargs="?", default=None, help="Base ref")
    p_diff.add_argument(
        "to_ref", nargs="?", default=None, help="Target ref or WORKING"
    )
    p_diff.add_argument("--raw", action="store_true", help="Include raw unified diff")

    # 5. history
    p_hist = sub.add_parser(
        "history", parents=[common], help="List sleep runs and rollback availability"
    )
    p_hist.add_argument(
        "--limit", type=int, default=20, help="Maximum sleep runs to display"
    )

    # 6. rollback
    p_rb = sub.add_parser(
        "rollback",
        parents=[common],
        help="Non-destructively roll back L1 to a Git snapshot ref",
    )
    p_rb.add_argument("ref", help="Target snapshot ref (SHA, HEAD, HEAD~N)")
    p_rb.add_argument(
        "--no-requeue",
        action="store_true",
        help="Do not return rolled-back events to pending",
    )
    p_rb.add_argument(
        "--yes", action="store_true", help="Skip interactive confirmation prompt"
    )

    # 7. import
    p_imp = sub.add_parser(
        "import",
        parents=[common],
        help="Idempotently import .md / Google Docs / .json dialogues into L2",
    )
    p_imp.add_argument("file", help="Path to dialogue file")
    p_imp.add_argument(
        "--format",
        choices=["auto", "md", "simple_json", "chatgpt_json"],
        default="auto",
        help="Input dialogue format",
    )
    p_imp.add_argument("--dry-run", action="store_true", help="Strictly read-only preview")
    p_imp.add_argument(
        "--no-sleep", action="store_true", help="Skip automatic sleep after import"
    )
    p_imp.add_argument(
        "--max-batches", type=int, default=None, help="Max sleep batches after import"
    )
    p_imp.add_argument(
        "--seq-mode",
        choices=["turns", "session"],
        default=None,
        help="event_seq progression mode",
    )
    p_imp.add_argument(
        "--speaker-map",
        action="append",
        default=None,
        help="Custom speaker mapping NAME=ROLE (repeatable)",
    )

    # 8. l0
    p_l0 = sub.add_parser("l0", parents=[common], help="Manage L0 pinned facts & candidates")
    l0_sub = p_l0.add_subparsers(dest="l0_cmd", required=True)
    l0_sub.add_parser("list", parents=[common], help="List active L0 pinned nodes")
    l0_sub.add_parser(
        "candidates", parents=[common], help="List L0 candidate proposals"
    )
    p_l0_pin = l0_sub.add_parser("pin", parents=[common], help="Pin a node to L0")
    p_l0_pin.add_argument("node_id", help="Target node_id")
    p_l0_pin.add_argument("--reason", default=None, help="Optional pin reason")
    p_l0_unpin = l0_sub.add_parser("unpin", parents=[common], help="Unpin a node from L0")
    p_l0_unpin.add_argument("node_id", help="Target node_id")
    p_l0_unpin.add_argument(
        "--dismiss", action="store_true", help="Also mark l0_status='dismissed'"
    )
    p_l0_dis = l0_sub.add_parser(
        "dismiss", parents=[common], help="Dismiss an L0 candidate"
    )
    p_l0_dis.add_argument("node_id", help="Target node_id")

    # 9. conflicts
    p_conf = sub.add_parser(
        "conflicts", parents=[common], help="Inspect and resolve Trust Ring / merge conflicts"
    )
    conf_sub = p_conf.add_subparsers(dest="conflicts_cmd", required=True)
    p_conf_list = conf_sub.add_parser("list", parents=[common], help="List conflicts")
    p_conf_list.add_argument(
        "--status",
        choices=["open", "resolved", "dismissed", "all"],
        default="open",
        help="Filter conflicts by status",
    )
    p_conf_show = conf_sub.add_parser("show", parents=[common], help="Show conflict details")
    p_conf_show.add_argument("conflict_id", help="Conflict ID")
    p_conf_res = conf_sub.add_parser(
        "resolve", parents=[common], help="Approve and apply a deferred conflict"
    )
    p_conf_res.add_argument("conflict_id", help="Conflict ID")
    p_conf_res.add_argument("--note", default=None, help="Optional resolution note")
    p_conf_dis = conf_sub.add_parser(
        "dismiss", parents=[common], help="Dismiss a conflict (records distinct_pairs for merges)"
    )
    p_conf_dis.add_argument("conflict_id", help="Conflict ID")
    p_conf_dis.add_argument("--note", default=None, help="Optional dismissal note")

    # 10. node
    p_node = sub.add_parser("node", parents=[common], help="Inspect or manage an L1 node")
    node_sub = p_node.add_subparsers(dest="node_cmd", required=True)
    p_node_show = node_sub.add_parser("show", parents=[common], help="Inspect node details")
    p_node_show.add_argument("node_id", help="Node ID")
    p_node_rest = node_sub.add_parser(
        "restore", parents=[common], help="Restore an archived node to active"
    )
    p_node_rest.add_argument("node_id", help="Node ID")
    p_node_prot = node_sub.add_parser(
        "protect", parents=[common], help="Toggle eviction protection on a node"
    )
    p_node_prot.add_argument("node_id", help="Node ID")
    prot_grp = p_node_prot.add_mutually_exclusive_group(required=True)
    prot_grp.add_argument("--on", action="store_true", help="Enable eviction protection")
    prot_grp.add_argument("--off", action="store_true", help="Disable eviction protection")

    # 11. config
    p_cfg = sub.add_parser(
        "config", parents=[common], help="View or update dynamic runtime settings"
    )
    cfg_sub = p_cfg.add_subparsers(dest="config_cmd", required=True)
    cfg_sub.add_parser("show", parents=[common], help="Show active settings")
    p_cfg_set = cfg_sub.add_parser("set", parents=[common], help="Update a runtime setting")
    p_cfg_set.add_argument("key", help="Runtime setting key")
    p_cfg_set.add_argument("value", help="New setting value")

    # 12. profile
    p_prof = sub.add_parser(
        "profile", parents=[common], help="Export, attach, or verify portable profiles"
    )
    prof_sub = p_prof.add_subparsers(dest="profile_cmd", required=True)
    p_prof_exp = prof_sub.add_parser(
        "export", parents=[common], help="Export portable .db or --bundle .zip"
    )
    p_prof_exp.add_argument("dest", help="Output .db or .zip path")
    p_prof_exp.add_argument(
        "--overwrite", action="store_true", help="Overwrite destination if it exists"
    )
    p_prof_exp.add_argument(
        "--bundle",
        action="store_true",
        help="Package memory.db, profile.json, and sanitized snapshots/ into .zip",
    )
    p_prof_att = prof_sub.add_parser(
        "attach", parents=[common], help="Attach an external .db or .zip profile wholly"
    )
    p_prof_att.add_argument("src", help="Source .db or .zip bundle path")
    p_prof_att.add_argument(
        "--force", action="store_true", help="Replace existing profile in --data-dir"
    )
    prof_sub.add_parser("verify", parents=[common], help="Verify profile integrity")

    # 13. bench
    p_bench = sub.add_parser(
        "bench", parents=[common], help="Run S01-S15 acceptance benchmark"
    )
    p_bench.add_argument(
        "--mode",
        choices=["deterministic", "live"],
        default="deterministic",
        help="Benchmark execution mode",
    )
    p_bench.add_argument(
        "--scenario",
        action="append",
        default=None,
        help="Scenario ID(s) to run, e.g. S01 or S01,S15 (repeatable)",
    )
    p_bench.add_argument(
        "--report",
        default=None,
        help="Optional path to write full JSON benchmark report",
    )
    p_bench.add_argument(
        "--base-url",
        default=None,
        help="Override OpenAI-compatible base_url for --mode live (e.g. http://127.0.0.1:1235/v1)",
    )
    p_bench.add_argument(
        "--model",
        default=None,
        help="Override model ID for --mode live (e.g. qwen/qwen4-35b-a3b)",
    )
    p_bench.add_argument(
        "--read-timeout",
        type=float,
        default=None,
        help="Override HTTP read_timeout_sec for --mode live",
    )
    p_bench.add_argument(
        "--structured-mode",
        choices=sorted(ALLOWED_STRUCTURED_MODES),
        default=None,
        help="Override structured_mode for --mode live",
    )
    p_bench.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional explicit max_tokens override for --mode live",
    )

    # 14. ui
    p_ui = sub.add_parser(
        "ui",
        parents=[common],
        help="Start local loopback Web UI server (zero external runtime deps)",
    )
    p_ui.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback bind host (127.0.0.1, localhost, or ::1)",
    )
    p_ui.add_argument(
        "--port",
        type=int,
        default=8765,
        help="TCP port to listen on (0..65535, default 8765)",
    )
    p_ui.add_argument(
        "--no-browser",
        action="store_true",
        default=False,
        help="Do not automatically open the default browser",
    )
    p_ui.add_argument(
        "--benchmarks-dir",
        default=None,
        help="Isolated local benchmarks root for the Benchmark tab (default %%LOCALAPPDATA%%\\ai-memory\\benchmarks)",
    )

    # 15. eval (personal replay benchmark, isolated in benchmarks_dir)
    eval_common = argparse.ArgumentParser(add_help=False)
    eval_common.add_argument(
        "--benchmarks-dir",
        default=argparse.SUPPRESS,
        help="Isolated local benchmarks root (default %%LOCALAPPDATA%%\\ai-memory\\benchmarks)",
    )

    p_eval = sub.add_parser(
        "eval",
        parents=[common, eval_common],
        help="Run isolated personal replay benchmark (list | cut | build-checkpoints | run | compare)",
    )
    eval_sub = p_eval.add_subparsers(dest="eval_cmd", required=True)

    p_ev_list = eval_sub.add_parser(
        "list",
        parents=[common, eval_common],
        help="List local eval suites or runs inside a suite",
    )
    p_ev_list.add_argument("--suite", default=None, help="Optional suite_id to list runs")

    p_ev_cut = eval_sub.add_parser(
        "cut",
        parents=[common, eval_common],
        help="Validate dataset.json invariants and generate autonomous cuts/*.md",
    )
    p_ev_cut.add_argument("--suite", required=True, help="Target suite_id")
    p_ev_cut.add_argument(
        "--include-external",
        action="store_true",
        default=False,
        help="Also generate cuts for external cases",
    )

    p_ev_cp = eval_sub.add_parser(
        "build-checkpoints",
        parents=[common, eval_common],
        help="Build or resume chronological O(N) SQLite checkpoints via SleepPipeline",
    )
    p_ev_cp.add_argument("--suite", required=True, help="Target suite_id")
    p_ev_cp.add_argument(
        "--limit-batches",
        type=int,
        default=None,
        help="Optional cap on sleep batches for a scout run",
    )
    p_ev_cp.add_argument(
        "--limit-cases",
        type=int,
        default=None,
        help="Optional cap on checkpoints completed in this call",
    )
    p_ev_cp.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing checkpoint progress (default: enabled; use --no-resume to rebuild from scratch)",
    )
    p_ev_cp.add_argument(
        "--forgetting-interval",
        type=int,
        default=DEFAULT_FORGETTING_INTERVAL_TURNS,
        help=f"Logical turns between P4 forgetting cycles (default {DEFAULT_FORGETTING_INTERVAL_TURNS})",
    )
    p_ev_cp.add_argument(
        "--seq-mode",
        choices=["turns", "session"],
        default="turns",
        help="Sequence increment mode during replay import (default turns)",
    )
    p_ev_cp.add_argument(
        "--include-external",
        action="store_true",
        default=False,
        help="Also build checkpoints for external cases",
    )

    p_ev_run = eval_sub.add_parser(
        "run",
        parents=[common, eval_common],
        help="Run replay evaluation and save a GitHub-release-synced run report",
    )
    p_ev_run.add_argument("--suite", required=True, help="Target suite_id")
    p_ev_run.add_argument(
        "--profile",
        choices=["realistic_post_sleep", "memory_only", "blind_spot_pending", "all"],
        default="realistic_post_sleep",
        help="Evaluation profile (default realistic_post_sleep)",
    )
    p_ev_run.add_argument(
        "--mode",
        choices=["retrieval_only", "retrieval_and_solver"],
        default="retrieval_only",
        help="Execution mode (default retrieval_only, 0 LLM calls)",
    )
    p_ev_run.add_argument("--label", default="", help="Optional short run label")
    p_ev_run.add_argument("--note", default="", help="Optional free-form run note")
    p_ev_run.add_argument(
        "--cases",
        default=None,
        help="Optional comma-separated list of case_ids to evaluate",
    )
    p_ev_run.add_argument(
        "--checkpoint-fp",
        default=None,
        help="Optional explicit checkpoint fingerprint to evaluate against",
    )
    p_ev_run.add_argument(
        "--forgetting-interval",
        type=int,
        default=DEFAULT_FORGETTING_INTERVAL_TURNS,
        help="Forgetting interval used when matching expected checkpoint fingerprint",
    )
    p_ev_run.add_argument(
        "--seq-mode",
        choices=["turns", "session"],
        default="turns",
        help="Sequence mode used when matching expected checkpoint fingerprint",
    )
    p_ev_run.add_argument(
        "--include-external",
        action="store_true",
        default=False,
        help="Include external cases in evaluation",
    )

    p_ev_cmp = eval_sub.add_parser(
        "compare",
        parents=[common, eval_common],
        help="Show structured A/B diff between two versioned eval runs",
    )
    p_ev_cmp.add_argument("--suite", required=True, help="Target suite_id")
    p_ev_cmp.add_argument("--base", required=True, help="Base run_id")
    p_ev_cmp.add_argument("--target", required=True, help="Target run_id")

    return parser


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    llm_factory: LLMFactory | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Execute CLI with injectable streams and LLM factory (for deterministic tests)."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr
    factory = llm_factory if llm_factory is not None else _default_llm_factory

    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 2

    as_json = bool(getattr(args, "json", False))
    try:
        cmd = args.command
        if cmd == "init":
            return _cmd_init(args, stdout=out_stream)
        if cmd == "chat":
            return _cmd_chat(
                args, llm_factory=factory, stdin=in_stream, stdout=out_stream
            )
        if cmd == "sleep":
            return _cmd_sleep(args, llm_factory=factory, stdout=out_stream)
        if cmd == "diff":
            return _cmd_diff(args, stdout=out_stream)
        if cmd == "history":
            return _cmd_history(args, stdout=out_stream)
        if cmd == "rollback":
            return _cmd_rollback(args, stdin=in_stream, stdout=out_stream)
        if cmd == "import":
            return _cmd_import(args, llm_factory=factory, stdout=out_stream)
        if cmd == "l0":
            return _cmd_l0(args, stdout=out_stream)
        if cmd == "conflicts":
            return _cmd_conflicts(args, stdout=out_stream)
        if cmd == "node":
            return _cmd_node(args, stdout=out_stream)
        if cmd == "config":
            return _cmd_config(args, stdout=out_stream)
        if cmd == "profile":
            return _cmd_profile(args, stdout=out_stream)
        if cmd == "bench":
            return _cmd_bench(args, stdout=out_stream)
        if cmd == "ui":
            return _cmd_ui(args, llm_factory=factory, stdout=out_stream)
        if cmd == "eval":
            return _cmd_eval(args, llm_factory=factory, stdout=out_stream)
        raise ValidationError(f"Unknown command: {cmd!r}")  # pragma: no cover
    except (AIMemoryError, ValueError, NotImplementedError, OSError) as exc:
        if as_json:
            _write_line(
                err_stream,
                _json_dumps(
                    {
                        "ok": False,
                        "error": type(exc).__name__,
                        "message": str(exc),
                    }
                ),
            )
        else:
            _write_line(err_stream, f"Error ({type(exc).__name__}): {exc}")
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Console script entry point (`ai-memory = ai_memory.cli.main:main`)."""
    # Ensure UTF-8 console streams on Windows where possible
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    return run_cli(argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
