"""U3 API handlers: sessions, online chat turns (202), TurnTrace, sleep plan/start, jobs polling."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ai_memory.config import ALLOWED_COMPRESSION_PRESETS, ALLOWED_PROJECTION_MODES
from ai_memory.core.models import ContextStatus, SleepReport, SleepSeriesReport, TurnTrace
from ai_memory.errors import (
    AIMemoryError,
    ConfigError,
    ConflictStateError,
    EntityNotFoundError,
    LLMTimeoutError,
    LLMTransportError,
    LockAcquisitionError,
    StorageError,
    ValidationError,
)
from ai_memory.pipelines.sleep import SleepPipeline
from ai_memory.pipelines.turn import TurnPipeline
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.sqlite_store import (
    SQLiteStore,
    read_ui_session_messages_readonly,
    read_ui_sessions_readonly,
    read_ui_sleep_plan_readonly,
    read_ui_trace_fallback_readonly,
)
from ai_memory.ui.handlers.system import _is_initialized_profile, _sanitize_error_text
from ai_memory.ui.state import JobController, UIContext

_MAX_CHAT_MESSAGE_CHARS = 200_000
_ALLOWED_CHAT_TURN_KEYS: frozenset[str] = frozenset(
    {"session_id", "message", "no_memory", "projection_mode"}
)
_ALLOWED_SLEEP_START_KEYS: frozenset[str] = frozenset(
    {"max_batches", "force_forgetting", "recompress_preset"}
)


def _validate_positive_int_query(
    query: Mapping[str, list[str]],
    name: str,
    *,
    default: int,
    max_val: int,
) -> int:
    vals = query.get(name)
    if not vals:
        return default
    if len(vals) > 1:
        raise ValidationError(f"Duplicate query parameter: {name!r}")
    raw = vals[0].strip()
    if not raw:
        return default
    try:
        parsed = int(raw, 10)
    except ValueError as exc:
        raise ValidationError(f"Query parameter {name!r} must be a positive integer") from exc
    if parsed < 1 or parsed > max_val:
        raise ValidationError(
            f"Query parameter {name!r} must be between 1 and {max_val}, got {parsed}"
        )
    return parsed


def _make_job_error_sanitizer(ctx: UIContext):
    def _sanitize(exc: BaseException) -> dict[str, Any]:
        cfg = ctx.get_config()
        secrets_tuple = (cfg.solver_llm.api_key, cfg.archivist_llm.api_key)
        msg = _sanitize_error_text(str(exc), secrets_tuple)
        code = "job_failed"
        details: dict[str, Any] = {}
        if isinstance(exc, LockAcquisitionError):
            code = "lock_busy"
            details = {
                "owner_pid": exc.owner_pid,
                "owner_op": exc.owner_op,
                "started_at": exc.started_at,
            }
        elif isinstance(exc, LLMTimeoutError):
            code = "llm_timeout"
        elif isinstance(exc, LLMTransportError):
            code = "llm_transport_error"
        elif isinstance(exc, ConflictStateError):
            code = "conflict_state_error"
        elif isinstance(exc, (ValidationError, ConfigError)):
            code = "bad_request"
        elif isinstance(exc, StorageError):
            code = "storage_error"
        elif isinstance(exc, AIMemoryError):
            code = "ai_memory_error"
        else:
            msg = "Internal background job error"
            code = "internal_error"
        return {
            "error": type(exc).__name__,
            "code": code,
            "message": msg,
            "details": details,
        }

    return _sanitize


def _serialize_context_status(cs: ContextStatus, *, max_l0_tokens: int) -> dict[str, Any]:
    return {
        "history_tokens_used": cs.history_tokens_used,
        "history_token_budget": cs.history_token_budget,
        "fill_percent": cs.fill_percent,
        "l0_tokens_used": cs.l0_tokens_used,
        "max_l0_tokens": max_l0_tokens,
        "l0_budget_exceeded": cs.l0_budget_exceeded,
        "is_overflow": cs.is_overflow,
        "dropped_pending_turns": cs.dropped_pending_turns,
        "estimated_sleep_minutes": cs.estimated_sleep_minutes,
        "overflow_warning": cs.overflow_warning,
    }


def _serialize_turn_trace(
    trace: TurnTrace,
    *,
    max_l0_tokens: int,
    node_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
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
                "raw_score": round(float(h.raw_score), 4),
                "norm_score": round(float(h.norm_score), 4),
                "matched_terms": list(h.matched_terms),
                "matched_triggers": list(h.matched_triggers),
            }
            for h in trace.candidate_hits
        ],
        "shown_n1_n2_ids": list(trace.shown_n1_n2_ids),
        "shown_beacon_ids": list(trace.shown_beacon_ids),
        "pending_fallback_event_ids": list(trace.pending_fallback_event_ids),
        "expanded_node_ids": list(trace.expanded_node_ids),
        "context_status": _serialize_context_status(
            trace.context_status, max_l0_tokens=max_l0_tokens
        ),
        "warnings": list(trace.warnings),
        "timings_ms": dict(trace.timings_ms),
        "node_summaries": node_summaries,
    }


def _serialize_sleep_report(rep: SleepReport) -> dict[str, Any]:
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
        "forgetting_ran": rep.forgetting_ran,
    }


def _serialize_sleep_series_report(rep: SleepSeriesReport) -> dict[str, Any]:
    stopped_early = "stopped_by_user_between_batches" in rep.warnings
    return {
        "runs": [_serialize_sleep_report(r) for r in rep.runs],
        "batches_executed": rep.batches_executed,
        "pending_remaining": rep.pending_remaining,
        "total_events_processed": rep.total_events_processed,
        "total_events_tokens": rep.total_events_tokens,
        "forgetting_ran": rep.forgetting_ran,
        "dry_run": rep.dry_run,
        "stopped_early": stopped_early,
        "warnings": list(rep.warnings),
    }


def handle_jobs_active(ctx: UIContext) -> dict[str, Any]:
    """GET /api/v1/jobs/active — active running job + up to 5 recent jobs."""
    return {
        "ok": True,
        "active_job": ctx.jobs.get_active(),
        "recent_jobs": ctx.jobs.get_recent(5),
    }


def handle_job_get(ctx: UIContext, job_id: str) -> dict[str, Any]:
    """GET /api/v1/jobs/{job_id} — current snapshot of a job by ID."""
    if not job_id or not job_id.strip():
        raise ValidationError("job_id must be non-empty")
    job = ctx.jobs.get_job(job_id.strip())
    if job is None:
        raise EntityNotFoundError(f"Job not found: {job_id!r}")
    return {"ok": True, "job": job}


def handle_job_cancel(ctx: UIContext, job_id: str) -> dict[str, Any]:
    """POST /api/v1/jobs/{job_id}/cancel — request cooperative stop after current batch."""
    if not job_id or not job_id.strip():
        raise ValidationError("job_id must be non-empty")
    job = ctx.jobs.request_cancel(job_id.strip())
    return {
        "ok": True,
        "cancel_requested": True,
        "job": job,
    }


def handle_sessions_list(
    ctx: UIContext, query: Mapping[str, list[str]]
) -> dict[str, Any]:
    """GET /api/v1/sessions?limit=50 — strictly read-only session list."""
    unknown = sorted(set(query) - {"limit"})
    if unknown:
        raise ValidationError(f"Unknown query parameter(s): {unknown}")
    limit = _validate_positive_int_query(query, "limit", default=50, max_val=200)

    cfg = ctx.get_config()
    if not _is_initialized_profile(cfg):
        return {"ok": True, "initialized": False, "sessions": []}

    sessions = read_ui_sessions_readonly(cfg.db_path, limit=limit)
    return {"ok": True, "initialized": True, "sessions": sessions}


def handle_session_messages(
    ctx: UIContext, session_id: str, query: Mapping[str, list[str]]
) -> dict[str, Any]:
    """GET /api/v1/sessions/{session_id}/messages?limit=200 — read-only turns + ContextStatus."""
    unknown = sorted(set(query) - {"limit"})
    if unknown:
        raise ValidationError(f"Unknown query parameter(s): {unknown}")
    limit = _validate_positive_int_query(query, "limit", default=200, max_val=500)

    cleaned_sid = session_id.strip()
    if not cleaned_sid or len(cleaned_sid) > 128:
        raise ValidationError("Invalid session_id")

    cfg = ctx.get_config()
    if not _is_initialized_profile(cfg):
        raise StorageError(
            "Profile is not initialized yet; initialize the profile before loading sessions"
        )

    exists, messages, context_status = read_ui_session_messages_readonly(
        cfg.db_path, cleaned_sid, cfg, limit=limit
    )
    if not exists:
        raise EntityNotFoundError(f"Session not found: {cleaned_sid!r}")

    for msg in messages:
        if msg["role"] == "assistant":
            msg["has_full_trace"] = ctx.get_trace(int(msg["event_id"])) is not None
        else:
            msg["has_full_trace"] = False

    return {
        "ok": True,
        "session_id": cleaned_sid,
        "messages": messages,
        "context_status": context_status,
    }


def handle_chat_turn_start(ctx: UIContext, body: Any) -> dict[str, Any]:
    """POST /api/v1/chat/turns — enqueue online TurnPipeline in JobManager (202 Accepted)."""
    if not isinstance(body, dict):
        raise ValidationError("Request body must be a JSON object")
    unknown = sorted(set(body) - _ALLOWED_CHAT_TURN_KEYS)
    if unknown:
        raise ValidationError(f"Unknown field(s) in chat turn request: {unknown}")

    raw_sid = body.get("session_id")
    if not isinstance(raw_sid, str) or not raw_sid.strip():
        raise ValidationError("session_id must be a non-empty string")
    session_id = raw_sid.strip()
    if len(session_id) > 128 or any(
        ord(ch) < 32 or ord(ch) == 127 or ch in ("/", "\\") for ch in session_id
    ):
        raise ValidationError("session_id contains invalid characters or exceeds 128 chars")

    raw_msg = body.get("message")
    if not isinstance(raw_msg, str) or not raw_msg.strip():
        raise ValidationError("message must be a non-empty string")
    if len(raw_msg) > _MAX_CHAT_MESSAGE_CHARS:
        raise ValidationError(
            f"message exceeds maximum length ({_MAX_CHAT_MESSAGE_CHARS} characters)"
        )
    message = raw_msg.strip()

    no_memory = body.get("no_memory", False)
    if not isinstance(no_memory, bool):
        raise ValidationError("no_memory must be a boolean")

    raw_proj = body.get("projection_mode")
    projection_mode: str | None = None
    if raw_proj is not None and raw_proj != "":
        if not isinstance(raw_proj, str) or raw_proj not in ALLOWED_PROJECTION_MODES:
            raise ValidationError(
                f"Invalid projection_mode {raw_proj!r}; allowed: {sorted(ALLOWED_PROJECTION_MODES)}"
            )
        projection_mode = raw_proj

    cfg = ctx.get_config()
    if not _is_initialized_profile(cfg):
        raise StorageError(
            "Profile is not initialized yet; initialize the profile before starting a chat"
        )

    def _worker(ctrl: JobController) -> dict[str, Any]:
        run_cfg = ctx.get_config()
        ctrl.update_progress(stage="retrieving", phase="retrieval", session_id=session_id)
        client = ctx.llm_client_factory(run_cfg.solver_llm)
        try:
            with SQLiteStore(run_cfg.data_dir, analyzer=ctx.analyzer) as store:
                snaps = GitSnapshotStore(run_cfg.snapshots_dir)
                settings = store.get_runtime_settings(run_cfg)
                pipeline = TurnPipeline(
                    config=run_cfg,
                    storage=store,
                    analyzer=ctx.analyzer,
                    llm_client=client,
                    snapshots=snaps,
                )
                ctrl.update_progress(
                    stage="generating", phase="solver_llm", session_id=session_id
                )
                turn_res = pipeline.run_turn(
                    session_id=session_id,
                    user_text=message,
                    no_memory=no_memory,
                    projection_mode_override=projection_mode,
                )
                tr = turn_res.trace
                ref_ids = list(
                    dict.fromkeys(
                        [
                            *(h.node_id for h in tr.candidate_hits),
                            *tr.shown_n1_n2_ids,
                            *tr.shown_beacon_ids,
                            *tr.expanded_node_ids,
                        ]
                    )
                )
                nodes_map = store.get_nodes_by_ids(ref_ids) if ref_ids else {}
                node_summaries = {
                    nid: {
                        "node_id": n.node_id,
                        "title": n.title,
                        "trust_tier": n.trust_tier,
                        "node_type": n.node_type,
                        "status": n.status,
                    }
                    for nid, n in nodes_map.items()
                }
        finally:
            client.close()

        trace_dict = _serialize_turn_trace(
            turn_res.trace,
            max_l0_tokens=settings.max_l0_tokens,
            node_summaries=node_summaries,
        )
        if turn_res.trace.assistant_event_id is not None:
            ctx.store_trace(int(turn_res.trace.assistant_event_id), trace_dict)

        return {
            "session_id": session_id,
            "user_event_id": turn_res.trace.user_event_id,
            "assistant_event_id": turn_res.trace.assistant_event_id,
            "answer": turn_res.answer,
            "context_status": _serialize_context_status(
                turn_res.context_status, max_l0_tokens=settings.max_l0_tokens
            ),
            "trace": trace_dict,
        }

    job = ctx.jobs.start_background(
        "chat_turn",
        _worker,
        cancellable=False,
        initial_progress={
            "stage": "starting",
            "phase": "init",
            "session_id": session_id,
            "percent": None,
        },
        error_sanitizer=_make_job_error_sanitizer(ctx),
    )
    return {
        "ok": True,
        "job_id": job["job_id"],
        "job": job,
    }


def handle_trace_get(ctx: UIContext, assistant_event_id: int) -> dict[str, Any]:
    """GET /api/v1/traces/{assistant_event_id} — RAM ring buffer or read-only L2 fallback."""
    if isinstance(assistant_event_id, bool) or assistant_event_id < 1:
        raise ValidationError("assistant_event_id must be a positive integer")

    cached = ctx.get_trace(assistant_event_id)
    if cached is not None:
        return {
            "ok": True,
            "full_trace_available": True,
            "trace": cached,
        }

    cfg = ctx.get_config()
    if not _is_initialized_profile(cfg):
        raise EntityNotFoundError(f"Trace not found for event {assistant_event_id}")

    fallback = read_ui_trace_fallback_readonly(cfg.db_path, assistant_event_id)
    if fallback is None:
        raise EntityNotFoundError(f"Assistant turn not found: {assistant_event_id}")
    return {
        "ok": True,
        "full_trace_available": False,
        "trace": fallback,
    }


def handle_sleep_plan(
    ctx: UIContext, query: Mapping[str, list[str]]
) -> dict[str, Any]:
    """GET /api/v1/sleep/plan — read-only dry-run sleep plan."""
    unknown = sorted(set(query) - {"max_batches"})
    if unknown:
        raise ValidationError(f"Unknown query parameter(s): {unknown}")

    cfg = ctx.get_config()
    max_batches: int | None = None
    if query.get("max_batches"):
        max_batches = _validate_positive_int_query(
            query,
            "max_batches",
            default=cfg.sleep.max_batches_per_call,
            max_val=500,
        )

    if not _is_initialized_profile(cfg):
        return {
            "ok": True,
            "initialized": False,
            "pending_events": 0,
            "estimated_tokens": 0,
            "total_batches": 0,
            "planned_batches": 0,
            "max_batches": max_batches or cfg.sleep.max_batches_per_call,
            "estimated_sleep_minutes": 0.0,
            "running_sleep_runs": 0,
        }

    plan = read_ui_sleep_plan_readonly(cfg.db_path, cfg, max_batches=max_batches)
    return {
        "ok": True,
        "initialized": True,
        **plan,
    }


def start_sleep_job(
    ctx: UIContext,
    *,
    max_batches: int | None = None,
    force_forgetting: bool = False,
    recompress_preset: str | None = None,
) -> dict[str, Any]:
    """Launch cancellable background SleepPipeline job in JobManager."""
    cfg = ctx.get_config()
    if not _is_initialized_profile(cfg):
        raise StorageError(
            "Profile is not initialized yet; initialize the profile before running sleep"
        )

    def _worker(ctrl: JobController) -> dict[str, Any]:
        run_cfg = ctx.get_config()
        client = ctx.llm_client_factory(run_cfg.archivist_llm)
        try:
            with SQLiteStore(run_cfg.data_dir, analyzer=ctx.analyzer) as store:
                snaps = GitSnapshotStore(run_cfg.snapshots_dir)
                pipeline = SleepPipeline(
                    config=run_cfg,
                    storage=store,
                    analyzer=ctx.analyzer,
                    llm_client=client,
                    snapshots=snaps,
                )
                series_report = pipeline.run_sleep(
                    max_batches=max_batches,
                    force_forgetting=force_forgetting,
                    recompress_preset=recompress_preset,
                    dry_run=False,
                    progress_callback=lambda data: ctrl.update_progress(**data),
                    should_stop=ctrl.is_cancel_requested,
                )
        finally:
            client.close()
            ctx.clear_diff_cache()

        return _serialize_sleep_series_report(series_report)

    return ctx.jobs.start_background(
        "sleep",
        _worker,
        cancellable=True,
        initial_progress={
            "stage": "starting",
            "phase": "preflight",
            "batch_index": 0,
            "batches_total": 0,
            "events_processed": 0,
            "events_remaining": 0,
            "percent": 0,
        },
        error_sanitizer=_make_job_error_sanitizer(ctx),
    )


def handle_sleep_start(ctx: UIContext, body: Any) -> dict[str, Any]:
    """POST /api/v1/sleep/start — start background SleepPipeline job (202 Accepted)."""
    if not isinstance(body, dict):
        raise ValidationError("Request body must be a JSON object")
    unknown = sorted(set(body) - _ALLOWED_SLEEP_START_KEYS)
    if unknown:
        raise ValidationError(f"Unknown field(s) in sleep start request: {unknown}")

    raw_mb = body.get("max_batches")
    max_batches: int | None = None
    if raw_mb is not None and raw_mb != "":
        if isinstance(raw_mb, bool) or not isinstance(raw_mb, int) or raw_mb < 1 or raw_mb > 500:
            raise ValidationError("max_batches must be an integer between 1 and 500")
        max_batches = raw_mb

    force_forgetting = body.get("force_forgetting", False)
    if not isinstance(force_forgetting, bool):
        raise ValidationError("force_forgetting must be a boolean")

    raw_preset = body.get("recompress_preset")
    recompress_preset: str | None = None
    if raw_preset is not None and raw_preset != "":
        if not isinstance(raw_preset, str) or raw_preset not in ALLOWED_COMPRESSION_PRESETS:
            raise ValidationError(
                f"Invalid recompress_preset {raw_preset!r}; "
                f"allowed: {sorted(ALLOWED_COMPRESSION_PRESETS)}"
            )
        recompress_preset = raw_preset

    job = start_sleep_job(
        ctx,
        max_batches=max_batches,
        force_forgetting=force_forgetting,
        recompress_preset=recompress_preset,
    )
    return {
        "ok": True,
        "job_id": job["job_id"],
        "job": job,
    }
