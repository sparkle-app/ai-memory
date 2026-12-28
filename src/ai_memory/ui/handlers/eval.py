"""Step 3 API handlers: Personal Replay Benchmark tab (`/api/v1/eval/...`).

Strictly isolated from `my_profile` (`memory.db` is never opened for writing or mutated here).
Works even when `my_profile` is uninitialized (`initialized: false`), and lists all historical
`runs/`, `sweeps/`, and `checkpoints/` regardless of current `archivist_fingerprint`.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from ai_memory.config import MemoryConfig, is_loopback_base_url
from ai_memory.errors import (
    AIMemoryError,
    EntityNotFoundError,
    StorageError,
    ValidationError,
)
from ai_memory.eval.checkpoints import (
    DEFAULT_FORGETTING_INTERVAL_TURNS,
    build_checkpoints,
    compute_archivist_fingerprint,
)
from ai_memory.eval.dataset import load_dataset, validate_dataset_and_parse
from ai_memory.eval.paths import (
    list_suite_runs,
    list_suites,
    resolve_suite_dir,
    resolve_within,
    validate_eval_id,
)
from ai_memory.eval.runner import (
    ALLOWED_EVAL_MODES,
    ALLOWED_EVAL_PROFILES,
    read_checkpoint_node_detail,
    read_checkpoint_node_previews,
    run_eval,
)
from ai_memory.eval.scoring import compare_runs, enrich_legacy_solver_run
from ai_memory.eval.sweep import list_sweeps, load_sweep
from ai_memory.storage.sqlite_store import read_ui_runtime_settings_readonly
from ai_memory.ui.handlers.chat_sleep import _make_job_error_sanitizer
from ai_memory.ui.handlers.review import serialize_ui_node_detail
from ai_memory.ui.handlers.system import _is_initialized_profile
from ai_memory.ui.state import JobController, UIContext

_ALLOWED_RUN_BODY_KEYS: frozenset[str] = frozenset(
    {
        "profile",
        "mode",
        "checkpoint_fp",
        "cases",
        "include_external",
        "label",
        "note",
        "seq_mode",
        "forgetting_interval_turns",
    }
)

_ALLOWED_BUILD_CP_KEYS: frozenset[str] = frozenset(
    {
        "resume",
        "limit_batches",
        "limit_cases",
        "seq_mode",
        "forgetting_interval_turns",
        "include_external",
    }
)

# Small thread-safe cache for expected_archivist_fingerprint keyed by file stats & config snapshot.
_FP_CACHE_LOCK = threading.Lock()
_FP_CACHE: dict[tuple[Any, ...], str] = {}
_FP_CACHE_MAX = 64


def _single_query(query: Mapping[str, list[str]], key: str) -> str | None:
    vals = query.get(key)
    if not vals:
        return None
    if len(vals) > 1:
        raise ValidationError(f"Duplicate query parameter: {key!r}")
    return vals[0]


def _require_suite_dir(ctx: UIContext, suite_id: str) -> tuple[str, Path]:
    safe_suite = validate_eval_id(suite_id, field_name="suite_id")
    suite_dir = resolve_suite_dir(ctx.benchmarks_dir, safe_suite)
    if not (suite_dir / "dataset.json").is_file():
        raise EntityNotFoundError(
            f"Eval suite not found: {safe_suite!r} in {ctx.benchmarks_dir}"
        )
    return safe_suite, suite_dir


def _file_stat_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _archivist_cfg_sig(cfg: MemoryConfig) -> str:
    payload = {
        "archivist_llm": {
            "model": cfg.archivist_llm.model,
            "structured_mode": cfg.archivist_llm.structured_mode,
            "temperature": cfg.archivist_llm.temperature,
            "max_tokens": cfg.archivist_llm.max_tokens,
            "reasoning_effort": cfg.archivist_llm.reasoning_effort,
        },
        "sleep": asdict(cfg.sleep),
        "compression": asdict(cfg.compression),
        "forgetting": asdict(cfg.forgetting),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _compute_expected_fp_cached(suite_dir: Path, cfg: MemoryConfig) -> str | None:
    """Compute default expected_archivist_fingerprint for a suite with stat-based caching."""
    ds_path = suite_dir / "dataset.json"
    ds_sig = _file_stat_sig(ds_path)
    if ds_sig is None:
        return None
    try:
        ds = load_dataset(suite_dir)
    except (AIMemoryError, OSError, json.JSONDecodeError):
        return None

    src_sigs: list[tuple[str, tuple[int, int] | None]] = []
    for src in ds.sources_ordered:
        try:
            sp = resolve_within(suite_dir, src.path, field_name="source_path")
            src_sigs.append((src.id, _file_stat_sig(sp)))
        except ValidationError:
            return None

    cache_key = (
        str(suite_dir.resolve()),
        ds_sig,
        tuple(src_sigs),
        _archivist_cfg_sig(cfg),
    )
    with _FP_CACHE_LOCK:
        cached = _FP_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        corpus, _ = validate_dataset_and_parse(suite_dir, ds)
        fp = compute_archivist_fingerprint(
            dataset=ds,
            corpus=corpus,
            config=cfg,
            seq_mode="turns",
            forgetting_interval_turns=DEFAULT_FORGETTING_INTERVAL_TURNS,
            include_external=False,
        )
    except (AIMemoryError, OSError):
        return None

    with _FP_CACHE_LOCK:
        if len(_FP_CACHE) >= _FP_CACHE_MAX:
            _FP_CACHE.clear()
        _FP_CACHE[cache_key] = fp
    return fp


def _llm_status_payload(ctx: UIContext, cfg: MemoryConfig) -> dict[str, Any]:
    """Return non-secret LLM endpoint summaries for UI popover display (strictly NO api_key)."""
    solver = cfg.solver_llm
    arch = cfg.archivist_llm
    return {
        "config_exists": ctx.config_path.is_file(),
        "solver": {
            "base_url": solver.base_url,
            "model": solver.model,
            "is_loopback": is_loopback_base_url(solver.base_url),
            "configured": bool(solver.base_url.strip() and solver.model.strip()),
        },
        "archivist": {
            "base_url": arch.base_url,
            "model": arch.model,
            "is_loopback": is_loopback_base_url(arch.base_url),
            "configured": bool(arch.base_url.strip() and arch.model.strip()),
        },
    }


def _safe_profile_initialized(cfg: MemoryConfig) -> bool:
    try:
        return _is_initialized_profile(cfg)
    except StorageError:
        return False


def _with_profile_runtime_settings(cfg: MemoryConfig) -> MemoryConfig:
    """Merge read-only `kv_state` runtime projection settings from initialized `my_profile`."""
    if not _safe_profile_initialized(cfg):
        return cfg
    try:
        settings, _overrides = read_ui_runtime_settings_readonly(cfg.db_path, cfg)
    except AIMemoryError:
        return cfg
    return replace(
        cfg,
        projection=replace(
            cfg.projection,
            max_history_tokens=settings.max_history_tokens,
            max_l0_tokens=settings.max_l0_tokens,
            total_dynamic_token_budget=settings.total_dynamic_token_budget,
            max_pending_fallback_tokens=settings.max_pending_fallback_tokens,
            projection_mode=settings.projection_mode,
        ),
    )


def _load_run_json(suite_dir: Path, run_id: str, *, field_name: str = "run_id") -> dict[str, Any]:
    safe_run = validate_eval_id(run_id, field_name=field_name)
    run_path = resolve_within(
        suite_dir / "runs", f"{safe_run}.json", field_name="run_file"
    )
    if not run_path.is_file():
        raise EntityNotFoundError(f"Eval run not found: {safe_run!r}")
    try:
        raw = json.loads(run_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Malformed eval run JSON {run_path.name}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValidationError(f"Malformed eval run JSON {run_path.name}: expected object")
    return raw


def _validate_optional_int(
    body: Mapping[str, Any],
    key: str,
    *,
    default: int | None,
    min_val: int,
    max_val: int,
) -> int | None:
    if key not in body or body[key] is None or body[key] == "":
        return default
    val = body[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValidationError(
            f"{key} must be an integer between {min_val} and {max_val}"
        )
    if val < min_val or val > max_val:
        raise ValidationError(
            f"{key} must be between {min_val} and {max_val}, got {val}"
        )
    return val


def _validate_bool(body: Mapping[str, Any], key: str, *, default: bool) -> bool:
    if key not in body or body[key] is None:
        return default
    val = body[key]
    if not isinstance(val, bool):
        raise ValidationError(f"{key} must be a boolean")
    return val


def _validate_optional_str(
    body: Mapping[str, Any], key: str, *, max_len: int
) -> str:
    val = body.get(key)
    if val is None:
        return ""
    if not isinstance(val, str):
        raise ValidationError(f"{key} must be a string")
    cleaned = val.strip()
    if len(cleaned) > max_len:
        raise ValidationError(f"{key} exceeds maximum length ({max_len})")
    return cleaned


# ---------------------------------------------------------------------------
# Read-only GET endpoints
# ---------------------------------------------------------------------------


def handle_eval_suites_list(ctx: UIContext) -> dict[str, Any]:
    """GET /api/v1/eval/suites — list all local benchmark suites & checkpoints."""
    cfg = ctx.get_config()
    raw_suites = list_suites(ctx.benchmarks_dir)
    enriched: list[dict[str, Any]] = []
    for s in raw_suites:
        suite_dir = resolve_suite_dir(ctx.benchmarks_dir, s["suite_id"])
        expected_fp = _compute_expected_fp_cached(suite_dir, cfg)
        cps: list[dict[str, Any]] = []
        for cp in s.get("checkpoints") or []:
            cp_item = dict(cp)
            cp_item["matches_current_config"] = bool(
                expected_fp is not None and cp.get("fingerprint") == expected_fp
            )
            cps.append(cp_item)
        # Order checkpoints: matching current config first, then complete, then newest updated_at
        cps.sort(
            key=lambda item: (
                1 if item["matches_current_config"] else 0,
                1 if item.get("complete") else 0,
                str(item.get("updated_at") or ""),
                str(item.get("fingerprint") or ""),
            ),
            reverse=True,
        )
        suite_item = dict(s)
        suite_item["expected_archivist_fingerprint"] = expected_fp
        suite_item["checkpoints"] = cps
        enriched.append(suite_item)

    return {
        "ok": True,
        "benchmarks_dir": str(ctx.benchmarks_dir),
        "profile_initialized": _safe_profile_initialized(cfg),
        "llm_status": _llm_status_payload(ctx, cfg),
        "suites": enriched,
    }


def handle_eval_runs_list(ctx: UIContext, suite_id: str) -> dict[str, Any]:
    """GET /api/v1/eval/suites/{suite}/runs — list all saved runs newest-first."""
    safe_suite, suite_dir = _require_suite_dir(ctx, suite_id)
    runs = list_suite_runs(suite_dir)
    ds = None
    ds_loaded = False
    for r in runs:
        if r.get("mode") != "retrieval_and_solver":
            continue
        psums = r.get("profile_summaries")
        if not isinstance(psums, dict):
            continue
        needs_enrich = any(
            isinstance(ps, dict) and not isinstance(ps.get("solver_summary"), dict)
            for ps in psums.values()
        )
        if not needs_enrich:
            continue
        if not ds_loaded:
            ds_loaded = True
            try:
                ds = load_dataset(suite_dir)
            except (AIMemoryError, OSError):
                ds = None
        try:
            full_doc = _load_run_json(suite_dir, str(r["run_id"]))
            enriched = enrich_legacy_solver_run(
                full_doc, ds, ctx.analyzer, suite_dir=suite_dir
            )
            r["profile_summaries"] = enriched.get("profile_summaries") or psums
        except (AIMemoryError, OSError):
            continue
    return {
        "ok": True,
        "suite_id": safe_suite,
        "runs": runs,
    }


def _extract_retrieval_thresholds(run_data: Mapping[str, Any]) -> dict[str, float]:
    cfg_snap = run_data.get("config_snapshot")
    rcfg = cfg_snap.get("retrieval") if isinstance(cfg_snap, Mapping) else None
    if not isinstance(rcfg, Mapping):
        rcfg = {}

    def _safe_float(key: str, default: float) -> float:
        val = rcfg.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return round(float(val), 4)
        return default

    return {
        "tau_gate": _safe_float("tau_gate", 0.45),
        "seed_min_score": _safe_float("seed_min_score", 0.35),
        "tau_pending": _safe_float("tau_pending", 0.48),
    }


def handle_eval_run_get(ctx: UIContext, suite_id: str, run_id: str) -> dict[str, Any]:
    """GET /api/v1/eval/suites/{suite}/runs/{run_id} — full report + dataset evidence_refs."""
    safe_suite, suite_dir = _require_suite_dir(ctx, suite_id)
    run_data = _load_run_json(suite_dir, run_id)

    evidence_refs_by_case: dict[str, list[dict[str, Any]]] = {}
    ds = None
    try:
        ds = load_dataset(suite_dir)
        for case in ds.cases:
            evidence_refs_by_case[case.case_id] = [
                {
                    "source_id": ev.source_id,
                    "msg_index": ev.msg_index,
                    "role": ev.role,
                    "quote": ev.quote,
                }
                for ev in case.evidence_refs
            ]
    except (AIMemoryError, OSError):
        pass

    if run_data.get("mode") == "retrieval_and_solver":
        run_data = enrich_legacy_solver_run(
            run_data, ds, ctx.analyzer, suite_dir=suite_dir
        )

    return {
        "ok": True,
        "suite_id": safe_suite,
        "run": run_data,
        "retrieval_thresholds": _extract_retrieval_thresholds(run_data),
        "evidence_refs_by_case": evidence_refs_by_case,
    }


def handle_eval_compare(
    ctx: UIContext, suite_id: str, query: Mapping[str, list[str]]
) -> dict[str, Any]:
    """GET /api/v1/eval/suites/{suite}/compare?base={a}&target={b} — deterministic A/B diff."""
    unknown = sorted(set(query) - {"base", "target"})
    if unknown:
        raise ValidationError(f"Unknown query parameter(s): {unknown}")
    base_raw = _single_query(query, "base")
    target_raw = _single_query(query, "target")
    if not base_raw or not target_raw:
        raise ValidationError("Query parameters 'base' and 'target' are required")

    safe_suite, suite_dir = _require_suite_dir(ctx, suite_id)
    base_run = _load_run_json(suite_dir, base_raw, field_name="base")
    target_run = _load_run_json(suite_dir, target_raw, field_name="target")

    diff = compare_runs(base_run, target_run)
    base_fp = base_run.get("checkpoint_fingerprint")
    target_fp = target_run.get("checkpoint_fingerprint")
    warnings = list(diff.get("warnings") or [])
    if base_fp and target_fp and base_fp != target_fp:
        warnings.append(
            f"Checkpoint fingerprint differs between base ({base_fp[:12]}) and target ({target_fp[:12]})."
        )
    diff["warnings"] = warnings
    diff["base_checkpoint_fingerprint"] = base_fp
    diff["target_checkpoint_fingerprint"] = target_fp

    return {
        "ok": True,
        "suite_id": safe_suite,
        "compare": diff,
    }


def handle_eval_sweeps_list(ctx: UIContext, suite_id: str) -> dict[str, Any]:
    """GET /api/v1/eval/suites/{suite}/sweeps — list all 1D parameter sweeps newest-first."""
    safe_suite, suite_dir = _require_suite_dir(ctx, suite_id)
    sweeps = list_sweeps(suite_dir)
    return {
        "ok": True,
        "suite_id": safe_suite,
        "sweeps": sweeps,
    }


def handle_eval_sweep_get(
    ctx: UIContext, suite_id: str, sweep_id: str
) -> dict[str, Any]:
    """GET /api/v1/eval/suites/{suite}/sweeps/{sweep_id} — full 1D sweep report."""
    safe_suite, suite_dir = _require_suite_dir(ctx, suite_id)
    sweep = load_sweep(suite_dir, sweep_id)
    return {
        "ok": True,
        "suite_id": safe_suite,
        "sweep": sweep,
    }


def handle_eval_checkpoint_node_get(
    ctx: UIContext,
    suite_id: str,
    fingerprint: str,
    case_id: str,
    node_id: str,
) -> dict[str, Any]:
    """GET /api/v1/eval/suites/{suite}/checkpoints/{fp}/{case_id}/nodes/{node_id} — read-only node card."""
    safe_suite, suite_dir = _require_suite_dir(ctx, suite_id)
    safe_fp = validate_eval_id(fingerprint, field_name="fingerprint")
    safe_case = validate_eval_id(case_id, field_name="case_id")
    safe_node = validate_eval_id(node_id, field_name="node_id")

    detail = read_checkpoint_node_detail(
        suite_dir,
        fingerprint=safe_fp,
        case_id=safe_case,
        node_id=safe_node,
    )
    cfg = ctx.get_config()
    payload = serialize_ui_node_detail(
        detail,
        read_only=True,
        retrieval_cfg=cfg.retrieval,
        forgetting_cfg=cfg.forgetting,
    )
    payload["suite_id"] = safe_suite
    payload["checkpoint_fingerprint"] = safe_fp
    payload["case_id"] = safe_case
    return payload


def handle_eval_checkpoint_previews_get(
    ctx: UIContext,
    suite_id: str,
    fingerprint: str,
    case_id: str,
    query: Mapping[str, list[str]],
) -> dict[str, Any]:
    """GET /api/v1/eval/suites/{suite}/checkpoints/{fp}/{case_id}/previews?ids=n_1,n_2 — lazy batch titles/previews."""
    unknown = sorted(set(query) - {"ids"})
    if unknown:
        raise ValidationError(f"Unknown query parameter(s): {unknown}")
    raw_ids = _single_query(query, "ids")
    if raw_ids is None or not raw_ids.strip():
        raise ValidationError("Query parameter 'ids' is required (comma-separated node_ids)")

    node_ids = [tok.strip() for tok in raw_ids.split(",") if tok.strip()]
    if not node_ids:
        raise ValidationError("Query parameter 'ids' must contain at least one node_id")

    safe_suite, suite_dir = _require_suite_dir(ctx, suite_id)
    safe_fp = validate_eval_id(fingerprint, field_name="fingerprint")
    safe_case = validate_eval_id(case_id, field_name="case_id")

    previews = read_checkpoint_node_previews(
        suite_dir,
        fingerprint=safe_fp,
        case_id=safe_case,
        node_ids=node_ids,
    )
    return {
        "ok": True,
        "suite_id": safe_suite,
        "checkpoint_fingerprint": safe_fp,
        "case_id": safe_case,
        "previews": previews,
    }


# ---------------------------------------------------------------------------
# Background POST endpoints (202 Accepted, cancellable)
# ---------------------------------------------------------------------------


def handle_eval_run_start(
    ctx: UIContext, suite_id: str, body: Any
) -> dict[str, Any]:
    """POST /api/v1/eval/suites/{suite}/run — enqueue cancellable `eval_run` job (202)."""
    if not isinstance(body, dict):
        raise ValidationError("Request body must be a JSON object")
    unknown = sorted(set(body) - _ALLOWED_RUN_BODY_KEYS)
    if unknown:
        raise ValidationError(f"Unknown field(s) in eval run request: {unknown}")

    safe_suite, suite_dir = _require_suite_dir(ctx, suite_id)
    dataset = load_dataset(suite_dir)

    raw_profile = body.get("profile", "all")
    if not isinstance(raw_profile, str) or raw_profile not in ALLOWED_EVAL_PROFILES:
        raise ValidationError(
            f"Unsupported profile {raw_profile!r}; allowed: {sorted(ALLOWED_EVAL_PROFILES)}"
        )

    raw_mode = body.get("mode", "retrieval_only")
    if not isinstance(raw_mode, str) or raw_mode not in ALLOWED_EVAL_MODES:
        raise ValidationError(
            f"Unsupported mode {raw_mode!r}; allowed: {sorted(ALLOWED_EVAL_MODES)}"
        )

    raw_cp = body.get("checkpoint_fp")
    checkpoint_fp: str | None = None
    if raw_cp is not None and raw_cp != "":
        checkpoint_fp = validate_eval_id(raw_cp, field_name="checkpoint_fp")

    raw_cases = body.get("cases")
    cases_filter: list[str] | None = None
    if raw_cases is not None:
        if not isinstance(raw_cases, list) or not raw_cases:
            raise ValidationError("cases must be a non-empty list of case_ids or null")
        cases_filter = [
            validate_eval_id(c, field_name="case_id") for c in raw_cases
        ]
        known_ids = {c.case_id for c in dataset.cases}
        bad_ids = sorted(set(cases_filter) - known_ids)
        if bad_ids:
            raise ValidationError(f"Unknown case_id(s): {bad_ids}")

    include_external = _validate_bool(body, "include_external", default=False)
    label = _validate_optional_str(body, "label", max_len=64)
    note = _validate_optional_str(body, "note", max_len=500)

    seq_mode = body.get("seq_mode", "turns")
    if seq_mode not in ("turns", "session"):
        raise ValidationError(f"Unsupported seq_mode: {seq_mode!r}")

    forgetting_interval = _validate_optional_int(
        body,
        "forgetting_interval_turns",
        default=DEFAULT_FORGETTING_INTERVAL_TURNS,
        min_val=1,
        max_val=10_000,
    )
    assert forgetting_interval is not None

    cfg = ctx.get_config()
    if raw_mode == "retrieval_and_solver":
        if not (cfg.solver_llm.base_url.strip() and cfg.solver_llm.model.strip()):
            raise ValidationError(
                "Solver LLM base_url and model must be configured before running retrieval_and_solver"
            )

    # Fast pre-check when caller explicitly chose checkpoint_fp on a post-sleep profile
    if checkpoint_fp is not None and raw_profile != "blind_spot_pending":
        cp_dir = resolve_within(
            suite_dir, Path("checkpoints") / checkpoint_fp, field_name="checkpoint_dir"
        )
        man_path = cp_dir / "manifest.json"
        if not man_path.is_file():
            raise ValidationError(
                f"Checkpoints not found for fingerprint {checkpoint_fp!r}"
            )
        try:
            man = json.loads(man_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValidationError(f"Invalid checkpoint manifest: {exc}") from exc
        if not isinstance(man, dict) or not man.get("complete"):
            raise ValidationError(
                f"Checkpoints for fingerprint {checkpoint_fp!r} are incomplete"
            )
        if cases_filter is not None:
            wanted_set = set(cases_filter)
            needed_cases = [c for c in dataset.cases if c.case_id in wanted_set]
        else:
            needed_cases = [
                c
                for c in dataset.cases
                if c.category != "external" or include_external
            ]
        missing_cases = [
            c
            for c in needed_cases
            if not resolve_within(
                cp_dir, f"cp_{c.case_id}.db", field_name="checkpoint_file"
            ).is_file()
        ]
        if missing_cases:
            sample = ", ".join(c.case_id for c in missing_cases[:5])
            extra = (
                f" (+{len(missing_cases) - 5} more)"
                if len(missing_cases) > 5
                else ""
            )
            has_missing_ext = any(c.category == "external" for c in missing_cases)
            hint = (
                "Rebuild checkpoints with include_external=true or disable external cases."
                if has_missing_ext
                else "Rebuild checkpoints for this fingerprint."
            )
            raise ValidationError(
                f"Checkpoint {checkpoint_fp[:12]} is missing file(s) for case(s): {sample}{extra}. {hint}"
            )

    def _worker(ctrl: JobController) -> dict[str, Any]:
        run_cfg = _with_profile_runtime_settings(ctx.get_config())
        solver = (
            ctx.llm_client_factory(run_cfg.solver_llm)
            if raw_mode == "retrieval_and_solver"
            else None
        )
        try:
            rep = run_eval(
                suite_dir=suite_dir,
                dataset=dataset,
                config=run_cfg,
                analyzer=ctx.analyzer,
                profile=raw_profile,  # type: ignore[arg-type]
                mode=raw_mode,  # type: ignore[arg-type]
                solver_llm=solver,
                cases_filter=cases_filter,
                include_external=include_external,
                checkpoint_fp=checkpoint_fp,
                seq_mode=seq_mode,
                forgetting_interval_turns=forgetting_interval,
                label=label,
                note=note,
                save_to_runs=True,
                progress_callback=lambda d: ctrl.update_progress(**d),
                should_stop=ctrl.is_cancel_requested,
            )
        finally:
            if solver is not None:
                solver.close()

        cancelled = bool(rep.get("cancelled"))
        return {
            "suite_id": safe_suite,
            "run_id": None if cancelled else rep.get("run_id"),
            "mode": rep.get("mode"),
            "profiles": list(rep.get("profiles") or []),
            "checkpoint_fingerprint": rep.get("checkpoint_fingerprint"),
            "duration_sec": rep.get("duration_sec"),
            "cancelled": cancelled,
            "stopped_early": cancelled,
            "profile_summaries": rep.get("profile_summaries") or {},
        }

    job = ctx.jobs.start_background(
        "eval_run",
        _worker,
        cancellable=True,
        initial_progress={
            "stage": "starting",
            "suite_id": safe_suite,
            "profile": raw_profile,
            "mode": raw_mode,
            "cases_done": 0,
            "cases_total": 0,
            "percent": 0,
        },
        error_sanitizer=_make_job_error_sanitizer(ctx),
    )
    return {
        "ok": True,
        "job_id": job["job_id"],
        "job": job,
    }


def handle_eval_checkpoints_build_start(
    ctx: UIContext, suite_id: str, body: Any
) -> dict[str, Any]:
    """POST /api/v1/eval/suites/{suite}/checkpoints/build — enqueue `eval_build_checkpoints` (202)."""
    if not isinstance(body, dict):
        raise ValidationError("Request body must be a JSON object")
    unknown = sorted(set(body) - _ALLOWED_BUILD_CP_KEYS)
    if unknown:
        raise ValidationError(
            f"Unknown field(s) in build checkpoints request: {unknown}"
        )

    safe_suite, suite_dir = _require_suite_dir(ctx, suite_id)
    dataset = load_dataset(suite_dir)

    resume = _validate_bool(body, "resume", default=True)
    limit_batches = _validate_optional_int(
        body, "limit_batches", default=None, min_val=1, max_val=10_000
    )
    limit_cases = _validate_optional_int(
        body, "limit_cases", default=None, min_val=1, max_val=1_000
    )
    seq_mode = body.get("seq_mode", "turns")
    if seq_mode not in ("turns", "session"):
        raise ValidationError(f"Unsupported seq_mode: {seq_mode!r}")
    forgetting_interval = _validate_optional_int(
        body,
        "forgetting_interval_turns",
        default=DEFAULT_FORGETTING_INTERVAL_TURNS,
        min_val=1,
        max_val=10_000,
    )
    assert forgetting_interval is not None
    include_external = _validate_bool(body, "include_external", default=False)

    cfg = ctx.get_config()
    if not (cfg.archivist_llm.base_url.strip() and cfg.archivist_llm.model.strip()):
        raise ValidationError(
            "Archivist LLM base_url and model must be configured before building checkpoints"
        )

    def _worker(ctrl: JobController) -> dict[str, Any]:
        run_cfg = ctx.get_config()
        archivist = ctx.llm_client_factory(run_cfg.archivist_llm)
        try:
            rep = build_checkpoints(
                suite_dir=suite_dir,
                dataset=dataset,
                config=run_cfg,
                analyzer=ctx.analyzer,
                archivist_llm=archivist,
                seq_mode=seq_mode,
                forgetting_interval_turns=forgetting_interval,
                include_external=include_external,
                resume=resume,
                limit_batches=limit_batches,
                limit_cases=limit_cases,
                progress_callback=lambda d: ctrl.update_progress(**d),
                should_stop=ctrl.is_cancel_requested,
            )
        finally:
            archivist.close()

        stopped_reason = str(rep.get("stopped_reason") or "")
        if stopped_reason.startswith("sleep_batch_failed_at_"):
            raise StorageError(f"Checkpoint build failed: {stopped_reason}")

        out = dict(rep)
        out["stopped_early"] = stopped_reason == "stopped_by_user"
        return out

    job = ctx.jobs.start_background(
        "eval_build_checkpoints",
        _worker,
        cancellable=True,
        initial_progress={
            "stage": "starting",
            "suite_id": safe_suite,
            "phase": "preflight",
            "cases_done": 0,
            "cases_total": 0,
            "batches_done": 0,
            "batches_total": 0,
            "percent": 0,
        },
        error_sanitizer=_make_job_error_sanitizer(ctx),
    )
    return {
        "ok": True,
        "job_id": job["job_id"],
        "job": job,
    }
