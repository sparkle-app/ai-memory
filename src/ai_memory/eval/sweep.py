"""1D parameter sensitivity sweeps saved strictly under `<suite_dir>/sweeps/`."""

from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_memory.config import MemoryConfig
from ai_memory.core.ports import TextAnalyzer
from ai_memory.errors import EntityNotFoundError, ValidationError
from ai_memory.eval.checkpoints import DEFAULT_FORGETTING_INTERVAL_TURNS
from ai_memory.eval.dataset import EvalDataset
from ai_memory.eval.paths import (
    atomic_write_json,
    collect_release_metadata,
    resolve_within,
    sanitize_config_snapshot,
    validate_eval_id,
)
from ai_memory.eval.runner import EvalProfile, _slugify, run_eval

# Allowlist of 1D sweep parameters -> (MemoryConfig section name, dataclass field name)
ALLOWED_SWEEP_PARAMS: dict[str, tuple[str, str]] = {
    "tau_gate": ("retrieval", "tau_gate"),
    "k_sat": ("retrieval", "k_sat"),
    "tail_cutoff_ratio": ("projection", "tail_cutoff_ratio"),
    "tau_pending": ("retrieval", "tau_pending"),
    "pending_k_sat": ("retrieval", "pending_k_sat"),
}


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _with_param_override(
    config: MemoryConfig, param_name: str, value: float
) -> MemoryConfig:
    section_name, field_name = ALLOWED_SWEEP_PARAMS[param_name]
    section_obj = getattr(config, section_name)
    updated_section = replace(section_obj, **{field_name: float(value)})
    return replace(config, **{section_name: updated_section})


def _extract_profile_point(
    prof: str,
    summary: dict[str, Any],
    case_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    buckets = summary.get("buckets") or {}
    rl = buckets.get("recall-long") or {}
    rs = buckets.get("recall-short") or {}
    rbs = buckets.get("recall-bs") or {}
    ab = buckets.get("absent") or {}

    recall_gates = [
        float(r["gate_score"])
        for r in case_rows
        if r.get("category") == "recall"
    ]
    non_hn_absent_gates = [
        float(r["gate_score"])
        for r in case_rows
        if r.get("category") == "absent"
        and r.get("absent_subtype") != "hard_negative"
    ]
    small_talk_gates = [
        float(r["gate_score"])
        for r in case_rows
        if r.get("category") == "absent"
        and r.get("absent_subtype") == "small_talk"
    ]
    nat_absent_gates = [
        float(r["gate_score"])
        for r in case_rows
        if r.get("category") == "absent"
        and r.get("absent_subtype") == "natural_absent"
    ]
    hn_gates = [
        float(r["gate_score"])
        for r in case_rows
        if r.get("category") == "absent"
        and r.get("absent_subtype") == "hard_negative"
    ]

    min_rec = round(min(recall_gates), 4) if recall_gates else None
    max_non_hn = round(max(non_hn_absent_gates), 4) if non_hn_absent_gates else None
    margin = (
        round(min_rec - max_non_hn, 4)
        if (min_rec is not None and max_non_hn is not None)
        else None
    )

    out: dict[str, Any] = {
        "profile": prof,
        "composite_score": summary.get("composite_score"),
        "absent_zero_inject": ab.get("zero_inject_rate"),
        "absent_soft_noise_count": ab.get("soft_noise_count"),
        "absent_false_inject_count": ab.get("false_inject_count"),
        "absent_mean_noise_tokens": ab.get("mean_noise_tokens"),
        "absent_by_subtype": ab.get("by_subtype") or {},
        "failure_counts": summary.get("failure_counts") or {},
        "min_recall_gate_score": min_rec,
        "max_non_hn_absent_gate_score": max_non_hn,
        "max_small_talk_gate_score": round(max(small_talk_gates), 4)
        if small_talk_gates
        else None,
        "max_natural_absent_gate_score": round(max(nat_absent_gates), 4)
        if nat_absent_gates
        else None,
        "hard_negative_gate_score": round(max(hn_gates), 4) if hn_gates else None,
        "margin": margin,
    }
    if rl:
        out["recall_long"] = {
            "count": rl.get("count"),
            "pass_prompt_rate": rl.get("pass_prompt_rate"),
            "pass_expandable_rate": rl.get("pass_expandable_rate"),
            "mean_delivery_score": rl.get("mean_delivery_score"),
            "mean_fact_coverage_direct": rl.get("mean_fact_coverage_direct"),
            "mean_snr": rl.get("mean_snr"),
            "mean_injected_tokens": rl.get("mean_injected_tokens"),
        }
    if rs:
        out["recall_short"] = {
            "count": rs.get("count"),
            "pass_prompt_rate": rs.get("pass_prompt_rate"),
            "mean_delivery_score": rs.get("mean_delivery_score"),
            "mean_fact_coverage_direct": rs.get("mean_fact_coverage_direct"),
            "mean_snr": rs.get("mean_snr"),
            "mean_injected_tokens": rs.get("mean_injected_tokens"),
        }
    if rbs:
        out["recall_bs"] = {
            "count": rbs.get("count"),
            "pass_prompt_rate": rbs.get("pass_prompt_rate"),
            "mean_delivery_score": rbs.get("mean_delivery_score"),
            "mean_fact_coverage_direct": rbs.get("mean_fact_coverage_direct"),
            "mean_snr": rbs.get("mean_snr"),
            "mean_injected_tokens": rbs.get("mean_injected_tokens"),
        }
    return out


def run_1d_sweep(
    *,
    suite_dir: Path,
    dataset: EvalDataset,
    config: MemoryConfig,
    analyzer: TextAnalyzer,
    param_name: str,
    values: Sequence[float],
    profile: EvalProfile = "all",
    cases_filter: Sequence[str] | None = None,
    include_external: bool = False,
    checkpoint_fp: str | None = None,
    seq_mode: str = "turns",
    forgetting_interval_turns: int = DEFAULT_FORGETTING_INTERVAL_TURNS,
    label: str = "",
    note: str = "",
    save_to_sweeps: bool = True,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run a strict 1D parameter sweep (`retrieval_only`, 0 LLM calls) without touching `runs/`."""
    if param_name not in ALLOWED_SWEEP_PARAMS:
        raise ValidationError(
            f"Unsupported sweep param {param_name!r}; allowed: {sorted(ALLOWED_SWEEP_PARAMS)}"
        )
    if not values:
        raise ValidationError("Sweep values must be non-empty")

    cleaned_values: list[float] = []
    point_configs: list[tuple[float, MemoryConfig]] = []
    for raw_v in values:
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            raise ValidationError(
                f"Sweep values must be finite numbers, got {raw_v!r}"
            )
        fv = float(raw_v)
        if not math.isfinite(fv):
            raise ValidationError(f"Sweep value must be finite, got {raw_v!r}")
        point_cfg = _with_param_override(config, param_name, fv)
        cleaned_values.append(fv)
        point_configs.append((fv, point_cfg))

    t0 = time.perf_counter()
    points: list[dict[str, Any]] = []
    used_checkpoint_fp: str | None = None
    sources_sha = ""
    parsed_sha = ""

    for idx, (val, point_cfg) in enumerate(point_configs, start=1):
        rep = run_eval(
            suite_dir=suite_dir,
            dataset=dataset,
            config=point_cfg,
            analyzer=analyzer,
            profile=profile,
            mode="retrieval_only",
            cases_filter=cases_filter,
            include_external=include_external,
            checkpoint_fp=checkpoint_fp,
            seq_mode=seq_mode,
            forgetting_interval_turns=forgetting_interval_turns,
            label=f"sweep-{param_name}-{val}",
            save_to_runs=False,
        )
        if used_checkpoint_fp is None:
            used_checkpoint_fp = rep.get("checkpoint_fingerprint")
            sources_sha = str(rep.get("sources_sha256") or "")
            parsed_sha = str(rep.get("parsed_messages_sha256") or "")

        prof_points: dict[str, Any] = {}
        for prof_name in rep.get("profiles", ()):
            psum = (rep.get("profile_summaries") or {}).get(prof_name) or {}
            prows = (rep.get("profile_results") or {}).get(prof_name) or []
            prof_points[prof_name] = _extract_profile_point(prof_name, psum, prows)

        points.append(
            {
                "value": val,
                "duration_sec": rep.get("duration_sec"),
                "profiles": prof_points,
            }
        )
        if progress_callback is not None:
            try:
                progress_callback(
                    {
                        "param_name": param_name,
                        "step": idx,
                        "total_steps": len(cleaned_values),
                        "value": val,
                    }
                )
            except Exception:
                pass

    release = collect_release_metadata()
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    slug_base = _slugify(label) if label else _slugify(param_name)
    sweep_id = f"{stamp}_{slug_base}" if slug_base else stamp
    validate_eval_id(sweep_id, field_name="sweep_id")

    section_name, field_name = ALLOWED_SWEEP_PARAMS[param_name]
    sweep_report: dict[str, Any] = {
        "schema_version": 1,
        "sweep_id": sweep_id,
        "created_at": _utc_now_iso(),
        "suite_id": dataset.suite_id,
        "dataset_version": dataset.dataset_version,
        "dataset_sha256": dataset.dataset_sha256,
        "sources_sha256": sources_sha,
        "parsed_messages_sha256": parsed_sha,
        "checkpoint_fingerprint": used_checkpoint_fp,
        "param_name": param_name,
        "config_section": section_name,
        "config_field": field_name,
        "values": cleaned_values,
        "label": label.strip(),
        "note": note.strip(),
        "duration_sec": round(time.perf_counter() - t0, 2),
        "release": release,
        "base_config_snapshot": sanitize_config_snapshot(config),
        "points": points,
    }

    if save_to_sweeps:
        sweeps_dir = suite_dir / "sweeps"
        sweeps_dir.mkdir(parents=True, exist_ok=True)
        sweep_path = resolve_within(
            sweeps_dir, f"{sweep_id}.json", field_name="sweep_file"
        )
        if sweep_path.exists():
            resolved = False
            for suffix in range(1, 100):
                cand_id = f"{sweep_id}_{suffix}"
                cand_path = resolve_within(
                    sweeps_dir, f"{cand_id}.json", field_name="sweep_file"
                )
                if not cand_path.exists():
                    sweep_id = cand_id
                    sweep_report["sweep_id"] = sweep_id
                    sweep_path = cand_path
                    resolved = True
                    break
            if not resolved:
                cand_id = f"{sweep_id}_{uuid.uuid4().hex[:6]}"
                sweep_id = validate_eval_id(cand_id, field_name="sweep_id")
                sweep_report["sweep_id"] = sweep_id
                sweep_path = resolve_within(
                    sweeps_dir, f"{sweep_id}.json", field_name="sweep_file"
                )
        atomic_write_json(sweep_path, sweep_report)
        sweep_report["sweep_path"] = str(sweep_path)
    else:
        sweep_report["sweep_path"] = None

    return sweep_report


def list_sweeps(suite_dir: Path) -> list[dict[str, Any]]:
    """List saved 1D sweep summaries under `<suite_dir>/sweeps/` newest-first."""
    sweeps_dir = suite_dir / "sweeps"
    if not sweeps_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(sweeps_dir.glob("*.json"), reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        out.append(
            {
                "sweep_id": data.get("sweep_id") or p.stem,
                "created_at": data.get("created_at"),
                "param_name": data.get("param_name"),
                "values": data.get("values") or [],
                "label": data.get("label") or "",
                "duration_sec": data.get("duration_sec"),
            }
        )
    return out


def load_sweep(suite_dir: Path, sweep_id: str) -> dict[str, Any]:
    """Load a saved 1D sweep JSON safely by validated `sweep_id`."""
    safe_id = validate_eval_id(sweep_id, field_name="sweep_id")
    path = resolve_within(
        suite_dir / "sweeps", f"{safe_id}.json", field_name="sweep_file"
    )
    if not path.is_file():
        raise EntityNotFoundError(f"Sweep report not found: {safe_id!r}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Malformed sweep JSON in {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"Malformed sweep JSON in {path.name}")
    return data
