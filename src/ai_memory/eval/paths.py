"""Safe path resolution, ID validation, Git release metadata, and secret hygiene for eval."""

from __future__ import annotations

import json
import os
import re
import subprocess
import uuid
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import ai_memory
from ai_memory.config import MemoryConfig
from ai_memory.errors import ValidationError

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_eval_id(value: Any, *, field_name: str = "id") -> str:
    """Validate suite_id / run_id / case_id / fingerprint against strict allowlist."""
    if not isinstance(value, str) or not value:
        raise ValidationError(f"{field_name} must be a non-empty string")
    if ".." in value or value in (".", ".."):
        raise ValidationError(f"{field_name} contains forbidden relative path segment: {value!r}")
    if not _SAFE_ID_RE.fullmatch(value):
        raise ValidationError(
            f"Invalid {field_name} {value!r}; expected ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$"
        )
    return value


def get_default_benchmarks_dir() -> Path:
    """Return isolated local benchmarks root outside Git repo and cloud sync folders."""
    env_override = os.environ.get("AI_MEMORY_BENCHMARKS_DIR", "").strip()
    if env_override:
        return Path(env_override).expanduser()
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
        return base / "ai-memory" / "benchmarks"
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data) if xdg_data else (Path.home() / ".local" / "share")
    return base / "ai-memory" / "benchmarks"


def resolve_within(
    root: Path,
    relative_path: str | Path,
    *,
    field_name: str = "path",
) -> Path:
    """Resolve `relative_path` strictly inside `root` (blocks traversal & absolute paths)."""
    rel = Path(relative_path)
    if rel.is_absolute() or rel.drive:
        raise ValidationError(f"{field_name} must be relative to {root}: {relative_path!r}")
    if any(part in ("..", "") for part in rel.parts):
        raise ValidationError(f"{field_name} contains forbidden segment: {relative_path!r}")
    root_resolved = root.resolve()
    target_resolved = (root_resolved / rel).resolve()
    if not target_resolved.is_relative_to(root_resolved):
        raise ValidationError(f"{field_name} escapes allowed root directory: {relative_path!r}")
    return target_resolved


def resolve_suite_dir(benchmarks_dir: Path, suite_id: str) -> Path:
    """Safely resolve `<benchmarks_dir>/<suite_id>`."""
    safe_id = validate_eval_id(suite_id, field_name="suite_id")
    return resolve_within(benchmarks_dir, safe_id, field_name="suite_id")


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically write UTF-8 JSON file using temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text file using temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def sanitize_error_message(message: str, secrets: Sequence[str] = ()) -> str:
    """Redact any non-empty secret strings (len >= 4) before persisting logs or reports."""
    out = str(message)
    for secret in secrets:
        if isinstance(secret, str) and len(secret) >= 4 and secret in out:
            out = out.replace(secret, "***REDACTED***")
    return out


def sanitize_config_snapshot(cfg: MemoryConfig) -> dict[str, Any]:
    """Export non-secret config parameters for versioned run reports (strictly NO api_key)."""
    solver = asdict(cfg.solver_llm)
    archivist = asdict(cfg.archivist_llm)
    solver.pop("api_key", None)
    archivist.pop("api_key", None)
    return {
        "solver_llm": solver,
        "archivist_llm": archivist,
        "sleep": asdict(cfg.sleep),
        "compression": asdict(cfg.compression),
        "projection": asdict(cfg.projection),
        "retrieval": asdict(cfg.retrieval),
        "forgetting": asdict(cfg.forgetting),
    }


def _run_git_ro(repo_dir: Path, args: Sequence[str]) -> tuple[int, str]:
    git_bin = "git.exe" if os.name == "nt" else "git"
    try:
        proc = subprocess.run(
            [git_bin, *args],
            cwd=str(repo_dir),
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        return proc.returncode, proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return 1, ""


def collect_release_metadata(repo_dir: Path | None = None) -> dict[str, Any]:
    """Collect app_version + Git release metadata for GitHub-release-synchronized runs."""
    app_version = str(getattr(ai_memory, "__version__", "0.0.0"))
    root = repo_dir if repo_dir is not None else Path(__file__).resolve().parents[3]

    rc_sha, full_sha = _run_git_ro(root, ["rev-parse", "HEAD"])
    if rc_sha != 0 or not full_sha:
        return {
            "app_version": app_version,
            "git_tag": None,
            "git_exact_tag": None,
            "git_branch": None,
            "git_commit": None,
            "git_short_commit": None,
            "git_dirty": False,
            "release_key": f"v{app_version}",
        }

    short_sha = full_sha[:7]
    rc_br, branch = _run_git_ro(root, ["rev-parse", "--abbrev-ref", "HEAD"])
    rc_st, status_out = _run_git_ro(root, ["status", "--porcelain"])
    git_dirty = (rc_st == 0) and bool(status_out.strip())

    rc_exact, exact_tag = _run_git_ro(root, ["describe", "--tags", "--exact-match"])
    exact_tag_val = exact_tag if (rc_exact == 0 and exact_tag) else None

    rc_desc, desc_tag = _run_git_ro(root, ["describe", "--tags", "--always", "--dirty"])
    git_tag_val = desc_tag if (rc_desc == 0 and desc_tag) else short_sha

    if exact_tag_val and not git_dirty:
        release_key = exact_tag_val
    else:
        dirty_suffix = "-dirty" if git_dirty else ""
        release_key = f"v{app_version}-dev+{short_sha}{dirty_suffix}"

    return {
        "app_version": app_version,
        "git_tag": git_tag_val,
        "git_exact_tag": exact_tag_val,
        "git_branch": branch if (rc_br == 0 and branch) else None,
        "git_commit": full_sha,
        "git_short_commit": short_sha,
        "git_dirty": git_dirty,
        "release_key": release_key,
    }


def list_suites(benchmarks_dir: Path) -> list[dict[str, Any]]:
    """List valid benchmark suites inside `benchmarks_dir` with checkpoint & run counts."""
    if not benchmarks_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for entry in sorted(benchmarks_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir():
            continue
        try:
            suite_id = validate_eval_id(entry.name, field_name="suite_id")
        except ValidationError:
            continue
        ds_path = entry / "dataset.json"
        if not ds_path.is_file():
            continue
        try:
            raw = json.loads(ds_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict):
            continue

        cases = raw.get("cases") if isinstance(raw.get("cases"), list) else []
        cat_counts: dict[str, int] = {"recall": 0, "external": 0, "absent": 0}
        for c in cases:
            if isinstance(c, dict):
                cat = str(c.get("category", ""))
                if cat in cat_counts:
                    cat_counts[cat] += 1

        cp_dir = entry / "checkpoints"
        checkpoints: list[dict[str, Any]] = []
        if cp_dir.is_dir():
            for fp_dir in sorted(cp_dir.iterdir(), key=lambda p: p.name):
                man_path = fp_dir / "manifest.json"
                if fp_dir.is_dir() and man_path.is_file():
                    try:
                        fp_name = validate_eval_id(
                            fp_dir.name, field_name="fingerprint"
                        )
                        man = json.loads(man_path.read_text(encoding="utf-8"))
                        if not isinstance(man, dict):
                            continue
                        completed_raw = man.get("completed_cases")
                        completed_cases = (
                            completed_raw if isinstance(completed_raw, list) else []
                        )
                        cases_total_raw = man.get("cases_total", 0)
                        batches_done_raw = man.get("batches_done", 0)
                        batches_total_raw = man.get("batches_total", 0)
                        rel_obj = man.get("release")
                        rel_key = (
                            rel_obj.get("release_key")
                            if isinstance(rel_obj, dict)
                            else man.get("release_key")
                        )
                        checkpoints.append(
                            {
                                "fingerprint": fp_name,
                                "complete": bool(man.get("complete", False)),
                                "cases_done": len(completed_cases),
                                "cases_total": int(cases_total_raw or 0),
                                "batches_done": int(batches_done_raw or 0),
                                "batches_total": int(batches_total_raw or 0),
                                "archivist_model": man.get("archivist_model"),
                                "seq_mode": man.get("seq_mode"),
                                "forgetting_interval_turns": man.get(
                                    "forgetting_interval_turns"
                                ),
                                "include_external": bool(
                                    man.get("include_external", False)
                                ),
                                "release_key": rel_key,
                                "stopped_reason": man.get("stopped_reason"),
                                "created_at": man.get("created_at"),
                                "updated_at": man.get("updated_at"),
                            }
                        )
                    except (OSError, json.JSONDecodeError, TypeError, ValueError, ValidationError):
                        continue

        runs_dir = entry / "runs"
        runs_count = (
            sum(1 for f in runs_dir.iterdir() if f.is_file() and f.suffix == ".json")
            if runs_dir.is_dir()
            else 0
        )

        sweeps_dir = entry / "sweeps"
        sweeps_count = (
            sum(1 for f in sweeps_dir.iterdir() if f.is_file() and f.suffix == ".json")
            if sweeps_dir.is_dir()
            else 0
        )

        out.append(
            {
                "suite_id": suite_id,
                "dataset_version": str(raw.get("dataset_version", "v1")),
                "cases_total": len(cases),
                "category_counts": cat_counts,
                "checkpoints": checkpoints,
                "runs_count": runs_count,
                "sweeps_count": sweeps_count,
                "has_pending_cache": (entry / "pending_cache").is_dir()
                and any((entry / "pending_cache").iterdir()),
            }
        )
    return out


def list_suite_runs(suite_dir: Path) -> list[dict[str, Any]]:
    """List saved versioned run summaries inside `<suite_dir>/runs/` newest-first."""
    runs_dir = suite_dir / "runs"
    if not runs_dir.is_dir():
        return []
    summaries: list[dict[str, Any]] = []
    for f in sorted(runs_dir.iterdir(), key=lambda p: p.name, reverse=True):
        if not f.is_file() or f.suffix != ".json":
            continue
        try:
            raw = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict):
            continue
        summaries.append(
            {
                "run_id": str(raw.get("run_id") or f.stem),
                "created_at": raw.get("created_at"),
                "label": raw.get("label") or "",
                "note": raw.get("note") or "",
                "mode": raw.get("mode"),
                "profiles": list(raw.get("profiles", [])),
                "dataset_version": raw.get("dataset_version"),
                "dataset_sha256": raw.get("dataset_sha256"),
                "release": raw.get("release") or {},
                "checkpoint_fingerprint": raw.get("checkpoint_fingerprint"),
                "profile_summaries": raw.get("profile_summaries") or {},
            }
        )
    return summaries
