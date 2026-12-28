"""U1 API handlers: profile status/init, ai-memory.toml config, kv_state runtime, LLM probe."""

from __future__ import annotations

import math
import sqlite3
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from ai_memory.config import (
    ALLOWED_COMPRESSION_PRESETS,
    ALLOWED_PROJECTION_MODES,
    ALLOWED_REASONING_EFFORTS,
    ALLOWED_STRUCTURED_MODES,
    COMPRESSION_PRESET_DEFAULTS,
    RUNTIME_INT_SETTING_MINS,
    CompressionConfig,
    ForgettingConfig,
    LLMProfileConfig,
    MemoryConfig,
    ProjectionConfig,
    RetrievalConfig,
    SleepConfig,
    base_url_origin,
    is_loopback_base_url,
    mask_api_key,
    normalize_base_url_key,
    save_config_toml,
    validate_base_url,
    validate_runtime_setting,
)
from ai_memory.core.locks import DataDirLock
from ai_memory.errors import (
    AIMemoryError,
    ConfigError,
    LLMError,
    SnapshotError,
    StorageError,
    ValidationError,
)
from ai_memory.llm.prompts import build_solver_system_prompt
from ai_memory.pipelines.recovery import recover_interrupted_sleep_runs
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.migrations import get_schema_version
from ai_memory.storage.sqlite_store import (
    SQLiteStore,
    export_l1_snapshot_readonly,
    open_readonly_connection,
    read_ui_runtime_settings_readonly,
    read_ui_status_readonly,
)
from ai_memory.ui.state import UIContext

_ALLOWED_CONFIG_TOP_KEYS: frozenset[str] = frozenset(
    {
        "data_dir",
        "solver_llm",
        "archivist_llm",
        "retrieval",
        "projection",
        "forgetting",
        "compression",
        "sleep",
        "sync_runtime",
    }
)

_ALLOWED_LLM_EDIT_KEYS: frozenset[str] = frozenset(
    {
        "base_url",
        "model",
        "api_key",
        "clear_api_key",
        "temperature",
        "max_tokens",
        "connect_timeout_sec",
        "read_timeout_sec",
        "structured_mode",
        "reasoning_effort",
    }
)


def _is_initialized_profile(cfg: MemoryConfig) -> bool:
    """Check whether `cfg.db_path` exists and has schema_version >= 1 strictly read-only."""
    if not cfg.db_path.is_file():
        return False
    try:
        if cfg.db_path.stat().st_size == 0:
            return False
    except OSError as exc:
        raise StorageError(f"Cannot inspect profile DB {cfg.db_path}: {exc}") from exc
    conn = open_readonly_connection(cfg.db_path)
    try:
        return get_schema_version(conn) >= 1
    except sqlite3.Error as exc:
        raise StorageError(
            f"Profile database {cfg.db_path} is corrupted or not a valid SQLite file: {exc}"
        ) from exc
    finally:
        conn.close()


def _file_stat_token(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _compute_has_uncommitted_diff_cached(ctx: UIContext, cfg: MemoryConfig) -> bool:
    """Compute has_uncommitted_diff using read-only SQLite and (HEAD, db/wal stat) cache."""
    if not (cfg.snapshots_dir / ".git").is_dir():
        return False
    try:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        head_sha = snaps.get_head_ref()
    except SnapshotError:
        return False

    cache_key = (
        str(cfg.db_path.resolve()),
        head_sha,
        _file_stat_token(cfg.db_path),
        _file_stat_token(cfg.data_dir / "memory.db-wal"),
    )
    cached = ctx.get_cached_diff(cache_key)
    if cached is not None:
        return cached

    try:
        live_l1 = export_l1_snapshot_readonly(cfg.db_path)
        has_diff = snaps.has_uncommitted_diff(live_l1)
    except (SnapshotError, StorageError):
        return False

    ctx.set_cached_diff(cache_key, has_diff)
    return has_diff


def _serialize_llm_profile(profile: LLMProfileConfig) -> dict[str, Any]:
    key_meta = mask_api_key(profile.api_key)
    return {
        "base_url": profile.base_url,
        "model": profile.model,
        **key_meta,
        "is_loopback": is_loopback_base_url(profile.base_url),
        "temperature": profile.temperature,
        "max_tokens": profile.max_tokens,
        "connect_timeout_sec": profile.connect_timeout_sec,
        "read_timeout_sec": profile.read_timeout_sec,
        "structured_mode": profile.structured_mode,
        "reasoning_effort": profile.reasoning_effort,
    }


def _serialize_file_config(cfg: MemoryConfig) -> dict[str, Any]:
    return {
        "solver_llm": _serialize_llm_profile(cfg.solver_llm),
        "archivist_llm": _serialize_llm_profile(cfg.archivist_llm),
        "retrieval": asdict(cfg.retrieval),
        "projection": asdict(cfg.projection),
        "forgetting": asdict(cfg.forgetting),
        "compression": asdict(cfg.compression),
        "sleep": asdict(cfg.sleep),
    }


def _runtime_defaults_from_file(cfg: MemoryConfig) -> dict[str, int | str]:
    return {
        "max_history_tokens": cfg.projection.max_history_tokens,
        "max_l0_tokens": cfg.projection.max_l0_tokens,
        "total_dynamic_token_budget": cfg.projection.total_dynamic_token_budget,
        "max_pending_fallback_tokens": cfg.projection.max_pending_fallback_tokens,
        "projection_mode": cfg.projection.projection_mode,
        "compression_profile": cfg.compression.preset,
    }


def _format_runtime_settings_payload(
    settings: Any, overrides: set[str], cfg: MemoryConfig
) -> dict[str, Any]:
    return {
        "values": {
            "max_history_tokens": settings.max_history_tokens,
            "max_l0_tokens": settings.max_l0_tokens,
            "total_dynamic_token_budget": settings.total_dynamic_token_budget,
            "max_pending_fallback_tokens": settings.max_pending_fallback_tokens,
            "projection_mode": settings.projection_mode,
            "compression_profile": settings.compression_profile,
        },
        "overridden_keys": sorted(overrides),
        "defaults_from_file": _runtime_defaults_from_file(cfg),
    }


def _read_runtime_settings_payload(
    store: SQLiteStore, cfg: MemoryConfig
) -> dict[str, Any]:
    settings = store.get_runtime_settings(cfg)
    overrides = store.list_runtime_setting_overrides()
    return _format_runtime_settings_payload(settings, overrides, cfg)


def _endpoint_warnings(cfg: MemoryConfig) -> list[str]:
    warnings: list[str] = []
    if not is_loopback_base_url(cfg.solver_llm.base_url):
        warnings.append(
            "solver_llm uses a non-local HTTPS endpoint: dialogue and recalled memory "
            "data will leave this device."
        )
    if not is_loopback_base_url(cfg.archivist_llm.base_url):
        warnings.append(
            "archivist_llm uses a non-local HTTPS endpoint: dialogue logs and memory "
            "consolidation data will leave this device."
        )
    return warnings


def _sanitize_error_text(raw: str, secrets_to_redact: tuple[str, ...]) -> str:
    cleaned = raw
    for secret in secrets_to_redact:
        if secret and len(secret) >= 3 and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def handle_status(ctx: UIContext) -> dict[str, Any]:
    """GET /api/v1/status — lightweight read-only profile and job status."""
    cfg = ctx.get_config()
    initialized = _is_initialized_profile(cfg)
    active_job = ctx.jobs.get_active()

    if not initialized:
        return {
            "ok": True,
            "initialized": False,
            "data_dir": str(cfg.data_dir),
            "config_path": str(ctx.config_path),
            "config_exists": ctx.config_path.is_file(),
            "profile_id": None,
            "schema_version": None,
            "counts": None,
            "l0_tokens_used": 0,
            "max_l0_tokens": cfg.projection.max_l0_tokens,
            "l0_budget_exceeded": False,
            "has_uncommitted_diff": False,
            "active_job": active_job,
        }

    summary, settings, l0_nodes = read_ui_status_readonly(cfg.db_path, cfg)
    _, l0_tokens_used = build_solver_system_prompt(l0_nodes)
    has_diff = _compute_has_uncommitted_diff_cached(ctx, cfg)

    return {
        "ok": True,
        "initialized": True,
        "data_dir": str(cfg.data_dir),
        "config_path": str(ctx.config_path),
        "config_exists": ctx.config_path.is_file(),
        "profile_id": summary["profile_id"],
        "schema_version": summary["schema_version"],
        "counts": {
            "nodes_active": summary["nodes_active"],
            "nodes_archived": summary["nodes_archived"],
            "nodes_merged": summary["nodes_merged"],
            "l0_pinned": summary["l0_pinned"],
            "l0_candidates": summary["l0_candidates"],
            "open_conflicts": summary["open_conflicts"],
            "pending_events": summary["pending_events"],
            "event_seq": summary["event_seq"],
            "sleep_cycle_count": summary["sleep_cycle_count"],
            "sessions_count": summary["sessions_count"],
            "running_sleep_runs": summary["running_sleep_runs"],
        },
        "l0_tokens_used": l0_tokens_used,
        "max_l0_tokens": settings.max_l0_tokens,
        "l0_budget_exceeded": l0_tokens_used > settings.max_l0_tokens,
        "has_uncommitted_diff": has_diff,
        "active_job": active_job,
    }


def handle_profile_init(ctx: UIContext) -> dict[str, Any]:
    """POST /api/v1/profile/init — idempotent profile initialization under .lock."""
    cfg = ctx.get_config()
    with ctx.jobs.acquire_sync("profile_init"):
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        with DataDirLock(
            cfg.data_dir,
            op_name="init",
            timeout_sec=cfg.sleep.lock_timeout_sec,
        ):
            with SQLiteStore(cfg.data_dir, analyzer=ctx.analyzer) as store:
                meta = store.init_profile_metadata()
                snaps = GitSnapshotStore(cfg.snapshots_dir)
                snap_info = snaps.ensure_initialized()
        ctx.clear_profile_caches()

    return {
        "ok": True,
        "data_dir": str(cfg.data_dir),
        "db_path": str(cfg.db_path),
        "profile_id": meta["profile_id"],
        "schema_version": meta["schema_version"],
        "head_ref": snap_info.ref,
        "initialized_new_snapshot": snap_info.committed,
    }


def handle_get_config(ctx: UIContext) -> dict[str, Any]:
    """GET /api/v1/config — file config (masked api_key) + kv_state runtime settings or null."""
    cfg = ctx.get_config()
    initialized = _is_initialized_profile(cfg)

    runtime_payload: dict[str, Any] | None = None
    if initialized:
        settings, overrides = read_ui_runtime_settings_readonly(cfg.db_path, cfg)
        runtime_payload = _format_runtime_settings_payload(settings, overrides, cfg)

    return {
        "ok": True,
        "initialized": initialized,
        "data_dir": str(cfg.data_dir),
        "config_path": str(ctx.config_path),
        "config_exists": ctx.config_path.is_file(),
        "config_writable": ctx.config_writable,
        "file_config": _serialize_file_config(cfg),
        "runtime_settings": runtime_payload,
        "warnings": _endpoint_warnings(cfg),
        "allowed_options": {
            "structured_modes": sorted(ALLOWED_STRUCTURED_MODES),
            "reasoning_efforts": sorted(ALLOWED_REASONING_EFFORTS),
            "projection_modes": sorted(ALLOWED_PROJECTION_MODES),
            "compression_presets": sorted(ALLOWED_COMPRESSION_PRESETS),
            "compression_preset_defaults": COMPRESSION_PRESET_DEFAULTS,
            "runtime_int_mins": RUNTIME_INT_SETTING_MINS,
        },
    }


def _merge_llm_section(
    current: LLMProfileConfig,
    raw: Any,
    section_name: str,
) -> LLMProfileConfig:
    if raw is None:
        return current
    if not isinstance(raw, dict):
        raise ConfigError(f"Config section {section_name!r} must be an object")
    unknown = sorted(set(raw) - _ALLOWED_LLM_EDIT_KEYS)
    if unknown:
        raise ConfigError(
            f"Unknown keys in config section {section_name!r}: {unknown}"
        )

    merged: dict[str, Any] = {
        "base_url": current.base_url,
        "model": current.model,
        "api_key": current.api_key,
        "temperature": current.temperature,
        "max_tokens": current.max_tokens,
        "connect_timeout_sec": current.connect_timeout_sec,
        "read_timeout_sec": current.read_timeout_sec,
        "structured_mode": current.structured_mode,
        "reasoning_effort": current.reasoning_effort,
    }

    clear_key = raw.get("clear_api_key", False)
    if not isinstance(clear_key, bool):
        raise ConfigError(f"{section_name}.clear_api_key must be a boolean")

    explicit_new_key = False
    for k, v in raw.items():
        if k == "clear_api_key":
            continue
        if k == "api_key":
            if clear_key:
                merged["api_key"] = ""
            elif v is None:
                pass
            elif not isinstance(v, str):
                raise ConfigError(f"{section_name}.api_key must be a string or null")
            elif v != "":
                merged["api_key"] = v
                explicit_new_key = True
            continue
        if k == "max_tokens":
            merged["max_tokens"] = None if (v is None or v == "") else v
            continue
        if k == "reasoning_effort":
            merged["reasoning_effort"] = None if (v is None or v == "") else v
            continue
        merged[k] = v

    if clear_key:
        merged["api_key"] = ""

    # Validate candidate base_url before origin comparison
    candidate_base_url = validate_base_url(merged["base_url"])
    merged["base_url"] = candidate_base_url

    # Prevent silent carryover of a non-default api_key when changing endpoint origin!
    origin_changed = base_url_origin(candidate_base_url) != base_url_origin(
        current.base_url
    )
    if (
        origin_changed
        and current.api_key
        and current.api_key != "lm-studio"
        and not explicit_new_key
        and not clear_key
    ):
        raise ConfigError(
            f"{section_name}: changing base_url origin requires providing a new api_key "
            "or explicitly setting clear_api_key=true to avoid sending the previous key to a new host"
        )

    return LLMProfileConfig(**merged)


def _merge_dataclass_section(
    cls: type[Any],
    current: Any,
    raw: Any,
    section_name: str,
) -> Any:
    if raw is None:
        return current
    if not isinstance(raw, dict):
        raise ConfigError(f"Config section {section_name!r} must be an object")
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(
            f"Unknown keys in config section {section_name!r}: {unknown}"
        )
    merged: dict[str, Any] = {f.name: getattr(current, f.name) for f in fields(cls)}
    for k, v in raw.items():
        if k == "max_history_turns" and (v is None or v == ""):
            merged[k] = None
        else:
            merged[k] = v
    return cls(**merged)


def handle_put_config_file(ctx: UIContext, body: Any) -> dict[str, Any]:
    """PUT /api/v1/config/file — validate & atomically save ai-memory.toml (data_dir read-only)."""
    if not isinstance(body, dict):
        raise ValidationError("Request body must be a JSON object")
    if not ctx.config_writable:
        raise ConfigError(
            f"Active config file {ctx.config_path.name!r} is not a .toml file and cannot be written from UI"
        )

    unknown_top = sorted(set(body) - _ALLOWED_CONFIG_TOP_KEYS)
    if unknown_top:
        raise ConfigError(f"Unknown top-level config keys: {unknown_top}")

    raw_sync_runtime = body.get("sync_runtime", False)
    if not isinstance(raw_sync_runtime, bool):
        raise ValidationError("sync_runtime must be a boolean")

    with ctx.jobs.acquire_sync("config_file_save"):
        current = ctx.get_config()

        if "data_dir" in body and body["data_dir"] is not None:
            raw_dd = body["data_dir"]
            if not isinstance(raw_dd, str) or not raw_dd.strip():
                raise ValidationError(
                    "data_dir is read-only in UI and cannot be changed via API"
                )
            if Path(raw_dd.strip()).resolve() != current.data_dir.resolve():
                raise ValidationError(
                    "data_dir is read-only in UI; restart `ai-memory ui --data-dir ...` to switch profiles"
                )

        new_solver = _merge_llm_section(
            current.solver_llm, body.get("solver_llm"), "solver_llm"
        )
        new_archivist = _merge_llm_section(
            current.archivist_llm, body.get("archivist_llm"), "archivist_llm"
        )
        new_retrieval = _merge_dataclass_section(
            RetrievalConfig, current.retrieval, body.get("retrieval"), "retrieval"
        )
        new_projection = _merge_dataclass_section(
            ProjectionConfig, current.projection, body.get("projection"), "projection"
        )
        new_forgetting = _merge_dataclass_section(
            ForgettingConfig, current.forgetting, body.get("forgetting"), "forgetting"
        )

        raw_comp = body.get("compression")
        if isinstance(raw_comp, dict) and "preset" in raw_comp:
            preset_val = raw_comp["preset"]
            if not isinstance(preset_val, str) or preset_val not in COMPRESSION_PRESET_DEFAULTS:
                raise ConfigError(
                    f"Unknown compression preset {preset_val!r}; "
                    f"allowed: {sorted(COMPRESSION_PRESET_DEFAULTS)}"
                )
            base_comp = (
                CompressionConfig.from_preset(preset_val)
                if preset_val != current.compression.preset
                else current.compression
            )
            new_compression = _merge_dataclass_section(
                CompressionConfig, base_comp, raw_comp, "compression"
            )
        else:
            new_compression = _merge_dataclass_section(
                CompressionConfig, current.compression, raw_comp, "compression"
            )

        new_sleep = _merge_dataclass_section(
            SleepConfig, current.sleep, body.get("sleep"), "sleep"
        )

        new_cfg = MemoryConfig(
            data_dir=current.data_dir,
            solver_llm=new_solver,
            archivist_llm=new_archivist,
            retrieval=new_retrieval,
            projection=new_projection,
            forgetting=new_forgetting,
            compression=new_compression,
            sleep=new_sleep,
        )

        runtime_payload: dict[str, Any] | None = None
        if raw_sync_runtime and _is_initialized_profile(current):
            runtime_updates = _runtime_defaults_from_file(new_cfg)
            validated_runtime = {
                k: validate_runtime_setting(k, v)
                for k, v in runtime_updates.items()
            }
            with DataDirLock(
                new_cfg.data_dir,
                op_name="config_set",
                timeout_sec=new_cfg.sleep.lock_timeout_sec,
            ):
                with SQLiteStore(new_cfg.data_dir, analyzer=ctx.analyzer) as store:
                    snaps = GitSnapshotStore(new_cfg.snapshots_dir)
                    snaps.ensure_initialized()
                    recover_interrupted_sleep_runs(
                        store, snaps, forgetting_cfg=new_cfg.forgetting
                    )
                    # Stage all 6 kv_state writes inside one BEGIN IMMEDIATE transaction;
                    # write ai-memory.toml before commit so a TOML save error rolls back SQLite cleanly.
                    toml_saved = False
                    try:
                        with store.write_transaction() as conn:
                            now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                            for key, val in validated_runtime.items():
                                conn.execute(
                                    """
                                    INSERT INTO kv_state (key, value, updated_at)
                                    VALUES (?, ?, ?)
                                    ON CONFLICT(key) DO UPDATE SET
                                        value = excluded.value,
                                        updated_at = excluded.updated_at
                                    """,
                                    (f"setting.{key}", str(val), now_iso),
                                )
                            backup_path = save_config_toml(
                                ctx.config_path, new_cfg, create_backup=True
                            )
                            toml_saved = True
                    except sqlite3.Error as exc:
                        if toml_saved:
                            ctx.set_config(new_cfg)
                        raise StorageError(
                            f"Failed to synchronize runtime settings into memory.db: {exc}"
                        ) from exc
                    ctx.set_config(new_cfg)
                    runtime_payload = _read_runtime_settings_payload(store, new_cfg)
        else:
            backup_path = save_config_toml(ctx.config_path, new_cfg, create_backup=True)
            ctx.set_config(new_cfg)
            try:
                if _is_initialized_profile(new_cfg):
                    settings, overrides = read_ui_runtime_settings_readonly(
                        new_cfg.db_path, new_cfg
                    )
                    runtime_payload = _format_runtime_settings_payload(
                        settings, overrides, new_cfg
                    )
            except AIMemoryError:
                runtime_payload = None

    return {
        "ok": True,
        "config_path": str(ctx.config_path),
        "backup_path": str(backup_path) if backup_path is not None else None,
        "file_config": _serialize_file_config(new_cfg),
        "runtime_settings": runtime_payload,
        "warnings": _endpoint_warnings(new_cfg),
    }


def handle_patch_config_runtime(ctx: UIContext, body: Any) -> dict[str, Any]:
    """PATCH /api/v1/config/runtime — update 1..6 dynamic runtime settings in kv_state."""
    if not isinstance(body, dict):
        raise ValidationError("Request body must be a JSON object")
    updates = body.get("updates")
    if not isinstance(updates, dict) or not updates:
        raise ValidationError("Request body must include non-empty 'updates' object")

    # Validate all keys/values BEFORE taking locks or mutating SQLite
    validated: dict[str, int | str] = {}
    for key, val in updates.items():
        validated[key] = validate_runtime_setting(key, val)

    cfg = ctx.get_config()
    if not _is_initialized_profile(cfg):
        raise StorageError(
            "Profile is not initialized yet; run profile initialization before updating runtime settings"
        )

    with ctx.jobs.acquire_sync("config_runtime_save"):
        with DataDirLock(
            cfg.data_dir,
            op_name="config_set",
            timeout_sec=cfg.sleep.lock_timeout_sec,
        ):
            with SQLiteStore(cfg.data_dir, analyzer=ctx.analyzer) as store:
                snaps = GitSnapshotStore(cfg.snapshots_dir)
                snaps.ensure_initialized()
                recover_interrupted_sleep_runs(
                    store, snaps, forgetting_cfg=cfg.forgetting
                )
                store.set_runtime_settings_batch(validated)
                runtime_payload = _read_runtime_settings_payload(store, cfg)

    return {
        "ok": True,
        "runtime_settings": runtime_payload,
    }


def handle_llm_probe(ctx: UIContext, body: Any) -> dict[str, Any]:
    """POST /api/v1/llm/probe — verify GET /v1/models without leaking old api_key to new URL."""
    if not isinstance(body, dict):
        raise ValidationError("Request body must be a JSON object")

    allowed_probe_keys = {
        "target",
        "base_url",
        "model",
        "api_key",
        "connect_timeout_sec",
    }
    unknown = sorted(set(body) - allowed_probe_keys)
    if unknown:
        raise ValidationError(f"Unknown probe fields: {unknown}")

    target = body.get("target")
    if target not in {"solver", "archivist"}:
        raise ValidationError("Probe 'target' must be 'solver' or 'archivist'")

    cfg = ctx.get_config()
    stored = cfg.solver_llm if target == "solver" else cfg.archivist_llm

    raw_base_url = body.get("base_url")
    if raw_base_url is None or (isinstance(raw_base_url, str) and not raw_base_url.strip()):
        probe_base_url = stored.base_url
    else:
        probe_base_url = validate_base_url(raw_base_url)

    raw_model = body.get("model")
    if raw_model is None or (isinstance(raw_model, str) and not raw_model.strip()):
        probe_model = stored.model
    elif isinstance(raw_model, str):
        probe_model = raw_model.strip()
    else:
        raise ValidationError("Probe 'model' must be a string")

    raw_timeout = body.get("connect_timeout_sec")
    if raw_timeout is None:
        probe_connect = min(stored.connect_timeout_sec, 10.0)
    else:
        if (
            isinstance(raw_timeout, bool)
            or not isinstance(raw_timeout, (int, float))
            or not math.isfinite(float(raw_timeout))
            or float(raw_timeout) <= 0.0
        ):
            raise ValidationError(
                "Probe 'connect_timeout_sec' must be a positive finite number (not bool)"
            )
        probe_connect = float(raw_timeout)

    # Critical security invariant: NEVER send stored api_key to a different base_url!
    same_endpoint = normalize_base_url_key(probe_base_url) == normalize_base_url_key(
        stored.base_url
    )
    raw_api_key = body.get("api_key")
    if raw_api_key is not None and not isinstance(raw_api_key, str):
        raise ValidationError("Probe 'api_key' must be a string or null")

    if isinstance(raw_api_key, str) and raw_api_key != "":
        probe_api_key = raw_api_key
        used_stored_key = False
    elif same_endpoint:
        probe_api_key = stored.api_key
        used_stored_key = bool(stored.api_key)
    else:
        probe_api_key = ""
        used_stored_key = False

    probe_profile = LLMProfileConfig(
        base_url=probe_base_url,
        model=probe_model,
        api_key=probe_api_key,
        temperature=stored.temperature,
        connect_timeout_sec=probe_connect,
        read_timeout_sec=min(max(float(probe_connect), 5.0), 15.0),
        structured_mode=stored.structured_mode,
        reasoning_effort=stored.reasoning_effort,
    )

    is_external_https = not is_loopback_base_url(probe_base_url)
    t0 = time.perf_counter()
    client = ctx.llm_client_factory(probe_profile)
    try:
        models = client.list_models()
    except LLMError as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        safe_msg = _sanitize_error_text(str(exc), (probe_api_key, stored.api_key))
        return {
            "ok": True,
            "target": target,
            "base_url": probe_base_url,
            "reachable": False,
            "models": [],
            "configured_model": probe_model,
            "configured_model_present": False,
            "latency_ms": latency_ms,
            "is_external_https": is_external_https,
            "used_stored_api_key": used_stored_key,
            "error": safe_msg,
        }
    finally:
        client.close()

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "ok": True,
        "target": target,
        "base_url": probe_base_url,
        "reachable": True,
        "models": list(models),
        "configured_model": probe_model,
        "configured_model_present": probe_model in models,
        "latency_ms": latency_ms,
        "is_external_https": is_external_https,
        "used_stored_api_key": used_stored_key,
        "error": None,
    }
