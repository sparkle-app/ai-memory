"""U2 API handlers: profile verify/export/attach and idempotent dialogue import preview/apply."""

from __future__ import annotations

import json
import re
import sqlite3
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ai_memory.core.models import ImportReport, L1SnapshotState, Role
from ai_memory.errors import (
    ConflictStateError,
    ImportFormatError,
    StorageError,
    ValidationError,
)
from ai_memory.pipelines.importer import ImportFormat, ImportPipeline, SeqMode
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.profile_io import (
    attach_profile,
    export_profile,
    validate_sqlite_db_readonly,
    verify_profile,
)
from ai_memory.storage.sqlite_store import (
    SQLiteStore,
    export_l1_snapshot_readonly,
    open_readonly_connection,
)
from ai_memory.ui.handlers.system import _is_initialized_profile
from ai_memory.ui.state import ActiveJobConflictError, UIContext


class StructuredConflictError(ConflictStateError):
    """ConflictStateError carrying a machine-readable UI error code and details."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "conflict_state_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.ui_code = code
        self.ui_details = dict(details or {})

MAX_IMPORT_UPLOAD_BYTES = 16 * 1024 * 1024  # 16 MiB
MAX_ATTACH_UPLOAD_BYTES = 512 * 1024 * 1024  # 512 MiB
MAX_SPEAKER_MAP_HEADER_BYTES = 8192
MAX_SPEAKER_MAP_ENTRIES = 64

_ALLOWED_IMPORT_FORMATS: frozenset[str] = frozenset(
    {"auto", "md", "simple_json", "chatgpt_json"}
)
_ALLOWED_SEQ_MODES: frozenset[str] = frozenset({"turns", "session"})
_ALLOWED_ROLES: frozenset[str] = frozenset({"user", "assistant", "tool", "system"})
_ALLOWED_ATTACH_EXTENSIONS: frozenset[str] = frozenset(
    {".db", ".sqlite", ".sqlite3", ".zip"}
)
_ALLOWED_IMPORT_EXTENSIONS: frozenset[str] = frozenset(
    {".md", ".markdown", ".txt", ".json"}
)
_WINDOWS_RESERVED_STEMS: frozenset[str] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)
_UNSAFE_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_ASCII_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def validate_allowed_query_keys(
    query: Mapping[str, list[str]], allowed: frozenset[str]
) -> None:
    """Reject unknown query parameters to catch typos and contract drift early."""
    unknown = sorted(set(query) - allowed)
    if unknown:
        raise ValidationError(f"Unknown query parameter(s): {unknown}")


def get_single_query_param(
    query: Mapping[str, list[str]], name: str
) -> str | None:
    vals = query.get(name)
    if not vals:
        return None
    if len(vals) > 1:
        raise ValidationError(f"Duplicate query parameter: {name!r}")
    return vals[0]


def parse_bool_query_param(
    query: Mapping[str, list[str]], name: str, *, default: bool = False
) -> bool:
    raw = get_single_query_param(query, name)
    if raw is None or raw == "":
        return default
    low = raw.strip().lower()
    if low in ("1", "true"):
        return True
    if low in ("0", "false"):
        return False
    raise ValidationError(
        f"Query parameter {name!r} must be 0/1 or false/true, got {raw!r}"
    )


def sanitize_upload_filename(
    raw_filename: str | None,
    *,
    default_name: str,
    allowed_extensions: frozenset[str] | None = None,
) -> str:
    """Validate and sanitize an uploaded filename into a single safe basename."""
    if raw_filename is None or not raw_filename.strip():
        return default_name

    name = raw_filename.strip()
    if any(ch in name for ch in ("/", "\\", "\x00")):
        raise ValidationError(
            "Filename must be a plain file name without directory separators"
        )
    if name in (".", ".."):
        raise ValidationError("Filename must not be a relative path segment")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise ValidationError("Filename contains forbidden control characters")

    cleaned = _UNSAFE_FILENAME_CHARS_RE.sub("_", name).strip(" .")
    if not cleaned:
        raise ValidationError("Filename is empty after sanitization")

    # Preserve extension while enforcing a reasonable max length for Windows paths
    p = Path(cleaned)
    suffix = p.suffix.lower()
    stem = p.stem.strip(" .") or "upload"
    if stem.lower() in _WINDOWS_RESERVED_STEMS:
        stem = f"file_{stem}"
    if len(stem) > 120:
        stem = stem[:120].rstrip(" .") or "upload"

    if allowed_extensions is not None:
        if not suffix or suffix not in allowed_extensions:
            allowed_list = ", ".join(sorted(allowed_extensions))
            raise ValidationError(
                f"Unsupported file extension {suffix or '(none)'!r}; expected one of: {allowed_list}"
            )

    return f"{stem}{suffix}"


def parse_import_params(
    query: Mapping[str, list[str]],
    *,
    raw_speaker_map_header: str | None = None,
    allow_start_sleep: bool = False,
) -> dict[str, Any]:
    """Validate query parameters and optional X-Speaker-Map JSON header for import routes."""
    allowed_keys = {"filename", "format", "seq_mode", "session_id"}
    if allow_start_sleep:
        allowed_keys.add("start_sleep")
    validate_allowed_query_keys(query, frozenset(allowed_keys))

    raw_fmt = get_single_query_param(query, "format")
    fmt: ImportFormat = "auto"
    if raw_fmt is not None and raw_fmt.strip():
        cand = raw_fmt.strip().lower()
        if cand not in _ALLOWED_IMPORT_FORMATS:
            raise ValidationError(
                f"Unsupported format {raw_fmt!r}; allowed: {sorted(_ALLOWED_IMPORT_FORMATS)}"
            )
        fmt = cand  # type: ignore[assignment]

    raw_seq = get_single_query_param(query, "seq_mode")
    seq_mode: SeqMode | None = None
    if raw_seq is not None and raw_seq.strip():
        cand_seq = raw_seq.strip().lower()
        if cand_seq not in _ALLOWED_SEQ_MODES:
            raise ValidationError(
                f"Unsupported seq_mode {raw_seq!r}; allowed: {sorted(_ALLOWED_SEQ_MODES)}"
            )
        seq_mode = cand_seq  # type: ignore[assignment]

    raw_sid = get_single_query_param(query, "session_id")
    session_id: str | None = None
    if raw_sid is not None and raw_sid.strip():
        cleaned_sid = raw_sid.strip()
        if len(cleaned_sid) > 128 or any(ord(c) < 32 or ord(c) == 127 for c in cleaned_sid):
            raise ValidationError("Invalid session_id parameter")
        session_id = cleaned_sid

    default_name = (
        "dialogue.json" if fmt in ("simple_json", "chatgpt_json") else "dialogue.md"
    )
    safe_filename = sanitize_upload_filename(
        get_single_query_param(query, "filename"),
        default_name=default_name,
        allowed_extensions=_ALLOWED_IMPORT_EXTENSIONS,
    )

    speaker_map = parse_speaker_map_header(raw_speaker_map_header)
    start_sleep = (
        parse_bool_query_param(query, "start_sleep", default=False)
        if allow_start_sleep
        else False
    )
    return {
        "filename": safe_filename,
        "format": fmt,
        "seq_mode": seq_mode,
        "session_id": session_id,
        "speaker_map": speaker_map,
        "start_sleep": start_sleep,
    }


def parse_speaker_map_header(
    raw_header: str | None,
) -> dict[str, Role] | None:
    """Parse optional X-Speaker-Map JSON object header (ASCII-escaped UTF-8 supported)."""
    if raw_header is None or not raw_header.strip():
        return None
    if len(raw_header.encode("utf-8", errors="ignore")) > MAX_SPEAKER_MAP_HEADER_BYTES:
        raise ValidationError(
            f"X-Speaker-Map header exceeds {MAX_SPEAKER_MAP_HEADER_BYTES} bytes"
        )
    try:
        parsed = json.loads(raw_header)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Malformed X-Speaker-Map JSON header: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValidationError("X-Speaker-Map header must be a JSON object")
    if len(parsed) > MAX_SPEAKER_MAP_ENTRIES:
        raise ValidationError(
            f"X-Speaker-Map has too many entries (max {MAX_SPEAKER_MAP_ENTRIES})"
        )

    out: dict[str, Role] = {}
    for raw_k, raw_v in parsed.items():
        if not isinstance(raw_k, str) or not raw_k.strip():
            raise ValidationError("X-Speaker-Map keys must be non-empty strings")
        if len(raw_k.strip()) > 64:
            raise ValidationError(f"X-Speaker-Map key too long: {raw_k[:32]!r}")
        if not isinstance(raw_v, str) or raw_v.strip().lower() not in _ALLOWED_ROLES:
            raise ValidationError(
                f"Invalid role {raw_v!r} in X-Speaker-Map for {raw_k!r}; "
                f"allowed: {sorted(_ALLOWED_ROLES)}"
            )
        role_val: Role = raw_v.strip().lower()  # type: ignore[assignment]
        out[raw_k.strip()] = role_val
    return out or None


def parse_attach_params(query: Mapping[str, list[str]]) -> dict[str, Any]:
    """Validate query parameters for POST /api/v1/profile/attach."""
    validate_allowed_query_keys(query, frozenset({"filename", "force"}))
    force = parse_bool_query_param(query, "force", default=False)
    safe_filename = sanitize_upload_filename(
        get_single_query_param(query, "filename"),
        default_name="profile.db",
        allowed_extensions=_ALLOWED_ATTACH_EXTENSIONS,
    )
    return {"filename": safe_filename, "force": force}


def parse_export_params(query: Mapping[str, list[str]]) -> dict[str, Any]:
    """Validate query parameters for GET /api/v1/profile/export."""
    validate_allowed_query_keys(query, frozenset({"bundle"}))
    bundle = parse_bool_query_param(query, "bundle", default=False)
    return {"bundle": bundle}


def profile_has_existing_data(data_dir: Path) -> bool:
    """Return True if data_dir already holds a non-empty memory.db or snapshots/.git."""
    db_path = data_dir / "memory.db"
    try:
        has_db = db_path.exists() and db_path.stat().st_size > 0
    except OSError:
        has_db = db_path.exists()
    has_git = (data_dir / "snapshots" / ".git").exists()
    return has_db or has_git


class _ReadOnlyImportStorage:
    """Minimal strictly read-only Storage adapter for `ImportPipeline.import_file(dry_run=True)`.

    Opens SQLite via `PRAGMA query_only = ON` (never creates `memory.db`, never acquires
    write locks) or returns empty state when the profile has not been initialized yet.
    """

    def __init__(self, db_path: Path | None) -> None:
        self._db_path = db_path

    def export_l1_snapshot(self) -> L1SnapshotState:
        if self._db_path is None:
            return L1SnapshotState(
                nodes=(),
                node_sources=(),
                triggers=(),
                edges=(),
                distinct_pairs=(),
                node_activations=(),
                conflicts=(),
            )
        return export_l1_snapshot_readonly(self._db_path)

    def find_existing_external_ids(
        self, source: str, external_ids: Sequence[str]
    ) -> set[str]:
        if self._db_path is None or not external_ids:
            return set()
        unique_ids = list(dict.fromkeys(external_ids))
        found: set[str] = set()
        conn = open_readonly_connection(self._db_path)
        try:
            for i in range(0, len(unique_ids), 500):
                chunk = unique_ids[i : i + 500]
                ph = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT external_id FROM events WHERE source = ? AND external_id IN ({ph})",
                    [source, *chunk],
                ).fetchall()
                for row in rows:
                    if row["external_id"] is not None:
                        found.add(str(row["external_id"]))
            return found
        except sqlite3.Error as exc:
            raise StorageError(
                f"Failed read-only duplicate check in {self._db_path}: {exc}"
            ) from exc
        finally:
            conn.close()


def _serialize_import_report(
    report: ImportReport,
    *,
    filename: str,
    extra_warnings: Sequence[str] = (),
) -> dict[str, Any]:
    warnings = list(report.warnings)
    for w in extra_warnings:
        if w not in warnings:
            warnings.append(w)
    return {
        "ok": True,
        "filename": filename,
        "detected_format": report.detected_format,
        "session_ids": list(report.session_ids),
        "seq_mode": report.seq_mode,
        "dry_run": report.dry_run,
        "total_parsed": report.total_parsed,
        "inserted_count": report.inserted_count,
        "duplicate_count": report.duplicate_count,
        "skipped_system_count": report.skipped_system_count,
        "logical_turns_parsed": report.logical_turns_parsed,
        "event_seq_ticks_added": report.event_seq_ticks_added,
        "estimated_tokens": report.estimated_tokens,
        "estimated_sleep_batches": report.estimated_sleep_batches,
        "roles_breakdown": dict(report.roles_breakdown),
        "warnings": warnings,
        "sleep_report": None,
    }


def handle_profile_verify(ctx: UIContext) -> dict[str, Any]:
    """GET /api/v1/profile/verify — strictly read-only DB + Git health check."""
    cfg = ctx.get_config()
    try:
        initialized = _is_initialized_profile(cfg)
    except StorageError:
        # Corrupted DB should still return a structured verify report rather than 400
        initialized = cfg.db_path.is_file()

    result = verify_profile(cfg.data_dir)
    return {
        "ok": True,
        "initialized": initialized,
        "healthy": result.ok,
        "verify": result.to_dict(),
    }


def prepare_profile_export(
    ctx: UIContext, *, bundle: bool
) -> tuple[tempfile.TemporaryDirectory[str], Path, str, str]:
    """Build portable .db or --bundle .zip backup into a temporary directory for HTTP streaming.

    Caller MUST clean up the returned `TemporaryDirectory` in a `finally` block.
    """
    cfg = ctx.get_config()
    if not _is_initialized_profile(cfg):
        raise StorageError(
            "Profile is not initialized yet; initialize the profile before exporting a backup"
        )

    tmp_dir = tempfile.TemporaryDirectory(prefix="ai_memory_ui_export_")
    try:
        ext = "zip" if bundle else "db"
        out_path = Path(tmp_dir.name) / f"export.{ext}"

        with ctx.jobs.acquire_sync("profile_export"):
            # Pre-check running sleep_runs strictly read-only so HTTP returns 409 Conflict
            info = validate_sqlite_db_readonly(cfg.db_path)
            if info["running_sleep_runs"] > 0:
                raise StructuredConflictError(
                    f"Cannot export profile with {info['running_sleep_runs']} interrupted "
                    "sleep_run(s) in status='running'; run sleep recovery first.",
                    code="running_sleep_runs",
                    details={"running_sleep_runs": info["running_sleep_runs"]},
                )

            try:
                res = export_profile(
                    cfg.data_dir,
                    out_path,
                    overwrite=True,
                    bundle=bundle,
                    lock_timeout_sec=cfg.sleep.lock_timeout_sec,
                )
            except StorageError as exc:
                if "status='running'" in str(exc):
                    raise StructuredConflictError(
                        str(exc), code="running_sleep_runs"
                    ) from exc
                raise

        slug_raw = (res.profile_id or "profile")[:16]
        slug = _ASCII_SLUG_RE.sub("-", slug_raw).strip("-") or "profile"
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        download_name = f"ai-memory-{slug}-{stamp}.{ext}"
        content_type = "application/zip" if bundle else "application/octet-stream"
        return tmp_dir, out_path, download_name, content_type
    except BaseException:
        tmp_dir.cleanup()
        raise


def precheck_profile_attach(ctx: UIContext, *, force: bool) -> None:
    """Fast-fail conflict checks BEFORE streaming up to 512 MiB to disk."""
    active = ctx.jobs.get_active()
    if active is not None:
        raise ActiveJobConflictError(active)

    cfg = ctx.get_config()
    if not force and profile_has_existing_data(cfg.data_dir):
        raise StructuredConflictError(
            f"Target data_dir already contains a profile ({cfg.data_dir.name}); "
            "confirm replacement with force=1.",
            code="profile_already_exists",
            details={"requires_force": True},
        )


def precheck_import_apply(ctx: UIContext) -> None:
    """Fast-fail active-job or uninitialized checks BEFORE streaming upload to disk."""
    active = ctx.jobs.get_active()
    if active is not None:
        raise ActiveJobConflictError(active)
    cfg = ctx.get_config()
    if not _is_initialized_profile(cfg):
        raise StorageError(
            "Profile is not initialized yet; initialize the profile before importing dialogues"
        )


def handle_profile_attach(
    ctx: UIContext,
    *,
    uploaded_path: Path,
    safe_filename: str,
    force: bool,
) -> dict[str, Any]:
    """POST /api/v1/profile/attach — atomically validate in staging and replace profile."""
    cfg = ctx.get_config()
    with ctx.jobs.acquire_sync("profile_attach"):
        if not force and profile_has_existing_data(cfg.data_dir):
            raise StructuredConflictError(
                f"Target data_dir already contains a profile ({cfg.data_dir.name}); "
                "confirm replacement with force=1.",
                code="profile_already_exists",
                details={"requires_force": True},
            )
        try:
            res = attach_profile(
                uploaded_path,
                cfg.data_dir,
                force=force,
                lock_timeout_sec=cfg.sleep.lock_timeout_sec,
            )
        except StorageError as exc:
            msg = str(exc)
            if "already contains a profile" in msg:
                raise StructuredConflictError(
                    msg,
                    code="profile_already_exists",
                    details={"requires_force": True},
                ) from exc
            if "status='running'" in msg:
                raise StructuredConflictError(msg, code="running_sleep_runs") from exc
            raise

        ctx.clear_profile_caches()

    payload = res.to_dict()
    # Replace internal temp directory path with clean uploaded basename
    payload["source_path"] = safe_filename
    return {
        "ok": True,
        "filename": safe_filename,
        **payload,
    }


def handle_import_preview(
    ctx: UIContext,
    *,
    uploaded_path: Path,
    safe_filename: str,
    fmt: ImportFormat,
    seq_mode: SeqMode | None,
    session_id: str | None,
    speaker_map: Mapping[str, Role] | None,
) -> dict[str, Any]:
    """POST /api/v1/import/preview — strictly read-only dry-run preview."""
    cfg = ctx.get_config()
    initialized = _is_initialized_profile(cfg)
    ro_storage = _ReadOnlyImportStorage(cfg.db_path if initialized else None)
    pipeline = ImportPipeline(
        config=cfg,
        storage=ro_storage,  # type: ignore[arg-type]
        snapshots=None,
        sleep_pipeline=None,
    )
    report = pipeline.import_file(
        uploaded_path,
        fmt=fmt,
        seq_mode=seq_mode,
        dry_run=True,
        run_sleep=False,
        session_id=session_id,
        speaker_map=speaker_map,
    )
    extra_warnings: list[str] = []
    if not initialized:
        extra_warnings.append(
            "Profile is not initialized yet: initialize the profile before saving to L2."
        )
    elif (
        seq_mode == "turns"
        and report.logical_turns_parsed > 50
        and any(n.status == "active" for n in ro_storage.export_l1_snapshot().nodes)
    ):
        extra_warnings.append(
            f"Importing {report.logical_turns_parsed} turns into a non-empty graph in turns mode "
            "will advance the ACT-R timeline; consider session mode for archived files."
        )
    return _serialize_import_report(
        report, filename=safe_filename, extra_warnings=extra_warnings
    )


def handle_import_apply(
    ctx: UIContext,
    *,
    uploaded_path: Path,
    safe_filename: str,
    fmt: ImportFormat,
    seq_mode: SeqMode | None,
    session_id: str | None,
    speaker_map: Mapping[str, Role] | None,
    start_sleep: bool = False,
) -> dict[str, Any]:
    """POST /api/v1/import/apply — idempotent atomic import into L2 (+ optional background sleep)."""
    cfg = ctx.get_config()
    if not _is_initialized_profile(cfg):
        raise StorageError(
            "Profile is not initialized yet; initialize the profile before importing dialogues"
        )

    with ctx.jobs.acquire_sync("import_apply"):
        with SQLiteStore(cfg.data_dir, analyzer=ctx.analyzer) as store:
            snaps = GitSnapshotStore(cfg.snapshots_dir)
            pipeline = ImportPipeline(
                config=cfg,
                storage=store,
                snapshots=snaps,
                sleep_pipeline=None,
            )
            report = pipeline.import_file(
                uploaded_path,
                fmt=fmt,
                seq_mode=seq_mode,
                dry_run=False,
                run_sleep=False,
                session_id=session_id,
                speaker_map=speaker_map,
            )

    extra_warnings: list[str] = []
    sleep_job: dict[str, Any] | None = None
    if start_sleep and report.inserted_count > 0:
        from ai_memory.ui.handlers.chat_sleep import start_sleep_job

        try:
            sleep_job = start_sleep_job(ctx)
        except ActiveJobConflictError:
            extra_warnings.append(
                "Import to L2 succeeded, but background Sleep was not started: another job is already running."
            )

    payload = _serialize_import_report(
        report, filename=safe_filename, extra_warnings=extra_warnings
    )
    payload["sleep_job_id"] = sleep_job["job_id"] if sleep_job is not None else None
    payload["sleep_job"] = sleep_job
    return payload
