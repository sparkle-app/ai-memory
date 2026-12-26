"""Portable profile export (VACUUM INTO / --bundle), verify, and safe attach (§7.2).

Implements docs/ARCHITECTURE.md §7.2:
- `export_profile`:
  - Holds `<data_dir>/.lock`, forbids exporting over active `memory.db` (or inside `snapshots/`).
  - Checks `PRAGMA integrity_check == 'ok'` AND refuses export when ANY
    `sleep_runs.status = 'running'` exists (both single `.db` and `--bundle`, strictly read-only).
  - Parameterized `VACUUM INTO ?` into a temp file (Windows `#`/`%`/space safe), RO-verifies
    output, then `os.replace`. Optional `--bundle` packs `.zip` (`memory.db`, `profile.json`,
    `snapshots/` excluding lock/hook/info files).
- `attach_profile`:
  - Attaches profile wholly without graph merging under `<data_dir>/.lock`.
  - All bundle `.zip` extraction, zip-slip / symlink / `.git`-file checks, pure-Python strict
    allowlist sanitization of `snapshots/.git/` BEFORE the first `git.exe` call, `git fsck --strict`,
    `git reset --mixed HEAD`, and RO `.db` verification run inside an isolated staging directory
    before touching `<data_dir>`.
  - Under `--force`, removes stale `memory.db-wal`, `memory.db-shm`, `memory.db-journal`, and
    previous `snapshots/` STRICTLY AFTER staging passes and BEFORE replacing `memory.db`.
  - For standalone `.db`, persists `snapshot_base_sleep_run_id = MAX(sleep_run_id) or 0` and
    initializes `snapshots/` via `GitSnapshotStore.ensure_initialized(initial_state=current_l1, ...)`.
    For `--bundle`, preserves `kv_state.snapshot_base_sleep_run_id` and sanitized `snapshots/`.
- `verify_profile`:
  - Read-only integrity, schema, table, `sleep_runs`, `profile.json`, and `git fsck --strict` check.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import tempfile
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ai_memory.core.locks import DataDirLock
from ai_memory.errors import (
    ImportFormatError,
    SnapshotError,
    StorageError,
    UnsupportedSchemaVersionError,
    ValidationError,
)
from ai_memory.storage.git_snapshots import (
    L1_JSONL_FILES,
    META_FILENAME,
    GitSnapshotStore,
)
from ai_memory.storage.migrations import (
    CURRENT_SCHEMA_VERSION,
    REQUIRED_TABLES,
    get_schema_version,
)
from ai_memory.storage.sqlite_store import SQLiteStore, open_readonly_connection

_GIT_BASE_FLAGS: tuple[str, ...] = (
    "-c",
    "core.autocrlf=false",
    "-c",
    "core.quotepath=false",
    "-c",
    "commit.gpgsign=false",
)

_SAFE_GIT_CONFIG = """\
[core]
\trepositoryformatversion = 0
\tfilemode = false
\tbare = false
\tlogallrefupdates = true
\tautocrlf = false
\tquotepath = false
[user]
\tname = ai-memory
\temail = local@ai-memory.invalid
[commit]
\tgpgsign = false
"""

_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_REF_PATH_RE = re.compile(r"^refs(?:/[A-Za-z0-9._-]+)+$")
_ALLOWED_BUNDLE_ROOT_NAMES: frozenset[str] = frozenset(
    {"memory.db", "profile.json", "snapshots"}
)
_ALLOWED_SNAPSHOTS_ROOT_NAMES: frozenset[str] = frozenset(
    set(L1_JSONL_FILES) | {META_FILENAME, ".git"}
)
_ALLOWED_GIT_ROOT_NAMES: frozenset[str] = frozenset(
    {"HEAD", "config", "objects", "refs", "packed-refs"}
)


@dataclass(frozen=True, slots=True)
class ProfileExportResult:
    """Result of `export_profile`."""

    dest_path: str
    bundle: bool
    size_bytes: int
    profile_id: str | None
    schema_version: int
    integrity_ok: bool
    snapshots_included: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "dest_path": self.dest_path,
            "bundle": self.bundle,
            "size_bytes": self.size_bytes,
            "profile_id": self.profile_id,
            "schema_version": self.schema_version,
            "integrity_ok": self.integrity_ok,
            "snapshots_included": self.snapshots_included,
        }


@dataclass(frozen=True, slots=True)
class ProfileAttachResult:
    """Result of `attach_profile`."""

    data_dir: str
    source_path: str
    bundle: bool
    profile_id: str
    schema_version: int
    snapshot_base_sleep_run_id: int
    head_ref: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_dir": self.data_dir,
            "source_path": self.source_path,
            "bundle": self.bundle,
            "profile_id": self.profile_id,
            "schema_version": self.schema_version,
            "snapshot_base_sleep_run_id": self.snapshot_base_sleep_run_id,
            "head_ref": self.head_ref,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class ProfileVerifyResult:
    """Result of `verify_profile`."""

    ok: bool
    data_dir: str
    db_integrity_ok: bool
    schema_version: int | None
    missing_tables: tuple[str, ...]
    profile_id: str | None
    profile_json_matches: bool
    running_sleep_runs: int
    snapshots_ok: bool
    head_ref: str | None
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "data_dir": self.data_dir,
            "db_integrity_ok": self.db_integrity_ok,
            "schema_version": self.schema_version,
            "missing_tables": list(self.missing_tables),
            "profile_id": self.profile_id,
            "profile_json_matches": self.profile_json_matches,
            "running_sleep_runs": self.running_sleep_runs,
            "snapshots_ok": self.snapshots_ok,
            "head_ref": self.head_ref,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


def _rmtree_force(path: Path) -> None:
    """Recursively remove directory, clearing Windows read-only attributes (e.g. git pack files)."""
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or path.is_file():
        try:
            os.chmod(path, stat.S_IWRITE)
        except OSError:
            pass
        path.unlink()
        return

    def _handle_exc(func: Any, target: str, _exc: BaseException) -> None:
        try:
            os.chmod(target, stat.S_IWRITE)
        except OSError:
            pass
        func(target)

    shutil.rmtree(path, onexc=_handle_exc)


def _run_git_raw(
    cwd: Path,
    args: list[str],
    *,
    git_executable: str = "git",
    timeout_sec: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    argv = [git_executable, *_GIT_BASE_FLAGS, *args]
    try:
        return subprocess.run(
            argv,
            cwd=str(cwd),
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SnapshotError(f"git command failed ({args[:2]}): {exc}") from exc


def validate_sqlite_db_readonly(db_path: Path) -> dict[str, Any]:
    """Validate a SQLite profile DB strictly in read-only mode (§2.2, §7.2)."""
    if not db_path.is_file():
        raise StorageError(f"SQLite database file not found: {db_path}")

    conn = open_readonly_connection(db_path)
    try:
        ic_rows = conn.execute("PRAGMA integrity_check").fetchall()
        ic_ok = len(ic_rows) == 1 and str(ic_rows[0][0]).lower() == "ok"
        if not ic_ok:
            details = "; ".join(str(r[0]) for r in ic_rows[:5])
            raise StorageError(
                f"SQLite integrity_check failed for {db_path}: {details}"
            )

        schema_version = get_schema_version(conn)
        if schema_version > CURRENT_SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(schema_version, CURRENT_SCHEMA_VERSION)
        if schema_version < 1:
            raise StorageError(
                f"Database {db_path} is not an initialized ai-memory profile "
                f"(PRAGMA user_version={schema_version})"
            )

        table_rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
        found_tables = {str(r[0]) for r in table_rows}
        missing_tables = sorted(REQUIRED_TABLES - found_tables)
        if missing_tables:
            raise StorageError(
                f"Database {db_path} is missing required tables: {missing_tables}"
            )

        kv_rows = conn.execute(
            "SELECT key, value FROM kv_state WHERE key IN "
            "('profile_id', 'snapshot_base_sleep_run_id', 'event_seq', 'sleep_cycle_count')"
        ).fetchall()
        kv = {str(r["key"]): str(r["value"]) for r in kv_rows}

        profile_id = (kv.get("profile_id") or "").strip()
        if not profile_id:
            raise StorageError(
                f"Database {db_path} is missing non-empty kv_state.profile_id"
            )

        def _parse_kv_nonneg_int(key_name: str, default_str: str = "0") -> int:
            raw_val = kv.get(key_name, default_str)
            try:
                parsed = int(raw_val, 10)
            except (ValueError, TypeError) as exc:
                raise StorageError(
                    f"Database {db_path} has corrupted integer kv_state.{key_name}: {raw_val!r}"
                ) from exc
            if parsed < 0:
                raise StorageError(
                    f"Database {db_path} has negative kv_state.{key_name}: {parsed}"
                )
            return parsed

        snapshot_base_run_id = _parse_kv_nonneg_int("snapshot_base_sleep_run_id", "0")
        event_seq = _parse_kv_nonneg_int("event_seq", "0")
        sleep_cycle_count = _parse_kv_nonneg_int("sleep_cycle_count", "0")

        running_row = conn.execute(
            "SELECT COUNT(*) FROM sleep_runs WHERE status = 'running'"
        ).fetchone()
        running_count = int(running_row[0]) if running_row is not None else 0

        max_run_row = conn.execute(
            "SELECT COALESCE(MAX(sleep_run_id), 0) FROM sleep_runs"
        ).fetchone()
        max_run_id = int(max_run_row[0]) if max_run_row is not None else 0

        return {
            "integrity_ok": True,
            "schema_version": schema_version,
            "profile_id": profile_id,
            "snapshot_base_sleep_run_id": snapshot_base_run_id,
            "event_seq": event_seq,
            "sleep_cycle_count": sleep_cycle_count,
            "running_sleep_runs": running_count,
            "max_sleep_run_id": max_run_id,
        }
    except (StorageError, UnsupportedSchemaVersionError):
        raise
    except sqlite3.Error as exc:
        raise StorageError(f"Failed to validate SQLite DB {db_path}: {exc}") from exc
    finally:
        conn.close()


def _validate_git_head_file(head_path: Path) -> str:
    """Validate snapshots/.git/HEAD content via pure Python before any git.exe call."""
    if not head_path.is_file() or head_path.is_symlink():
        raise ImportFormatError("Bundle snapshots/.git/HEAD must be a regular file")
    try:
        raw_bytes = head_path.read_bytes()
    except OSError as exc:
        raise ImportFormatError(f"Cannot read snapshots/.git/HEAD: {exc}") from exc
    if len(raw_bytes) > 512:
        raise ImportFormatError("Bundle snapshots/.git/HEAD is unexpectedly large")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ImportFormatError("Bundle snapshots/.git/HEAD is not valid UTF-8") from exc

    stripped = text.rstrip("\r\n")
    if not stripped or "\n" in stripped or "\r" in stripped:
        raise ImportFormatError(f"Invalid multiline/empty snapshots/.git/HEAD: {text!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in stripped):
        raise ImportFormatError("Bundle snapshots/.git/HEAD contains control characters")

    if _SHA40_RE.fullmatch(stripped):
        return stripped

    if stripped.startswith("ref: "):
        ref_target = stripped[len("ref: ") :]
        if (
            _REF_PATH_RE.fullmatch(ref_target)
            and ".." not in ref_target
            and "\\\\" not in ref_target
            and "\\" not in ref_target
            and "@{" not in ref_target
        ):
            segments = ref_target.split("/")
            if all(
                seg
                and not seg.startswith(".")
                and not seg.startswith("-")
                and not seg.endswith(".lock")
                for seg in segments
            ):
                return stripped

    raise ImportFormatError(f"Unsafe or malformed snapshots/.git/HEAD: {stripped!r}")


def _sanitize_staged_snapshots_git(
    stage_snapshots: Path,
    *,
    git_executable: str = "git",
) -> tuple[str, list[str]]:
    """Strictly validate & allowlist-sanitize staged snapshots/.git/ BEFORE git.exe (§7.2 п. 2).

    Returns `(head_sha, warnings)`.
    """
    warnings: list[str] = []
    if not stage_snapshots.is_dir() or stage_snapshots.is_symlink():
        raise ImportFormatError("Bundle snapshots/ must be a real directory")

    # 1. Verify root of snapshots/: strictly 7 *.jsonl, meta.json, and real .git/ directory
    root_entries = {entry.name: entry for entry in stage_snapshots.iterdir()}
    unexpected_root = sorted(set(root_entries) - _ALLOWED_SNAPSHOTS_ROOT_NAMES)
    if unexpected_root:
        raise ImportFormatError(
            f"Bundle snapshots/ contains unexpected entries: {unexpected_root}"
        )

    for required_file in (*L1_JSONL_FILES, META_FILENAME):
        entry = root_entries.get(required_file)
        if entry is None or not entry.is_file() or entry.is_symlink():
            raise ImportFormatError(
                f"Bundle snapshots/{required_file} must exist as a regular file"
            )

    git_dir = stage_snapshots / ".git"
    if not git_dir.exists() or git_dir.is_symlink() or not git_dir.is_dir():
        raise ImportFormatError(
            "Bundle snapshots/.git must be a real directory (not a file/gitdir: pointer or symlink)"
        )

    # 2. Pure-Python strict allowlist sanitization of snapshots/.git/ BEFORE first git.exe call!
    for child in list(git_dir.iterdir()):
        if child.is_symlink():
            raise ImportFormatError(
                f"Bundle snapshots/.git/{child.name} is a forbidden symlink"
            )
        if child.name not in _ALLOWED_GIT_ROOT_NAMES:
            warnings.append(f"removed_disallowed_git_entry:{child.name}")
            _rmtree_force(child)

    # Validate HEAD
    _validate_git_head_file(git_dir / "HEAD")

    # Overwrite .git/config unconditionally with minimal hardcoded allowlist
    cfg_path = git_dir / "config"
    if cfg_path.exists() or cfg_path.is_symlink():
        _rmtree_force(cfg_path)
    cfg_path.write_text(_SAFE_GIT_CONFIG, encoding="utf-8", newline="\n")

    # Validate & sanitize objects/ (delete objects/info/ incl. alternates & any *.lock)
    objects_dir = git_dir / "objects"
    if not objects_dir.is_dir() or objects_dir.is_symlink():
        raise ImportFormatError("Bundle snapshots/.git/objects must be a real directory")
    objects_info = objects_dir / "info"
    if objects_info.exists() or objects_info.is_symlink():
        warnings.append("removed_git_objects_info")
        _rmtree_force(objects_info)

    for cur_root, dirnames, filenames in os.walk(objects_dir, followlinks=False):
        root_p = Path(cur_root)
        for d in dirnames:
            dp = root_p / d
            if dp.is_symlink():
                raise ImportFormatError(f"Forbidden symlink inside .git/objects: {d!r}")
        for f in filenames:
            fp = root_p / f
            if fp.is_symlink():
                raise ImportFormatError(f"Forbidden symlink inside .git/objects: {f!r}")
            if f.endswith(".lock"):
                fp.unlink()

    # Optional packed-refs (required for valid git-gc repos)
    packed_refs = git_dir / "packed-refs"
    if packed_refs.exists() or packed_refs.is_symlink():
        if not packed_refs.is_file() or packed_refs.is_symlink():
            raise ImportFormatError("Bundle snapshots/.git/packed-refs must be a regular file")

    # Validate & sanitize refs/ (no symlinks, no *.lock).
    # Note: after `git gc`, all loose refs move into `packed-refs` leaving `refs/` empty;
    # zippers that omit empty dirs may not emit `snapshots/.git/refs/`, so recreate empty
    # `refs/` strictly when `packed-refs` is present and `refs` does not exist.
    refs_dir = git_dir / "refs"
    if not refs_dir.exists() and not refs_dir.is_symlink() and packed_refs.is_file():
        refs_dir.mkdir(parents=True, exist_ok=True)
    if not refs_dir.is_dir() or refs_dir.is_symlink():
        raise ImportFormatError("Bundle snapshots/.git/refs must be a real directory")
    for cur_root, dirnames, filenames in os.walk(refs_dir, followlinks=False):
        root_p = Path(cur_root)
        for d in dirnames:
            dp = root_p / d
            if dp.is_symlink():
                raise ImportFormatError(f"Forbidden symlink inside .git/refs: {d!r}")
        for f in filenames:
            fp = root_p / f
            if fp.is_symlink():
                raise ImportFormatError(f"Forbidden symlink inside .git/refs: {f!r}")
            if f.endswith(".lock"):
                fp.unlink()

    # 3. Verify sanitized repository with git.exe (shell=False)
    fsck = _run_git_raw(
        stage_snapshots, ["fsck", "--strict"], git_executable=git_executable
    )
    if fsck.returncode != 0:
        raise ImportFormatError(
            f"Bundle snapshots/ failed git fsck --strict: "
            f"{fsck.stderr.strip() or fsck.stdout.strip()}"
        )

    rev = _run_git_raw(
        stage_snapshots,
        ["rev-parse", "--verify", "HEAD^{commit}"],
        git_executable=git_executable,
    )
    if rev.returncode != 0:
        raise ImportFormatError(
            f"Bundle snapshots/ HEAD does not resolve to a valid commit: "
            f"{rev.stderr.strip() or rev.stdout.strip()}"
        )
    head_sha = rev.stdout.strip()

    # Rebuild clean .git/index from HEAD and align working tree files with verified HEAD commit
    reset_proc = _run_git_raw(
        stage_snapshots, ["reset", "--mixed", "HEAD"], git_executable=git_executable
    )
    if reset_proc.returncode != 0:
        raise ImportFormatError(
            f"Bundle snapshots/ failed git reset --mixed HEAD: "
            f"{reset_proc.stderr.strip() or reset_proc.stdout.strip()}"
        )

    # Verify all 7 L1 *.jsonl in HEAD commit deserialize cleanly
    try:
        stage_store = GitSnapshotStore(stage_snapshots, git_executable=git_executable)
        stage_store.read_snapshot("HEAD")
    except SnapshotError as exc:
        raise ImportFormatError(
            f"Bundle snapshots/ HEAD commit L1 JSONL validation failed: {exc}"
        ) from exc

    checkout_proc = _run_git_raw(
        stage_snapshots,
        ["checkout", "HEAD", "--", *L1_JSONL_FILES, META_FILENAME],
        git_executable=git_executable,
    )
    if checkout_proc.returncode != 0:
        raise ImportFormatError(
            f"Bundle snapshots/ failed git checkout HEAD: "
            f"{checkout_proc.stderr.strip() or checkout_proc.stdout.strip()}"
        )

    return head_sha, warnings


def _extract_bundle_zip_safely(zip_path: Path, stage_dir: Path) -> None:
    """Safely extract a profile bundle .zip into `stage_dir` with strict security checks (§7.2)."""
    stage_resolved = stage_dir.resolve()
    try:
        zf = zipfile.ZipFile(zip_path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise ImportFormatError(f"Invalid zip bundle {zip_path}: {exc}") from exc

    with zf:
        infos = zf.infolist()
        if not infos:
            raise ImportFormatError(f"Empty zip bundle: {zip_path}")

        seen_files: set[str] = set()
        seen_dirs: set[str] = set()
        validated_entries: list[tuple[zipfile.ZipInfo, tuple[str, ...], bool]] = []

        for info in infos:
            raw_name = info.filename
            if not raw_name or "\x00" in raw_name:
                raise ImportFormatError(f"Invalid archive member name: {raw_name!r}")
            if "\\" in raw_name:
                raise ImportFormatError(
                    f"Zip archive contains forbidden backslash path: {raw_name!r}"
                )
            if raw_name.startswith("/") or ":" in raw_name:
                raise ImportFormatError(
                    f"Zip archive contains forbidden absolute/drive path: {raw_name!r}"
                )

            # Check POSIX mode bits for symlinks / special files
            mode = (info.external_attr >> 16) & 0o170000
            if stat.S_ISLNK(mode):
                raise ImportFormatError(
                    f"Zip archive contains forbidden symlink: {raw_name!r}"
                )
            if mode and mode not in (stat.S_IFREG, stat.S_IFDIR):
                raise ImportFormatError(
                    f"Zip archive contains forbidden special file: {raw_name!r}"
                )

            is_dir = info.is_dir() or raw_name.endswith("/")
            stripped = raw_name.rstrip("/")
            if not stripped:
                continue
            raw_segments = stripped.split("/")
            if any(seg in ("", ".", "..") for seg in raw_segments):
                raise ImportFormatError(
                    f"Zip archive contains path traversal segment: {raw_name!r}"
                )
            if raw_segments[0] not in _ALLOWED_BUNDLE_ROOT_NAMES:
                raise ImportFormatError(
                    f"Zip archive contains disallowed top-level entry: {raw_segments[0]!r}"
                )

            rel_posix = PurePosixPath(*raw_segments)
            dest = (stage_dir / rel_posix).resolve()
            if not dest.is_relative_to(stage_resolved):
                raise ImportFormatError(
                    f"Zip archive path escapes staging directory: {raw_name!r}"
                )

            norm_key = "/".join(raw_segments)
            if is_dir:
                if norm_key in seen_files:
                    raise ImportFormatError(
                        f"Zip archive mixes file and directory for {norm_key!r}"
                    )
                seen_dirs.add(norm_key)
            else:
                if norm_key in seen_dirs:
                    raise ImportFormatError(
                        f"Zip archive mixes directory and file for {norm_key!r}"
                    )
                seen_files.add(norm_key)
                # Ensure no parent prefix is registered as a file
                for i in range(1, len(raw_segments)):
                    parent_key = "/".join(raw_segments[:i])
                    if parent_key in seen_files:
                        raise ImportFormatError(
                            f"Zip archive conflict: {parent_key!r} is both file and parent dir"
                        )
                    seen_dirs.add(parent_key)

            validated_entries.append((info, tuple(raw_segments), is_dir))

        # Extract validated entries manually without relying on zipfile.extractall()
        for info, segments, is_dir in validated_entries:
            dest = stage_dir.joinpath(*segments)
            if is_dir:
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_f, dest.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f, length=65536)


def export_profile(
    data_dir: Path | str,
    dest: Path | str,
    *,
    overwrite: bool = False,
    bundle: bool = False,
    lock_timeout_sec: float = 5.0,
) -> ProfileExportResult:
    """Export portable SQLite profile via parameterized `VACUUM INTO ?` or `--bundle` `.zip` (§7.2)."""
    data_path = Path(data_dir)
    dest_path = Path(dest)
    db_path = data_path / "memory.db"

    if dest_path.exists() and dest_path.is_dir():
        raise ValidationError(f"Export destination is a directory, not a file: {dest_path}")

    # MINOR-1 guard: verify source dir & DB exist BEFORE DataDirLock creates an empty dir/.lock!
    if not data_path.is_dir() or not db_path.is_file():
        raise StorageError(f"Profile database not found: {db_path}")

    with DataDirLock(data_path, op_name="profile_export", timeout_sec=lock_timeout_sec):
        if not db_path.is_file():
            raise StorageError(f"Profile database not found: {db_path}")

        db_resolved = db_path.resolve()
        dest_resolved = dest_path.resolve()
        lock_resolved = (data_path / ".lock").resolve()
        snaps_resolved = (data_path / "snapshots").resolve()
        protected_files = {
            db_resolved,
            (data_path / "memory.db-wal").resolve(),
            (data_path / "memory.db-shm").resolve(),
            (data_path / "memory.db-journal").resolve(),
            (data_path / "profile.json").resolve(),
            lock_resolved,
        }

        if dest_resolved == db_resolved:
            raise ValidationError(
                "Refusing to export profile over the currently open memory.db"
            )
        if dest_resolved in protected_files or dest_resolved.is_relative_to(
            snaps_resolved
        ):
            raise ValidationError(
                f"Refusing to export profile into internal data_dir path: {dest_path}"
            )

        if dest_path.exists() and not overwrite:
            raise StorageError(
                f"Destination already exists (use --overwrite to replace): {dest_path}"
            )

        # Read-only pre-flight checks on source DB (integrity + no stuck status='running')
        src_info = validate_sqlite_db_readonly(db_path)
        if src_info["running_sleep_runs"] > 0:
            raise StorageError(
                f"Refusing to export profile with {src_info['running_sleep_runs']} "
                "interrupted sleep_run(s) in status='running'; run `ai-memory sleep` first "
                "to complete crash recovery."
            )

        if bundle:
            snaps_dir = data_path / "snapshots"
            if not (snaps_dir / ".git").is_dir():
                raise StorageError(
                    f"Cannot export --bundle: snapshots Git repository missing in {snaps_dir}"
                )

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        uid = uuid.uuid4().hex[:8]
        tmp_db = dest_path.parent / f".{dest_path.name}.vacuum.tmp.{os.getpid()}.{uid}"
        tmp_zip = dest_path.parent / f".{dest_path.name}.bundle.tmp.{os.getpid()}.{uid}"

        conn: sqlite3.Connection | None = None
        try:
            # Open normal connection (PRAGMA query_only=ON blocks VACUUM INTO in SQLite)
            conn = sqlite3.connect(str(db_path), isolation_level=None)
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA foreign_keys = ON")
            # Parameterized VACUUM INTO ? (safe with #, %, spaces, quotes on Windows!)
            conn.execute("VACUUM INTO ?", (str(tmp_db),))
            conn.close()
            conn = None

            # Verify exported .db strictly in read-only mode
            exp_info = validate_sqlite_db_readonly(tmp_db)

            if not bundle:
                if dest_path.exists() and not overwrite:
                    raise StorageError(
                        f"Destination already exists (use --overwrite to replace): {dest_path}"
                    )
                os.replace(tmp_db, dest_path)
                final_size = dest_path.stat().st_size
                return ProfileExportResult(
                    dest_path=str(dest_path),
                    bundle=False,
                    size_bytes=final_size,
                    profile_id=exp_info["profile_id"],
                    schema_version=int(exp_info["schema_version"]),
                    integrity_ok=True,
                    snapshots_included=False,
                )

            # Build --bundle .zip archive (memory.db + profile.json + sanitized snapshots/)
            snaps_dir = data_path / "snapshots"
            with zipfile.ZipFile(
                tmp_zip, "w", compression=zipfile.ZIP_DEFLATED
            ) as zf:
                zf.write(tmp_db, arcname="memory.db")

                profile_json_path = data_path / "profile.json"
                if profile_json_path.is_file():
                    zf.write(profile_json_path, arcname="profile.json")
                else:
                    synth = json.dumps(
                        {
                            "profile_id": exp_info["profile_id"],
                            "schema_version": exp_info["schema_version"],
                        },
                        ensure_ascii=False,
                        indent=2,
                        sort_keys=True,
                    ) + "\n"
                    zf.writestr("profile.json", synth)

                # Pack 7 L1 *.jsonl and meta.json
                for fname in (*L1_JSONL_FILES, META_FILENAME):
                    fpath = snaps_dir / fname
                    if fpath.is_file() and not fpath.is_symlink():
                        zf.write(fpath, arcname=f"snapshots/{fname}")

                # Pack sanitized snapshots/.git/ (skip locks, hooks, info, objects/info, symlinks)
                git_dir = snaps_dir / ".git"
                for top_name in sorted(_ALLOWED_GIT_ROOT_NAMES):
                    top_path = git_dir / top_name
                    if not top_path.exists() or top_path.is_symlink():
                        continue
                    if top_path.is_file():
                        zf.write(top_path, arcname=f"snapshots/.git/{top_name}")
                    elif top_path.is_dir():
                        # Emit directory entry itself (e.g., empty refs/ after `git gc`)
                        zf.writestr(f"snapshots/.git/{top_name}/", b"")
                        for cur_root, dirnames, filenames in os.walk(
                            top_path, followlinks=False
                        ):
                            root_p = Path(cur_root)
                            # Prune objects/info and any symlink dirs
                            dirnames[:] = sorted(
                                d
                                for d in dirnames
                                if not (root_p / d).is_symlink()
                                and not (
                                    top_name == "objects"
                                    and root_p == top_path
                                    and d == "info"
                                )
                            )
                            for f in sorted(filenames):
                                if f.endswith(".lock"):
                                    continue
                                fp = root_p / f
                                if fp.is_symlink():
                                    continue
                                rel_inside_git = fp.relative_to(git_dir).as_posix()
                                zf.write(fp, arcname=f"snapshots/.git/{rel_inside_git}")

            if dest_path.exists() and not overwrite:
                raise StorageError(
                    f"Destination already exists (use --overwrite to replace): {dest_path}"
                )
            os.replace(tmp_zip, dest_path)
            final_size = dest_path.stat().st_size
            return ProfileExportResult(
                dest_path=str(dest_path),
                bundle=True,
                size_bytes=final_size,
                profile_id=exp_info["profile_id"],
                schema_version=int(exp_info["schema_version"]),
                integrity_ok=True,
                snapshots_included=True,
            )
        except Exception:
            if conn is not None:
                conn.close()
            if tmp_zip.exists():
                try:
                    tmp_zip.unlink()
                except OSError:
                    pass
            raise
        finally:
            if conn is not None:
                conn.close()
            if tmp_db.exists():
                try:
                    tmp_db.unlink()
                except OSError:
                    pass


def attach_profile(
    src: Path | str,
    data_dir: Path | str,
    *,
    force: bool = False,
    lock_timeout_sec: float = 5.0,
    git_executable: str = "git",
) -> ProfileAttachResult:
    """Attach a portable .db or --bundle .zip profile wholly into `data_dir` (§7.2 п. 2)."""
    src_path = Path(src)
    target_dir = Path(data_dir)
    if not src_path.is_file():
        raise ImportFormatError(f"Profile source file not found: {src_path}")

    is_bundle = src_path.suffix.lower() == ".zip" or zipfile.is_zipfile(src_path)
    target_db = target_dir / "memory.db"

    src_resolved = src_path.resolve()
    if src_resolved == target_db.resolve() or src_resolved.is_relative_to(
        (target_dir / "snapshots").resolve()
    ):
        raise ValidationError(
            "Refusing to attach target memory.db or a file inside target snapshots/ onto itself"
        )

    target_dir.mkdir(parents=True, exist_ok=True)

    with DataDirLock(target_dir, op_name="profile_attach", timeout_sec=lock_timeout_sec):
        has_existing = (target_db.exists() and target_db.stat().st_size > 0) or (
            target_dir / "snapshots" / ".git"
        ).exists()
        if has_existing and not force:
            raise StorageError(
                f"Target data_dir already contains a profile ({target_dir}); "
                "pass --force to replace it."
            )

        warnings: list[str] = []

        # ALL validation, zip extraction, .git allowlist sanitization, git fsck, and RO DB checks
        # happen strictly in an isolated staging directory BEFORE touching target_dir!
        with tempfile.TemporaryDirectory(prefix="ai_memory_attach_stage_") as stage_str:
            stage_dir = Path(stage_str)
            stage_db = stage_dir / "memory.db"
            stage_snapshots = stage_dir / "snapshots"

            if is_bundle:
                _extract_bundle_zip_safely(src_path, stage_dir)
                if not stage_db.is_file() or stage_db.is_symlink():
                    raise ImportFormatError(
                        "Bundle archive is missing regular file memory.db"
                    )
                head_sha, git_warnings = _sanitize_staged_snapshots_git(
                    stage_snapshots, git_executable=git_executable
                )
                warnings.extend(git_warnings)
            else:
                shutil.copy2(src_path, stage_db)
                head_sha = ""

            # Strictly read-only DB validation inside staging
            db_info = validate_sqlite_db_readonly(stage_db)
            if db_info["running_sleep_runs"] > 0:
                raise StorageError(
                    f"Source profile contains {db_info['running_sleep_runs']} "
                    "interrupted sleep_run(s) in status='running'; refusing to attach "
                    "an uncommitted/mid-crash database."
                )

            # --- Staging 100% passed! Commit into target_dir under held .lock ---
            # CRITICAL WAL safety: delete stale -wal / -shm / -journal & old snapshots/
            # strictly BEFORE replacing memory.db!
            for stale_name in ("memory.db-wal", "memory.db-shm", "memory.db-journal"):
                stale_p = target_dir / stale_name
                if stale_p.exists() or stale_p.is_symlink():
                    stale_p.unlink()

            target_snapshots = target_dir / "snapshots"
            if target_snapshots.exists() or target_snapshots.is_symlink():
                _rmtree_force(target_snapshots)

            tmp_target_db = (
                target_dir / f".memory.db.attach.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            )
            try:
                shutil.copy2(stage_db, tmp_target_db)
                os.replace(tmp_target_db, target_db)
            except Exception:
                if tmp_target_db.exists():
                    try:
                        tmp_target_db.unlink()
                    except OSError:
                        pass
                raise

            if is_bundle:
                shutil.copytree(stage_snapshots, target_snapshots)

        # Open attached DB with auto_migrate=True, sync profile.json, finalize snapshots/
        with SQLiteStore(target_dir, auto_migrate=True) as store:
            if not is_bundle:
                max_run_id = int(db_info["max_sleep_run_id"])
                store.set_kv("snapshot_base_sleep_run_id", str(max_run_id))
                current_l1 = store.export_l1_snapshot()
                snaps = GitSnapshotStore(
                    target_dir / "snapshots", git_executable=git_executable
                )
                snap_info = snaps.ensure_initialized(
                    initial_state=current_l1,
                    meta={
                        "snapshot_kind": "attach",
                        "sleep_run_id": None,
                        "event_seq": store.get_event_seq(),
                        "snapshot_base_sleep_run_id": max_run_id,
                    },
                )
                head_sha = snap_info.ref
                final_base_run_id = max_run_id
            else:
                # Preserve original kv_state.snapshot_base_sleep_run_id for full --bundle!
                final_base_run_id = store.get_snapshot_base_sleep_run_id()
                snaps = GitSnapshotStore(
                    target_dir / "snapshots", git_executable=git_executable
                )
                head_sha = snaps.get_head_ref()

            meta = store.init_profile_metadata()
            final_profile_id = str(meta["profile_id"])
            final_schema_version = int(meta["schema_version"])

        return ProfileAttachResult(
            data_dir=str(target_dir),
            source_path=str(src_path),
            bundle=is_bundle,
            profile_id=final_profile_id,
            schema_version=final_schema_version,
            snapshot_base_sleep_run_id=final_base_run_id,
            head_ref=head_sha,
            warnings=tuple(warnings),
        )


def verify_profile(
    data_dir: Path | str,
    *,
    git_executable: str = "git",
) -> ProfileVerifyResult:
    """Strictly read-only health & integrity check of an existing profile directory (§7.3)."""
    data_path = Path(data_dir)
    db_path = data_path / "memory.db"
    errors: list[str] = []
    warnings: list[str] = []

    db_integrity_ok = False
    schema_version: int | None = None
    missing_tables: list[str] = []
    profile_id: str | None = None
    running_sleep_runs = 0

    if not db_path.is_file():
        errors.append(f"memory.db not found in {data_path}")
    else:
        conn: sqlite3.Connection | None = None
        try:
            conn = open_readonly_connection(db_path)
            ic_rows = conn.execute("PRAGMA integrity_check").fetchall()
            db_integrity_ok = len(ic_rows) == 1 and str(ic_rows[0][0]).lower() == "ok"
            if not db_integrity_ok:
                errors.append(
                    "SQLite PRAGMA integrity_check failed: "
                    + "; ".join(str(r[0]) for r in ic_rows[:5])
                )

            schema_version = get_schema_version(conn)
            if schema_version > CURRENT_SCHEMA_VERSION:
                errors.append(
                    f"Unsupported schema user_version={schema_version} "
                    f"(max supported={CURRENT_SCHEMA_VERSION})"
                )
            elif schema_version < 1:
                errors.append(f"Uninitialized schema user_version={schema_version}")

            table_rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
            found_tables = {str(r[0]) for r in table_rows}
            missing_tables = sorted(REQUIRED_TABLES - found_tables)
            if missing_tables:
                errors.append(f"Missing required tables: {missing_tables}")

            if "kv_state" in found_tables:
                row = conn.execute(
                    "SELECT value FROM kv_state WHERE key = 'profile_id'"
                ).fetchone()
                raw_pid = str(row["value"]).strip() if row is not None else ""
                profile_id = raw_pid or None
                if not profile_id:
                    errors.append("Missing profile_id in kv_state")

            if "sleep_runs" in found_tables:
                r_row = conn.execute(
                    "SELECT COUNT(*) FROM sleep_runs WHERE status = 'running'"
                ).fetchone()
                running_sleep_runs = int(r_row[0]) if r_row is not None else 0
                if running_sleep_runs > 0:
                    warnings.append(
                        f"{running_sleep_runs} interrupted sleep_run(s) in status='running'; "
                        "run `ai-memory sleep` to complete crash recovery."
                    )
        except (StorageError, sqlite3.Error) as exc:
            errors.append(f"SQLite read error: {exc}")
        finally:
            if conn is not None:
                conn.close()

    # Verify profile.json
    profile_json_path = data_path / "profile.json"
    profile_json_matches = False
    if not profile_json_path.is_file():
        warnings.append("profile.json not found")
    else:
        try:
            pdata = json.loads(profile_json_path.read_text(encoding="utf-8"))
            if isinstance(pdata, dict) and pdata.get("profile_id") == profile_id and profile_id:
                profile_json_matches = True
            else:
                warnings.append("profile.json profile_id does not match kv_state.profile_id")
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"profile.json is unreadable/invalid JSON: {exc}")

    # Verify snapshots/ git repository (strictly read-only!)
    snaps_dir = data_path / "snapshots"
    snapshots_ok = False
    head_ref: str | None = None
    git_dir = snaps_dir / ".git"
    if not git_dir.is_dir() or git_dir.is_symlink():
        errors.append("snapshots/.git repository missing or not a directory")
    else:
        try:
            fsck = _run_git_raw(
                snaps_dir, ["fsck", "--strict"], git_executable=git_executable
            )
            rev = _run_git_raw(
                snaps_dir,
                ["rev-parse", "--verify", "HEAD^{commit}"],
                git_executable=git_executable,
            )
            if fsck.returncode != 0:
                errors.append(
                    f"snapshots git fsck --strict failed: "
                    f"{fsck.stderr.strip() or fsck.stdout.strip()}"
                )
            elif rev.returncode != 0:
                errors.append(
                    f"snapshots HEAD commit invalid: {rev.stderr.strip() or rev.stdout.strip()}"
                )
            else:
                head_ref = rev.stdout.strip()
                GitSnapshotStore(snaps_dir, git_executable=git_executable).read_snapshot(
                    head_ref
                )
                snapshots_ok = True
        except SnapshotError as exc:
            errors.append(f"snapshots verification failed: {exc}")

    ok = (
        len(errors) == 0
        and db_integrity_ok
        and len(missing_tables) == 0
        and snapshots_ok
    )
    return ProfileVerifyResult(
        ok=ok,
        data_dir=str(data_path),
        db_integrity_ok=db_integrity_ok,
        schema_version=schema_version,
        missing_tables=tuple(missing_tables),
        profile_id=profile_id,
        profile_json_matches=profile_json_matches,
        running_sleep_runs=running_sleep_runs,
        snapshots_ok=snapshots_ok,
        head_ref=head_ref,
        warnings=tuple(warnings),
        errors=tuple(errors),
    )
