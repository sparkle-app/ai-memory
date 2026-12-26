"""Cross-platform exclusive file lock (<data_dir>/.lock) on pure stdlib.

Windows (`msvcrt.locking`): locks sentinel byte 0 exclusively while storing
JSON owner metadata starting at byte offset 1, so contending processes can read
owner details without hitting ERROR_LOCK_VIOLATION on byte 0.

POSIX (`fcntl.flock`): locks the file descriptor exclusively with LOCK_EX|LOCK_NB
and stores the exact same layout (1-byte sentinel + JSON metadata from offset 1).

The lock file is never unlinked on release to prevent inode races across processes.
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

from ai_memory.errors import LockAcquisitionError

if os.name == "nt":
    import msvcrt
else:
    import fcntl

_SENTINEL_BYTE = b"\n"
_POLL_INTERVAL_SEC = 0.02


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _try_lock_fd(fd: int) -> bool:
    if os.name == "nt":
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    else:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False


def _unlock_fd(fd: int) -> None:
    if os.name == "nt":
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _read_owner_metadata(lock_path: Path) -> dict[str, Any]:
    """Best-effort read of JSON metadata stored after sentinel byte 0."""
    try:
        with lock_path.open("rb") as fh:
            fh.seek(1)
            raw = fh.read(4096)
    except OSError:
        return {}
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _write_owner_metadata(fd: int, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    os.lseek(fd, 0, os.SEEK_SET)
    os.write(fd, _SENTINEL_BYTE)
    os.write(fd, encoded)
    os.ftruncate(fd, 1 + len(encoded))
    os.fsync(fd)


def _clear_owner_metadata(fd: int) -> None:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, _SENTINEL_BYTE)
        os.ftruncate(fd, 1)
    except OSError:
        pass


class DataDirLock:
    """Exclusive cross-process and intra-process mutex backed by <data_dir>/.lock."""

    def __init__(
        self,
        data_dir: Path | str,
        *,
        op_name: str,
        timeout_sec: float = 5.0,
    ) -> None:
        if not isinstance(op_name, str) or not op_name.strip():
            raise ValueError("op_name must be a non-empty string")
        if (
            not isinstance(timeout_sec, (int, float))
            or isinstance(timeout_sec, bool)
            or not math.isfinite(float(timeout_sec))
            or timeout_sec < 0
        ):
            raise ValueError("timeout_sec must be a finite number >= 0 (not bool)")
        self.data_dir = Path(data_dir)
        self.lock_path = self.data_dir / ".lock"
        self.op_name = op_name.strip()
        self.timeout_sec = float(timeout_sec)
        self._fd: int | None = None

    @property
    def is_locked(self) -> bool:
        return self._fd is not None

    def acquire(self) -> DataDirLock:
        if self._fd is not None:
            raise LockAcquisitionError(
                str(self.lock_path),
                owner_pid=os.getpid(),
                owner_op=self.op_name,
                message=f"Lock {self.lock_path} is already held by this instance",
            )

        self.data_dir.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY

        fd = os.open(str(self.lock_path), flags, 0o600)
        deadline = time.monotonic() + self.timeout_sec
        acquired = False

        try:
            while True:
                if _try_lock_fd(fd):
                    acquired = True
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(_POLL_INTERVAL_SEC, remaining))

            if not acquired:
                meta = _read_owner_metadata(self.lock_path)
                owner_pid = meta.get("pid") if isinstance(meta.get("pid"), int) else None
                owner_op = meta.get("op_name") if isinstance(meta.get("op_name"), str) else None
                started_at = (
                    meta.get("started_at") if isinstance(meta.get("started_at"), str) else None
                )
                raise LockAcquisitionError(
                    str(self.lock_path),
                    owner_pid=owner_pid,
                    owner_op=owner_op,
                    started_at=started_at,
                )

            _write_owner_metadata(
                fd,
                {
                    "pid": os.getpid(),
                    "op_name": self.op_name,
                    "started_at": _utc_now_iso(),
                },
            )
            self._fd = fd
            return self
        except BaseException:
            if acquired:
                _clear_owner_metadata(fd)
                try:
                    _unlock_fd(fd)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass
            raise

    def release(self) -> None:
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        try:
            _clear_owner_metadata(fd)
            _unlock_fd(fd)
        finally:
            os.close(fd)

    def __enter__(self) -> DataDirLock:
        return self.acquire()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.release()
