"""Stage 1 gate tests: cross-platform <data_dir>/.lock (intra-process and cross-process)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ai_memory.core.locks import DataDirLock
from ai_memory.errors import LockAcquisitionError


def test_lock_acquire_release_and_same_process_contention(tmp_path: Path) -> None:
    lock1 = DataDirLock(tmp_path, op_name="sleep", timeout_sec=0.1)
    lock2 = DataDirLock(tmp_path, op_name="chat", timeout_sec=0.1)

    with lock1:
        assert lock1.is_locked is True
        assert (tmp_path / ".lock").is_file()
        with pytest.raises(LockAcquisitionError) as exc_info:
            lock2.acquire()
        err = exc_info.value
        assert err.owner_pid == os.getpid()
        assert err.owner_op == "sleep"
        assert err.started_at is not None

    assert lock1.is_locked is False

    # Re-acquiring after clean release succeeds.
    with lock2:
        assert lock2.is_locked is True


def test_lock_releases_on_exception_inside_context(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        with DataDirLock(tmp_path, op_name="rollback", timeout_sec=0.1):
            raise RuntimeError("boom")

    with DataDirLock(tmp_path, op_name="chat", timeout_sec=0.1) as lock:
        assert lock.is_locked is True


def test_lock_rejects_invalid_timeout_values(tmp_path: Path) -> None:
    for bad_timeout in (True, False, -0.1, float("nan"), float("inf"), float("-inf"), "1.0"):
        with pytest.raises(ValueError):
            DataDirLock(tmp_path, op_name="sleep", timeout_sec=bad_timeout)  # type: ignore[arg-type]


def test_lock_cross_process_contention_reports_owner_pid(tmp_path: Path) -> None:
    """S15 lock invariant: second OS process fails cleanly with LockAcquisitionError."""
    ready_file = tmp_path / "lock_ready"
    release_file = tmp_path / "release_now"

    holder_script = f"""
import os, pathlib, time
from ai_memory.core.locks import DataDirLock
ready = pathlib.Path({str(ready_file)!r})
release = pathlib.Path({str(release_file)!r})
with DataDirLock({str(tmp_path)!r}, op_name="sleep_holder", timeout_sec=2.0):
    ready.write_text(str(os.getpid()), encoding="utf-8")
    deadline = time.monotonic() + 10.0
    while not release.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 5.0
        while not ready_file.exists() and time.monotonic() < deadline:
            assert proc.poll() is None, f"Holder exited early: {proc.stderr.read()}"
            time.sleep(0.02)
        assert ready_file.exists(), "Holder process did not acquire lock in time"
        holder_pid = int(ready_file.read_text(encoding="utf-8").strip())

        with pytest.raises(LockAcquisitionError) as exc_info:
            DataDirLock(tmp_path, op_name="chat_contender", timeout_sec=0.15).acquire()

        err = exc_info.value
        assert err.owner_pid == holder_pid
        assert err.owner_op == "sleep_holder"
        assert err.started_at is not None

        release_file.write_text("go", encoding="utf-8")
        stdout, stderr = proc.communicate(timeout=5.0)
        assert proc.returncode == 0, f"Holder failed: {stdout} {stderr}"

        # Once holder exits, lock is immediately available.
        with DataDirLock(tmp_path, op_name="after_holder", timeout_sec=0.5) as lock:
            assert lock.is_locked is True
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=5.0)
