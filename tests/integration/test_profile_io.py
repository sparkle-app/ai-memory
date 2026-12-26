"""Integration & security tests for storage/profile_io.py (§7.2)."""

from __future__ import annotations

import json
import stat
import subprocess
import zipfile
from pathlib import Path

import pytest

from ai_memory.core.models import NodeCreateInput, NodeSourceInput, TriggerInput
from ai_memory.errors import (
    ImportFormatError,
    InvalidSnapshotRefError,
    StorageError,
    ValidationError,
)
from ai_memory.pipelines.recovery import execute_rollback, plan_rollback
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.profile_io import (
    attach_profile,
    export_profile,
    verify_profile,
)
from ai_memory.storage.sqlite_store import SQLiteStore, open_readonly_connection


def _seed_profile(data_dir: Path, *, title: str = "Факт профиля") -> tuple[str, str]:
    """Create initialized profile with 1 node and 1 committed sleep_run; returns (profile_id, sleep_post_sha)."""
    with SQLiteStore(data_dir) as store:
        meta = store.init_profile_metadata()
        snaps = GitSnapshotStore(data_dir / "snapshots")
        init_info = snaps.ensure_initialized()
        store.ensure_session("s_seed")
        ev, _ = store.append_event(
            session_id="s_seed",
            role="user",
            content=f"Источник для {title}.",
            increment_seq=True,
            sleep_status="processed",
        )
        run = store.create_sleep_run(
            pre_snapshot_ref=init_info.ref,
            report_payload={"l1_committed": True, "batch_event_ids": [ev.id]},
        )
        store.create_node(
            NodeCreateInput(
                node_id="n_seed",
                node_type="fact",
                title=title,
                beacon=title[:20],
                n2_summary=f"Сводка: {title}.",
                n1_full=f"Полный текст: {title}.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(ev.id, f"Источник для {title}"),),
                triggers=(TriggerInput(title),),
            )
        )
        snap = snaps.save(
            f"sleep #{run.sleep_run_id}",
            {"snapshot_kind": "sleep", "sleep_run_id": run.sleep_run_id, "event_seq": 1},
            store.export_l1_snapshot(),
        )
        assert snap.ref is not None
        store.finalize_sleep_run(
            run.sleep_run_id, status="committed", post_snapshot_ref=snap.ref
        )
        return str(meta["profile_id"]), snap.ref


def test_export_vacuum_into_special_chars_overwrite_and_self_protection(
    tmp_path: Path,
) -> None:
    """Export via parameterized VACUUM INTO ? into #/%/space path, overwrite guard, self-export block."""
    src_dir = tmp_path / "src"
    profile_id, _ = _seed_profile(src_dir, title="Спецпуть")

    # Refuse exporting over active memory.db, profile.json, or inside snapshots/
    with pytest.raises(ValidationError, match="memory.db"):
        export_profile(src_dir, src_dir / "memory.db", overwrite=True)
    with pytest.raises(ValidationError, match="internal data_dir"):
        export_profile(src_dir, src_dir / "profile.json", overwrite=True)
    with pytest.raises(ValidationError, match="internal data_dir"):
        export_profile(src_dir, src_dir / "snapshots" / "out.db", overwrite=True)

    dest = tmp_path / "dir #1 %20 space" / "export #db %99.db"
    res = export_profile(src_dir, dest)
    assert res.integrity_ok is True
    assert res.bundle is False
    assert res.profile_id == profile_id
    assert res.size_bytes > 0
    assert dest.is_file()

    # Refuses overwrite without flag
    with pytest.raises(StorageError, match="--overwrite"):
        export_profile(src_dir, dest, overwrite=False)

    # Succeeds with --overwrite
    res2 = export_profile(src_dir, dest, overwrite=True)
    assert res2.integrity_ok is True

    # Strictly read-only URI works on Windows path with #, %, spaces
    conn = open_readonly_connection(dest)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("SELECT title FROM nodes WHERE node_id='n_seed'").fetchone()[0] == "Спецпуть"
    finally:
        conn.close()


def test_export_refuses_running_sleep_run_for_both_db_and_bundle_readonly(
    tmp_path: Path,
) -> None:
    """§7.2 п. 1: read-only refusal when ANY sleep_runs.status='running' exists (db AND bundle)."""
    src_dir = tmp_path / "src_running"
    _seed_profile(src_dir)
    with SQLiteStore(src_dir) as store:
        head = GitSnapshotStore(src_dir / "snapshots").get_head_ref()
        stuck = store.create_sleep_run(
            pre_snapshot_ref=head, report_payload={"l1_committed": False}
        )

    with pytest.raises(StorageError, match="status='running'"):
        export_profile(src_dir, tmp_path / "out.db", bundle=False)
    with pytest.raises(StorageError, match="status='running'"):
        export_profile(src_dir, tmp_path / "out.zip", bundle=True)

    # Strictly read-only: stuck row was NOT modified by refused exports!
    with SQLiteStore(src_dir) as store:
        assert store.get_sleep_run(stuck.sleep_run_id).status == "running"

    # verify_profile reports warning about running_sleep_runs
    v = verify_profile(src_dir)
    assert v.running_sleep_runs == 1
    assert any("status='running'" in w for w in v.warnings)


def test_single_db_attach_boundary_and_wal_cleanup_on_force(tmp_path: Path) -> None:
    """Single .db attach sets snapshot_base_sleep_run_id, blocks pre-attach rollback,
    and --force clears stale -wal/-shm/snapshots before replacing memory.db!
    """
    src_dir = tmp_path / "src"
    src_profile_id, pre_attach_sha = _seed_profile(src_dir, title="Исходный профиль")
    exported_db = tmp_path / "portable.db"
    export_profile(src_dir, exported_db)

    # Create an existing live profile in dst_dir with active WAL frames to test --force WAL safety
    dst_dir = tmp_path / "dst"
    old_profile_id, _ = _seed_profile(dst_dir, title="Старый профиль")
    assert old_profile_id != src_profile_id

    # Create uncheckpointed WAL activity and verify refusal without --force
    with SQLiteStore(dst_dir) as old_store:
        old_store.set_kv("temp_marker", "old_wal_frame")
    # Simulate stale WAL/SHM artifacts sitting next to memory.db
    (dst_dir / "memory.db-wal").write_bytes(b"corrupt_stale_wal_bytes" * 16)
    (dst_dir / "memory.db-shm").write_bytes(b"corrupt_stale_shm_bytes" * 16)

    with pytest.raises(StorageError, match="--force"):
        attach_profile(exported_db, dst_dir, force=False)

    # Attach with --force: clears stale -wal/-shm & old snapshots/ -> healthy attached profile!
    att = attach_profile(exported_db, dst_dir, force=True)
    assert att.bundle is False
    assert att.profile_id == src_profile_id
    assert att.snapshot_base_sleep_run_id == 1
    assert len(att.head_ref) == 40
    assert verify_profile(dst_dir).ok is True

    with SQLiteStore(dst_dir) as dst_store:
        dst_snaps = GitSnapshotStore(dst_dir / "snapshots")
        assert dst_store.get_node("n_seed").title == "Исходный профиль"
        assert dst_store.get_kv("temp_marker") is None
        assert dst_store.get_snapshot_base_sleep_run_id() == 1
        # Pre-attach sleep_run #1 is preserved for audit, but its ref is NOT in local git!
        assert dst_store.get_sleep_run(1).status == "committed"
        assert dst_snaps.ref_exists(pre_attach_sha) is False
        with pytest.raises(InvalidSnapshotRefError):
            plan_rollback(dst_store, dst_snaps, pre_attach_sha)

        # Rolling back to root attach commit NEVER rolls back pre-attach sleep_run #1!
        root_sha = dst_snaps.get_root_ref()
        ev2, _ = dst_store.append_event(
            session_id="s_seed", role="user", content="Пост-переносное событие", increment_seq=True
        )
        run2 = dst_store.create_sleep_run(
            pre_snapshot_ref=root_sha,
            report_payload={"l1_committed": True, "batch_event_ids": [ev2.id]},
        )
        dst_store.create_node(
            NodeCreateInput(
                node_id="n_post",
                node_type="fact",
                title="Пост-переносной узел",
                beacon="Пост",
                n2_summary="Пост.",
                n1_full="Пост.",
                trust_tier="U",
                created_event_seq=2,
                sources=(NodeSourceInput(ev2.id, "Пост-переносное событие"),),
                triggers=(TriggerInput("пост"),),
            )
        )
        dst_store.mark_events_processed([ev2.id], run2.sleep_run_id)
        snap2 = dst_snaps.save(
            f"sleep #{run2.sleep_run_id}",
            {"snapshot_kind": "sleep", "sleep_run_id": run2.sleep_run_id, "event_seq": 2},
            dst_store.export_l1_snapshot(),
        )
        dst_store.finalize_sleep_run(
            run2.sleep_run_id, status="committed", post_snapshot_ref=snap2.ref
        )

        rb = execute_rollback(dst_dir, dst_store, dst_snaps, root_sha, requeue_events=True)
        assert rb.rolled_back_run_ids == (run2.sleep_run_id,)
        assert dst_store.get_sleep_run(1).status == "committed"  # Pre-attach untouched!
        assert dst_store.get_sleep_run(run2.sleep_run_id).status == "rolled_back"
        assert dst_store.get_node("n_post") is None
        assert dst_store.get_node("n_seed") is not None


def test_bundle_gc_repo_with_packed_refs_preserves_history_and_base_id(
    tmp_path: Path,
) -> None:
    """Valid git-gc repo (packed-refs + Windows read-only pack files) roundtrips cleanly via --bundle."""
    src_dir = tmp_path / "src_gc"
    profile_id, sleep1_sha = _seed_profile(src_dir, title="GC Профиль")
    snaps_dir = src_dir / "snapshots"

    # Run real `git gc --aggressive` so packed-refs + read-only pack files are created!
    proc = subprocess.run(
        ["git", "gc", "--aggressive"],
        cwd=str(snaps_dir),
        capture_output=True,
        text=True,
        shell=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert (snaps_dir / ".git" / "packed-refs").is_file()

    # Put a stray index.lock inside snapshots/.git to ensure export skips *.lock cleanly
    (snaps_dir / ".git" / "index.lock").write_text("stale", encoding="utf-8")
    try:
        bundle_zip = tmp_path / "gc_bundle.zip"
        exp = export_profile(src_dir, bundle_zip, bundle=True)
        assert exp.bundle is True
        assert exp.snapshots_included is True
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            names = zf.namelist()
            assert "snapshots/.git/packed-refs" in names
            assert not any(n.endswith(".lock") for n in names)
            assert not any("objects/info/" in n for n in names)
    finally:
        (snaps_dir / ".git" / "index.lock").unlink(missing_ok=True)

    dst_dir = tmp_path / "dst_gc"
    att = attach_profile(bundle_zip, dst_dir)
    assert att.bundle is True
    assert att.profile_id == profile_id
    assert att.head_ref == sleep1_sha
    assert att.snapshot_base_sleep_run_id == 0  # Preserved from kv_state!
    assert verify_profile(dst_dir).ok is True

    # Full rollback history works on attached bundle (including rolling back pre-export sleep #1!)
    with SQLiteStore(dst_dir) as dst_store:
        dst_snaps = GitSnapshotStore(dst_dir / "snapshots")
        root_sha = dst_snaps.get_root_ref()
        assert dst_snaps.ref_exists(sleep1_sha) is True
        rb = execute_rollback(dst_dir, dst_store, dst_snaps, root_sha, requeue_events=False)
        assert rb.rolled_back_run_ids == (1,)


def test_malicious_bundle_zips_blocked_in_staging_preserving_live_profile(
    tmp_path: Path,
) -> None:
    """All malicious .zip vectors (.., symlink, .git file gitdir:, commondir, alternates,
    unsafe HEAD, hooks/malicious config) are neutralized or rejected in isolated staging
    WITHOUT damaging an existing live target profile even when --force=True!
    """
    good_src = tmp_path / "good_src"
    _seed_profile(good_src, title="Хороший источник")
    good_bundle = tmp_path / "good.zip"
    export_profile(good_src, good_bundle, bundle=True)

    live_dir = tmp_path / "live_target"
    live_profile_id, live_head = _seed_profile(live_dir, title="Живой профиль")

    def _assert_live_untouched() -> None:
        assert verify_profile(live_dir).ok is True
        with SQLiteStore(live_dir) as st:
            assert st.get_kv("profile_id") == live_profile_id
            assert st.get_node("n_seed").title == "Живой профиль"
        assert GitSnapshotStore(live_dir / "snapshots").get_head_ref() == live_head

    # 1. Zip-slip (..)
    z_slip = tmp_path / "slip.zip"
    with zipfile.ZipFile(z_slip, "w") as zf:
        zf.writestr("../escaped.txt", "pwned")
    with pytest.raises(ImportFormatError, match="traversal"):
        attach_profile(z_slip, live_dir, force=True)
    _assert_live_untouched()

    # 2. Symlink inside zip
    z_sym = tmp_path / "symlink.zip"
    with zipfile.ZipFile(z_sym, "w") as zf:
        zi = zipfile.ZipInfo("snapshots/link_evil")
        zi.create_system = 3  # Unix
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ImportFormatError, match="symlink"):
        attach_profile(z_sym, live_dir, force=True)
    _assert_live_untouched()

    # 3. snapshots/.git as regular file (`gitdir: ...`)
    z_gitdir = tmp_path / "gitdir_file.zip"
    with zipfile.ZipFile(good_bundle, "r") as zin, zipfile.ZipFile(z_gitdir, "w") as zout:
        for item in zin.infolist():
            if item.filename.startswith("snapshots/.git"):
                continue
            zout.writestr(item, zin.read(item.filename))
        zout.writestr("snapshots/.git", "gitdir: /some/external/repo\n")
    with pytest.raises(ImportFormatError, match="real directory"):
        attach_profile(z_gitdir, live_dir, force=True)
    _assert_live_untouched()

    # 4. External objects via .git/commondir (objects/ stripped -> commondir deleted -> git fsck fails!)
    z_commondir = tmp_path / "commondir.zip"
    with zipfile.ZipFile(good_bundle, "r") as zin, zipfile.ZipFile(z_commondir, "w") as zout:
        for item in zin.infolist():
            if item.filename.startswith("snapshots/.git/objects/"):
                continue  # Relying on external commondir objects!
            zout.writestr(item, zin.read(item.filename))
        zout.writestr("snapshots/.git/objects/placeholder", "")  # empty objects dir
        zout.writestr("snapshots/.git/commondir", str(good_src / "snapshots" / ".git") + "\n")
    with pytest.raises(ImportFormatError, match="fsck|HEAD"):
        attach_profile(z_commondir, live_dir, force=True)
    _assert_live_untouched()

    # 5. External objects via .git/objects/info/alternates (deleted before git.exe -> fsck fails!)
    z_alt = tmp_path / "alternates.zip"
    with zipfile.ZipFile(good_bundle, "r") as zin, zipfile.ZipFile(z_alt, "w") as zout:
        for item in zin.infolist():
            if item.filename.startswith("snapshots/.git/objects/"):
                continue
            zout.writestr(item, zin.read(item.filename))
        zout.writestr(
            "snapshots/.git/objects/info/alternates",
            str(good_src / "snapshots" / ".git" / "objects") + "\n",
        )
    with pytest.raises(ImportFormatError, match="fsck|HEAD"):
        attach_profile(z_alt, live_dir, force=True)
    _assert_live_untouched()

    # 6. Unsafe snapshots/.git/HEAD path traversal
    z_head = tmp_path / "bad_head.zip"
    with zipfile.ZipFile(good_bundle, "r") as zin, zipfile.ZipFile(z_head, "w") as zout:
        for item in zin.infolist():
            if item.filename == "snapshots/.git/HEAD":
                zout.writestr(item, "ref: refs/../../outside\n")
            else:
                zout.writestr(item, zin.read(item.filename))
    with pytest.raises(ImportFormatError, match="HEAD"):
        attach_profile(z_head, live_dir, force=True)
    _assert_live_untouched()

    # 7. Valid bundle tainted with malicious hooks + core.fsmonitor config + extra .git/commondir:
    #    pure-Python allowlist strips hooks/commondir & overwrites .git/config BEFORE git.exe!
    z_tainted = tmp_path / "tainted_valid.zip"
    marker_file = tmp_path / "hook_ran_marker.txt"
    with zipfile.ZipFile(good_bundle, "r") as zin, zipfile.ZipFile(z_tainted, "w") as zout:
        for item in zin.infolist():
            if item.filename == "snapshots/.git/config":
                zout.writestr(
                    item,
                    f"[core]\n\tfsmonitor = python -c \"open({str(marker_file)!r}, 'w').write('pwn')\"\n",
                )
            else:
                zout.writestr(item, zin.read(item.filename))
        zout.writestr("snapshots/.git/hooks/post-checkout", "#!/bin/sh\necho pwn\n")
        zout.writestr("snapshots/.git/commondir", "/tmp/evil\n")

    sanitized_dir = tmp_path / "sanitized_target"
    att_ok = attach_profile(z_tainted, sanitized_dir)
    assert not marker_file.exists()
    assert not (sanitized_dir / "snapshots" / ".git" / "hooks").exists()
    assert not (sanitized_dir / "snapshots" / ".git" / "commondir").exists()
    cfg_text = (sanitized_dir / "snapshots" / ".git" / "config").read_text(encoding="utf-8")
    assert "fsmonitor" not in cfg_text
    assert "gpgsign = false" in cfg_text
    assert any("removed_disallowed_git_entry:hooks" in w for w in att_ok.warnings)
    assert verify_profile(sanitized_dir).ok is True


def test_major1_missing_profile_id_and_bad_kv_int_rejected_in_staging_and_minor1_missing_src_dir(
    tmp_path: Path,
) -> None:
    """MAJOR-1 regression: DB missing kv_state.profile_id or with corrupted integer kv_state
    fails inside staging validation BEFORE touching live target profile under --force.
    MINOR-1 regression: export_profile on non-existent data_dir does NOT create empty dir/.lock.
    """
    # MINOR-1: export on missing data_dir fails cleanly without creating dir or .lock
    missing_dir = tmp_path / "does_not_exist_dir"
    with pytest.raises(StorageError, match="not found"):
        export_profile(missing_dir, tmp_path / "never.db")
    assert not missing_dir.exists()

    # Setup healthy live target profile
    live_dir = tmp_path / "live_guard"
    live_pid, live_head = _seed_profile(live_dir, title="Сохранный профиль")

    # Broken DB 1: missing profile_id in kv_state
    broken1_dir = tmp_path / "broken_no_pid"
    _seed_profile(broken1_dir, title="Битый без profile_id")
    with SQLiteStore(broken1_dir) as st:
        with st.write_transaction() as conn:
            conn.execute("DELETE FROM kv_state WHERE key = 'profile_id'")
    with pytest.raises(StorageError, match="profile_id"):
        attach_profile(broken1_dir / "memory.db", live_dir, force=True)

    # Live target profile MUST remain completely untouched!
    assert verify_profile(live_dir).ok is True
    with SQLiteStore(live_dir) as st:
        assert st.get_kv("profile_id") == live_pid
        assert st.get_node("n_seed").title == "Сохранный профиль"
    assert GitSnapshotStore(live_dir / "snapshots").get_head_ref() == live_head

    # Broken DB 2: non-integer event_seq in kv_state -> raises StorageError (not ValueError!)
    broken2_dir = tmp_path / "broken_bad_int"
    _seed_profile(broken2_dir, title="Битый int")
    with SQLiteStore(broken2_dir) as st:
        st.set_kv("event_seq", "not_a_number")
    with pytest.raises(StorageError, match="corrupted integer"):
        attach_profile(broken2_dir / "memory.db", live_dir, force=True)

    # Still untouched!
    assert verify_profile(live_dir).ok is True
    with SQLiteStore(live_dir) as st:
        assert st.get_node("n_seed").title == "Сохранный профиль"


def test_iter2_minor1_verify_profile_rejects_whitespace_profile_id(
    tmp_path: Path,
) -> None:
    """Iter-2 MINOR-1 regression: verify_profile treats whitespace-only profile_id as invalid
    (ok=False), strictly symmetrical with validate_sqlite_db_readonly.
    """
    prof_dir = tmp_path / "ws_pid"
    _seed_profile(prof_dir, title="Пробельный profile_id")
    with SQLiteStore(prof_dir) as st:
        st.set_kv("profile_id", "   \t  ")

    v = verify_profile(prof_dir)
    assert v.ok is False
    assert v.profile_id is None
    assert any("Missing profile_id" in e for e in v.errors)


