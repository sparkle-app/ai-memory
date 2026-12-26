"""Stage 2 gate tests: GitSnapshotStore (canonical JSONL, no_op, dirty index, refs, diff, rollback)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from ai_memory.core.models import L1SnapshotState, Node, Trigger
from ai_memory.errors import InvalidSnapshotRefError
from ai_memory.storage.git_snapshots import (
    L1_JSONL_FILES,
    GitSnapshotStore,
    serialize_l1_state,
    validate_git_ref,
)


def _sample_state(title: str = "WAL mode", *, decay_score: float = 1.0) -> L1SnapshotState:
    node = Node(
        id=42,  # Surrogate ID must NOT appear in nodes.jsonl
        node_id="n_000000000001",
        node_type="decision",
        title=title,
        beacon="SQLite WAL",
        n2_summary="Use SQLite WAL.",
        n1_full="Always run SQLite in WAL mode.",
        extra_levels_json='{"b": "2", "a": "1"}',
        trust_tier="U",
        decay_score=decay_score,  # Derived cache must NOT appear in nodes.jsonl
        created_event_seq=1,
        last_activated_event_seq=1,
        created_at="2026-12-26T00:00:00Z",
        updated_at="2026-12-26T00:00:00Z",
    )
    trig = Trigger(
        trigger_id=99,  # Surrogate trigger_id must NOT appear in triggers.jsonl
        node_id="n_000000000001",
        raw_phrase="WAL",
        normalized_phrase="wal",
        lemmatized_phrase="wal",
        created_at="2026-12-26T00:00:00Z",
    )
    return L1SnapshotState(nodes=(node,), triggers=(trig,))


def test_validate_git_ref_security_allowlist() -> None:
    assert validate_git_ref("HEAD") == "HEAD"
    assert validate_git_ref("HEAD~1") == "HEAD~1"
    assert validate_git_ref("HEAD~999") == "HEAD~999"
    assert validate_git_ref("abcdef1") == "abcdef1"
    assert validate_git_ref("0" * 40) == "0" * 40

    for bad in (
        "",
        "   ",
        "HEAD\n",
        " abcdef1 ",
        "--upload-pack=calc",
        "-n",
        "HEAD~0",
        "HEAD~1000",
        "HEAD..HEAD~1",
        "HEAD@{1}",
        "refs/heads/main",
        "abc123",  # < 7 chars
        "not_hex_sha",
    ):
        with pytest.raises(InvalidSnapshotRefError):
            validate_git_ref(bad)


def test_canonical_jsonl_omits_surrogate_ids_and_decay_score() -> None:
    files_a = serialize_l1_state(_sample_state("WAL", decay_score=1.0))
    files_b = serialize_l1_state(_sample_state("WAL", decay_score=0.87))
    # Changing decay_score produces ZERO diff in nodes.jsonl!
    assert files_a == files_b
    node_rec = json.loads(files_a["nodes.jsonl"].strip())
    assert "id" not in node_rec
    assert "decay_score" not in node_rec
    # extra_levels_json deterministically sort_keys=True
    assert node_rec["extra_levels_json"] == '{"a": "1", "b": "2"}'
    trig_rec = json.loads(files_a["triggers.jsonl"].strip())
    assert "trigger_id" not in trig_rec


def test_git_snapshot_init_attach_noop_dirty_index_and_index_lock(tmp_path: Path) -> None:
    # 1) Empty init + idempotent second call
    snaps_dir = tmp_path / "snapshots"
    store = GitSnapshotStore(snaps_dir)
    info0 = store.ensure_initialized()
    assert info0.committed is True
    assert info0.ref and len(info0.ref) == 40
    info0_again = store.ensure_initialized()
    assert info0_again.committed is False
    assert info0_again.ref == info0.ref

    # 2) Save state -> real commit; repeat identical state -> pure no_op (meta.json untouched!)
    st1 = _sample_state("SQLite WAL v1")
    info1 = store.save(
        "sleep #1",
        {"snapshot_kind": "sleep", "sleep_run_id": 1, "event_seq": 2},
        st1,
    )
    assert info1.committed is True and info1.is_empty is False
    assert info1.ref != info0.ref

    meta_before_noop = (snaps_dir / "meta.json").read_text(encoding="utf-8")
    info_noop = store.save(
        "sleep #2 noop",
        {"snapshot_kind": "sleep", "sleep_run_id": 2, "event_seq": 3},
        st1,
    )
    assert info_noop.committed is False and info_noop.is_empty is True
    assert info_noop.ref == info1.ref
    assert (snaps_dir / "meta.json").read_text(encoding="utf-8") == meta_before_noop

    # 3) H1.7: Dirty .git/index left from an interrupted run before commit must NOT trigger false commit!
    st_dirty = _sample_state("Unsaved crashed sleep")
    dirty_files = serialize_l1_state(st_dirty)
    for fname in L1_JSONL_FILES:
        (snaps_dir / fname).write_text(dirty_files[fname], encoding="utf-8", newline="\n")
    subprocess.run(
        ["git", "add", "--", *L1_JSONL_FILES],
        cwd=str(snaps_dir),
        check=True,
        capture_output=True,
    )
    # Now save identical st1 -> git reset --mixed HEAD + git diff --quiet HEAD -> pure no_op!
    info_after_dirty = store.save(
        "sleep #3 after dirty index",
        {"snapshot_kind": "sleep", "sleep_run_id": 3, "event_seq": 4},
        st1,
    )
    assert info_after_dirty.committed is False and info_after_dirty.is_empty is True
    assert info_after_dirty.ref == info1.ref

    # 4) H1.4 reflexivity: is_strict_ancestor(sha, sha) is False, while init -> info1 is True
    assert store.is_strict_ancestor(info1.ref, info1.ref) is False
    assert store.is_ancestor_or_equal(info1.ref, info1.ref) is True
    assert store.is_strict_ancestor(info0.ref, info1.ref) is True
    assert store.is_strict_ancestor(info1.ref, info0.ref) is False

    # 5) H2.2: read_head_meta() & read_snapshot() work read-only even when .git/index.lock exists!
    index_lock = snaps_dir / ".git" / "index.lock"
    index_lock.write_text("locked", encoding="utf-8")
    try:
        head_meta = store.read_head_meta()
        assert head_meta is not None
        assert head_meta[0] == info1.ref
        assert head_meta[1]["snapshot_kind"] == "sleep"
        assert head_meta[1]["sleep_run_id"] == 1
        loaded = store.read_snapshot(info1.ref)
        assert len(loaded.nodes) == 1 and loaded.nodes[0].title == "SQLite WAL v1"
        assert store.reset_index_best_effort() is False
    finally:
        index_lock.unlink()

    # 6) Structured diff HEAD vs WORKING
    st2 = _sample_state("SQLite WAL v2")
    assert store.has_uncommitted_diff(st2) is True
    diff = store.diff("HEAD", "WORKING", working_state=st2)
    assert diff.is_empty is False
    assert diff.nodes_updated == (("n_000000000001", ("title",)),)

    # 7) H1.9: ensure_initialized with initial_state (single .db attach) commits real L1!
    attach_dir = tmp_path / "attach_snaps"
    attach_store = GitSnapshotStore(attach_dir)
    attach_info = attach_store.ensure_initialized(
        initial_state=st2,
        meta={"snapshot_kind": "attach", "snapshot_base_sleep_run_id": 7},
    )
    assert attach_info.committed is True
    restored_attach = attach_store.read_snapshot(attach_info.ref)
    assert len(restored_attach.nodes) == 1 and restored_attach.nodes[0].title == "SQLite WAL v2"
    _, attach_meta = attach_store.read_head_meta()
    assert attach_meta["snapshot_kind"] == "attach"
    assert attach_meta["snapshot_base_sleep_run_id"] == 7


def test_jsonl_roundtrip_preserves_unicode_line_separators(tmp_path: Path) -> None:
    """MAJOR-1 regression: U+2028 / U+2029 / U+0085 inside text fields never break JSONL."""
    snaps = GitSnapshotStore(tmp_path / "snaps_unicode")
    snaps.ensure_initialized()
    tricky_title = "Line\u2028Sep\u2029Para\x85Nel"
    st = _sample_state(tricky_title)
    info = snaps.save(
        "unicode line sep",
        {"snapshot_kind": "sleep", "sleep_run_id": 1, "event_seq": 1},
        st,
    )
    assert info.committed is True and info.ref is not None
    loaded = snaps.read_snapshot(info.ref)
    assert len(loaded.nodes) == 1
    assert loaded.nodes[0].title == tricky_title
    assert snaps.has_uncommitted_diff(st) is False
    diff = snaps.diff("HEAD~1", "HEAD")
    assert diff.is_empty is False
    assert diff.nodes_added == ("n_000000000001",)
