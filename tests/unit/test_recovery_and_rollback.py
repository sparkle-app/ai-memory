"""Stage 2 gate tests: crash recovery (3 branches), 4-rule rollback, manual L0/conflicts/merge."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_memory.config import ForgettingConfig
from ai_memory.core.models import (
    ConflictCandidate,
    NodeCreateInput,
    NodeSourceInput,
    TriggerInput,
)
from ai_memory.errors import ConflictStateError
from ai_memory.pipelines.recovery import (
    execute_rollback,
    plan_rollback,
    recover_interrupted_sleep_runs,
)
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.sqlite_store import SQLiteStore


def _make_node(
    nid: str,
    event_id: int,
    *,
    title: str = "Fact",
    trust_tier: str = "U",
    created_seq: int = 1,
    cluster_id: str | None = None,
) -> NodeCreateInput:
    return NodeCreateInput(
        node_id=nid,
        node_type="fact",
        title=title,
        beacon=title[:20],
        n2_summary=f"Summary of {title}",
        n1_full=f"Full text of {title}",
        trust_tier=trust_tier,  # type: ignore[arg-type]
        created_event_seq=created_seq,
        sources=(NodeSourceInput(event_id=event_id, evidence_quote=title),),
        triggers=(TriggerInput(title),),
        cluster_id=cluster_id,
    )


def _simulate_committed_sleep(
    store: SQLiteStore,
    snaps: GitSnapshotStore,
    *,
    batch_event_ids: list[int],
    add_nodes: list[dict],
    compress_by_id: dict[str, dict],
) -> tuple[int, str, str]:
    """Helper mimicking Phase 4 two-phase commit (running -> save -> committed)."""
    live = store.export_l1_snapshot()
    if snaps.has_uncommitted_diff(live):
        cp = snaps.save(
            "manual-checkpoint-before-sleep",
            {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": store.get_event_seq()},
            live,
        )
        pre_ref = cp.ref
    else:
        pre_ref = snaps.get_head_ref()
    assert pre_ref is not None

    run = store.create_sleep_run(
        pre_snapshot_ref=pre_ref,
        report_payload={
            "l1_committed": False,
            "batch_event_ids": batch_event_ids,
            "pre_sleep_cycle_count": store.get_sleep_cycle_count(),
        },
    )
    store.apply_l1_mutations_atomic(
        sleep_run_id=run.sleep_run_id,
        batch_event_ids=batch_event_ids,
        add_nodes=add_nodes,
        compress_by_id=compress_by_id,
    )
    post_info = snaps.save(
        f"sleep #{run.sleep_run_id}",
        {
            "snapshot_kind": "sleep",
            "sleep_run_id": run.sleep_run_id,
            "event_seq": store.get_event_seq(),
        },
        store.export_l1_snapshot(),
    )
    if post_info.committed:
        store.finalize_sleep_run(
            run.sleep_run_id, status="committed", post_snapshot_ref=post_info.ref
        )
    else:
        store.finalize_sleep_run(run.sleep_run_id, status="no_op")
    return run.sleep_run_id, pre_ref, post_info.ref or pre_ref


def test_crash_recovery_all_three_branches(tmp_path: Path) -> None:
    """H1.3 + H2.2: pre-commit preserves manual edits; post-git-commit rolls forward;
    post-SQLite-COMMIT pre-git-commit restores via read-only git show even with index.lock.
    """
    with SQLiteStore(tmp_path) as store:
        snaps = GitSnapshotStore(tmp_path / "snapshots")
        snaps.ensure_initialized()
        store.ensure_session("s1")
        e1, _ = store.append_event(session_id="s1", role="user", content="Fact one", increment_seq=True)
        e2, _ = store.append_event(session_id="s1", role="user", content="Fact two", increment_seq=True)
        e3, _ = store.append_event(session_id="s1", role="user", content="Fact three", increment_seq=True)

        # Baseline node committed in sleep #1
        _, _, c1 = _simulate_committed_sleep(
            store,
            snaps,
            batch_event_ids=[e1.id],
            add_nodes=[
                {
                    "draft_id": "d1",
                    "node_type": "fact",
                    "title": "Fact one",
                    "n1_full": "Fact one full",
                    "trust_tier": "U",
                    "triggers": ["Fact one"],
                    "sources": [{"event_id": e1.id, "quote": "Fact one"}],
                    "created_event_seq": 1,
                }
            ],
            compress_by_id={"d1": {"n2_summary": "Sum1", "beacon": "Fact one", "extra_levels": {}}},
        )
        n1_id = store.export_l1_snapshot().nodes[0].node_id

        # BRANCH 1 (H1.3): Crash BEFORE Phase 4 COMMIT (l1_committed=false), followed by manual L0 pin
        r_pre = store.create_sleep_run(
            pre_snapshot_ref=c1,
            report_payload={"l1_committed": False, "batch_event_ids": [e2.id], "pre_sleep_cycle_count": 1},
        )
        store.pin_node_l0(n1_id)
        assert store.get_node(n1_id).l0_status == "pinned"

        rec1 = recover_interrupted_sleep_runs(store, snaps)
        assert len(rec1.actions) == 1
        assert rec1.actions[0].action == "marked_failed_pre_commit"
        assert store.get_sleep_run(r_pre.sleep_run_id).status == "failed"
        # Manual pin MUST survive untouched!
        assert store.get_node(n1_id).l0_status == "pinned"

        # Checkpoint the pin before Branch 2
        cp_pin = snaps.save(
            "manual-checkpoint-before-sleep",
            {"snapshot_kind": "manual_checkpoint", "sleep_run_id": None, "event_seq": store.get_event_seq()},
            store.export_l1_snapshot(),
        )
        assert cp_pin.ref is not None

        # BRANCH 2 (H2.2): Crash AFTER git commit, BEFORE finalizing UPDATE sleep_runs
        r_fwd = store.create_sleep_run(
            pre_snapshot_ref=cp_pin.ref,
            report_payload={"l1_committed": False, "batch_event_ids": [e2.id], "pre_sleep_cycle_count": 1},
        )
        store.apply_l1_mutations_atomic(
            sleep_run_id=r_fwd.sleep_run_id,
            batch_event_ids=[e2.id],
            add_nodes=[
                {
                    "draft_id": "d2",
                    "node_type": "fact",
                    "title": "Fact two",
                    "n1_full": "Fact two full",
                    "trust_tier": "U",
                    "triggers": ["Fact two"],
                    "sources": [{"event_id": e2.id, "quote": "Fact two"}],
                    "created_event_seq": 2,
                }
            ],
            compress_by_id={"d2": {"n2_summary": "Sum2", "beacon": "Fact two", "extra_levels": {}}},
        )
        git_c2 = snaps.save(
            f"sleep #{r_fwd.sleep_run_id}",
            {"snapshot_kind": "sleep", "sleep_run_id": r_fwd.sleep_run_id, "event_seq": 2},
            store.export_l1_snapshot(),
        )
        assert git_c2.committed and git_c2.ref is not None
        # Process crashes before store.finalize_sleep_run(...)!
        assert store.get_sleep_run(r_fwd.sleep_run_id).status == "running"

        rec2 = recover_interrupted_sleep_runs(store, snaps)
        assert len(rec2.actions) == 1
        assert rec2.actions[0].action == "rolled_forward_committed"
        run_fwd_after = store.get_sleep_run(r_fwd.sleep_run_id)
        assert run_fwd_after.status == "committed"
        assert run_fwd_after.post_snapshot_ref == git_c2.ref
        assert len(store.export_l1_snapshot().nodes) == 2

        # BRANCH 3: Crash AFTER SQLite COMMIT (l1_committed=true), BEFORE git commit (with .git/index.lock!)
        pre_cycles = store.get_sleep_cycle_count()
        r_rb = store.create_sleep_run(
            pre_snapshot_ref=git_c2.ref,
            report_payload={"l1_committed": False, "batch_event_ids": [e3.id], "pre_sleep_cycle_count": pre_cycles},
        )
        store.apply_l1_mutations_atomic(
            sleep_run_id=r_rb.sleep_run_id,
            batch_event_ids=[e3.id],
            add_nodes=[
                {
                    "draft_id": "d3",
                    "node_type": "fact",
                    "title": "Fact three",
                    "n1_full": "Fact three full",
                    "trust_tier": "U",
                    "triggers": ["Fact three"],
                    "sources": [{"event_id": e3.id, "quote": "Fact three"}],
                    "created_event_seq": 3,
                }
            ],
            compress_by_id={"d3": {"n2_summary": "Sum3", "beacon": "Fact three", "extra_levels": {}}},
        )
        assert store.get_event(e3.id).sleep_status == "processed"
        assert len(store.export_l1_snapshot().nodes) == 3

        index_lock = tmp_path / "snapshots" / ".git" / "index.lock"
        index_lock.write_text("stale lock", encoding="utf-8")
        try:
            rec3 = recover_interrupted_sleep_runs(store, snaps)
        finally:
            index_lock.unlink()

        assert len(rec3.actions) == 1
        assert rec3.actions[0].action == "rolled_back_after_commit"
        assert rec3.actions[0].requeued_events == 1
        assert store.get_sleep_run(r_rb.sleep_run_id).status == "failed"
        assert store.get_event(e3.id).sleep_status == "pending"
        assert store.get_sleep_cycle_count() == pre_cycles
        assert len(store.export_l1_snapshot().nodes) == 2


def test_rollback_four_rules_head_tilde_shift_guard_and_h1_5_warning(
    tmp_path: Path,
) -> None:
    """S13 + H1.4 + H1.5: HEAD~1 canonicalized before checkpoint, rolled_back warning,
    skipped events never requeued, event_seq never decreases, snapshot_base_sleep_run_id respected.
    """
    with SQLiteStore(tmp_path) as store:
        snaps = GitSnapshotStore(tmp_path / "snapshots")
        snaps.ensure_initialized()
        store.ensure_session("s1")
        e1, _ = store.append_event(session_id="s1", role="user", content="Alpha one", increment_seq=True)
        e_skip, _ = store.append_event(
            session_id="s1", role="tool", tool_name="expand_node", content="echo", sleep_status="skipped", event_seq=1
        )
        e2, _ = store.append_event(session_id="s1", role="user", content="Beta two", increment_seq=True)
        e3, _ = store.append_event(session_id="s1", role="user", content="Gamma three", increment_seq=True)

        # Sleep #1 (C1)
        r1, _, c1 = _simulate_committed_sleep(
            store,
            snaps,
            batch_event_ids=[e1.id],
            add_nodes=[
                {
                    "draft_id": "d1",
                    "node_type": "fact",
                    "title": "Alpha one",
                    "n1_full": "Alpha one full",
                    "trust_tier": "U",
                    "triggers": ["Alpha one"],
                    "sources": [{"event_id": e1.id, "quote": "Alpha one"}],
                    "created_event_seq": 1,
                }
            ],
            compress_by_id={"d1": {"n2_summary": "SumA", "beacon": "Alpha one", "extra_levels": {}}},
        )
        # Sleep #2 (C2)
        r2, _, c2 = _simulate_committed_sleep(
            store,
            snaps,
            batch_event_ids=[e2.id],
            add_nodes=[
                {
                    "draft_id": "d2",
                    "node_type": "fact",
                    "title": "Beta two",
                    "n1_full": "Beta two full",
                    "trust_tier": "U",
                    "triggers": ["Beta two"],
                    "sources": [{"event_id": e2.id, "quote": "Beta two"}],
                    "created_event_seq": 2,
                }
            ],
            compress_by_id={"d2": {"n2_summary": "SumB", "beacon": "Beta two", "extra_levels": {}}},
        )
        assert len(store.export_l1_snapshot().nodes) == 2

        # Unsaved manual pin on node 1, then rollback("HEAD~1") -> MUST resolve to C1 BEFORE checkpoint (H1.4)!
        n1_id = store.export_l1_snapshot().nodes[0].node_id
        store.pin_node_l0(n1_id)

        rb1 = execute_rollback(tmp_path, store, snaps, "HEAD~1", requeue_events=True)
        assert rb1.plan.target_sha == c1
        assert rb1.plan.matched_rule == 1
        assert rb1.checkpoint_ref is not None  # manual-checkpoint-before-rollback created!
        assert rb1.rolled_back_run_ids == (r2,)
        assert rb1.requeued_events_count == 1
        assert store.get_event(e2.id).sleep_status == "pending"
        assert store.get_event(e_skip.id).sleep_status == "skipped"  # Never touched!
        assert store.get_event_seq() == 3  # Never decreased!
        assert store.get_sleep_run(r2).status == "rolled_back"
        assert len(store.export_l1_snapshot().nodes) == 1

        # Sleep #3 processes e2 + e3 on top of RB1
        r3, _, _ = _simulate_committed_sleep(
            store,
            snaps,
            batch_event_ids=[e2.id, e3.id],
            add_nodes=[
                {
                    "draft_id": "d3",
                    "node_type": "fact",
                    "title": "Gamma three",
                    "n1_full": "Gamma three full",
                    "trust_tier": "U",
                    "triggers": ["Gamma three"],
                    "sources": [{"event_id": e3.id, "quote": "Gamma three"}],
                    "created_event_seq": 2,
                }
            ],
            compress_by_id={"d3": {"n2_summary": "SumG", "beacon": "Gamma three", "extra_levels": {}}},
        )

        # H1.5: Planning rollback to manual-checkpoint-before-rollback (which descends from rolled_back C2)
        # MUST emit a warning regardless of active descendants!
        plan_h15 = plan_rollback(store, snaps, rb1.checkpoint_ref)
        assert plan_h15.matched_rule == 4
        assert plan_h15.requires_confirmation is True
        assert any("rolled_back" in w for w in plan_h15.warnings)

        # snapshot_base_sleep_run_id protection: setting base = r1 protects r1 on root rollback!
        store.set_kv("snapshot_base_sleep_run_id", str(r1))
        root_plan = plan_rollback(store, snaps, snaps.get_root_ref())
        assert root_plan.matched_rule == 3
        assert r1 not in root_plan.sleep_run_ids_to_rollback
        assert r3 in root_plan.sleep_run_ids_to_rollback


def test_manual_l0_restore_conflicts_and_merge_invariants(tmp_path: Path) -> None:
    """S04, S10, S11, S12 DB integration: pin_node_l0, restore_archived_node,
    resolve_conflict active guard + quarantined draft fallback, dismiss_conflict distinct_pairs,
    and full §3.4 п. 9 merge_nodes invariants.
    """
    with SQLiteStore(tmp_path) as store:
        store.ensure_session("s1")
        e1, _ = store.append_event(session_id="s1", role="user", content="Rule alpha", increment_seq=True)
        e2, _ = store.append_event(session_id="s1", role="user", content="Rule beta", increment_seq=True)
        e3, _ = store.append_event(session_id="s1", role="user", content="Rule gamma", increment_seq=True)

        n1 = store.create_node(_make_node("n_1", e1.id, title="Rule alpha", trust_tier="T", created_seq=1))
        n2 = store.create_node(_make_node("n_2", e2.id, title="Rule beta", trust_tier="A", created_seq=2))
        n3 = store.create_node(_make_node("n_3", e3.id, title="Rule gamma", trust_tier="U", created_seq=2))

        # 1) pin_node_l0 on T-node preserves trust_tier='T', logs skipped l0_pin_action absent from events_fts
        pinned = store.pin_node_l0(n1.node_id)
        assert pinned.l0_status == "pinned"
        assert pinned.trust_tier == "T"
        assert pinned.l0_pinned_event_id is not None
        pin_ev = store.get_event(pinned.l0_pinned_event_id)
        assert pin_ev is not None and pin_ev.role == "user" and pin_ev.sleep_status == "skipped"
        assert store.search_events_fts('"l0_pin_action"') == []
        assert store.get_node(n1.node_id).activation_count == 0  # user_pinned doesn't inflate count!

        # 2) restore_archived_node recomputes decay_score immediately & resets sleep_cycles_survived
        store.conn.execute(
            "UPDATE nodes SET status = 'archived', decay_score = 0.851, sleep_cycles_survived = 1 WHERE node_id = 'n_2'"
        )
        store.rebuild_nodes_fts()
        store.set_kv("event_seq", "200")
        restored = store.restore_archived_node("n_2", forgetting_cfg=ForgettingConfig())
        assert restored.status == "active"
        assert restored.sleep_cycles_survived == 0
        assert restored.decay_score > 0.99  # Fresh manual_restore boost at S_now=200!
        assert restored.activation_count == 0

        # 3) merge_nodes §3.4 п. 9: direct keep<->drop edges deleted, active+deprecated collapse,
        #    distinct_pairs transferred & drop_id deleted, open conflicts on drop auto-closed without distinct_pairs
        now = "2026-12-26T00:00:00Z"
        store.conn.execute(
            """
            INSERT INTO edges (
                src_id, dst_id, relation_type, prior_weight, co_activation_count,
                transition_count, trust_tier, status, last_co_activated_seq, created_at, updated_at
            ) VALUES
                ('n_3', 'n_2', 'relates_to', 0.5, 2, 1, 'U', 'active', 10, ?, ?),
                ('n_2', 'n_3', 'depends_on', 0.4, 1, 0, 'A', 'active', 5, ?, ?),
                ('n_3', 'n_1', 'relates_to', 0.3, 2, 1, 'U', 'active', 10, ?, ?),
                ('n_2', 'n_1', 'relates_to', 0.9, 3, 2, 'A', 'deprecated', 15, ?, ?)
            """,
            (now, now, now, now, now, now, now, now),
        )
        store.conn.execute(
            "INSERT INTO distinct_pairs (node_a, node_b, reason, created_at) VALUES ('n_1', 'n_2', 'keep apart', ?)",
            (now,),
        )
        store.record_activation("n_3", event_seq=10, event_id=e3.id, activation_kind="used_in_answer")
        store.record_activation("n_2", event_seq=10, event_id=e2.id, activation_kind="expand_node")
        store.record_activation("n_2", event_seq=20, event_id=e2.id, activation_kind="expand_node")

        # Add an open conflict referencing n_2 + a quarantined supersede conflict on n_3
        run = store.create_sleep_run(pre_snapshot_ref=None, report_payload={"l1_committed": False})
        c_open_on_drop = ConflictCandidate(
            conflict_type="blocked_by_trust",
            node_a_id="n_2",
            node_b_id=None,
            source_event_id=e2.id,
            fingerprint="fp_drop_open",
            description="stale conflict on drop",
            proposed_payload={"op_type": "archive_node", "op": {"node_id": "n_2"}},
        )
        c_quarantine = ConflictCandidate(
            conflict_type="blocked_by_trust",
            node_a_id="n_3",
            node_b_id=None,
            source_event_id=e3.id,
            fingerprint="fp_quarantine_sup",
            description="quarantined supersede",
            proposed_payload={
                "op_type": "supersede_node",
                "op": {"old_node_id": "n_3", "new_node_draft_id": "d_q", "sources": [{"event_id": e3.id, "quote": "Rule gamma"}]},
                "quarantined_draft": {
                    "draft_id": "d_q",
                    "node_type": "fact",
                    "title": "New Rule Gamma",
                    "n1_full": "Updated detailed rule gamma replacing old rule.",
                    "trust_tier": "A",
                    "triggers": ["gamma_new"],
                    "sources": [{"event_id": e3.id, "quote": "Rule gamma"}],
                    "created_event_seq": 2,
                },
                "dependent_edges": [],
            },
        )
        store.apply_l1_mutations_atomic(
            sleep_run_id=run.sleep_run_id,
            batch_event_ids=[],
            conflicts=[c_open_on_drop, c_quarantine],
        )
        store.finalize_sleep_run(run.sleep_run_id, status="committed")

        # Execute merge_nodes(keep=n_3, drop=n_2) in a new sleep_run
        run2 = store.create_sleep_run(pre_snapshot_ref=None, report_payload={"l1_committed": False})
        store.apply_l1_mutations_atomic(
            sleep_run_id=run2.sleep_run_id,
            batch_event_ids=[],
            merge_nodes_ops=[
                {
                    "keep_id": "n_3",
                    "drop_id": "n_2",
                    "merged_title": None,
                    "merged_n1_full": None,
                    "merged_rationale": None,
                    "add_triggers": [],
                    "sources": [],
                    "texts_frozen": True,
                }
            ],
        )
        store.finalize_sleep_run(run2.sleep_run_id, status="committed")

        # Verify merge invariants:
        merged_keep = store.get_node("n_3")
        merged_drop = store.get_node("n_2")
        assert merged_drop.status == "merged" and merged_drop.merged_into_node_id == "n_3"
        # Activation dedup: seq=10 upgraded to expand_node + seq=20 -> activation_count == 2!
        assert merged_keep.activation_count == 2
        assert merged_keep.last_activated_event_seq == 20
        assert merged_keep.created_event_seq == 2  # Preserved!
        # Direct edges between n_3 and n_2 deleted; (n_3, n_1, relates_to) collapsed active+deprecated:
        # status='active', trust_tier='U' (from active), co=2+3=5, tr=1+2=3, prior=max(0.3,0.9)=0.9, last_seq=15
        edge_31 = store.conn.execute(
            "SELECT * FROM edges WHERE src_id = 'n_3' AND dst_id = 'n_1' AND relation_type = 'relates_to'"
        ).fetchone()
        assert edge_31["status"] == "active"
        assert edge_31["trust_tier"] == "U"
        assert edge_31["co_activation_count"] == 5
        assert edge_31["transition_count"] == 3
        assert edge_31["last_co_activated_seq"] == 15
        # distinct_pairs transferred ('n_1','n_2') -> ('n_1','n_3') and ZERO rows left with 'n_2'
        dps = store.conn.execute("SELECT node_a, node_b FROM distinct_pairs").fetchall()
        assert [(r[0], r[1]) for r in dps] == [("n_1", "n_3")]
        # Open conflict on n_2 auto-closed as auto_closed:merged_into:n_3
        closed_c = store.conn.execute(
            "SELECT status, resolution_note FROM conflicts WHERE fingerprint = 'fp_drop_open'"
        ).fetchone()
        assert closed_c["status"] == "resolved"
        assert closed_c["resolution_note"] == "auto_closed:merged_into:n_3"

        # 4) resolve_conflict on quarantined draft succeeds with deterministic n2/beacon fallback!
        q_conf = store.conn.execute(
            "SELECT conflict_id FROM conflicts WHERE fingerprint = 'fp_quarantine_sup'"
        ).fetchone()
        resolved = store.resolve_conflict(q_conf["conflict_id"], note="approved by user")
        assert resolved.status == "resolved"
        assert store.get_node("n_3").status == "archived"
        assert store.get_node("n_3").epistemic_status == "superseded"
        # New materialized node exists and is active with non-empty n2_summary & beacon
        new_nodes = [n for n in store.export_l1_snapshot().nodes if n.title == "New Rule Gamma"]
        assert len(new_nodes) == 1
        assert new_nodes[0].n2_summary and new_nodes[0].beacon

        # 5) User clarification #3: resolve_conflict on inactive target node -> clean ConflictStateError!
        run3 = store.create_sleep_run(pre_snapshot_ref=None, report_payload={"l1_committed": False})
        c_stale = ConflictCandidate(
            conflict_type="ambiguous_merge",
            node_a_id="n_1",
            node_b_id="n_3",  # n_3 is now archived!
            source_event_id=None,
            fingerprint="fp_stale_inactive",
            description="stale merge",
            proposed_payload={"op_type": "merge_nodes", "op": {"keep_id": "n_1", "drop_id": "n_3"}},
        )
        store.apply_l1_mutations_atomic(
            sleep_run_id=run3.sleep_run_id, batch_event_ids=[], conflicts=[c_stale]
        )
        store.finalize_sleep_run(run3.sleep_run_id, status="committed")
        stale_cid = store.conn.execute(
            "SELECT conflict_id FROM conflicts WHERE fingerprint = 'fp_stale_inactive'"
        ).fetchone()["conflict_id"]

        with pytest.raises(ConflictStateError, match="dismiss"):
            store.resolve_conflict(stale_cid)
        # Conflict remains open until user runs dismiss; dismiss writes distinct_pairs for ambiguous_merge!
        assert store.get_conflict(stale_cid).status == "open"
        dismissed = store.dismiss_conflict(stale_cid, note="target already archived")
        assert dismissed.status == "dismissed"
        assert store.conn.execute(
            "SELECT 1 FROM distinct_pairs WHERE node_a = 'n_1' AND node_b = 'n_3'"
        ).fetchone() is not None


def test_minor3_recovery_ignores_boolean_true_sleep_run_id_in_meta(tmp_path: Path) -> None:
    """MINOR-3 regression: sleep_run_id=true in corrupted meta.json must NOT match sleep_run_id==1."""
    with SQLiteStore(tmp_path) as store:
        snaps = GitSnapshotStore(tmp_path / "snapshots")
        init_info = snaps.ensure_initialized()
        store.ensure_session("s1")
        e1, _ = store.append_event(session_id="s1", role="user", content="Alpha", increment_seq=True)

        run1 = store.create_sleep_run(
            pre_snapshot_ref=init_info.ref,
            report_payload={"l1_committed": False, "batch_event_ids": [e1.id], "pre_sleep_cycle_count": 0},
        )
        assert run1.sleep_run_id == 1
        store.apply_l1_mutations_atomic(
            sleep_run_id=run1.sleep_run_id,
            batch_event_ids=[e1.id],
            add_nodes=[
                {
                    "draft_id": "d1",
                    "node_type": "fact",
                    "title": "Alpha",
                    "n1_full": "Alpha full",
                    "trust_tier": "U",
                    "triggers": ["Alpha"],
                    "sources": [{"event_id": e1.id, "quote": "Alpha"}],
                    "created_event_seq": 1,
                }
            ],
            compress_by_id={"d1": {"n2_summary": "Sum", "beacon": "Alpha", "extra_levels": {}}},
        )
        # Write a commit whose meta.json has boolean `true` instead of int `1`
        snaps.save(
            "corrupted bool meta",
            {"snapshot_kind": "sleep", "sleep_run_id": True, "event_seq": 1},
            store.export_l1_snapshot(),
        )
        rec = recover_interrupted_sleep_runs(store, snaps)
        assert len(rec.actions) == 1
        assert rec.actions[0].action == "rolled_back_after_commit"
        assert store.get_sleep_run(1).status == "failed"


def test_minor1_noop_distinct_and_add_edge_do_not_mark_l1_changed(tmp_path: Path) -> None:
    """MINOR-1 regression: duplicate distinct_marks / no-op add_edges keep l1_changed=False."""
    with SQLiteStore(tmp_path) as store:
        store.ensure_session("s1")
        e1, _ = store.append_event(session_id="s1", role="user", content="Alpha", increment_seq=True)
        store.create_node(_make_node("n_a", e1.id, title="Alpha", trust_tier="U"))
        store.create_node(_make_node("n_b", e1.id, title="Beta", trust_tier="U"))

        r1 = store.create_sleep_run(pre_snapshot_ref=None, report_payload={"l1_committed": False})
        res1 = store.apply_l1_mutations_atomic(
            sleep_run_id=r1.sleep_run_id,
            batch_event_ids=[],
            add_edges=[
                {
                    "src_id": "n_a",
                    "dst_id": "n_b",
                    "relation_type": "relates_to",
                    "prior_weight": 0.6,
                    "trust_tier": "U",
                    "source_event_id": e1.id,
                    "evidence_quote": "Alpha",
                }
            ],
            distinct_marks=[{"node_a": "n_a", "node_b": "n_b", "reason": "different"}],
        )
        assert res1["l1_changed"] is True
        store.finalize_sleep_run(r1.sleep_run_id, status="committed")
        cycles_after_r1 = store.get_sleep_cycle_count()

        # Re-applying lower/equal no-op edge & already-existing distinct pair -> l1_changed=False!
        r2 = store.create_sleep_run(pre_snapshot_ref=None, report_payload={"l1_committed": False})
        res2 = store.apply_l1_mutations_atomic(
            sleep_run_id=r2.sleep_run_id,
            batch_event_ids=[],
            add_edges=[
                {
                    "src_id": "n_a",
                    "dst_id": "n_b",
                    "relation_type": "relates_to",
                    "prior_weight": 0.4,
                    "trust_tier": "A",
                    "source_event_id": e1.id,
                    "evidence_quote": None,
                }
            ],
            distinct_marks=[{"node_a": "n_a", "node_b": "n_b", "reason": "different"}],
            run_forgetting=True,
        )
        assert res2["l1_changed"] is False
        assert store.get_sleep_cycle_count() == cycles_after_r1
        # sleep_cycles_survived must NOT have been burned on a no-op!
        assert store.get_node("n_a").sleep_cycles_survived == 0


def test_iter3_major1_same_run_merge_auto_closes_conflicts_on_both_node_a_and_node_b_with_chains(
    tmp_path: Path,
) -> None:
    """Iter-3 MAJOR-1 regression: Phase 1 conflicts referencing a node merged in Phase 2
    of the SAME apply_l1_mutations_atomic (via node_a_id OR node_b_id, including chained merges
    n_c -> n_b -> n_u) are immediately inserted as status='resolved' with
    auto_closed:merged_into:<final_keep_id> and NO distinct_pairs side effect.
    """
    with SQLiteStore(tmp_path) as store:
        store.ensure_session("s1")
        e1, _ = store.append_event(session_id="s1", role="user", content="Nodes", increment_seq=True)
        store.create_node(_make_node("n_u", e1.id, title="Master U", trust_tier="U"))
        store.create_node(_make_node("n_b", e1.id, title="Mid T", trust_tier="T"))
        store.create_node(_make_node("n_c", e1.id, title="Leaf A", trust_tier="A"))
        store.create_node(_make_node("n_other", e1.id, title="Other Active", trust_tier="U"))

        run = store.create_sleep_run(pre_snapshot_ref=None, report_payload={"l1_committed": False})
        # Conflict 1: node_a_id is n_c (chained merge n_c -> n_b -> n_u)
        c_on_a = ConflictCandidate(
            conflict_type="blocked_by_trust",
            node_a_id="n_c",
            node_b_id=None,
            source_event_id=e1.id,
            fingerprint="fp_chain_node_a",
            description="Phase 1 conflict on node_a_id=n_c",
            proposed_payload={"op_type": "archive_node", "op": {"node_id": "n_c"}},
        )
        # Conflict 2: node_a_id is active n_other, node_b_id is n_c (chained merge -> n_u!)
        c_on_b = ConflictCandidate(
            conflict_type="blocked_by_trust",
            node_a_id="n_other",
            node_b_id="n_c",
            source_event_id=e1.id,
            fingerprint="fp_chain_node_b",
            description="Phase 1 conflict on node_b_id=n_c",
            proposed_payload={"op_type": "deprecate_edge", "op": {"src_id": "n_other", "dst_id": "n_c"}},
        )
        # Conflict 3: neither node merged -> stays open
        c_stay_open = ConflictCandidate(
            conflict_type="blocked_by_trust",
            node_a_id="n_other",
            node_b_id="n_u",
            source_event_id=e1.id,
            fingerprint="fp_active_stays_open",
            description="Conflict on surviving active nodes",
            proposed_payload={"op_type": "deprecate_edge", "op": {"src_id": "n_other", "dst_id": "n_u"}},
        )

        store.apply_l1_mutations_atomic(
            sleep_run_id=run.sleep_run_id,
            batch_event_ids=[],
            merge_nodes_ops=[
                {
                    "keep_id": "n_b",
                    "drop_id": "n_c",
                    "texts_frozen": True,
                },
                {
                    "keep_id": "n_u",
                    "drop_id": "n_b",
                    "texts_frozen": True,
                },
            ],
            conflicts=[c_on_a, c_on_b, c_stay_open],
        )

        row_a = store.conn.execute(
            "SELECT status, resolution_note FROM conflicts WHERE fingerprint = 'fp_chain_node_a'"
        ).fetchone()
        assert row_a["status"] == "resolved"
        assert row_a["resolution_note"] == "auto_closed:merged_into:n_u"

        row_b = store.conn.execute(
            "SELECT status, resolution_note FROM conflicts WHERE fingerprint = 'fp_chain_node_b'"
        ).fetchone()
        assert row_b["status"] == "resolved"
        assert row_b["resolution_note"] == "auto_closed:merged_into:n_u"

        row_open = store.conn.execute(
            "SELECT status, resolution_note FROM conflicts WHERE fingerprint = 'fp_active_stays_open'"
        ).fetchone()
        assert row_open["status"] == "open"
        assert row_open["resolution_note"] is None

        # Auto-closing must NEVER write distinct_pairs
        assert store.conn.execute("SELECT COUNT(*) FROM distinct_pairs").fetchone()[0] == 0


def test_iter3_minor1_pre_sleep_cycle_count_saved_automatically_for_recovery(
    tmp_path: Path,
) -> None:
    """Iter-3 MINOR-1 regression: even if create_sleep_run omitted pre_sleep_cycle_count,
    apply_l1_mutations_atomic records it before incrementing so crash recovery restores it.
    """
    with SQLiteStore(tmp_path) as store:
        snaps = GitSnapshotStore(tmp_path / "snapshots")
        init_info = snaps.ensure_initialized()
        store.ensure_session("s1")
        e1, _ = store.append_event(session_id="s1", role="user", content="Alpha", increment_seq=True)
        store.set_kv("sleep_cycle_count", "7")

        # Deliberately omit pre_sleep_cycle_count in create_sleep_run!
        run = store.create_sleep_run(
            pre_snapshot_ref=init_info.ref,
            report_payload={"l1_committed": False, "batch_event_ids": [e1.id]},
        )
        store.apply_l1_mutations_atomic(
            sleep_run_id=run.sleep_run_id,
            batch_event_ids=[e1.id],
            add_nodes=[
                {
                    "draft_id": "d1",
                    "node_type": "fact",
                    "title": "Alpha",
                    "n1_full": "Alpha full",
                    "trust_tier": "U",
                    "triggers": ["Alpha"],
                    "sources": [{"event_id": e1.id, "quote": "Alpha"}],
                    "created_event_seq": 1,
                }
            ],
            compress_by_id={"d1": {"n2_summary": "Sum", "beacon": "Alpha", "extra_levels": {}}},
        )
        assert store.get_sleep_cycle_count() == 8
        saved_report = json.loads(store.get_sleep_run(run.sleep_run_id).report_json or "{}")
        assert saved_report["pre_sleep_cycle_count"] == 7

        # Crash before git commit -> recovery restores sleep_cycle_count back to 7!
        rec = recover_interrupted_sleep_runs(store, snaps)
        assert len(rec.actions) == 1
        assert rec.actions[0].action == "rolled_back_after_commit"
        assert store.get_sleep_cycle_count() == 7


def test_iter3_minor2_recompress_noop_and_null_safe_is_not_transition(
    tmp_path: Path,
) -> None:
    """Iter-3 MINOR-2 regression: identical --recompress keeps l1_changed=False and preserves
    updated_at; extra_levels=None / '{}' -> JSON transition updates via NULL-safe IS NOT.
    """
    with SQLiteStore(tmp_path) as store:
        store.ensure_session("s1")
        e1, _ = store.append_event(session_id="s1", role="user", content="Alpha", increment_seq=True)
        node = store.create_node(_make_node("n_comp", e1.id, title="Alpha", trust_tier="U"))
        # Backdate updated_at so any spurious UPDATE is immediately detectable
        old_ts = "2020-01-01T00:00:00Z"
        store.conn.execute("UPDATE nodes SET updated_at = ? WHERE node_id = 'n_comp'", (old_ts,))

        # 1) Identical --recompress (including extra_levels=None normalizing to '{}'): NO-OP!
        r1 = store.create_sleep_run(pre_snapshot_ref=None, report_payload={"l1_committed": False})
        res1 = store.apply_l1_mutations_atomic(
            sleep_run_id=r1.sleep_run_id,
            batch_event_ids=[],
            compress_by_id={
                "n_comp": {
                    "n2_summary": node.n2_summary,
                    "beacon": node.beacon,
                    "extra_levels": None,
                    "compression_profile": node.compression_profile,
                }
            },
            run_forgetting=True,
        )
        assert res1["l1_changed"] is False
        after_noop = store.get_node("n_comp")
        assert after_noop is not None
        assert after_noop.updated_at == old_ts
        assert after_noop.sleep_cycles_survived == 0

        # 2) Transition '{}' -> non-empty JSON object: MUST update and mark l1_changed=True!
        r2 = store.create_sleep_run(pre_snapshot_ref=None, report_payload={"l1_committed": False})
        res2 = store.apply_l1_mutations_atomic(
            sleep_run_id=r2.sleep_run_id,
            batch_event_ids=[],
            compress_by_id={
                "n_comp": {
                    "n2_summary": node.n2_summary,
                    "beacon": node.beacon,
                    "extra_levels": {"n3": "Condensed L3"},
                    "compression_profile": node.compression_profile,
                }
            },
        )
        assert res2["l1_changed"] is True
        after_json = store.get_node("n_comp")
        assert after_json is not None
        assert json.loads(after_json.extra_levels_json) == {"n3": "Condensed L3"}
        assert after_json.updated_at != old_ts

        # 3) Explicit SQLite NULL -> JSON check proving IS NOT works on nullable SQL values too:
        # Verify on an in-memory scratch table with the exact IS NOT predicate shape used in step 11.
        store.conn.execute("CREATE TEMP TABLE _t_null_check (id TEXT PRIMARY KEY, extra TEXT)")
        store.conn.execute("INSERT INTO _t_null_check (id, extra) VALUES ('x', NULL)")
        cur_null = store.conn.execute(
            "UPDATE _t_null_check SET extra = ? WHERE id = 'x' AND extra IS NOT ?",
            ('{"n3":"v"}', '{"n3":"v"}'),
        )
        assert cur_null.rowcount == 1
        assert store.conn.execute("SELECT extra FROM _t_null_check WHERE id = 'x'").fetchone()[0] == '{"n3":"v"}'
        # Repeating identical value is a no-op
        cur_same = store.conn.execute(
            "UPDATE _t_null_check SET extra = ? WHERE id = 'x' AND extra IS NOT ?",
            ('{"n3":"v"}', '{"n3":"v"}'),
        )
        assert cur_same.rowcount == 0
        store.conn.execute("DROP TABLE _t_null_check")
