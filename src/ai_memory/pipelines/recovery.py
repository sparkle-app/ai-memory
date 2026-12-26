"""LLM-free crash recovery and 4-step non-destructive L1 rollback orchestration.

Lives in pipelines/recovery.py so:
- storage/git_snapshots.py never depends on storage/sqlite_store.py;
- Stage 3 pipelines/turn.py never has an inverse dependency on Stage 4 pipelines/sleep.py.

Implements docs/ARCHITECTURE.md §2.5, §6.1 п. 3, and §6.4 п. 4.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ai_memory.config import ForgettingConfig
from ai_memory.core.locks import DataDirLock
from ai_memory.core.models import (
    RecoveryAction,
    RecoveryReport,
    RollbackPlan,
    RollbackResult,
    SleepRun,
)
from ai_memory.core.ports import SnapshotStore, StoragePort
from ai_memory.errors import InvalidSnapshotRefError, SnapshotError


def _parse_report_json(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def recover_interrupted_sleep_runs(
    storage: StoragePort,
    snapshots: SnapshotStore,
    *,
    forgetting_cfg: ForgettingConfig | None = None,
) -> RecoveryReport:
    """Pre-flight guard executed under <data_dir>/.lock before any mutating command (§6.1 п. 3).

    Handles all 3 crash points for any `sleep_runs` row still in `status = 'running'`:
    1) `l1_committed` missing/false (crash before Phase 4 SQLite COMMIT):
       NEVER overwrites L1 from `pre_snapshot_ref` (preserves manual edits!);
       best-effort resets git index and marks row `status = 'failed'`.
    2) `l1_committed == true` AND read-only Git `HEAD:meta.json` already contains
       `snapshot_kind == 'sleep'` and `sleep_run_id == run_id` (crash after `git commit`
       before finalizing SQLite `UPDATE sleep_runs`):
       idempotently rolls forward to `status = 'committed', post_snapshot_ref = head_sha`.
    3) `l1_committed == true` AND Git HEAD does NOT contain this run's commit:
       performs read-only compensating restore via `git show <pre_snapshot_ref>:<file>`
       (no git commit, independent of `.git/index.lock`), requeues `batch_event_ids`
       to `pending`, restores `kv_state.sleep_cycle_count = pre_sleep_cycle_count`,
       best-effort resets git index, and marks row `status = 'failed'`.
    """
    running_runs = storage.get_running_sleep_runs()
    if not running_runs:
        return RecoveryReport(actions=())

    actions: list[RecoveryAction] = []
    head_info = snapshots.read_head_meta()

    for run in running_runs:
        report = _parse_report_json(run.report_json)
        l1_committed = bool(report.get("l1_committed") is True)

        if not l1_committed:
            snapshots.reset_index_best_effort()
            storage.finalize_sleep_run(
                run.sleep_run_id,
                status="failed",
                error_message="interrupted_before_commit",
            )
            actions.append(
                RecoveryAction(
                    sleep_run_id=run.sleep_run_id,
                    action="marked_failed_pre_commit",
                    snapshot_ref=run.pre_snapshot_ref,
                    requeued_events=0,
                    note="Sleep crashed before Phase 4 COMMIT; live L1 left untouched.",
                )
            )
            continue

        # l1_committed == True: check read-only HEAD:meta.json before rolling back SQLite (H2.2)
        if head_info is not None:
            head_sha, head_meta = head_info
            meta_run_id = head_meta.get("sleep_run_id")
            if (
                head_sha != run.pre_snapshot_ref
                and head_meta.get("snapshot_kind") == "sleep"
                and isinstance(meta_run_id, int)
                and not isinstance(meta_run_id, bool)
                and meta_run_id == run.sleep_run_id
            ):
                snapshots.reset_index_best_effort()
                storage.finalize_sleep_run(
                    run.sleep_run_id,
                    status="committed",
                    post_snapshot_ref=head_sha,
                )
                actions.append(
                    RecoveryAction(
                        sleep_run_id=run.sleep_run_id,
                        action="rolled_forward_committed",
                        snapshot_ref=head_sha,
                        requeued_events=0,
                        note="Git snapshot commit already present on HEAD; finalized sleep_run as committed.",
                    )
                )
                continue

        # Compensating read-only restore from pre_snapshot_ref (no git commit!)
        if not run.pre_snapshot_ref:
            raise SnapshotError(
                f"Interrupted sleep_run {run.sleep_run_id} has l1_committed=true "
                "but missing pre_snapshot_ref"
            )
        prev_state = snapshots.read_snapshot(run.pre_snapshot_ref)
        raw_batch_ids = report.get("batch_event_ids")
        batch_event_ids: list[int] = (
            [int(eid) for eid in raw_batch_ids if isinstance(eid, int) and not isinstance(eid, bool)]
            if isinstance(raw_batch_ids, list)
            else []
        )
        raw_pre_cycles = report.get("pre_sleep_cycle_count")
        pre_cycles: int | None = (
            int(raw_pre_cycles)
            if isinstance(raw_pre_cycles, int) and not isinstance(raw_pre_cycles, bool)
            else None
        )

        _, requeued = storage.restore_l1_snapshot(
            prev_state,
            forgetting_cfg=forgetting_cfg,
            rolled_back_run_ids=(),
            requeue_events=True,
            batch_requeue_event_ids=batch_event_ids,
            restore_sleep_cycle_count=pre_cycles,
        )
        storage.finalize_sleep_run(
            run.sleep_run_id,
            status="failed",
            error_message="interrupted_after_commit",
        )
        snapshots.reset_index_best_effort()
        actions.append(
            RecoveryAction(
                sleep_run_id=run.sleep_run_id,
                action="rolled_back_after_commit",
                snapshot_ref=run.pre_snapshot_ref,
                requeued_events=requeued,
                note=(
                    f"Restored L1 from pre_snapshot_ref {run.pre_snapshot_ref[:12]} "
                    f"via read-only git show; requeued {requeued} events."
                ),
            )
        )

    return RecoveryReport(actions=tuple(actions))


def plan_rollback(
    storage: StoragePort,
    snapshots: SnapshotStore,
    target_ref: str,
    *,
    requeue_events: bool = True,
) -> RollbackPlan:
    """Compute canonical 4-rule rollback plan STRICTLY BEFORE creating any checkpoint (§2.5 п. 1).

    Resolving `target_ref` -> `target_sha` before any `manual-checkpoint-before-rollback`
    prevents HEAD/HEAD~N shifting (H1.4).
    """
    # 1. Validate & canonicalize target_ref strictly before checkpoints & rules 1-4
    target_sha = snapshots.resolve_ref(target_ref)

    base_run_id = storage.get_snapshot_base_sleep_run_id()
    active_runs: Sequence[SleepRun] = storage.get_active_sleep_runs_above(base_run_id)
    root_sha = snapshots.get_root_ref()
    warnings: list[str] = []
    requires_confirmation = False

    # Check if target_ref matches a pre-attach sleep_run (below base_run_id) that does not exist
    # (already guaranteed to exist in local git by resolve_ref above).

    matched_rule: int
    runs_to_rollback: list[SleepRun]

    # Rule 1: exact match on post_snapshot_ref among active (committed/no_op) runs
    # (Check all committed/no_op runs to detect if target_sha is a post_snapshot_ref <= base_run_id too)
    all_runs = storage.list_sleep_runs()
    post_match = next(
        (
            r
            for r in all_runs
            if r.status in ("committed", "no_op") and r.post_snapshot_ref == target_sha
        ),
        None,
    )
    if post_match is not None:
        matched_rule = 1
        cutoff = max(post_match.sleep_run_id, base_run_id)
        runs_to_rollback = [r for r in active_runs if r.sleep_run_id > cutoff]
    else:
        # Rule 2: exact match on pre_snapshot_ref among active runs above base_run_id
        pre_matches = [r for r in active_runs if r.pre_snapshot_ref == target_sha]
        if pre_matches:
            matched_rule = 2
            min_run_id = min(r.sleep_run_id for r in pre_matches)
            runs_to_rollback = [r for r in active_runs if r.sleep_run_id >= min_run_id]
        elif target_sha == root_sha:
            # Rule 3: root init / attach commit -> strictly runs > snapshot_base_sleep_run_id
            matched_rule = 3
            runs_to_rollback = list(active_runs)
        else:
            # Rule 4: checkpoint / rollback commit / rolled-back ref -> strict descendants
            matched_rule = 4
            runs_to_rollback = []
            for run in active_runs:
                run_sha = run.post_snapshot_ref or run.pre_snapshot_ref
                if not run_sha:
                    continue
                if snapshots.ref_exists(run_sha) and snapshots.is_strict_ancestor(
                    target_sha, run_sha
                ):
                    runs_to_rollback.append(run)

            if len(runs_to_rollback) == 0:
                warnings.append(
                    "Target commit has 0 active descendant sleep_runs: L1 will be restored "
                    "from target_sha, 0 sleep_runs will change status, and any previously "
                    "requeued pending L2 events will NOT be moved back to processed."
                )
                requires_confirmation = True

            # H1.5: ALWAYS check if target_sha equals or descends from any rolled_back run
            # regardless of active descendant count!
            rb_runs = storage.get_rolled_back_sleep_runs_above(base_run_id)
            included_rb_ids: list[int] = []
            for rb in rb_runs:
                if (
                    rb.post_snapshot_ref
                    and snapshots.ref_exists(rb.post_snapshot_ref)
                    and snapshots.is_ancestor_or_equal(rb.post_snapshot_ref, target_sha)
                ):
                    included_rb_ids.append(rb.sleep_run_id)
            if included_rb_ids:
                warnings.append(
                    f"Target snapshot {target_sha[:12]} already contains L1 state from "
                    f"previously rolled_back sleep_runs {included_rb_ids} whose L2 events "
                    "remain/return to pending (next sleep may reprocess them over existing L1)."
                )
                requires_confirmation = True

    run_ids = tuple(sorted(r.sleep_run_id for r in runs_to_rollback))
    events_count = (
        storage.count_processed_events_for_runs(run_ids)
        if requeue_events and run_ids
        else 0
    )
    live_state = storage.export_l1_snapshot()
    has_manual = snapshots.has_uncommitted_diff(live_state)

    return RollbackPlan(
        target_ref=target_ref,
        target_sha=target_sha,
        matched_rule=matched_rule,  # type: ignore[arg-type]
        sleep_run_ids_to_rollback=run_ids,
        events_to_requeue_count=events_count,
        has_manual_changes=has_manual,
        warnings=tuple(warnings),
        requires_confirmation=requires_confirmation,
    )


def execute_rollback(
    data_dir: Path | str,
    storage: StoragePort,
    snapshots: SnapshotStore,
    target_ref: str,
    *,
    requeue_events: bool = True,
    lock_timeout_sec: float = 5.0,
    forgetting_cfg: ForgettingConfig | None = None,
) -> RollbackResult:
    """Execute full crash-safe, non-destructive L1 rollback under <data_dir>/.lock (§2.5, §6.4)."""
    with DataDirLock(data_dir, op_name="rollback", timeout_sec=lock_timeout_sec):
        # 1. Pre-flight crash recovery before touching L1 or snapshots
        recover_interrupted_sleep_runs(
            storage, snapshots, forgetting_cfg=forgetting_cfg
        )

        # 2. Canonicalize target_ref & compute plan STRICTLY BEFORE lazy checkpoint!
        plan = plan_rollback(
            storage, snapshots, target_ref, requeue_events=requeue_events
        )

        # 3. Lazy manual-checkpoint-before-rollback (only if live L1 differs from HEAD)
        checkpoint_ref: str | None = None
        if plan.has_manual_changes:
            live_state = storage.export_l1_snapshot()
            cp_info = snapshots.save(
                "manual-checkpoint-before-rollback",
                {
                    "snapshot_kind": "manual_checkpoint",
                    "sleep_run_id": None,
                    "event_seq": storage.get_event_seq(),
                },
                live_state,
            )
            if cp_info.committed:
                checkpoint_ref = cp_info.ref

        # 4. Read target L1 snapshot via read-only git show <target_sha>:<file>
        target_state = snapshots.read_snapshot(plan.target_sha)

        # 5. Atomic SQLite restore (L1 + nodes_fts + decay_score + sleep_runs + requeue)
        rebuilt_fts, requeued_count = storage.restore_l1_snapshot(
            target_state,
            forgetting_cfg=forgetting_cfg,
            rolled_back_run_ids=plan.sleep_run_ids_to_rollback,
            requeue_events=requeue_events,
        )

        # 6. Non-destructive forward rollback commit on top of HEAD
        restored_state = storage.export_l1_snapshot()
        rb_info = snapshots.commit_rollback(
            plan.target_sha,
            {
                "snapshot_kind": "rollback",
                "sleep_run_id": None,
                "event_seq": storage.get_event_seq(),
                "rolled_back_sleep_run_ids": list(plan.sleep_run_ids_to_rollback),
            },
            restored_state,
        )
        if not rb_info.ref:
            raise InvalidSnapshotRefError("commit_rollback returned empty commit SHA")

        return RollbackResult(
            plan=plan,
            checkpoint_ref=checkpoint_ref,
            rollback_commit_ref=rb_info.ref,
            rolled_back_run_ids=plan.sleep_run_ids_to_rollback,
            requeued_events_count=requeued_count,
            rebuilt_fts_count=rebuilt_fts,
        )
