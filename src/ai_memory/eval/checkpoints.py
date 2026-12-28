"""Chronological O(N) checkpoint builder with resume, realistic forgetting schedule, and pending_cache."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import shutil
import stat
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_memory.config import MemoryConfig
from ai_memory.core.locks import DataDirLock
from ai_memory.core.models import (
    NodeCreateInput,
    NodeSourceInput,
    TriggerInput,
    estimate_tokens,
)
from ai_memory.core.ports import LLMClient, TextAnalyzer
from ai_memory.errors import StorageError, ValidationError
from ai_memory.eval.dataset import (
    EvalCase,
    EvalDataset,
    ParsedCorpus,
    validate_dataset_and_parse,
)
from ai_memory.eval.paths import (
    atomic_write_json,
    collect_release_metadata,
    resolve_within,
    sanitize_config_snapshot,
    sanitize_error_message,
    validate_eval_id,
)
from ai_memory.llm import prompts as prompts_module
from ai_memory.pipelines.importer import ParsedMessage
from ai_memory.pipelines.sleep import SleepPipeline
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.sqlite_store import SQLiteStore

DEFAULT_FORGETTING_INTERVAL_TURNS = 50
EVAL_REPLAY_EVENT_SOURCE = "eval_replay"
EVAL_L0_SEED_SOURCE = "eval_l0_seed"


def _rmtree_windows_safe(path: Path) -> None:
    """Remove directory tree including Windows read-only Git object files."""
    if not path.exists():
        return

    def _on_exc(func: Any, p: str, _exc: BaseException) -> None:
        os.chmod(p, stat.S_IWRITE)
        func(p)

    shutil.rmtree(path, onexc=_on_exc)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _prompts_sha256() -> str:
    try:
        src = inspect.getsource(prompts_module)
    except OSError:
        src = str(prompts_module.__file__ or "")
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def _select_checkpoint_cases(
    dataset: EvalDataset,
    *,
    include_external: bool = False,
) -> list[EvalCase]:
    order_by_source = {s.id: s.order for s in dataset.sources_ordered}
    chosen = [
        c
        for c in dataset.cases
        if c.category != "external" or include_external
    ]
    chosen.sort(key=lambda c: (order_by_source[c.source_id], c.cut_msg_index, c.case_id))
    return chosen


def compute_archivist_fingerprint(
    *,
    dataset: EvalDataset,
    corpus: ParsedCorpus,
    config: MemoryConfig,
    seq_mode: str = "turns",
    forgetting_interval_turns: int = DEFAULT_FORGETTING_INTERVAL_TURNS,
    include_external: bool = False,
) -> str:
    """Compute canonical SHA-256 fingerprint of every parameter that affects sleep graph state (§4.1)."""
    cases = _select_checkpoint_cases(dataset, include_external=include_external)
    cut_points = [
        {
            "case_id": c.case_id,
            "source_id": c.source_id,
            "cut_msg_index": c.cut_msg_index,
        }
        for c in cases
    ]
    payload = {
        "schema_version": 1,
        "sources_sha256": corpus.sources_sha256,
        "parsed_messages_sha256": corpus.parsed_messages_sha256,
        "cut_points": cut_points,
        "include_external": bool(include_external),
        "seq_mode": seq_mode,
        "forgetting_schedule": {
            "mode": "session_boundary_or_turn_interval",
            "forgetting_interval_turns": int(forgetting_interval_turns),
        },
        "archivist_llm": {
            "model": config.archivist_llm.model,
            "structured_mode": config.archivist_llm.structured_mode,
            "temperature": config.archivist_llm.temperature,
            "max_tokens": config.archivist_llm.max_tokens,
            "reasoning_effort": config.archivist_llm.reasoning_effort,
        },
        "archivist_prompts_sha256": _prompts_sha256(),
        "sleep_config": asdict(config.sleep),
        "compression_config": asdict(config.compression),
        "forgetting_config": asdict(config.forgetting),
        "l0_seed_rules": [asdict(r) for r in dataset.l0_seed_rules],
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _build_global_stream(
    dataset: EvalDataset,
    corpus: ParsedCorpus,
) -> tuple[list[tuple[str, int, ParsedMessage]], dict[tuple[str, int], int]]:
    stream: list[tuple[str, int, ParsedMessage]] = []
    pos_map: dict[tuple[str, int], int] = {}
    for src in dataset.sources_ordered:
        msgs = corpus.messages_by_source[src.id]
        for idx, msg in enumerate(msgs):
            pos_map[(src.id, idx)] = len(stream)
            stream.append((src.id, idx, msg))
    return stream, pos_map


def _group_records_into_turns(
    items: Sequence[tuple[str, int, ParsedMessage]],
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    sessions: dict[str, dict[str, Any]] = {}
    turns: list[list[dict[str, Any]]] = []
    cur_turn: list[dict[str, Any]] = []

    for src_id, msg_idx, msg in items:
        sid = f"eval_src:{src_id}"
        if sid not in sessions:
            sessions[sid] = {
                "session_id": sid,
                "title": src_id,
                "source": EVAL_REPLAY_EVENT_SOURCE,
                "metadata": {"source_id": src_id},
            }
        rec = {
            "session_id": sid,
            "role": msg.role,
            "content": msg.content,
            "source": EVAL_REPLAY_EVENT_SOURCE,
            "external_id": f"eval:{src_id}:{msg_idx}",
            "sleep_status": "skipped" if msg.role == "system" else "pending",
            "tool_name": msg.tool_name,
            "tool_call_id": None,
            "created_at": msg.created_at,
            "metadata": {"source_id": src_id, "msg_index": msg_idx},
        }
        if cur_turn and (rec["role"] == "user" or rec["session_id"] != cur_turn[-1]["session_id"]):
            turns.append(cur_turn)
            cur_turn = [rec]
        else:
            cur_turn.append(rec)
    if cur_turn:
        turns.append(cur_turn)
    return list(sessions.values()), turns


def _reconcile_msg_event_map(store: SQLiteStore) -> dict[str, int]:
    """Rebuild `(source_id:msg_index) -> events.id` directly from SQLite (crash-safe resume)."""
    rows = store.conn.execute(
        "SELECT id, external_id FROM events WHERE source = ? AND external_id IS NOT NULL",
        (EVAL_REPLAY_EVENT_SOURCE,),
    ).fetchall()
    mapping: dict[str, int] = {}
    prefix = "eval:"
    for r in rows:
        ext = str(r["external_id"])
        if ext.startswith(prefix):
            key = ext[len(prefix) :]  # "<source_id>:<msg_index>"
            mapping[key] = int(r["id"])
    return mapping


def _seed_l0_rules_idempotent(store: SQLiteStore, dataset: EvalDataset) -> None:
    """Idempotently seed optional `l0_seed_rules` into `_work/memory.db`."""
    if not dataset.l0_seed_rules:
        return
    store.ensure_session("eval_l0_seed", title="Eval L0 Seed", source=EVAL_L0_SEED_SOURCE)
    for rule in dataset.l0_seed_rules:
        existing = store.get_node(rule.node_id)
        if existing is not None:
            if existing.l0_status != "pinned" and existing.status == "active":
                store.pin_node_l0(rule.node_id, session_id="eval_l0_seed", reason="dataset_l0_seed")
            continue
        ev, _ = store.append_event(
            session_id="eval_l0_seed",
            role="user",
            content=rule.n1_full,
            source=EVAL_L0_SEED_SOURCE,
            increment_seq=False,
            event_seq=0,
            sleep_status="skipped",
            external_id=f"l0_seed:{rule.node_id}",
            ignore_duplicate=True,
        )
        triggers = tuple(TriggerInput(t) for t in rule.triggers) if rule.triggers else (
            TriggerInput(rule.title),
        )
        store.create_node(
            NodeCreateInput(
                node_id=rule.node_id,
                node_type="fact",
                title=rule.title,
                beacon=rule.beacon,
                n2_summary=rule.n2_summary,
                n1_full=rule.n1_full,
                trust_tier=rule.trust_tier,
                created_event_seq=0,
                sources=(NodeSourceInput(ev.id, rule.n1_full[:120]),),
                triggers=triggers,
            )
        )
        store.pin_node_l0(rule.node_id, session_id="eval_l0_seed", reason="dataset_l0_seed")


def _vacuum_checkpoint_atomic(store: SQLiteStore, dest_path: Path) -> None:
    """Snapshot clean standalone SQLite checkpoint atomically via parameterized VACUUM INTO ?."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.parent / f".{dest_path.name}.tmp"
    tmp_path.unlink(missing_ok=True)
    try:
        store.conn.execute("VACUUM INTO ?", (str(tmp_path),))
        os.replace(tmp_path, dest_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _estimate_segment_batches(
    items: Sequence[tuple[str, int, ParsedMessage]],
    *,
    batch_max_events: int,
    batch_max_tokens: int,
) -> int:
    """Estimate exact number of SleepPipeline batches for a slice of messages."""
    non_skipped = [it for it in items if it[2].role != "system"]
    if not non_skipped:
        return 0
    _, turns = _group_records_into_turns(non_skipped)
    batches = 0
    cur_ev = 0
    cur_tok = 0
    for turn in turns:
        t_ev = len(turn)
        t_tok = sum(estimate_tokens(r["content"]) for r in turn)
        if cur_ev > 0 and (cur_ev + t_ev > batch_max_events or cur_tok + t_tok > batch_max_tokens):
            batches += 1
            cur_ev = t_ev
            cur_tok = t_tok
        else:
            cur_ev += t_ev
            cur_tok += t_tok
    if cur_ev > 0:
        batches += 1
    return batches


def ensure_pending_cache(
    suite_dir: Path,
    dataset: EvalDataset,
    corpus: ParsedCorpus,
    *,
    analyzer: TextAnalyzer,
    lock_timeout_sec: float = 10.0,
) -> tuple[Path, dict[str, int]]:
    """Build or reuse read-only unconsolidated `pending_cache/<sources_sha256>/memory.db` (0 LLM)."""
    cache_dir = resolve_within(
        suite_dir,
        Path("pending_cache") / corpus.sources_sha256[:24],
        field_name="pending_cache_dir",
    )
    db_path = cache_dir / "memory.db"
    map_path = cache_dir / "msg_event_map.json"
    meta_path = cache_dir / "meta.json"

    if db_path.is_file() and map_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                isinstance(meta, dict)
                and meta.get("sources_sha256") == corpus.sources_sha256
                and meta.get("parsed_messages_sha256") == corpus.parsed_messages_sha256
            ):
                raw_map = json.loads(map_path.read_text(encoding="utf-8"))
                if isinstance(raw_map, dict):
                    return db_path, {str(k): int(v) for k, v in raw_map.items()}
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    with DataDirLock(suite_dir, op_name="eval_pending_cache", timeout_sec=lock_timeout_sec):
        # Double-check inside lock
        if db_path.is_file() and map_path.is_file() and meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (
                    isinstance(meta, dict)
                    and meta.get("sources_sha256") == corpus.sources_sha256
                    and meta.get("parsed_messages_sha256") == corpus.parsed_messages_sha256
                ):
                    raw_map = json.loads(map_path.read_text(encoding="utf-8"))
                    if isinstance(raw_map, dict):
                        return db_path, {str(k): int(v) for k, v in raw_map.items()}
            except (OSError, json.JSONDecodeError, ValueError):
                pass

        cache_dir.mkdir(parents=True, exist_ok=True)
        for stale in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
            stale.unlink(missing_ok=True)

        stream, _ = _build_global_stream(dataset, corpus)
        with SQLiteStore(cache_dir, analyzer=analyzer) as store:
            # Import source-by-source in exact chronological order
            for src in dataset.sources_ordered:
                src_items = [it for it in stream if it[0] == src.id]
                if not src_items:
                    continue
                sessions, turns = _group_records_into_turns(src_items)
                store.import_events_batch_atomic(
                    sessions=sessions,
                    turns_with_events=turns,
                    seq_mode="turns",
                )
            msg_map = _reconcile_msg_event_map(store)
            # Clean standalone WAL checkpoint so read-only readers see all rows immediately
            store.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

        atomic_write_json(map_path, msg_map)
        atomic_write_json(
            meta_path,
            {
                "sources_sha256": corpus.sources_sha256,
                "parsed_messages_sha256": corpus.parsed_messages_sha256,
                "created_at": _utc_now_iso(),
                "events_mapped": len(msg_map),
            },
        )
        return db_path, msg_map


def build_checkpoints(
    *,
    suite_dir: Path,
    dataset: EvalDataset,
    config: MemoryConfig,
    analyzer: TextAnalyzer,
    archivist_llm: LLMClient,
    seq_mode: str = "turns",
    forgetting_interval_turns: int = DEFAULT_FORGETTING_INTERVAL_TURNS,
    include_external: bool = False,
    resume: bool = True,
    limit_batches: int | None = None,
    limit_cases: int | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Build or resume chronological O(N) SQLite checkpoints under `<suite_dir>/.lock`."""
    if seq_mode not in ("turns", "session"):
        raise ValidationError(f"Unsupported seq_mode: {seq_mode!r}")
    if (
        isinstance(forgetting_interval_turns, bool)
        or not isinstance(forgetting_interval_turns, int)
        or forgetting_interval_turns < 1
    ):
        raise ValidationError("forgetting_interval_turns must be an int >= 1")
    if limit_batches is not None and (
        isinstance(limit_batches, bool) or not isinstance(limit_batches, int) or limit_batches < 1
    ):
        raise ValidationError("limit_batches must be an int >= 1")
    if limit_cases is not None and (
        isinstance(limit_cases, bool) or not isinstance(limit_cases, int) or limit_cases < 1
    ):
        raise ValidationError("limit_cases must be an int >= 1")

    corpus, _distances = validate_dataset_and_parse(suite_dir, dataset)
    cases = _select_checkpoint_cases(dataset, include_external=include_external)
    if not cases:
        raise ValidationError("No active cases selected for checkpoint building")

    fp = compute_archivist_fingerprint(
        dataset=dataset,
        corpus=corpus,
        config=config,
        seq_mode=seq_mode,
        forgetting_interval_turns=forgetting_interval_turns,
        include_external=include_external,
    )
    validate_eval_id(fp, field_name="archivist_fingerprint")

    fp_dir = resolve_within(suite_dir, Path("checkpoints") / fp, field_name="checkpoint_dir")
    work_dir = fp_dir / "_work"
    manifest_path = fp_dir / "manifest.json"
    map_path = fp_dir / "msg_event_map.json"

    stream, pos_map = _build_global_stream(dataset, corpus)
    case_cut_pos = {c.case_id: pos_map[(c.source_id, c.cut_msg_index)] for c in cases}

    # Estimate total batches across all segments up to the last active cut point
    total_batches_est = 0
    prev_pos = 0
    for c in cases:
        cpos = case_cut_pos[c.case_id]
        if cpos > prev_pos:
            # Split across source boundaries just like execution does
            seg = stream[prev_pos:cpos]
            cur_src = seg[0][0]
            sub_seg: list[tuple[str, int, ParsedMessage]] = []
            for item in seg:
                if item[0] != cur_src:
                    total_batches_est += _estimate_segment_batches(
                        sub_seg,
                        batch_max_events=config.sleep.batch_max_events,
                        batch_max_tokens=config.sleep.batch_max_tokens,
                    )
                    sub_seg = [item]
                    cur_src = item[0]
                else:
                    sub_seg.append(item)
            if sub_seg:
                total_batches_est += _estimate_segment_batches(
                    sub_seg,
                    batch_max_events=config.sleep.batch_max_events,
                    batch_max_tokens=config.sleep.batch_max_tokens,
                )
            prev_pos = cpos

    secrets_to_redact = [config.archivist_llm.api_key, config.solver_llm.api_key]
    t_run_start = time.perf_counter()

    def _emit(payload: dict[str, Any]) -> None:
        if progress_callback is None:
            return
        try:
            progress_callback(payload)
        except Exception:
            pass

    with DataDirLock(
        suite_dir,
        op_name="eval_build_checkpoints",
        timeout_sec=config.sleep.lock_timeout_sec,
    ):
        fp_dir.mkdir(parents=True, exist_ok=True)

        # Load existing manifest for resume or start fresh
        manifest: dict[str, Any]
        if resume and manifest_path.is_file():
            try:
                loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("fingerprint") == fp:
                    manifest = loaded
                else:
                    manifest = {}
            except (OSError, json.JSONDecodeError):
                manifest = {}
        else:
            manifest = {}

        if not manifest:
            # Clean fresh _work directory (Windows-safe for read-only .git/objects) & stale cp_*.db
            _rmtree_windows_safe(work_dir)
            for stale_cp in fp_dir.glob("cp_*.db"):
                stale_cp.unlink(missing_ok=True)
            manifest = {
                "schema_version": 1,
                "suite_id": dataset.suite_id,
                "dataset_version": dataset.dataset_version,
                "fingerprint": fp,
                "archivist_model": config.archivist_llm.model,
                "release": collect_release_metadata(),
                "config_snapshot": sanitize_config_snapshot(config),
                "seq_mode": seq_mode,
                "forgetting_interval_turns": forgetting_interval_turns,
                "include_external": bool(include_external),
                "created_at": _utc_now_iso(),
                "updated_at": _utc_now_iso(),
                "complete": False,
                "stopped_reason": None,
                "imported_cursor": 0,
                "turns_since_forgetting": 0,
                "forgetting_due": False,
                "batches_done": 0,
                "batches_total": total_batches_est,
                "cases_total": len(cases),
                "completed_cases": [],
                "batch_telemetry": [],
                "elapsed_sec_total": 0.0,
            }

        # Verify completed_cases still have their cp_<case_id>.db files on disk
        verified_completed: list[str] = []
        for cid in list(manifest.get("completed_cases", [])):
            cp_file = resolve_within(fp_dir, f"cp_{cid}.db", field_name="checkpoint_file")
            if cp_file.is_file():
                verified_completed.append(cid)
        manifest["completed_cases"] = verified_completed
        manifest["batches_total"] = max(int(manifest.get("batches_done", 0)), total_batches_est)
        manifest["cases_total"] = len(cases)

        work_cfg = MemoryConfig(
            data_dir=work_dir,
            solver_llm=config.solver_llm,
            archivist_llm=config.archivist_llm,
            sleep=config.sleep,
            compression=config.compression,
            projection=config.projection,
            retrieval=config.retrieval,
            forgetting=config.forgetting,
        )

        batches_executed_this_call = 0
        cases_completed_this_call = 0
        stopped_reason: str | None = None

        with SQLiteStore(work_dir, analyzer=analyzer) as store:
            snaps = GitSnapshotStore(work_cfg.snapshots_dir)
            snaps.ensure_initialized()
            _seed_l0_rules_idempotent(store, dataset)

            # Crash-safe reconciliation of msg_event_map directly from _work/memory.db
            msg_event_map = _reconcile_msg_event_map(store)
            atomic_write_json(map_path, msg_event_map)

            # Determine exact already-imported global cursor from _work/memory.db
            reconciled_cursor = 0
            while reconciled_cursor < len(stream):
                s_id, m_idx, _ = stream[reconciled_cursor]
                if f"{s_id}:{m_idx}" in msg_event_map:
                    reconciled_cursor += 1
                else:
                    break
            manifest["imported_cursor"] = reconciled_cursor
            atomic_write_json(manifest_path, manifest)

            sleep_pipeline = SleepPipeline(
                config=work_cfg,
                storage=store,
                snapshots=snaps,
                analyzer=analyzer,
                llm_client=archivist_llm,
            )

            batch_durations: list[float] = [
                float(b["duration_sec"])
                for b in manifest.get("batch_telemetry", [])
                if isinstance(b, dict) and isinstance(b.get("duration_sec"), (int, float))
            ]

            def _eta_sec(batches_done_now: int) -> float | None:
                rem = max(0, int(manifest["batches_total"]) - batches_done_now)
                if rem == 0:
                    return 0.0
                if not batch_durations:
                    return None
                recent = batch_durations[-10:]
                return round((sum(recent) / len(recent)) * rem, 1)

            def _run_pending_batches(
                *,
                want_forgetting: bool,
                current_case_id: str,
            ) -> bool:
                """Drain pending events in `_work/memory.db` respecting limit_batches & should_stop.

                Returns True iff all pending events were drained (safe to snapshot checkpoint).
                """
                nonlocal batches_executed_this_call, stopped_reason

                while True:
                    pending_now = store.get_unprocessed_events()
                    if not pending_now:
                        if want_forgetting:
                            if should_stop is not None and should_stop():
                                stopped_reason = "stopped_by_user"
                                return False
                            # Run maintenance forgetting at 0 pending only when explicitly requested
                            t_b0 = time.perf_counter()
                            rep_f = sleep_pipeline.run_sleep(
                                max_batches=1,
                                forgetting_mode="force",
                            )
                            dur_f = round(time.perf_counter() - t_b0, 2)
                            manifest["turns_since_forgetting"] = 0
                            manifest["forgetting_due"] = False
                            manifest["updated_at"] = _utc_now_iso()
                            manifest["elapsed_sec_total"] = round(
                                float(manifest.get("elapsed_sec_total", 0.0)) + dur_f, 2
                            )
                            if rep_f.runs and rep_f.runs[-1].status == "failed":
                                raise StorageError(
                                    sanitize_error_message(
                                        f"Maintenance forgetting failed at case {current_case_id}",
                                        secrets_to_redact,
                                    )
                                )
                            atomic_write_json(manifest_path, manifest)
                        return True

                    if should_stop is not None and should_stop():
                        stopped_reason = "stopped_by_user"
                        return False
                    if limit_batches is not None and batches_executed_this_call >= limit_batches:
                        stopped_reason = "limit_batches_reached"
                        return False

                    # Determine whether pending will be exhausted after 1 batch
                    all_pending_batches = sleep_pipeline.run_sleep(max_batches=10_000, dry_run=True)
                    will_exhaust_now = all_pending_batches.batches_executed <= 1
                    f_mode: str = "force" if (want_forgetting and will_exhaust_now) else "never"

                    batches_before = int(manifest["batches_done"])
                    batches_tot = max(batches_before + 1, int(manifest["batches_total"]))

                    def _on_sleep_progress(ev: dict[str, Any]) -> None:
                        ph = str(ev.get("phase") or "P1")
                        ph_frac = {
                            "preflight": 0.02,
                            "P0": 0.08,
                            "P1": 0.25,
                            "P2": 0.55,
                            "P3": 0.78,
                            "P4": 0.92,
                            "done": 1.0,
                        }.get(ph, 0.5)
                        pct = min(
                            99,
                            max(0, round(100.0 * (batches_before + ph_frac) / max(1, batches_tot))),
                        )
                        _emit(
                            {
                                "stage": "building_checkpoints",
                                "phase": ph,
                                "case_id": current_case_id,
                                "cases_done": len(manifest["completed_cases"]),
                                "cases_total": len(cases),
                                "batches_done": batches_before,
                                "batches_total": batches_tot,
                                "percent": pct,
                                "elapsed_sec": round(time.perf_counter() - t_run_start, 1),
                                "eta_sec": _eta_sec(batches_before),
                            }
                        )

                    t_b0 = time.perf_counter()
                    try:
                        series_rep = sleep_pipeline.run_sleep(
                            max_batches=1,
                            forgetting_mode=f_mode,  # type: ignore[arg-type]
                            progress_callback=_on_sleep_progress,
                            should_stop=should_stop,
                        )
                    except Exception as exc:
                        manifest["stopped_reason"] = sanitize_error_message(
                            f"{type(exc).__name__}: {exc}", secrets_to_redact
                        )
                        manifest["updated_at"] = _utc_now_iso()
                        atomic_write_json(manifest_path, manifest)
                        raise

                    if (
                        series_rep.batches_executed == 0
                        and "stopped_by_user_between_batches" in series_rep.warnings
                    ):
                        stopped_reason = "stopped_by_user"
                        return False

                    dur_b = round(time.perf_counter() - t_b0, 2)
                    batches_executed_this_call += 1
                    manifest["batches_done"] = int(manifest["batches_done"]) + 1
                    manifest["batches_total"] = max(
                        int(manifest["batches_total"]), int(manifest["batches_done"])
                    )
                    batch_durations.append(dur_b)

                    # Collect per-batch telemetry (tokens, duration, retries, bisect/failed)
                    failed_runs = sum(1 for r in series_rep.runs if r.status == "failed")
                    unrecovered_failure = any(
                        w.endswith("_failed_stopping_remaining_batches")
                        for w in series_rep.warnings
                    ) or (bool(series_rep.runs) and series_rep.runs[-1].status == "failed")
                    bisected_runs = max(0, len(series_rep.runs) - 1)
                    retries_total = 0
                    for r in series_rep.runs:
                        srun = store.get_sleep_run(r.sleep_run_id)
                        if srun and srun.report_json:
                            try:
                                rj = json.loads(srun.report_json)
                                if isinstance(rj, dict):
                                    pr = rj.get("phase_retries")
                                    if isinstance(pr, dict):
                                        retries_total += sum(int(v) for v in pr.values())
                            except json.JSONDecodeError:
                                pass

                    manifest["batch_telemetry"].append(
                        {
                            "batch_index": int(manifest["batches_done"]),
                            "case_id": current_case_id,
                            "events_processed": series_rep.total_events_processed,
                            "events_tokens": series_rep.total_events_tokens,
                            "duration_sec": dur_b,
                            "forgetting_ran": series_rep.forgetting_ran,
                            "retries": retries_total,
                            "bisect_splits": bisected_runs,
                            "failed_runs": failed_runs,
                            "planned_pending_tokens": all_pending_batches.total_events_tokens,
                        }
                    )
                    manifest["elapsed_sec_total"] = round(
                        float(manifest.get("elapsed_sec_total", 0.0)) + dur_b, 2
                    )
                    if series_rep.forgetting_ran:
                        manifest["turns_since_forgetting"] = 0
                        manifest["forgetting_due"] = False
                    manifest["updated_at"] = _utc_now_iso()
                    atomic_write_json(manifest_path, manifest)

                    _emit(
                        {
                            "stage": "batch_done",
                            "phase": "P4",
                            "case_id": current_case_id,
                            "cases_done": len(manifest["completed_cases"]),
                            "cases_total": len(cases),
                            "batches_done": int(manifest["batches_done"]),
                            "batches_total": int(manifest["batches_total"]),
                            "percent": min(
                                99,
                                round(
                                    100.0
                                    * int(manifest["batches_done"])
                                    / max(1, int(manifest["batches_total"]))
                                ),
                            ),
                            "elapsed_sec": round(time.perf_counter() - t_run_start, 1),
                            "eta_sec": _eta_sec(int(manifest["batches_done"])),
                        }
                    )

                    if unrecovered_failure:
                        stopped_reason = f"sleep_batch_failed_at_{current_case_id}"
                        manifest["stopped_reason"] = stopped_reason
                        atomic_write_json(manifest_path, manifest)
                        return False

            completed_set = set(manifest["completed_cases"])
            for case in cases:
                if case.case_id in completed_set:
                    continue

                if should_stop is not None and should_stop():
                    stopped_reason = "stopped_by_user"
                    break
                if limit_cases is not None and cases_completed_this_call >= limit_cases:
                    stopped_reason = "limit_cases_reached"
                    break

                target_pos = case_cut_pos[case.case_id]
                cur_pos = int(manifest["imported_cursor"])
                if cur_pos > target_pos:
                    raise ValidationError(
                        f"Cannot safely resume checkpoint for case {case.case_id!r}: "
                        f"_work/memory.db already imported up to stream position {cur_pos} > "
                        f"cut position {target_pos} (likely missing deleted cp_{case.case_id}.db). "
                        "Rebuild checkpoints cleanly with --no-resume."
                    )

                # First drain any leftover pending events from a prior interrupted resume
                if store.get_unprocessed_events() or manifest.get("forgetting_due"):
                    drained = _run_pending_batches(
                        want_forgetting=bool(manifest.get("forgetting_due", False)),
                        current_case_id=case.case_id,
                    )
                    if not drained:
                        break

                # Import & sleep chronological segments strictly before `target_pos`,
                # splitting cleanly at source_id boundaries for realistic end-of-session forgetting!
                segment_ok = True
                if target_pos > cur_pos:
                    seg = stream[cur_pos:target_pos]
                    # Split `seg` into contiguous sub-segments by source_id
                    sub_segments: list[tuple[str, list[tuple[str, int, ParsedMessage]], bool]] = []
                    cur_src = seg[0][0]
                    buf: list[tuple[str, int, ParsedMessage]] = []
                    for item in seg:
                        if item[0] != cur_src:
                            sub_segments.append((cur_src, buf, True))  # finished source boundary!
                            cur_src = item[0]
                            buf = [item]
                        else:
                            buf.append(item)
                    if buf:
                        # Last sub-segment finishes a source boundary iff target_pos is at start of a later source
                        next_src_at_target = stream[target_pos][0]
                        finished_src = cur_src != next_src_at_target
                        sub_segments.append((cur_src, buf, finished_src))

                    for _s_id, sub_items, finished_source_boundary in sub_segments:
                        sessions, turns = _group_records_into_turns(sub_items)
                        store.import_events_batch_atomic(
                            sessions=sessions,
                            turns_with_events=turns,
                            seq_mode=seq_mode,
                            reuse_session_seq=(seq_mode == "session"),
                        )
                        cur_pos += len(sub_items)
                        manifest["imported_cursor"] = cur_pos
                        user_turns_added = sum(
                            1 for _, _, m in sub_items if m.role == "user"
                        )
                        manifest["turns_since_forgetting"] = (
                            int(manifest.get("turns_since_forgetting", 0)) + user_turns_added
                        )
                        msg_event_map = _reconcile_msg_event_map(store)
                        atomic_write_json(map_path, msg_event_map)
                        atomic_write_json(manifest_path, manifest)

                        should_forget = finished_source_boundary or (
                            int(manifest["turns_since_forgetting"]) >= forgetting_interval_turns
                        )
                        if should_forget:
                            manifest["forgetting_due"] = True
                            atomic_write_json(manifest_path, manifest)
                        drained = _run_pending_batches(
                            want_forgetting=bool(manifest.get("forgetting_due", False)),
                            current_case_id=case.case_id,
                        )
                        if not drained:
                            segment_ok = False
                            break

                if not segment_ok:
                    break

                # Snapshot clean standalone SQLite checkpoint for `case.case_id`!
                cp_path = resolve_within(
                    fp_dir, f"cp_{case.case_id}.db", field_name="checkpoint_file"
                )
                _vacuum_checkpoint_atomic(store, cp_path)
                completed_set.add(case.case_id)
                manifest["completed_cases"].append(case.case_id)
                cases_completed_this_call += 1
                manifest["updated_at"] = _utc_now_iso()
                atomic_write_json(manifest_path, manifest)

            all_done = len(completed_set) == len(cases)
            manifest["complete"] = all_done
            manifest["stopped_reason"] = None if all_done else stopped_reason
            manifest["updated_at"] = _utc_now_iso()
            atomic_write_json(manifest_path, manifest)

            if all_done:
                _emit(
                    {
                        "stage": "completed",
                        "phase": "done",
                        "case_id": cases[-1].case_id,
                        "cases_done": len(cases),
                        "cases_total": len(cases),
                        "batches_done": int(manifest["batches_done"]),
                        "batches_total": int(manifest["batches_total"]),
                        "percent": 100,
                        "elapsed_sec": round(time.perf_counter() - t_run_start, 1),
                        "eta_sec": 0.0,
                    }
                )

    return {
        "suite_id": dataset.suite_id,
        "fingerprint": fp,
        "checkpoint_dir": str(fp_dir),
        "complete": bool(manifest["complete"]),
        "stopped_reason": manifest["stopped_reason"],
        "cases_done": len(manifest["completed_cases"]),
        "cases_total": len(cases),
        "batches_done": int(manifest["batches_done"]),
        "batches_total": int(manifest["batches_total"]),
        "batches_executed_this_call": batches_executed_this_call,
        "cases_completed_this_call": cases_completed_this_call,
        "elapsed_sec_this_call": round(time.perf_counter() - t_run_start, 2),
        "elapsed_sec_total": float(manifest["elapsed_sec_total"]),
    }
