"""Offline Archivist SleepPipeline (Phases 0-4, docs/ARCHITECTURE.md Block 6).

Implements:
- Exclusive `<data_dir>/.lock` + pre-flight `recover_interrupted_sleep_runs()`.
- Lazy `manual-checkpoint-before-sleep` when live L1 differs from `HEAD`.
- Logical-turn batching (`<= 40` events / `<= 6000` tokens, guaranteeing `>= 1` whole turn,
  compatible with `--seq-mode session`).
- Isolated LLM phases with strict flat JSON Schemas (no tools, no oneOf):
  Phase 0 (RecordUsed, fast-path) -> Phase 1 (Extract + top-25 pre-retrieval) ->
  Phase 2 (Resolve + 2-channel dedup queue with full n1_full, fast-path) ->
  Phase 3 (Star Compress N1 -> {N2, [N3...], beacon}, fast-path) ->
  Phase 4 (Atomic SQLite COMMIT keeping status='running' + l1_committed=true ->
           GitSnapshotStore.save -> committed / no_op, with read-only git show
           compensating rollback on save failure).
- Deterministic Model 3 forgetting strictly when pending queue is exhausted (or explicit
  `force_forgetting=True`), protecting `series_created_node_ids` and clean `no_op`.
- `bisect` strictly on Phase 0 / Phase 1 failures along logical-turn boundaries (never on
  Phase 2 / Phase 3), plus opt-in `drop_invalid_ops_after_max_retries` with cascade drop.
- `--recompress <preset>` works at 0 pending events (skipping L0 pinned and forgetting).
"""

from __future__ import annotations

import copy
import inspect
import json
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal

from ai_memory.config import CompressionConfig, MemoryConfig
from ai_memory.core.forgetting import generate_dedup_candidates
from ai_memory.core.locks import DataDirLock
from ai_memory.core.models import (
    ConflictCandidate,
    Edge,
    Event,
    L1SnapshotState,
    Node,
    SleepReport,
    SleepSeriesReport,
    Trigger,
    ValidationErrorDetail,
    estimate_tokens,
)
from ai_memory.core.ports import (
    LLMClient,
    SnapshotStore,
    StoragePort,
    TextAnalyzer,
)
from ai_memory.core.retrieval import Fts5CandidateChannel
from ai_memory.core.validator import (
    ShadowState,
    Tier2Validator,
    ValidatedPhase0Result,
    ValidatedPhase1Result,
    ValidatedPhase2Result,
    ValidatedPhase3Result,
)
from ai_memory.errors import (
    LLMStructuredOutputError,
    LLMTimeoutError,
    LLMTransportError,
    StorageError,
    ValidationError,
)
from ai_memory.llm.prompts import (
    build_overflow_retry_message,
    build_phase0_messages,
    build_phase1_messages,
    build_phase2_messages,
    build_phase3_messages,
    build_retry_feedback_message,
)
from ai_memory.llm.schemas import (
    SLEEP_PHASE0_SCHEMA,
    SLEEP_PHASE0_SCHEMA_NAME,
    SLEEP_PHASE1_SCHEMA,
    SLEEP_PHASE1_SCHEMA_NAME,
    SLEEP_PHASE2_SCHEMA,
    SLEEP_PHASE2_SCHEMA_NAME,
    SLEEP_PHASE3_SCHEMA,
    SLEEP_PHASE3_SCHEMA_NAME,
)
from ai_memory.pipelines.recovery import recover_interrupted_sleep_runs

_CONSCIOUS_KINDS: frozenset[str] = frozenset({"expand_node", "used_in_answer"})

_PHASE1_OP_TYPE_TO_KEY: dict[str, str] = {
    "add_node": "add_nodes",
    "update_node": "update_nodes",
    "supersede_node": "supersede_nodes",
    "reconsider_rejected": "reconsider_rejected",
    "add_edge": "add_edges",
    "deprecate_edge": "deprecate_edges",
    "archive_node": "archive_nodes",
    "propose_l0_candidate": "propose_l0_candidates",
}

_PHASE2_OP_TYPE_TO_KEY: dict[str, str] = {
    "mark_distinct": "distinct_marks",
    "merge_nodes": "merges",
}

_CONTEXT_OVERFLOW_MARKERS: tuple[str, ...] = (
    "context length",
    "context_length",
    "n_ctx",
    "maximum context",
    "exceeds the context",
    "prompt is too long",
    "too many tokens",
    "context window",
    "tokens to keep",
)

_ESCALATION_TEMP_SCHEDULE: tuple[float, ...] = (0.25, 0.45, 0.55, 0.65)


def _is_context_overflow_transport_error(exc: LLMTransportError) -> bool:
    """Detect HTTP 400 context-length overflow errors (never matches timeouts or 5xx)."""
    if isinstance(exc, LLMTimeoutError):
        return False
    low = str(exc).lower()
    return ("http 400" in low) and any(marker in low for marker in _CONTEXT_OVERFLOW_MARKERS)


def _error_signature(
    errors: Sequence[ValidationErrorDetail],
) -> tuple[tuple[str, int, str, str], ...]:
    """Deterministic signature of Tier-2/parse errors for stuck-loop detection."""
    return tuple((e.op_type, e.op_index, e.field, e.error_code) for e in errors)


def _escalation_temperatures(base_temp: float, count: int) -> list[float]:
    """Compute strictly elevated temperatures for stuck-case escalation retries."""
    if count <= 0:
        return []
    out: list[float] = []
    prev = float(base_temp)
    for step in _ESCALATION_TEMP_SCHEDULE[:count]:
        if base_temp <= 0.0:
            t = step
        else:
            t = min(0.7, round(max(step, base_temp + step), 2))
            if t <= prev:
                t = min(0.7, round(prev + 0.15, 2))
        out.append(t)
        prev = t
    return out


def _extract_targeted_error_excerpt(
    phase: str,
    payload: Mapping[str, Any],
    errors: Sequence[ValidationErrorDetail],
    *,
    max_tokens: int = 1500,
) -> str:
    """Extract only offending items from a large JSON payload for compact Tier-2 retry."""
    picked: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, int]] = set()
    extra: dict[str, Any] = {}

    for err in errors:
        arr_key: str | None = None
        if phase == "phase0":
            arr_key = "turns"
        elif phase == "phase1":
            arr_key = _PHASE1_OP_TYPE_TO_KEY.get(err.op_type)
        elif phase == "phase2":
            arr_key = _PHASE2_OP_TYPE_TO_KEY.get(err.op_type)
        elif phase == "phase3":
            arr_key = "compressed_nodes"
            if err.error_code == "INCOMPLETE_COMPRESS_RESULT":
                raw_items = payload.get("compressed_nodes")
                if isinstance(raw_items, list):
                    extra["returned_node_ids"] = [
                        item.get("node_id")
                        for item in raw_items
                        if isinstance(item, dict) and "node_id" in item
                    ]
                continue

        if arr_key is None or (arr_key, err.op_index) in seen:
            continue
        arr = payload.get(arr_key)
        if isinstance(arr, list) and 0 <= err.op_index < len(arr):
            seen.add((arr_key, err.op_index))
            picked[arr_key].append({"index": err.op_index, "item": arr[err.op_index]})

    summary_obj: dict[str, Any] = {}
    if picked:
        summary_obj["problematic_items"] = dict(picked)
    if extra:
        summary_obj.update(extra)
    if not summary_obj:
        # Fallback: include top-level key counts only
        summary_obj["payload_counts"] = {
            str(k): (len(v) if isinstance(v, list) else type(v).__name__)
            for k, v in payload.items()
        }

    serialized = json.dumps(summary_obj, ensure_ascii=False, separators=(",", ":"))
    return _truncate_text(serialized, max(64, max_tokens * 3))


def _build_retry_messages(
    *,
    base_messages: Sequence[dict[str, Any]],
    phase: str,
    last_payload: dict[str, Any] | None,
    last_raw_text: str | None,
    errors: Sequence[ValidationErrorDetail],
    max_retry_context_tokens: int,
    is_trunc_or_empty: bool = False,
    shrunk_pre_retrieval: bool = False,
) -> list[dict[str, Any]]:
    """Build bounded O(1) retry messages with split overflow vs Tier-2 validation paths."""
    fresh_base = [dict(m) for m in base_messages]
    if is_trunc_or_empty:
        # Overflow / truncation / empty path: NEVER append broken raw_text!
        return [
            *fresh_base,
            build_overflow_retry_message(shrunk_pre_retrieval=shrunk_pre_retrieval),
        ]

    # Tier-2 validation path: keep self-correction context within max_retry_context_tokens
    base_tok = sum(estimate_tokens(str(m.get("content", ""))) for m in fresh_base)
    plain_fb = build_retry_feedback_message(errors)
    fb_tok = estimate_tokens(str(plain_fb["content"]))

    if last_raw_text:
        raw_tok = estimate_tokens(last_raw_text)
        if base_tok + raw_tok + fb_tok <= max_retry_context_tokens:
            return [
                *fresh_base,
                {"role": "assistant", "content": last_raw_text},
                plain_fb,
            ]
        # Full raw_text would blow context budget -> send targeted offending excerpt if budget allows
        avail = max_retry_context_tokens - base_tok - fb_tok - 128
        if isinstance(last_payload, dict) and avail >= 128:
            excerpt_budget = min(1500, avail)
            excerpt = _extract_targeted_error_excerpt(
                phase, last_payload, errors, max_tokens=excerpt_budget
            )
            return [
                *fresh_base,
                build_retry_feedback_message(errors, targeted_excerpt_json=excerpt),
            ]

    return [*fresh_base, plain_fb]


def _collect_valid_phase3_items(
    payload: Mapping[str, Any],
    *,
    expected_set: set[str],
    compression_cfg: CompressionConfig,
    validator: Tier2Validator,
    valid_raw_by_id: dict[str, dict[str, Any]],
) -> None:
    """Validate and accumulate individually clean Phase 3 items across failed batch attempts."""
    raw_items = payload.get("compressed_nodes")
    if not isinstance(raw_items, list):
        return
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        nid = item.get("node_id")
        if not isinstance(nid, str) or nid not in expected_set or nid in valid_raw_by_id:
            continue
        single_check = validator.validate_phase3_compress(
            {"compressed_nodes": [item]},
            expected_ids=[nid],
            compression_cfg=compression_cfg,
        )
        if not single_check.has_retry_errors:
            valid_raw_by_id[nid] = copy.deepcopy(item)


class _PhaseValidationExhaustedError(Exception):
    """Internal signal that a phase exhausted retries under strict_batch_atomicity."""

    def __init__(
        self,
        phase: str,
        message: str,
        report: SleepReport,
    ) -> None:
        super().__init__(message)
        self.phase = phase
        self.report = report


def group_pending_into_logical_turns(events: Sequence[Event]) -> list[list[Event]]:
    """Group pending L2 events into logical turns (user + following assistant/tool).

    Cuts strictly on logical turn boundaries (NEVER blindly on event_seq equality),
    so `--seq-mode session` imports with 300 turns sharing 1 event_seq split cleanly.
    """
    turns: list[list[Event]] = []
    current: list[Event] = []
    for ev in events:
        if ev.role == "user" and current:
            turns.append(current)
            current = [ev]
        else:
            current.append(ev)
    if current:
        turns.append(current)
    return turns


def pack_logical_turns_into_batches(
    turns: Sequence[Sequence[Event]],
    *,
    max_events: int,
    max_tokens: int,
) -> list[list[list[Event]]]:
    """Pack logical turns into batches respecting max_events & max_tokens (>=1 turn per batch)."""
    batches: list[list[list[Event]]] = []
    cur_turns: list[list[Event]] = []
    cur_events = 0
    cur_tokens = 0

    for turn in turns:
        t_list = list(turn)
        t_events = len(t_list)
        t_tokens = sum(estimate_tokens(ev.content) for ev in t_list)
        if cur_turns and (
            cur_events + t_events > max_events or cur_tokens + t_tokens > max_tokens
        ):
            batches.append(cur_turns)
            cur_turns = [t_list]
            cur_events = t_events
            cur_tokens = t_tokens
        else:
            cur_turns.append(t_list)
            cur_events += t_events
            cur_tokens += t_tokens

    if cur_turns:
        batches.append(cur_turns)
    return batches


def _clone_shadow(shadow: ShadowState) -> ShadowState:
    return ShadowState(
        created_nodes={k: v.copy() for k, v in shadow.created_nodes.items()},
        created_payloads=copy.deepcopy(shadow.created_payloads),
        updated_nodes={k: v.copy() for k, v in shadow.updated_nodes.items()},
        edges_overlay={k: copy.copy(v) for k, v in shadow.edges_overlay.items()},
        quarantined_drafts=dict(shadow.quarantined_drafts),
        quarantined_conflicts=copy.deepcopy(shadow.quarantined_conflicts),
        merged_drops=set(shadow.merged_drops),
        archived_nodes=set(shadow.archived_nodes),
        added_distinct_pairs=set(shadow.added_distinct_pairs),
        seen_conflict_fingerprints=set(shadow.seen_conflict_fingerprints),
        used_drafts_in_replace=set(shadow.used_drafts_in_replace),
        dropped_cross_quarantine_edges=copy.deepcopy(
            shadow.dropped_cross_quarantine_edges
        ),
    )


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[: max(1, limit)]
    cut = text[: limit - 3].rstrip()
    if not cut:
        cut = text[: limit - 3]
    return cut + "..."


def _deterministic_compress_fallback(
    *,
    title: str,
    n1_full: str,
    rationale: str | None,
    node_type: str,
    compression_cfg: CompressionConfig,
) -> dict[str, Any]:
    """Deterministic N2/beacon fallback when Phase 3 fails in opt-in drop mode (§3.4/§6.2)."""
    max_n2_chars = max(48, compression_cfg.n2_max_tokens * 3)
    base_n2 = " ".join(n1_full.strip().split()) or " ".join(title.strip().split())
    if node_type == "rejected_option" and rationale and rationale.strip():
        rat = " ".join(rationale.strip().split())
        prefix = " (Причина отказа: "
        suffix = ")"
        kept_prefix = (
            base_n2[: max_n2_chars - 3] if len(base_n2) > max_n2_chars else base_n2
        )
        if rat.lower() in kept_prefix.lower():
            n2 = _truncate_text(base_n2, max_n2_chars)
        else:
            avail = max_n2_chars - len(prefix) - len(suffix)
            if len(base_n2) + len(rat) <= avail:
                n2 = f"{base_n2}{prefix}{rat}{suffix}"
            else:
                # Reserve space for both start of n1_full and rationale so neither starves the other.
                min_body = max(12, max_n2_chars // 3)
                min_rat = max(10, avail // 3)
                if len(base_n2) <= avail - min_rat:
                    body_part = base_n2
                    rat_part = _truncate_text(rat, avail - len(body_part))
                elif len(rat) <= avail - min_body:
                    rat_part = rat
                    body_part = _truncate_text(base_n2, avail - len(rat_part))
                else:
                    body_budget = max(min_body, avail // 2)
                    rat_budget = avail - body_budget
                    body_part = _truncate_text(base_n2, body_budget)
                    rat_part = _truncate_text(rat, rat_budget)
                n2 = f"{body_part}{prefix}{rat_part}{suffix}"
    else:
        n2 = _truncate_text(base_n2, max_n2_chars)

    n2 = n2.strip() or title.strip() or "Факт"
    beacon_words = title.strip().split()[: compression_cfg.beacon_max_words]
    beacon = " ".join(beacon_words) if beacon_words else "Факт"
    return {
        "n2_summary": n2,
        "beacon": beacon,
        "extra_levels": {},
        "compression_profile": compression_cfg.preset,
    }


def _cascade_drop_draft_id_from_phase1_payload(
    payload: dict[str, Any],
    draft_id: str,
    dropped_ops: list[dict[str, Any]],
    reason: str,
) -> None:
    """Cascade-remove draft_id and every dependent op from raw Phase 1 payload."""
    for key, pred in (
        ("add_nodes", lambda op: isinstance(op, dict) and op.get("draft_id") == draft_id),
        (
            "supersede_nodes",
            lambda op: isinstance(op, dict) and op.get("new_node_draft_id") == draft_id,
        ),
        (
            "reconsider_rejected",
            lambda op: isinstance(op, dict) and op.get("new_node_draft_id") == draft_id,
        ),
        (
            "add_edges",
            lambda op: isinstance(op, dict)
            and (op.get("src_id") == draft_id or op.get("dst_id") == draft_id),
        ),
        (
            "propose_l0_candidates",
            lambda op: isinstance(op, dict) and op.get("node_id") == draft_id,
        ),
    ):
        arr = payload.get(key)
        if not isinstance(arr, list):
            continue
        kept: list[Any] = []
        for item in arr:
            if pred(item):
                dropped_ops.append(
                    {"phase": "phase1", "array": key, "reason": reason, "op": item}
                )
            else:
                kept.append(item)
        payload[key] = kept


class SleepPipeline:
    """Orchestrates multi-batch offline Archivist consolidation strictly per Block 6."""

    def __init__(
        self,
        *,
        config: MemoryConfig,
        storage: StoragePort,
        analyzer: TextAnalyzer,
        llm_client: LLMClient,
        snapshots: SnapshotStore,
    ) -> None:
        self._config = config
        self._storage = storage
        self._analyzer = analyzer
        self._llm = llm_client
        self._snapshots = snapshots
        self._pre_retrieval_channel = Fts5CandidateChannel(
            storage, analyzer, config.retrieval
        )
        try:
            sig = inspect.signature(llm_client.chat_structured)
            self._llm_accepts_temperature = (
                "temperature" in sig.parameters
                or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
            )
        except (TypeError, ValueError):
            self._llm_accepts_temperature = False

    def _call_chat_structured(
        self,
        messages: list[dict[str, Any]],
        schema_name: str,
        json_schema: dict[str, Any],
        *,
        temperature: float | None = None,
    ) -> Any:
        if temperature is not None and self._llm_accepts_temperature:
            return self._llm.chat_structured(
                messages, schema_name, json_schema, temperature=temperature
            )
        return self._llm.chat_structured(messages, schema_name, json_schema)

    def _effective_escalation_temps(self) -> list[float]:
        # When max_phase_retries == 1, retries are explicitly disabled (no escalation).
        if self._config.sleep.max_phase_retries <= 1:
            return []
        return _escalation_temperatures(
            self._config.archivist_llm.temperature,
            self._config.sleep.escalation_retries,
        )

    @property
    def _include_schema_in_prompt(self) -> bool:
        return self._config.archivist_llm.structured_mode == "json_object_fallback"

    def _resolve_compression_config(
        self, recompress_preset: str | None
    ) -> CompressionConfig:
        settings = self._storage.get_runtime_settings(self._config)
        preset = recompress_preset or settings.compression_profile
        if preset == self._config.compression.preset:
            return self._config.compression
        return CompressionConfig.from_preset(preset)

    def _build_validator_context(
        self,
        l1_snap: L1SnapshotState,
        batch_events: Sequence[Event],
        s_now: int,
    ) -> tuple[Tier2Validator, dict[int, Event]]:
        db_nodes = {n.node_id: n for n in l1_snap.nodes}
        db_node_sources: dict[str, list[Any]] = defaultdict(list)
        needed_event_ids: set[int] = {ev.id for ev in batch_events}
        for src in l1_snap.node_sources:
            db_node_sources[src.node_id].append(src)
            needed_event_ids.add(src.event_id)
        for edge in l1_snap.edges:
            if edge.source_event_id is not None:
                needed_event_ids.add(edge.source_event_id)

        db_events = self._storage.get_events_by_ids(sorted(needed_event_ids))
        for ev in batch_events:
            db_events[ev.id] = ev

        db_edges = {(e.src_id, e.dst_id, e.relation_type): e for e in l1_snap.edges}
        db_distinct = [(dp.node_a, dp.node_b) for dp in l1_snap.distinct_pairs]
        existing_fps = [c.fingerprint for c in l1_snap.conflicts]
        open_pairs = [
            (c.node_a_id, c.node_b_id)
            for c in l1_snap.conflicts
            if c.status == "open"
            and c.node_b_id is not None
            and c.conflict_type in ("blocked_by_trust", "ambiguous_merge")
        ]

        validator = Tier2Validator(
            db_nodes=db_nodes,
            db_node_sources=db_node_sources,
            db_edges=db_edges,
            db_events=db_events,
            db_distinct_pairs=db_distinct,
            existing_conflict_fingerprints=existing_fps,
            open_conflict_pairs=open_pairs,
            s_now=s_now,
            forgetting_cfg=self._config.forgetting,
        )
        return validator, db_events

    def _run_phase0(
        self,
        *,
        batch_events: Sequence[Event],
        l1_snap: L1SnapshotState,
        validator: Tier2Validator,
        dropped_ops: list[dict[str, Any]],
        retry_log: list[dict[str, Any]] | None = None,
        can_bisect: bool = False,
    ) -> tuple[ValidatedPhase0Result, int]:
        """Execute Phase 0 (RecordUsed) with fast-path, split retries, and stuck escalation."""
        db_nodes = {n.node_id: n for n in l1_snap.nodes}
        existing_conscious_by_seq: dict[int, set[str]] = defaultdict(set)
        for act in l1_snap.node_activations:
            if act.activation_kind in _CONSCIOUS_KINDS:
                existing_conscious_by_seq[act.event_seq].add(act.node_id)

        # Map each event_seq in batch to its user text for concise Phase 0 context
        user_by_seq: dict[int, str] = {}
        for ev in batch_events:
            if ev.role == "user" and ev.event_seq not in user_by_seq:
                user_by_seq[ev.event_seq] = ev.content

        shown_whitelist: dict[int, set[str]] = {}
        turn_cards: list[dict[str, Any]] = []
        for ev in batch_events:
            if ev.role != "assistant":
                continue
            raw_shown = ev.metadata.get("shown_n1_n2_ids")
            if not isinstance(raw_shown, list) or not raw_shown:
                continue
            already_recorded = existing_conscious_by_seq.get(ev.event_seq, set())
            remainder = [
                str(nid)
                for nid in raw_shown
                if isinstance(nid, str)
                and nid not in already_recorded
                and nid in db_nodes
                and db_nodes[nid].status == "active"
            ]
            if not remainder:
                continue
            shown_whitelist[ev.id] = set(remainder)
            turn_cards.append(
                {
                    "assistant_event_id": ev.id,
                    "user_content": user_by_seq.get(ev.event_seq, ""),
                    "assistant_content": ev.content,
                    "candidates": [
                        {
                            "node_id": nid,
                            "title": db_nodes[nid].title,
                            "n2_summary": db_nodes[nid].n2_summary,
                        }
                        for nid in remainder
                    ],
                }
            )

        # Fast-path: 0 LLM calls when no unconfirmed shown_n1_n2_ids exist!
        if not turn_cards:
            return ValidatedPhase0Result(errors=(), allowed_items=()), 0

        base_messages = build_phase0_messages(
            turn_items=turn_cards,
            include_schema_in_prompt=self._include_schema_in_prompt,
        )
        messages = [dict(m) for m in base_messages]
        max_retries = self._config.sleep.max_phase_retries
        max_ctx_tok = self._config.sleep.max_retry_context_tokens
        esc_temps = self._effective_escalation_temps()
        retries_used = 0
        last_res: ValidatedPhase0Result | None = None
        last_payload: dict[str, Any] | None = None
        last_raw_text: str | None = None
        last_was_context_overflow = False
        last_was_trunc = False
        prev_sig: tuple[tuple[str, int, str, str], ...] | None = None
        short_circuit_to_bisect = False

        def _invoke_p0(
            cur_msgs: list[dict[str, Any]], *, temp: float | None
        ) -> tuple[ValidatedPhase0Result, dict[str, Any] | None, str | None, bool, bool]:
            try:
                resp = self._call_chat_structured(
                    cur_msgs,
                    SLEEP_PHASE0_SCHEMA_NAME,
                    SLEEP_PHASE0_SCHEMA,
                    temperature=temp,
                )
                v_res = validator.validate_phase0_used_in_answer(
                    resp.data,
                    shown_n1_n2_by_assistant_event_id=shown_whitelist,
                )
                trunc = resp.finish_reason == "length"
                return (
                    v_res,
                    resp.data,
                    None if trunc else resp.raw_text,
                    False,
                    trunc,
                )
            except LLMStructuredOutputError as exc:
                trunc = exc.is_truncated or exc.is_empty
                code = "OUTPUT_TRUNCATED_OR_EMPTY" if trunc else "INVALID_JSON"
                return (
                    ValidatedPhase0Result(
                        errors=(
                            ValidationErrorDetail(
                                "record_used_in_answer", 0, "json", code, str(exc)
                            ),
                        ),
                        allowed_items=(),
                    ),
                    None,
                    None,
                    False,
                    trunc,
                )
            except LLMTransportError as exc:
                if not _is_context_overflow_transport_error(exc):
                    raise
                return (
                    ValidatedPhase0Result(
                        errors=(
                            ValidationErrorDetail(
                                "record_used_in_answer",
                                0,
                                "context",
                                "CONTEXT_OVERFLOW",
                                str(exc),
                            ),
                        ),
                        allowed_items=(),
                    ),
                    None,
                    None,
                    True,
                    True,
                )

        def _log_p0_errors(
            errs: Sequence[ValidationErrorDetail],
            attempt_num: int,
            *,
            escalated: bool = False,
            temp: float | None = None,
        ) -> None:
            if retry_log is None:
                return
            for err in errs:
                entry: dict[str, Any] = {
                    "phase": "phase0",
                    "attempt": attempt_num,
                    "op_type": err.op_type,
                    "op_index": err.op_index,
                    "field": err.field,
                    "error_code": err.error_code,
                    "hint": err.hint,
                }
                if escalated:
                    entry["escalated"] = True
                    entry["temperature"] = temp
                retry_log.append(entry)

        # 1. Normal base-temperature attempts (0.0 by default)
        for attempt in range(max_retries):
            res, payload, raw_text, is_overflow, is_trunc = _invoke_p0(
                messages, temp=None
            )
            last_res = res
            last_payload = payload
            last_raw_text = raw_text
            last_was_context_overflow = is_overflow
            last_was_trunc = is_trunc

            if not res.has_retry_errors:
                return res, retries_used

            if is_overflow:
                _log_p0_errors(res.errors, attempt + 1)
                short_circuit_to_bisect = can_bisect
                break

            cur_sig = _error_signature(res.errors)
            repeated_sig = prev_sig is not None and cur_sig == prev_sig
            prev_sig = cur_sig

            if is_trunc and repeated_sig and can_bisect:
                _log_p0_errors(res.errors, attempt + 1)
                short_circuit_to_bisect = True
                break

            if repeated_sig and esc_temps:
                _log_p0_errors(res.errors, attempt + 1)
                break

            if attempt + 1 < max_retries:
                retries_used += 1
                _log_p0_errors(res.errors, attempt + 1)
                messages = _build_retry_messages(
                    base_messages=base_messages,
                    phase="phase0",
                    last_payload=last_payload,
                    last_raw_text=last_raw_text,
                    errors=res.errors,
                    max_retry_context_tokens=max_ctx_tok,
                    is_trunc_or_empty=is_trunc,
                )

        # 2. Stuck-case temperature escalation (ONLY if normal retries failed/stuck)
        assert last_res is not None
        if (
            last_res.has_retry_errors
            and esc_temps
            and not last_was_context_overflow
            and not short_circuit_to_bisect
            and not (last_was_trunc and can_bisect)
        ):
            for esc_idx, esc_temp in enumerate(esc_temps, start=1):
                retries_used += 1
                esc_messages = _build_retry_messages(
                    base_messages=base_messages,
                    phase="phase0",
                    last_payload=last_payload,
                    last_raw_text=last_raw_text,
                    errors=last_res.errors,
                    max_retry_context_tokens=max_ctx_tok,
                    is_trunc_or_empty=last_was_trunc,
                )
                res, payload, raw_text, is_overflow, is_trunc = _invoke_p0(
                    esc_messages, temp=esc_temp
                )
                last_res = res
                last_payload = payload
                last_raw_text = raw_text
                last_was_context_overflow = is_overflow
                last_was_trunc = is_trunc
                if not res.has_retry_errors:
                    return res, retries_used
                _log_p0_errors(
                    res.errors,
                    max_retries + esc_idx,
                    escalated=True,
                    temp=esc_temp,
                )
                if is_overflow:
                    break

        # Exhausted retries
        if self._config.sleep.drop_invalid_ops_after_max_retries:
            for err in last_res.errors:
                dropped_ops.append(
                    {
                        "phase": "phase0",
                        "error_code": err.error_code,
                        "field": err.field,
                        "hint": err.hint,
                    }
                )
            return (
                ValidatedPhase0Result(
                    errors=(), allowed_items=last_res.allowed_items
                ),
                retries_used,
            )
        return last_res, retries_used

    def _run_phase1(
        self,
        *,
        batch_events: Sequence[Event],
        l1_snap: L1SnapshotState,
        validator: Tier2Validator,
        dropped_ops: list[dict[str, Any]],
        retry_log: list[dict[str, Any]] | None = None,
        can_bisect: bool = False,
    ) -> tuple[ValidatedPhase1Result, ShadowState, int]:
        """Execute Phase 1 (Extract) with bounded pre-retrieval, split retries, and stuck escalation."""
        db_nodes = {n.node_id: n for n in l1_snap.nodes}
        l0_nodes = [
            n
            for n in l1_snap.nodes
            if n.status == "active" and n.l0_status == "pinned"
        ]
        triggers_by_node: dict[str, list[str]] = defaultdict(list)
        for tr in l1_snap.triggers:
            triggers_by_node[tr.node_id].append(tr.raw_phrase)

        # Deterministic pre-retrieval: top-25 active L1 nodes via Fts5CandidateChannel
        combined_text = "\n".join(ev.content for ev in batch_events if ev.content)
        analyzed = self._analyzer.analyze(
            combined_text, max_terms=self._config.retrieval.max_query_terms
        )
        pre_hits = (
            self._pre_retrieval_channel.retrieve(
                analyzed, limit=self._config.sleep.pre_retrieval_limit
            )
            if analyzed.groups
            else []
        )
        retrieved_ids = [h.node_id for h in pre_hits if h.node_id in db_nodes]
        # Ensure L0 pinned nodes are also present in the relevant set for conflict lookup
        relevant_id_set = set(retrieved_ids) | {n.node_id for n in l0_nodes}
        existing_l1_nodes = [
            db_nodes[nid]
            for nid in retrieved_ids
            if db_nodes[nid].status == "active"
        ]
        open_conflicts = [
            c
            for c in l1_snap.conflicts
            if c.status == "open"
            and (
                c.node_a_id in relevant_id_set
                or (c.node_b_id is not None and c.node_b_id in relevant_id_set)
            )
        ]

        sleep_cfg = self._config.sleep
        max_pre_stage = 2 if existing_l1_nodes else 0
        stage1_budget = max(256, sleep_cfg.pre_retrieval_max_tokens // 2)
        stage1_same_as_stage0 = (
            sleep_cfg.pre_retrieval_n1_limit == 0
            and stage1_budget == sleep_cfg.pre_retrieval_max_tokens
        )

        def _next_pre_stage(cur_stage: int) -> int:
            if cur_stage == 0 and stage1_same_as_stage0:
                return 2
            return cur_stage + 1

        def _build_p1_base(stage: int) -> list[dict[str, Any]]:
            if stage <= 0:
                return build_phase1_messages(
                    batch_events=batch_events,
                    existing_l1_nodes=existing_l1_nodes,
                    triggers_by_node=triggers_by_node,
                    l0_nodes=l0_nodes,
                    open_conflicts=open_conflicts,
                    include_schema_in_prompt=self._include_schema_in_prompt,
                    pre_retrieval_max_tokens=sleep_cfg.pre_retrieval_max_tokens,
                    pre_retrieval_n1_limit=sleep_cfg.pre_retrieval_n1_limit,
                )
            if stage == 1:
                return build_phase1_messages(
                    batch_events=batch_events,
                    existing_l1_nodes=existing_l1_nodes,
                    triggers_by_node=triggers_by_node,
                    l0_nodes=l0_nodes,
                    open_conflicts=open_conflicts,
                    include_schema_in_prompt=self._include_schema_in_prompt,
                    pre_retrieval_max_tokens=stage1_budget,
                    pre_retrieval_n1_limit=0,
                )
            return build_phase1_messages(
                batch_events=batch_events,
                existing_l1_nodes=(),
                triggers_by_node=triggers_by_node,
                l0_nodes=l0_nodes,
                open_conflicts=open_conflicts,
                include_schema_in_prompt=self._include_schema_in_prompt,
            )

        pre_stage = 0
        base_messages = _build_p1_base(pre_stage)
        messages = [dict(m) for m in base_messages]

        max_retries = sleep_cfg.max_phase_retries
        max_ctx_tok = sleep_cfg.max_retry_context_tokens
        esc_temps = self._effective_escalation_temps()
        retries_used = 0
        last_res: ValidatedPhase1Result | None = None
        last_shadow = ShadowState()
        last_payload: dict[str, Any] | None = None
        last_dict_payload: dict[str, Any] | None = None
        last_raw_text: str | None = None
        last_was_context_overflow = False
        last_was_trunc = False
        prev_sig: tuple[tuple[str, int, str, str], ...] | None = None
        short_circuit_to_bisect = False

        def _empty_p1_error(field_name: str, code: str, msg: str) -> ValidatedPhase1Result:
            return ValidatedPhase1Result(
                errors=(ValidationErrorDetail("phase1", 0, field_name, code, msg),),
                allowed_add_nodes=(),
                allowed_update_nodes=(),
                allowed_supersede_nodes=(),
                allowed_reconsider_rejected=(),
                allowed_add_edges=(),
                allowed_deprecate_edges=(),
                allowed_archive_nodes=(),
                allowed_propose_l0=(),
                conflicts=(),
                dropped_cross_quarantine_edges=(),
            )

        def _invoke_p1(
            cur_msgs: list[dict[str, Any]], *, temp: float | None
        ) -> tuple[ValidatedPhase1Result, ShadowState, dict[str, Any] | None, str | None, bool, bool]:
            trial_shadow = ShadowState()
            try:
                resp = self._call_chat_structured(
                    cur_msgs,
                    SLEEP_PHASE1_SCHEMA_NAME,
                    SLEEP_PHASE1_SCHEMA,
                    temperature=temp,
                )
                v_res = validator.validate_phase1_extract(resp.data, trial_shadow)
                trunc = resp.finish_reason == "length"
                return (
                    v_res,
                    trial_shadow,
                    resp.data,
                    None if trunc else resp.raw_text,
                    False,
                    trunc,
                )
            except LLMStructuredOutputError as exc:
                trunc = exc.is_truncated or exc.is_empty
                code = "OUTPUT_TRUNCATED_OR_EMPTY" if trunc else "INVALID_JSON"
                return (
                    _empty_p1_error("json", code, str(exc)),
                    trial_shadow,
                    None,
                    None,
                    False,
                    trunc,
                )
            except LLMTransportError as exc:
                if not _is_context_overflow_transport_error(exc):
                    raise
                return (
                    _empty_p1_error("context", "CONTEXT_OVERFLOW", str(exc)),
                    trial_shadow,
                    None,
                    None,
                    True,
                    True,
                )

        def _log_p1_errors(
            errs: Sequence[ValidationErrorDetail],
            attempt_num: int,
            *,
            escalated: bool = False,
            temp: float | None = None,
            pre_stage_after: int | None = None,
        ) -> None:
            if retry_log is None:
                return
            for err in errs:
                entry: dict[str, Any] = {
                    "phase": "phase1",
                    "attempt": attempt_num,
                    "op_type": err.op_type,
                    "op_index": err.op_index,
                    "field": err.field,
                    "error_code": err.error_code,
                    "hint": err.hint,
                }
                if escalated:
                    entry["escalated"] = True
                    entry["temperature"] = temp
                if pre_stage_after is not None:
                    entry["pre_retrieval_stage"] = pre_stage_after
                retry_log.append(entry)

        # 1. Normal base-temperature attempts (0.0 by default)
        for attempt in range(max_retries):
            res, trial_shadow, payload, raw_text, is_overflow, is_trunc = _invoke_p1(
                messages, temp=None
            )
            last_res = res
            last_shadow = trial_shadow
            last_payload = payload
            if isinstance(payload, dict):
                last_dict_payload = payload
            last_raw_text = raw_text
            last_was_context_overflow = is_overflow
            last_was_trunc = is_trunc

            if not res.has_retry_errors:
                return res, trial_shadow, retries_used

            if is_overflow:
                if attempt + 1 < max_retries and pre_stage < max_pre_stage:
                    pre_stage = _next_pre_stage(pre_stage)
                    retries_used += 1
                    _log_p1_errors(
                        res.errors, attempt + 1, pre_stage_after=pre_stage
                    )
                    base_messages = _build_p1_base(pre_stage)
                    messages = [dict(m) for m in base_messages]
                    continue
                _log_p1_errors(res.errors, attempt + 1)
                short_circuit_to_bisect = can_bisect
                break

            if is_trunc:
                if attempt + 1 < max_retries and pre_stage < max_pre_stage:
                    pre_stage = _next_pre_stage(pre_stage)
                    retries_used += 1
                    _log_p1_errors(
                        res.errors, attempt + 1, pre_stage_after=pre_stage
                    )
                    base_messages = _build_p1_base(pre_stage)
                    messages = _build_retry_messages(
                        base_messages=base_messages,
                        phase="phase1",
                        last_payload=None,
                        last_raw_text=None,
                        errors=res.errors,
                        max_retry_context_tokens=max_ctx_tok,
                        is_trunc_or_empty=True,
                        shrunk_pre_retrieval=True,
                    )
                    prev_sig = _error_signature(res.errors)
                    continue

            cur_sig = _error_signature(res.errors)
            repeated_sig = prev_sig is not None and cur_sig == prev_sig
            prev_sig = cur_sig

            if is_trunc and repeated_sig and can_bisect:
                _log_p1_errors(res.errors, attempt + 1)
                short_circuit_to_bisect = True
                break

            if repeated_sig and esc_temps:
                _log_p1_errors(res.errors, attempt + 1)
                break

            if attempt + 1 < max_retries:
                retries_used += 1
                _log_p1_errors(res.errors, attempt + 1)
                messages = _build_retry_messages(
                    base_messages=base_messages,
                    phase="phase1",
                    last_payload=last_payload,
                    last_raw_text=last_raw_text,
                    errors=res.errors,
                    max_retry_context_tokens=max_ctx_tok,
                    is_trunc_or_empty=is_trunc,
                )

        # 2. Stuck-case temperature escalation (skipped on context overflow or multi-turn truncation -> bisect)
        assert last_res is not None
        if (
            last_res.has_retry_errors
            and esc_temps
            and not last_was_context_overflow
            and not short_circuit_to_bisect
            and not (last_was_trunc and can_bisect)
        ):
            for esc_idx, esc_temp in enumerate(esc_temps, start=1):
                retries_used += 1
                esc_messages = _build_retry_messages(
                    base_messages=base_messages,
                    phase="phase1",
                    last_payload=last_payload,
                    last_raw_text=last_raw_text,
                    errors=last_res.errors,
                    max_retry_context_tokens=max_ctx_tok,
                    is_trunc_or_empty=last_was_trunc,
                )
                res, trial_shadow, payload, raw_text, is_overflow, is_trunc = _invoke_p1(
                    esc_messages, temp=esc_temp
                )
                last_res = res
                last_shadow = trial_shadow
                last_payload = payload
                if isinstance(payload, dict):
                    last_dict_payload = payload
                last_raw_text = raw_text
                last_was_context_overflow = is_overflow
                last_was_trunc = is_trunc
                if not res.has_retry_errors:
                    return res, trial_shadow, retries_used
                _log_p1_errors(
                    res.errors,
                    max_retries + esc_idx,
                    escalated=True,
                    temp=esc_temp,
                )
                if is_overflow:
                    break

        if (
            self._config.sleep.drop_invalid_ops_after_max_retries
            and isinstance(last_dict_payload, dict)
        ):
            filtered = copy.deepcopy(last_dict_payload)
            # Ensure all array keys are lists before filtering
            for k in _PHASE1_OP_TYPE_TO_KEY.values():
                if not isinstance(filtered.get(k), list):
                    if k in filtered:
                        dropped_ops.append(
                            {
                                "phase": "phase1",
                                "array": k,
                                "reason": "NON_LIST_ARRAY_DROPPED",
                            }
                        )
                    filtered[k] = []

            for _pass in range(8):
                clean_shadow = ShadowState()
                cur_res = validator.validate_phase1_extract(filtered, clean_shadow)
                if not cur_res.has_retry_errors:
                    return cur_res, clean_shadow, retries_used

                bad_by_array: dict[str, set[int]] = defaultdict(set)
                err_codes_by_item: dict[tuple[str, int], set[str]] = defaultdict(set)
                for err in cur_res.errors:
                    arr_key = _PHASE1_OP_TYPE_TO_KEY.get(err.op_type)
                    if arr_key is not None:
                        bad_by_array[arr_key].add(err.op_index)
                        err_codes_by_item[(arr_key, err.op_index)].add(err.error_code)

                if not bad_by_array:
                    break

                dropped_draft_ids: set[str] = set()
                for arr_key, bad_indices in bad_by_array.items():
                    arr = filtered.get(arr_key, [])
                    kept: list[Any] = []
                    for i, item in enumerate(arr):
                        if i in bad_indices:
                            dropped_ops.append(
                                {
                                    "phase": "phase1",
                                    "array": arr_key,
                                    "reason": "REJECT_RETRY_DROPPED",
                                    "op": item,
                                }
                            )
                            # MAJOR-1 guard: NEVER cascade-drop on DUPLICATE_OR_COLLIDING_DRAFT_ID,
                            # otherwise an existing DB node_id or earlier valid add_node loses its ops!
                            codes = err_codes_by_item.get((arr_key, i), set())
                            if (
                                arr_key == "add_nodes"
                                and isinstance(item, dict)
                                and isinstance(item.get("draft_id"), str)
                                and "DUPLICATE_OR_COLLIDING_DRAFT_ID" not in codes
                            ):
                                dropped_draft_ids.add(item["draft_id"])
                        else:
                            kept.append(item)
                    filtered[arr_key] = kept

                # MINOR-2 guard: never cascade-drop a draft_id that still has a surviving
                # valid entry in filtered["add_nodes"] (e.g. add_nodes[0] failed quote,
                # while add_nodes[1] with same draft_id was valid).
                remaining_draft_ids = {
                    item["draft_id"]
                    for item in filtered.get("add_nodes", [])
                    if isinstance(item, dict) and isinstance(item.get("draft_id"), str)
                }
                for did in sorted(dropped_draft_ids - remaining_draft_ids):
                    _cascade_drop_draft_id_from_phase1_payload(
                        filtered,
                        did,
                        dropped_ops,
                        reason=f"CASCADE_DROP_FROM_ADD_NODE:{did}",
                    )

            final_shadow = ShadowState()
            final_res = validator.validate_phase1_extract(filtered, final_shadow)
            return final_res, final_shadow, retries_used

        return last_res, last_shadow, retries_used

    def _build_effective_dedup_snapshot(
        self,
        *,
        l1_snap: L1SnapshotState,
        phase0_res: ValidatedPhase0Result,
        phase1_res: ValidatedPhase1Result,
        shadow: ShadowState,
    ) -> tuple[
        list[Node],
        list[Edge],
        dict[str, list[Trigger]],
        list[tuple[str, str]],
        list[tuple[str, str]],
    ]:
        """Build effective DB + Phase0 + Phase1 snapshot for Phase 2 dedup queue (§6.2)."""
        # 1. Reflect Phase 0 accepted activations in activation_count and edge co_activation_count
        existing_conscious_by_seq: dict[int, set[str]] = defaultdict(set)
        for act in l1_snap.node_activations:
            if act.activation_kind in _CONSCIOUS_KINDS:
                existing_conscious_by_seq[act.event_seq].add(act.node_id)

        act_delta: dict[str, int] = defaultdict(int)
        by_seq: dict[int, list[str]] = defaultdict(list)
        for item in phase0_res.allowed_items:
            by_seq[int(item["event_seq"])].append(str(item["node_id"]))

        co_pairs_by_seq: dict[int, tuple[set[str], set[str]]] = {}
        for seq, nids in by_seq.items():
            already = set(existing_conscious_by_seq.get(seq, set()))
            newly: set[str] = set()
            for nid in nids:
                if nid not in already and nid not in newly:
                    newly.add(nid)
                    act_delta[nid] += 1
            if newly:
                co_pairs_by_seq[seq] = (already, newly)

        # 2. Effective active existing DB nodes (excluding archived/merged & draft_ids!)
        eff_nodes: list[Node] = []
        active_existing_ids: set[str] = set()
        for node in l1_snap.nodes:
            if (
                node.status != "active"
                or node.node_id in shadow.archived_nodes
                or node.node_id in shadow.merged_drops
            ):
                continue
            upd = shadow.updated_nodes.get(node.node_id)
            delta = act_delta.get(node.node_id, 0)
            if upd is not None or delta > 0:
                eff_node = replace(
                    node,
                    title=upd.title if upd is not None else node.title,
                    n1_full=upd.n1_full if upd is not None else node.n1_full,
                    rationale=upd.rationale if upd is not None else node.rationale,
                    trust_tier=upd.trust_tier if upd is not None else node.trust_tier,
                    epistemic_status=(
                        upd.epistemic_status if upd is not None else node.epistemic_status
                    ),  # type: ignore[arg-type]
                    cluster_id=upd.cluster_id if upd is not None else node.cluster_id,
                    activation_count=node.activation_count + delta,
                )
            else:
                eff_node = node
            eff_nodes.append(eff_node)
            active_existing_ids.add(eff_node.node_id)

        # 3. Effective active edges (DB + Phase 1 edges_overlay + Phase 0 co_activation delta)
        edge_map: dict[tuple[str, str, str], Edge] = {
            (e.src_id, e.dst_id, e.relation_type): e for e in l1_snap.edges
        }
        for key, ov in shadow.edges_overlay.items():
            if ov.src_id not in active_existing_ids or ov.dst_id not in active_existing_ids:
                continue
            prev_e = edge_map.get(key)
            if prev_e is not None:
                edge_map[key] = replace(
                    prev_e,
                    status=ov.status,  # type: ignore[arg-type]
                    trust_tier=ov.trust_tier,
                    prior_weight=ov.prior_weight,
                )
            else:
                edge_map[key] = Edge(
                    src_id=ov.src_id,
                    dst_id=ov.dst_id,
                    relation_type=ov.relation_type,  # type: ignore[arg-type]
                    trust_tier=ov.trust_tier,
                    created_at="",
                    updated_at="",
                    prior_weight=ov.prior_weight,
                    status=ov.status,  # type: ignore[arg-type]
                )

        # Apply Phase 0 co-activation increments to active edges
        for _seq, (already, newly) in co_pairs_by_seq.items():
            pool = sorted(already | newly)
            bumped_edges: set[tuple[str, str, str]] = set()
            for i in range(len(pool)):
                for j in range(i + 1, len(pool)):
                    u, v = pool[i], pool[j]
                    if u not in newly and v not in newly:
                        continue
                    for key, edge in list(edge_map.items()):
                        if edge.status != "active" or key in bumped_edges:
                            continue
                        if (edge.src_id == u and edge.dst_id == v) or (
                            edge.src_id == v and edge.dst_id == u
                        ):
                            edge_map[key] = replace(
                                edge, co_activation_count=edge.co_activation_count + 1
                            )
                            bumped_edges.add(key)

        eff_edges = [
            e
            for e in edge_map.values()
            if e.status == "active"
            and e.src_id in active_existing_ids
            and e.dst_id in active_existing_ids
        ]

        # 4. Effective triggers (DB + Phase 1 update_nodes add_triggers)
        eff_triggers: dict[str, list[Trigger]] = defaultdict(list)
        seen_norm_trigs: dict[str, set[str]] = defaultdict(set)
        for tr in l1_snap.triggers:
            if tr.node_id in active_existing_ids:
                eff_triggers[tr.node_id].append(tr)
                seen_norm_trigs[tr.node_id].add(tr.normalized_phrase)
        for upd_op in phase1_res.allowed_update_nodes:
            nid = str(upd_op["node_id"])
            if nid not in active_existing_ids:
                continue
            for raw_p in upd_op.get("add_triggers", []):
                norm_p = self._analyzer.normalize_phrase(raw_p)
                if norm_p and norm_p not in seen_norm_trigs[nid]:
                    seen_norm_trigs[nid].add(norm_p)
                    eff_triggers[nid].append(
                        Trigger(
                            node_id=nid,
                            raw_phrase=raw_p,
                            normalized_phrase=norm_p,
                            lemmatized_phrase=self._analyzer.lemmatize_phrase(raw_p),
                        )
                    )

        distinct_pairs = [
            (dp.node_a, dp.node_b) for dp in l1_snap.distinct_pairs
        ] + list(shadow.added_distinct_pairs)
        open_conflict_pairs = [
            (c.node_a_id, c.node_b_id)
            for c in l1_snap.conflicts
            if c.status == "open"
            and c.node_b_id is not None
            and c.conflict_type in ("blocked_by_trust", "ambiguous_merge")
        ] + [
            (c.node_a_id, c.node_b_id)
            for c in phase1_res.conflicts
            if c.node_b_id is not None
            and c.conflict_type in ("blocked_by_trust", "ambiguous_merge")
        ]

        return eff_nodes, eff_edges, eff_triggers, distinct_pairs, open_conflict_pairs

    def _run_phase2(
        self,
        *,
        l1_snap: L1SnapshotState,
        phase0_res: ValidatedPhase0Result,
        phase1_res: ValidatedPhase1Result,
        base_shadow: ShadowState,
        validator: Tier2Validator,
        dropped_ops: list[dict[str, Any]],
        retry_log: list[dict[str, Any]] | None = None,
    ) -> tuple[ValidatedPhase2Result, ShadowState, int]:
        """Execute Phase 2 (Resolve) with 2-channel dedup queue fast-path and <= max_phase_retries."""
        (
            eff_nodes,
            eff_edges,
            eff_triggers,
            distinct_pairs,
            open_conflict_pairs,
        ) = self._build_effective_dedup_snapshot(
            l1_snap=l1_snap,
            phase0_res=phase0_res,
            phase1_res=phase1_res,
            shadow=base_shadow,
        )

        candidates = generate_dedup_candidates(
            eff_nodes,
            eff_edges,
            eff_triggers,
            distinct_pairs=distinct_pairs,
            open_conflict_pairs=open_conflict_pairs,
            analyzer=self._analyzer,
            cfg=self._config.forgetting,
        )
        # Fast-path: 0 LLM calls when dedup queue is empty!
        if not candidates:
            return (
                ValidatedPhase2Result(
                    errors=(),
                    allowed_distinct_marks=(),
                    allowed_merges=(),
                    conflicts=(),
                ),
                base_shadow,
                0,
            )

        node_by_id = {n.node_id: n for n in eff_nodes}
        edges_by_node: dict[str, list[str]] = defaultdict(list)
        for e in eff_edges:
            edges_by_node[e.src_id].append(f"->{e.relation_type}->{e.dst_id}")
            edges_by_node[e.dst_id].append(f"<-{e.relation_type}<-{e.src_id}")

        def _node_card(nid: str) -> dict[str, Any]:
            n = node_by_id[nid]
            return {
                "node_id": n.node_id,
                "node_type": n.node_type,
                "trust_tier": n.trust_tier,
                "l0_status": n.l0_status,
                "title": n.title,
                "n1_full": n.n1_full,
                "rationale": n.rationale,
                "triggers": [t.raw_phrase for t in eff_triggers.get(nid, ())],
                "edges": edges_by_node.get(nid, [])[:10],
            }

        pair_cards = [
            {
                "pair_score": c.pair_score,
                "w_dup_a": c.w_dup_a,
                "lemma_jaccard_b": c.lemma_jaccard_b,
                "matched_rare_triggers": list(c.matched_rare_triggers),
                "node_a": _node_card(c.node_a_id),
                "node_b": _node_card(c.node_b_id),
            }
            for c in candidates
        ]
        allowed_pairs = [(c.node_a_id, c.node_b_id) for c in candidates]

        base_messages = build_phase2_messages(
            pair_cards=pair_cards,
            include_schema_in_prompt=self._include_schema_in_prompt,
        )
        messages = [dict(m) for m in base_messages]
        max_retries = self._config.sleep.max_phase_retries
        max_ctx_tok = self._config.sleep.max_retry_context_tokens
        esc_temps = self._effective_escalation_temps()
        retries_used = 0
        last_res: ValidatedPhase2Result | None = None
        last_shadow = _clone_shadow(base_shadow)
        last_payload: dict[str, Any] | None = None
        last_dict_payload: dict[str, Any] | None = None
        last_raw_text: str | None = None
        last_was_context_overflow = False
        last_was_trunc = False
        prev_sig: tuple[tuple[str, int, str, str], ...] | None = None

        def _invoke_p2(
            cur_msgs: list[dict[str, Any]], *, temp: float | None
        ) -> tuple[ValidatedPhase2Result, ShadowState, dict[str, Any] | None, str | None, bool, bool]:
            trial_shadow = _clone_shadow(base_shadow)
            try:
                resp = self._call_chat_structured(
                    cur_msgs,
                    SLEEP_PHASE2_SCHEMA_NAME,
                    SLEEP_PHASE2_SCHEMA,
                    temperature=temp,
                )
                v_res = validator.validate_phase2_resolve(
                    resp.data,
                    trial_shadow,
                    allowed_structural_merge_pairs=allowed_pairs,
                )
                trunc = resp.finish_reason == "length"
                return (
                    v_res,
                    trial_shadow,
                    resp.data,
                    None if trunc else resp.raw_text,
                    False,
                    trunc,
                )
            except LLMStructuredOutputError as exc:
                trunc = exc.is_truncated or exc.is_empty
                code = "OUTPUT_TRUNCATED_OR_EMPTY" if trunc else "INVALID_JSON"
                return (
                    ValidatedPhase2Result(
                        errors=(
                            ValidationErrorDetail("phase2", 0, "json", code, str(exc)),
                        ),
                        allowed_distinct_marks=(),
                        allowed_merges=(),
                        conflicts=(),
                    ),
                    trial_shadow,
                    None,
                    None,
                    False,
                    trunc,
                )
            except LLMTransportError as exc:
                if not _is_context_overflow_transport_error(exc):
                    raise
                return (
                    ValidatedPhase2Result(
                        errors=(
                            ValidationErrorDetail(
                                "phase2", 0, "context", "CONTEXT_OVERFLOW", str(exc)
                            ),
                        ),
                        allowed_distinct_marks=(),
                        allowed_merges=(),
                        conflicts=(),
                    ),
                    trial_shadow,
                    None,
                    None,
                    True,
                    True,
                )

        def _log_p2_errors(
            errs: Sequence[ValidationErrorDetail],
            attempt_num: int,
            *,
            escalated: bool = False,
            temp: float | None = None,
        ) -> None:
            if retry_log is None:
                return
            for err in errs:
                entry: dict[str, Any] = {
                    "phase": "phase2",
                    "attempt": attempt_num,
                    "op_type": err.op_type,
                    "op_index": err.op_index,
                    "field": err.field,
                    "error_code": err.error_code,
                    "hint": err.hint,
                }
                if escalated:
                    entry["escalated"] = True
                    entry["temperature"] = temp
                retry_log.append(entry)

        # 1. Normal base-temperature attempts (0.0 by default)
        for attempt in range(max_retries):
            res, trial_shadow, payload, raw_text, is_overflow, is_trunc = _invoke_p2(
                messages, temp=None
            )
            last_res = res
            last_shadow = trial_shadow
            last_payload = payload
            if isinstance(payload, dict):
                last_dict_payload = payload
            last_raw_text = raw_text
            last_was_context_overflow = is_overflow
            last_was_trunc = is_trunc

            if not res.has_retry_errors:
                return res, trial_shadow, retries_used

            if is_overflow:
                _log_p2_errors(res.errors, attempt + 1)
                break

            cur_sig = _error_signature(res.errors)
            repeated_sig = prev_sig is not None and cur_sig == prev_sig
            prev_sig = cur_sig
            if repeated_sig and esc_temps:
                _log_p2_errors(res.errors, attempt + 1)
                break

            if attempt + 1 < max_retries:
                retries_used += 1
                _log_p2_errors(res.errors, attempt + 1)
                messages = _build_retry_messages(
                    base_messages=base_messages,
                    phase="phase2",
                    last_payload=last_payload,
                    last_raw_text=last_raw_text,
                    errors=res.errors,
                    max_retry_context_tokens=max_ctx_tok,
                    is_trunc_or_empty=is_trunc,
                )

        # 2. Stuck-case temperature escalation
        assert last_res is not None
        if last_res.has_retry_errors and esc_temps and not last_was_context_overflow:
            for esc_idx, esc_temp in enumerate(esc_temps, start=1):
                retries_used += 1
                esc_messages = _build_retry_messages(
                    base_messages=base_messages,
                    phase="phase2",
                    last_payload=last_payload,
                    last_raw_text=last_raw_text,
                    errors=last_res.errors,
                    max_retry_context_tokens=max_ctx_tok,
                    is_trunc_or_empty=last_was_trunc,
                )
                res, trial_shadow, payload, raw_text, is_overflow, is_trunc = _invoke_p2(
                    esc_messages, temp=esc_temp
                )
                last_res = res
                last_shadow = trial_shadow
                last_payload = payload
                if isinstance(payload, dict):
                    last_dict_payload = payload
                last_raw_text = raw_text
                last_was_context_overflow = is_overflow
                last_was_trunc = is_trunc
                if not res.has_retry_errors:
                    return res, trial_shadow, retries_used
                _log_p2_errors(
                    res.errors,
                    max_retries + esc_idx,
                    escalated=True,
                    temp=esc_temp,
                )
                if is_overflow:
                    break

        if (
            self._config.sleep.drop_invalid_ops_after_max_retries
            and isinstance(last_dict_payload, dict)
        ):
            filtered = copy.deepcopy(last_dict_payload)
            for k in ("distinct_marks", "merges"):
                if not isinstance(filtered.get(k), list):
                    filtered[k] = []

            for _pass in range(8):
                clean_shadow = _clone_shadow(base_shadow)
                cur_res = validator.validate_phase2_resolve(
                    filtered,
                    clean_shadow,
                    allowed_structural_merge_pairs=allowed_pairs,
                )
                if not cur_res.has_retry_errors:
                    return cur_res, clean_shadow, retries_used
                bad_dm: set[int] = set()
                bad_m: set[int] = set()
                for err in cur_res.errors:
                    if err.op_type == "mark_distinct":
                        bad_dm.add(err.op_index)
                    elif err.op_type == "merge_nodes":
                        bad_m.add(err.op_index)
                if not bad_dm and not bad_m:
                    break
                if bad_dm:
                    kept_dm = []
                    for i, item in enumerate(filtered["distinct_marks"]):
                        if i in bad_dm:
                            dropped_ops.append(
                                {
                                    "phase": "phase2",
                                    "array": "distinct_marks",
                                    "reason": "REJECT_RETRY_DROPPED",
                                    "op": item,
                                }
                            )
                        else:
                            kept_dm.append(item)
                    filtered["distinct_marks"] = kept_dm
                if bad_m:
                    kept_m = []
                    for i, item in enumerate(filtered["merges"]):
                        if i in bad_m:
                            dropped_ops.append(
                                {
                                    "phase": "phase2",
                                    "array": "merges",
                                    "reason": "REJECT_RETRY_DROPPED",
                                    "op": item,
                                }
                            )
                        else:
                            kept_m.append(item)
                    filtered["merges"] = kept_m

            final_shadow = _clone_shadow(base_shadow)
            final_res = validator.validate_phase2_resolve(
                filtered,
                final_shadow,
                allowed_structural_merge_pairs=allowed_pairs,
            )
            return final_res, final_shadow, retries_used

        return last_res, last_shadow, retries_used

    def _collect_nodes_to_compress(
        self,
        *,
        l1_snap: L1SnapshotState,
        phase1_res: ValidatedPhase1Result,
        phase2_res: ValidatedPhase2Result,
        shadow: ShadowState,
        recompress_all_non_l0: bool,
    ) -> list[dict[str, Any]]:
        """Collect all nodes needing Phase 3 Star Compression (§6.2)."""
        items: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        # 1. All non-quarantined drafts from Phase 1
        for op in phase1_res.allowed_add_nodes:
            did = str(op["draft_id"])
            if did in shadow.quarantined_drafts or did in seen_ids:
                continue
            seen_ids.add(did)
            items.append(
                {
                    "node_id": did,
                    "node_type": op["node_type"],
                    "title": op["title"],
                    "n1_full": op["n1_full"],
                    "rationale": op.get("rationale"),
                }
            )

        # 2. Existing active nodes whose n1_full or rationale changed in Phase 1 or Phase 2
        changed_existing_ids: list[str] = []
        for op in phase1_res.allowed_update_nodes:
            if op.get("n1_full") is not None or op.get("rationale") is not None:
                changed_existing_ids.append(str(op["node_id"]))
        for m_op in phase2_res.allowed_merges:
            if not m_op.get("texts_frozen", False) and (
                m_op.get("merged_n1_full") is not None
                or m_op.get("merged_rationale") is not None
            ):
                changed_existing_ids.append(str(m_op["keep_id"]))

        db_nodes = {n.node_id: n for n in l1_snap.nodes}
        for nid in changed_existing_ids:
            if (
                nid in seen_ids
                or nid in shadow.archived_nodes
                or nid in shadow.merged_drops
            ):
                continue
            eff = shadow.updated_nodes.get(nid)
            if eff is not None:
                seen_ids.add(nid)
                items.append(
                    {
                        "node_id": nid,
                        "node_type": eff.node_type,
                        "title": eff.title,
                        "n1_full": eff.n1_full,
                        "rationale": eff.rationale,
                    }
                )
            elif nid in db_nodes and db_nodes[nid].status == "active":
                n = db_nodes[nid]
                seen_ids.add(nid)
                items.append(
                    {
                        "node_id": nid,
                        "node_type": n.node_type,
                        "title": n.title,
                        "n1_full": n.n1_full,
                        "rationale": n.rationale,
                    }
                )

        # 3. --recompress: all remaining active non-L0-pinned nodes (L0 pinned ALWAYS skipped!)
        if recompress_all_non_l0:
            for node in sorted(l1_snap.nodes, key=lambda x: x.node_id):
                nid = node.node_id
                if (
                    node.status != "active"
                    or node.l0_status == "pinned"
                    or nid in seen_ids
                    or nid in shadow.archived_nodes
                    or nid in shadow.merged_drops
                ):
                    continue
                eff = shadow.updated_nodes.get(nid)
                seen_ids.add(nid)
                items.append(
                    {
                        "node_id": nid,
                        "node_type": eff.node_type if eff is not None else node.node_type,
                        "title": eff.title if eff is not None else node.title,
                        "n1_full": eff.n1_full if eff is not None else node.n1_full,
                        "rationale": eff.rationale if eff is not None else node.rationale,
                    }
                )

        return items

    def _run_phase3(
        self,
        *,
        nodes_to_compress: Sequence[Mapping[str, Any]],
        compression_cfg: CompressionConfig,
        validator: Tier2Validator,
        retry_log: list[dict[str, Any]] | None = None,
    ) -> tuple[ValidatedPhase3Result, int]:
        """Execute Phase 3 (Star Compress) with split retries, escalation, and per-node fallback."""
        if not nodes_to_compress:
            return ValidatedPhase3Result(errors=(), compressed_by_id={}), 0

        expected_ids = [str(item["node_id"]) for item in nodes_to_compress]
        expected_set = set(expected_ids)
        item_by_id = {str(item["node_id"]): item for item in nodes_to_compress}
        base_messages = build_phase3_messages(
            nodes_to_compress=nodes_to_compress,
            compression_cfg=compression_cfg,
            include_schema_in_prompt=self._include_schema_in_prompt,
        )
        messages = [dict(m) for m in base_messages]
        max_retries = self._config.sleep.max_phase_retries
        max_ctx_tok = self._config.sleep.max_retry_context_tokens
        esc_temps = self._effective_escalation_temps()
        retries_used = 0
        last_res: ValidatedPhase3Result | None = None
        last_payload: dict[str, Any] | None = None
        last_raw_text: str | None = None
        last_was_context_overflow = False
        last_was_trunc = False
        prev_sig: tuple[tuple[str, int, str, str], ...] | None = None
        valid_raw_by_id: dict[str, dict[str, Any]] = {}

        def _invoke_p3(
            cur_msgs: list[dict[str, Any]],
            *,
            target_ids: Sequence[str],
            temp: float | None,
        ) -> tuple[ValidatedPhase3Result, dict[str, Any] | None, str | None, bool, bool]:
            try:
                resp = self._call_chat_structured(
                    cur_msgs,
                    SLEEP_PHASE3_SCHEMA_NAME,
                    SLEEP_PHASE3_SCHEMA,
                    temperature=temp,
                )
                v_res = validator.validate_phase3_compress(
                    resp.data,
                    expected_ids=target_ids,
                    compression_cfg=compression_cfg,
                )
                trunc = resp.finish_reason == "length"
                return (
                    v_res,
                    resp.data,
                    None if trunc else resp.raw_text,
                    False,
                    trunc,
                )
            except LLMStructuredOutputError as exc:
                trunc = exc.is_truncated or exc.is_empty
                code = "OUTPUT_TRUNCATED_OR_EMPTY" if trunc else "INVALID_JSON"
                return (
                    ValidatedPhase3Result(
                        errors=(
                            ValidationErrorDetail(
                                "recompress_node", 0, "json", code, str(exc)
                            ),
                        ),
                        compressed_by_id={},
                    ),
                    None,
                    None,
                    False,
                    trunc,
                )
            except LLMTransportError as exc:
                if not _is_context_overflow_transport_error(exc):
                    raise
                return (
                    ValidatedPhase3Result(
                        errors=(
                            ValidationErrorDetail(
                                "recompress_node",
                                0,
                                "context",
                                "CONTEXT_OVERFLOW",
                                str(exc),
                            ),
                        ),
                        compressed_by_id={},
                    ),
                    None,
                    None,
                    True,
                    True,
                )

        def _log_p3_errors(
            errs: Sequence[ValidationErrorDetail],
            attempt_num: int,
            *,
            escalated: bool = False,
            temp: float | None = None,
            fallback_node_id: str | None = None,
        ) -> None:
            if retry_log is None:
                return
            for err in errs:
                entry: dict[str, Any] = {
                    "phase": "phase3",
                    "attempt": attempt_num,
                    "op_type": err.op_type,
                    "op_index": err.op_index,
                    "field": err.field,
                    "error_code": err.error_code,
                    "hint": err.hint,
                }
                if escalated:
                    entry["escalated"] = True
                    entry["temperature"] = temp
                if fallback_node_id is not None:
                    entry["fallback_node_id"] = fallback_node_id
                retry_log.append(entry)

        # 1. Normal base-temperature attempts (0.0 by default)
        for attempt in range(max_retries):
            res, payload, raw_text, is_overflow, is_trunc = _invoke_p3(
                messages, target_ids=expected_ids, temp=None
            )
            last_res = res
            last_payload = payload
            last_raw_text = raw_text
            last_was_context_overflow = is_overflow
            last_was_trunc = is_trunc
            if isinstance(payload, dict):
                _collect_valid_phase3_items(
                    payload,
                    expected_set=expected_set,
                    compression_cfg=compression_cfg,
                    validator=validator,
                    valid_raw_by_id=valid_raw_by_id,
                )

            if not res.has_retry_errors:
                return res, retries_used

            if is_overflow:
                _log_p3_errors(res.errors, attempt + 1)
                break

            cur_sig = _error_signature(res.errors)
            repeated_sig = prev_sig is not None and cur_sig == prev_sig
            prev_sig = cur_sig
            if repeated_sig and esc_temps:
                _log_p3_errors(res.errors, attempt + 1)
                break

            if attempt + 1 < max_retries:
                retries_used += 1
                _log_p3_errors(res.errors, attempt + 1)
                messages = _build_retry_messages(
                    base_messages=base_messages,
                    phase="phase3",
                    last_payload=last_payload,
                    last_raw_text=last_raw_text,
                    errors=res.errors,
                    max_retry_context_tokens=max_ctx_tok,
                    is_trunc_or_empty=is_trunc,
                )

        # 2. Stuck-case temperature escalation on full batch (skipped on context overflow)
        assert last_res is not None
        if last_res.has_retry_errors and esc_temps and not last_was_context_overflow:
            for esc_idx, esc_temp in enumerate(esc_temps, start=1):
                retries_used += 1
                esc_messages = _build_retry_messages(
                    base_messages=base_messages,
                    phase="phase3",
                    last_payload=last_payload,
                    last_raw_text=last_raw_text,
                    errors=last_res.errors,
                    max_retry_context_tokens=max_ctx_tok,
                    is_trunc_or_empty=last_was_trunc,
                )
                res, payload, raw_text, is_overflow, is_trunc = _invoke_p3(
                    esc_messages, target_ids=expected_ids, temp=esc_temp
                )
                last_res = res
                last_payload = payload
                last_raw_text = raw_text
                last_was_context_overflow = is_overflow
                last_was_trunc = is_trunc
                if isinstance(payload, dict):
                    _collect_valid_phase3_items(
                        payload,
                        expected_set=expected_set,
                        compression_cfg=compression_cfg,
                        validator=validator,
                        valid_raw_by_id=valid_raw_by_id,
                    )
                if not res.has_retry_errors:
                    return res, retries_used
                _log_p3_errors(
                    res.errors,
                    max_retries + esc_idx,
                    escalated=True,
                    temp=esc_temp,
                )
                if is_overflow:
                    break

        # 3. Per-node fallback for missing/invalid node_ids (only when retries enabled & >=2 nodes)
        if last_res.has_retry_errors and max_retries > 1 and len(expected_ids) >= 2:
            missing_ids = [nid for nid in expected_ids if nid not in valid_raw_by_id]
            single_temps: list[float | None] = [None]
            if esc_temps:
                single_temps.append(esc_temps[0])

            for nid in missing_ids:
                single_base = build_phase3_messages(
                    nodes_to_compress=[item_by_id[nid]],
                    compression_cfg=compression_cfg,
                    include_schema_in_prompt=self._include_schema_in_prompt,
                )
                s_msgs = [dict(m) for m in single_base]
                for s_idx, s_temp in enumerate(single_temps):
                    retries_used += 1
                    s_res, s_payload, s_raw, s_over, s_trunc = _invoke_p3(
                        s_msgs, target_ids=[nid], temp=s_temp
                    )
                    if not s_res.has_retry_errors and isinstance(s_payload, dict):
                        _collect_valid_phase3_items(
                            s_payload,
                            expected_set={nid},
                            compression_cfg=compression_cfg,
                            validator=validator,
                            valid_raw_by_id=valid_raw_by_id,
                        )
                        if nid in valid_raw_by_id:
                            break
                    _log_p3_errors(
                        s_res.errors,
                        s_idx + 1,
                        escalated=(s_temp is not None),
                        temp=s_temp,
                        fallback_node_id=nid,
                    )
                    if s_over:
                        break
                    if s_idx + 1 < len(single_temps):
                        s_msgs = _build_retry_messages(
                            base_messages=single_base,
                            phase="phase3",
                            last_payload=s_payload,
                            last_raw_text=s_raw,
                            errors=s_res.errors,
                            max_retry_context_tokens=max_ctx_tok,
                            is_trunc_or_empty=s_trunc,
                        )

            combined_payload = {
                "compressed_nodes": [
                    valid_raw_by_id[nid] for nid in expected_ids if nid in valid_raw_by_id
                ]
            }
            assembled = validator.validate_phase3_compress(
                combined_payload,
                expected_ids=expected_ids,
                compression_cfg=compression_cfg,
            )
            return assembled, retries_used

        return last_res, retries_used

    def _ensure_pre_sleep_snapshot(self) -> str:
        """Lazy pre-sleep manual checkpoint (§6.1 п. 2, Variant 1A)."""
        live_l1 = self._storage.export_l1_snapshot()
        if self._snapshots.has_uncommitted_diff(live_l1):
            cp = self._snapshots.save(
                "manual-checkpoint-before-sleep",
                {
                    "snapshot_kind": "manual_checkpoint",
                    "sleep_run_id": None,
                    "event_seq": self._storage.get_event_seq(),
                },
                live_l1,
            )
            if cp.ref:
                return cp.ref
        return self._snapshots.get_head_ref()

    def _emit_progress(
        self,
        callback: Callable[[dict[str, Any]], None] | None,
        payload: dict[str, Any],
    ) -> None:
        if callback is None:
            return
        try:
            callback(payload)
        except Exception:
            # Progress telemetry must never abort or corrupt an atomic sleep commit.
            return

    def _execute_single_batch(
        self,
        *,
        batch_events: Sequence[Event],
        compression_cfg: CompressionConfig,
        run_forgetting: bool,
        recompress_all_non_l0: bool,
        series_created_node_ids: set[str],
        series_l1_changed_before: bool,
        phase_progress_fn: Callable[[str], None] | None = None,
        can_bisect: bool = False,
    ) -> tuple[SleepReport, bool]:
        """Execute Phases 0-4 for a single atomic sleep_run.

        Returns `(sleep_report, l1_changed)`. Raises `_PhaseValidationExhaustedError`
        when a phase fails after max retries under strict atomicity.
        """
        t_start = time.perf_counter()
        phase_timings_ms: dict[str, float] = {}
        phase_retries: dict[str, int] = {}
        phase_retry_errors: list[dict[str, Any]] = []
        dropped_ops: list[dict[str, Any]] = []
        warnings: list[str] = []

        pre_snapshot_ref = self._ensure_pre_sleep_snapshot()
        pre_sleep_cycle_count = self._storage.get_sleep_cycle_count()
        batch_event_ids = [ev.id for ev in batch_events]
        batch_tokens = sum(estimate_tokens(ev.content) for ev in batch_events)

        run = self._storage.create_sleep_run(
            pre_snapshot_ref=pre_snapshot_ref,
            report_payload={
                "l1_committed": False,
                "batch_event_ids": batch_event_ids,
                "pre_sleep_cycle_count": pre_sleep_cycle_count,
                "events_processed_tokens": batch_tokens,
            },
        )

        def _fail_run(
            phase_name: str, err_msg: str, retry_errors: Sequence[ValidationErrorDetail] = ()
        ) -> SleepReport:
            self._storage.finalize_sleep_run(
                run.sleep_run_id,
                status="failed",
                error_message=err_msg,
                report_patch={
                    "failed_phase": phase_name,
                    "phase_retries": phase_retries,
                    "phase_retry_errors": phase_retry_errors,
                    "phase_timings_ms": phase_timings_ms,
                    "retry_errors": [
                        {
                            "op_type": e.op_type,
                            "op_index": e.op_index,
                            "field": e.field,
                            "error_code": e.error_code,
                            "hint": e.hint,
                        }
                        for e in retry_errors
                    ],
                },
            )
            return SleepReport(
                sleep_run_id=run.sleep_run_id,
                status="failed",
                events_processed_count=0,
                events_processed_tokens=0,
                ops_applied_count=0,
                ops_rejected_count=len(retry_errors) + len(dropped_ops),
                pre_snapshot_ref=pre_snapshot_ref,
                post_snapshot_ref=None,
                warnings=tuple(warnings),
                error_message=err_msg,
                phase_retries=dict(phase_retries),
                dropped_ops=tuple(dropped_ops),
                forgetting_ran=False,
            )

        l1_snap = self._storage.export_l1_snapshot()
        s_now = self._storage.get_event_seq()
        validator, _db_events = self._build_validator_context(
            l1_snap, batch_events, s_now
        )

        try:
            # --- Phase 0: RecordUsed ---
            if phase_progress_fn is not None:
                phase_progress_fn("P0")
            t0 = time.perf_counter()
            if batch_events:
                phase0_res, r0 = self._run_phase0(
                    batch_events=batch_events,
                    l1_snap=l1_snap,
                    validator=validator,
                    dropped_ops=dropped_ops,
                    retry_log=phase_retry_errors,
                    can_bisect=can_bisect,
                )
            else:
                phase0_res, r0 = ValidatedPhase0Result(errors=(), allowed_items=()), 0
            phase_retries["phase0"] = r0
            phase_timings_ms["phase0"] = round((time.perf_counter() - t0) * 1000.0, 2)
            if phase0_res.has_retry_errors:
                err_msg = f"phase0_validation_failed: {phase0_res.errors[0].error_code}"
                rep = _fail_run("phase0", err_msg, phase0_res.errors)
                raise _PhaseValidationExhaustedError("phase0", err_msg, rep)

            # --- Phase 1: Extract ---
            if phase_progress_fn is not None:
                phase_progress_fn("P1")
            t0 = time.perf_counter()
            if batch_events:
                phase1_res, shadow_after_p1, r1 = self._run_phase1(
                    batch_events=batch_events,
                    l1_snap=l1_snap,
                    validator=validator,
                    dropped_ops=dropped_ops,
                    retry_log=phase_retry_errors,
                    can_bisect=can_bisect,
                )
            else:
                phase1_res = ValidatedPhase1Result(
                    errors=(),
                    allowed_add_nodes=(),
                    allowed_update_nodes=(),
                    allowed_supersede_nodes=(),
                    allowed_reconsider_rejected=(),
                    allowed_add_edges=(),
                    allowed_deprecate_edges=(),
                    allowed_archive_nodes=(),
                    allowed_propose_l0=(),
                    conflicts=(),
                    dropped_cross_quarantine_edges=(),
                )
                shadow_after_p1 = ShadowState()
                r1 = 0
            phase_retries["phase1"] = r1
            phase_timings_ms["phase1"] = round((time.perf_counter() - t0) * 1000.0, 2)
            if phase1_res.has_retry_errors:
                err_msg = f"phase1_validation_failed: {phase1_res.errors[0].error_code}"
                rep = _fail_run("phase1", err_msg, phase1_res.errors)
                raise _PhaseValidationExhaustedError("phase1", err_msg, rep)

            # --- Phase 2: Resolve ---
            if phase_progress_fn is not None:
                phase_progress_fn("P2")
            t0 = time.perf_counter()
            if batch_events:
                phase2_res, shadow_after_p2, r2 = self._run_phase2(
                    l1_snap=l1_snap,
                    phase0_res=phase0_res,
                    phase1_res=phase1_res,
                    base_shadow=shadow_after_p1,
                    validator=validator,
                    dropped_ops=dropped_ops,
                    retry_log=phase_retry_errors,
                )
            else:
                phase2_res = ValidatedPhase2Result(
                    errors=(),
                    allowed_distinct_marks=(),
                    allowed_merges=(),
                    conflicts=(),
                )
                shadow_after_p2 = shadow_after_p1
                r2 = 0
            phase_retries["phase2"] = r2
            phase_timings_ms["phase2"] = round((time.perf_counter() - t0) * 1000.0, 2)
            if phase2_res.has_retry_errors:
                err_msg = f"phase2_validation_failed: {phase2_res.errors[0].error_code}"
                rep = _fail_run("phase2", err_msg, phase2_res.errors)
                raise _PhaseValidationExhaustedError("phase2", err_msg, rep)

            # --- Phase 3: Star Compress ---
            if phase_progress_fn is not None:
                phase_progress_fn("P3")
            t0 = time.perf_counter()
            nodes_to_compress = self._collect_nodes_to_compress(
                l1_snap=l1_snap,
                phase1_res=phase1_res,
                phase2_res=phase2_res,
                shadow=shadow_after_p2,
                recompress_all_non_l0=recompress_all_non_l0,
            )
            phase3_res, r3 = self._run_phase3(
                nodes_to_compress=nodes_to_compress,
                compression_cfg=compression_cfg,
                validator=validator,
                retry_log=phase_retry_errors,
            )
            phase_retries["phase3"] = r3
            phase_timings_ms["phase3"] = round((time.perf_counter() - t0) * 1000.0, 2)

            # Prepare final allowed lists (handling opt-in cascade drop on Phase 3 failure!)
            allowed_adds = list(phase1_res.allowed_add_nodes)
            allowed_supersedes = list(phase1_res.allowed_supersede_nodes)
            allowed_reconsiders = list(phase1_res.allowed_reconsider_rejected)
            allowed_add_edges = list(phase1_res.allowed_add_edges)
            allowed_propose_l0 = list(phase1_res.allowed_propose_l0)
            compress_by_id = dict(phase3_res.compressed_by_id)

            if phase3_res.has_retry_errors:
                if not self._config.sleep.drop_invalid_ops_after_max_retries:
                    err_msg = (
                        f"phase3_validation_failed: {phase3_res.errors[0].error_code}"
                    )
                    rep = _fail_run("phase3", err_msg, phase3_res.errors)
                    raise _PhaseValidationExhaustedError("phase3", err_msg, rep)

                # Opt-in drop mode: cascade-drop any uncompressed draft_id (§6.2)
                missing_drafts = {
                    str(op["draft_id"])
                    for op in allowed_adds
                    if str(op["draft_id"]) not in compress_by_id
                }
                for did in sorted(missing_drafts):
                    dropped_ops.append(
                        {
                            "phase": "phase3",
                            "draft_id": did,
                            "reason": "UNCOMPRESSED_DRAFT_CASCADE_DROPPED",
                        }
                    )
                if missing_drafts:
                    allowed_adds = [
                        op for op in allowed_adds if str(op["draft_id"]) not in missing_drafts
                    ]
                    allowed_supersedes = [
                        op
                        for op in allowed_supersedes
                        if str(op["new_node_draft_id"]) not in missing_drafts
                    ]
                    allowed_reconsiders = [
                        op
                        for op in allowed_reconsiders
                        if str(op["new_node_draft_id"]) not in missing_drafts
                    ]
                    allowed_add_edges = [
                        op
                        for op in allowed_add_edges
                        if str(op["src_id"]) not in missing_drafts
                        and str(op["dst_id"]) not in missing_drafts
                    ]
                    allowed_propose_l0 = [
                        op
                        for op in allowed_propose_l0
                        if str(op["node_id"]) not in missing_drafts
                    ]
                    for conf in phase1_res.conflicts:
                        dep_edges = conf.proposed_payload.get("dependent_edges")
                        if isinstance(dep_edges, list):
                            conf.proposed_payload["dependent_edges"] = [
                                e
                                for e in dep_edges
                                if str(e.get("src_id")) not in missing_drafts
                                and str(e.get("dst_id")) not in missing_drafts
                            ]
                # MINOR-1 guard: for existing active nodes whose n1_full/rationale changed
                # in Phase 1 or Phase 2 but failed Phase 3 compression, synthesize deterministic
                # N2/beacon fallback so n1_full and n2_summary/beacon never desync!
                modified_existing_ids: set[str] = set()
                for op in phase1_res.allowed_update_nodes:
                    if op.get("n1_full") is not None or op.get("rationale") is not None:
                        modified_existing_ids.add(str(op["node_id"]))
                for m_op in phase2_res.allowed_merges:
                    if not m_op.get("texts_frozen", False) and (
                        m_op.get("merged_n1_full") is not None
                        or m_op.get("merged_rationale") is not None
                    ):
                        modified_existing_ids.add(str(m_op["keep_id"]))

                compress_items_by_id = {
                    str(item["node_id"]): item for item in nodes_to_compress
                }
                for nid in sorted(modified_existing_ids):
                    if nid in compress_by_id or nid not in compress_items_by_id:
                        continue
                    c_item = compress_items_by_id[nid]
                    compress_by_id[nid] = _deterministic_compress_fallback(
                        title=str(c_item["title"]),
                        n1_full=str(c_item["n1_full"]),
                        rationale=c_item.get("rationale"),
                        node_type=str(c_item["node_type"]),
                        compression_cfg=compression_cfg,
                    )
                    warnings.append(f"phase3_deterministic_fallback_applied:{nid}")
                    dropped_ops.append(
                        {
                            "phase": "phase3",
                            "node_id": nid,
                            "reason": "MODIFIED_NODE_DETERMINISTIC_COMPRESS_FALLBACK",
                        }
                    )

                # Log any non-draft Phase 3 errors as dropped
                for err in phase3_res.errors:
                    dropped_ops.append(
                        {
                            "phase": "phase3",
                            "error_code": err.error_code,
                            "field": err.field,
                            "hint": err.hint,
                        }
                    )
        except _PhaseValidationExhaustedError:
            raise
        except Exception as exc:
            _fail_run("llm_or_pipeline", f"{type(exc).__name__}: {exc}")
            raise

        # --- Phase 4: Atomic SQLite COMMIT (running + l1_committed=true) -> GitSnapshotStore.save ---
        if phase_progress_fn is not None:
            phase_progress_fn("P4")
        t0 = time.perf_counter()
        all_conflicts: list[ConflictCandidate] = [
            *phase1_res.conflicts,
            *phase2_res.conflicts,
        ]
        ops_by_type = {
            "used_in_answer": len(phase0_res.allowed_items),
            "add_nodes": len(allowed_adds),
            "update_nodes": len(phase1_res.allowed_update_nodes),
            "supersede_nodes": len(allowed_supersedes),
            "reconsider_rejected": len(allowed_reconsiders),
            "add_edges": len(allowed_add_edges),
            "deprecate_edges": len(phase1_res.allowed_deprecate_edges),
            "archive_nodes": len(phase1_res.allowed_archive_nodes),
            "propose_l0_candidates": len(allowed_propose_l0),
            "distinct_marks": len(phase2_res.allowed_distinct_marks),
            "merge_nodes": len(phase2_res.allowed_merges),
            "compressed_nodes": len(compress_by_id),
        }

        try:
            commit_res = self._storage.apply_l1_mutations_atomic(
                sleep_run_id=run.sleep_run_id,
                batch_event_ids=batch_event_ids,
                phase0_used_items=phase0_res.allowed_items,
                add_nodes=allowed_adds,
                update_nodes=phase1_res.allowed_update_nodes,
                supersede_nodes=allowed_supersedes,
                reconsider_rejected=allowed_reconsiders,
                add_edges=allowed_add_edges,
                deprecate_edges=phase1_res.allowed_deprecate_edges,
                archive_nodes=phase1_res.allowed_archive_nodes,
                propose_l0_candidates=allowed_propose_l0,
                distinct_marks=phase2_res.allowed_distinct_marks,
                merge_nodes_ops=phase2_res.allowed_merges,
                compress_by_id=compress_by_id,
                conflicts=all_conflicts,
                run_forgetting=run_forgetting,
                forgetting_cfg=self._config.forgetting,
                series_created_node_ids=sorted(series_created_node_ids),
                series_l1_changed_before=series_l1_changed_before,
                ops_rejected_count=len(dropped_ops),
                report_extra={
                    "events_processed_tokens": batch_tokens,
                    "compression_profile": compression_cfg.preset,
                    "ops_applied_by_type": ops_by_type,
                    "dropped_ops": dropped_ops,
                    "phase_retries": phase_retries,
                    "phase_retry_errors": phase_retry_errors,
                    "phase_timings_ms": phase_timings_ms,
                    "dropped_cross_quarantine_edges": list(
                        phase1_res.dropped_cross_quarantine_edges
                    ),
                },
            )
        except StorageError as db_exc:
            try:
                self._storage.finalize_sleep_run(
                    run.sleep_run_id,
                    status="failed",
                    error_message=f"phase4_db_commit_failed: {db_exc}",
                )
            except StorageError:
                pass
            raise

        # Phase 4 Step 2: GitSnapshotStore.save with crash-safe compensating read-only rollback!
        try:
            snap_info = self._snapshots.save(
                f"sleep #{run.sleep_run_id}",
                {
                    "snapshot_kind": "sleep",
                    "sleep_run_id": run.sleep_run_id,
                    "event_seq": self._storage.get_event_seq(),
                    "compression_profile": compression_cfg.preset,
                },
                self._storage.export_l1_snapshot(),
            )
        except Exception as save_exc:
            # Check read-only HEAD:meta.json first in case git commit succeeded right before exception
            head_meta = self._snapshots.read_head_meta()
            if (
                head_meta is not None
                and head_meta[0] != pre_snapshot_ref
                and head_meta[1].get("snapshot_kind") == "sleep"
                and isinstance(head_meta[1].get("sleep_run_id"), int)
                and not isinstance(head_meta[1].get("sleep_run_id"), bool)
                and head_meta[1].get("sleep_run_id") == run.sleep_run_id
            ):
                self._snapshots.reset_index_best_effort()
                duration_min = max(1e-4, (time.perf_counter() - t_start) / 60.0)
                self._storage.finalize_sleep_run(
                    run.sleep_run_id,
                    status="committed",
                    post_snapshot_ref=head_meta[0],
                    report_patch={"duration_minutes": round(duration_min, 4)},
                )
                series_created_node_ids.update(commit_res["created_node_ids"])
                return (
                    SleepReport(
                        sleep_run_id=run.sleep_run_id,
                        status="committed",
                        events_processed_count=int(commit_res["events_marked"]),
                        events_processed_tokens=batch_tokens,
                        ops_applied_count=sum(
                            v for k, v in ops_by_type.items() if k != "compressed_nodes"
                        ),
                        ops_rejected_count=len(dropped_ops),
                        pre_snapshot_ref=pre_snapshot_ref,
                        post_snapshot_ref=head_meta[0],
                        conflicts_added=int(commit_res["conflicts_added"]),
                        archived_u_nodes=tuple(commit_res["archived_u_nodes"]),
                        warnings=tuple(warnings),
                        phase_retries=dict(phase_retries),
                        ops_by_type=dict(ops_by_type),
                        dropped_ops=tuple(dropped_ops),
                        forgetting_ran=run_forgetting,
                    ),
                    bool(commit_res["l1_changed"]),
                )

            # Read-only compensating rollback via `git show <pre_snapshot_ref>:<file>` (NO git commit!)
            prev_state = self._snapshots.read_snapshot(pre_snapshot_ref)
            self._storage.restore_l1_snapshot(
                prev_state,
                forgetting_cfg=self._config.forgetting,
                rolled_back_run_ids=(),
                requeue_events=True,
                batch_requeue_event_ids=batch_event_ids,
                restore_sleep_cycle_count=pre_sleep_cycle_count,
            )
            self._storage.finalize_sleep_run(
                run.sleep_run_id,
                status="failed",
                error_message=f"snapshot_save_failed: {save_exc}",
            )
            self._snapshots.reset_index_best_effort()
            raise

        phase_timings_ms["phase4"] = round((time.perf_counter() - t0) * 1000.0, 2)
        duration_min = max(1e-4, (time.perf_counter() - t_start) / 60.0)
        final_status = "committed" if snap_info.committed else "no_op"
        post_ref = snap_info.ref if snap_info.committed else None

        self._storage.finalize_sleep_run(
            run.sleep_run_id,
            status=final_status,  # type: ignore[arg-type]
            post_snapshot_ref=post_ref,
            report_patch={
                "duration_minutes": round(duration_min, 4),
                "phase_timings_ms": phase_timings_ms,
            },
        )

        series_created_node_ids.update(commit_res["created_node_ids"])
        report = SleepReport(
            sleep_run_id=run.sleep_run_id,
            status=final_status,  # type: ignore[arg-type]
            events_processed_count=int(commit_res["events_marked"]),
            events_processed_tokens=batch_tokens,
            ops_applied_count=sum(
                v for k, v in ops_by_type.items() if k != "compressed_nodes"
            ),
            ops_rejected_count=len(dropped_ops),
            pre_snapshot_ref=pre_snapshot_ref,
            post_snapshot_ref=post_ref,
            conflicts_added=int(commit_res["conflicts_added"]),
            archived_u_nodes=tuple(commit_res["archived_u_nodes"]),
            warnings=tuple(warnings),
            phase_retries=dict(phase_retries),
            ops_by_type=dict(ops_by_type),
            dropped_ops=tuple(dropped_ops),
            forgetting_ran=run_forgetting,
        )
        return report, bool(commit_res["l1_changed"])

    def _run_turns_with_bisect(
        self,
        *,
        logical_turns: list[list[Event]],
        compression_cfg: CompressionConfig,
        is_final_forgetting_batch: bool,
        recompress_on_final: bool,
        series_created_node_ids: set[str],
        series_state: dict[str, Any],
        runs_out: list[SleepReport],
        phase_progress_fn: Callable[[str], None] | None = None,
    ) -> bool:
        """Execute a batch of logical turns, bisecting strictly on Phase 0/1 failures (§6.2)."""
        flat_events = [ev for turn in logical_turns for ev in turn]
        can_bisect_here = (
            len(logical_turns) >= 2
            and self._config.sleep.strict_batch_atomicity
            and not self._config.sleep.drop_invalid_ops_after_max_retries
        )
        try:
            rep, changed = self._execute_single_batch(
                batch_events=flat_events,
                compression_cfg=compression_cfg,
                run_forgetting=is_final_forgetting_batch,
                recompress_all_non_l0=recompress_on_final,
                series_created_node_ids=series_created_node_ids,
                series_l1_changed_before=bool(series_state["l1_changed"]),
                phase_progress_fn=phase_progress_fn,
                can_bisect=can_bisect_here,
            )
            runs_out.append(rep)
            if changed:
                series_state["l1_changed"] = True
            if is_final_forgetting_batch:
                series_state["forgetting_ran"] = True
            return True
        except _PhaseValidationExhaustedError as exc:
            runs_out.append(exc.report)
            can_bisect = (
                exc.phase in ("phase0", "phase1")
                and len(logical_turns) >= 2
                and self._config.sleep.strict_batch_atomicity
                and not self._config.sleep.drop_invalid_ops_after_max_retries
            )
            if not can_bisect:
                return False

            mid = len(logical_turns) // 2
            left_turns = logical_turns[:mid]
            right_turns = logical_turns[mid:]
            ok_left = self._run_turns_with_bisect(
                logical_turns=left_turns,
                compression_cfg=compression_cfg,
                is_final_forgetting_batch=False,
                recompress_on_final=False,
                series_created_node_ids=series_created_node_ids,
                series_state=series_state,
                runs_out=runs_out,
                phase_progress_fn=phase_progress_fn,
            )
            ok_right = self._run_turns_with_bisect(
                logical_turns=right_turns,
                compression_cfg=compression_cfg,
                is_final_forgetting_batch=is_final_forgetting_batch and ok_left,
                recompress_on_final=recompress_on_final and ok_left,
                series_created_node_ids=series_created_node_ids,
                series_state=series_state,
                runs_out=runs_out,
                phase_progress_fn=phase_progress_fn,
            )
            return ok_left and ok_right

    def run_sleep(
        self,
        *,
        max_batches: int | None = None,
        force_forgetting: bool = False,
        forgetting_mode: Literal["auto", "never", "force"] = "auto",
        recompress_preset: str | None = None,
        dry_run: bool = False,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> SleepSeriesReport:
        """Execute offline Archivist consolidation (0-pending fast-path, multi-batch, bisect)."""
        if forgetting_mode not in ("auto", "never", "force"):
            raise ValidationError(
                f"Invalid forgetting_mode {forgetting_mode!r}; allowed: auto, never, force"
            )
        if force_forgetting and forgetting_mode == "never":
            raise ValidationError(
                "Cannot combine force_forgetting=True with forgetting_mode='never'"
            )
        effective_force_forgetting = force_forgetting or (forgetting_mode == "force")
        suppress_forgetting = forgetting_mode == "never"

        effective_max_batches = (
            self._config.sleep.max_batches_per_call
            if max_batches is None
            else max_batches
        )
        if isinstance(effective_max_batches, bool) or effective_max_batches < 1:
            raise ValidationError("max_batches must be a positive integer")

        compression_cfg = self._resolve_compression_config(recompress_preset)

        if dry_run:
            pending = self._storage.get_unprocessed_events()
            turns = group_pending_into_logical_turns(pending)
            batches = pack_logical_turns_into_batches(
                turns,
                max_events=self._config.sleep.batch_max_events,
                max_tokens=self._config.sleep.batch_max_tokens,
            )
            total_tokens = sum(estimate_tokens(ev.content) for ev in pending)
            return SleepSeriesReport(
                runs=(),
                batches_executed=min(len(batches), effective_max_batches),
                pending_remaining=len(pending),
                total_events_processed=0,
                total_events_tokens=total_tokens,
                forgetting_ran=False,
                dry_run=True,
                warnings=(),
            )

        phase_weights: dict[str, float] = {
            "P0": 0.05,
            "P1": 0.22,
            "P2": 0.52,
            "P3": 0.74,
            "P4": 0.90,
        }

        warnings: list[str] = []
        with DataDirLock(
            self._config.data_dir,
            op_name="sleep",
            timeout_sec=self._config.sleep.lock_timeout_sec,
        ):
            self._emit_progress(
                progress_callback,
                {
                    "stage": "preflight",
                    "phase": "preflight",
                    "batch_index": 0,
                    "batches_total": 0,
                    "events_processed": 0,
                    "events_remaining": 0,
                    "percent": 0,
                },
            )
            # 0. Ensure snapshots initialized & run pre-flight crash recovery
            self._snapshots.ensure_initialized()
            rec = recover_interrupted_sleep_runs(
                self._storage,
                self._snapshots,
                forgetting_cfg=self._config.forgetting,
            )
            if rec.had_interrupted_runs:
                warnings.append(
                    f"pre_flight_recovery_handled:{len(rec.actions)}_interrupted_sleep_runs"
                )

            pending = self._storage.get_unprocessed_events()

            # 0-pending cases (§6.1 п. 4)
            if not pending:
                if not effective_force_forgetting and recompress_preset is None:
                    head_ref = self._snapshots.get_head_ref()
                    run = self._storage.create_sleep_run(
                        pre_snapshot_ref=head_ref,
                        report_payload={
                            "l1_committed": False,
                            "batch_event_ids": [],
                            "events_processed_tokens": 0,
                        },
                    )
                    self._storage.finalize_sleep_run(
                        run.sleep_run_id, status="no_op", post_snapshot_ref=None
                    )
                    noop_rep = SleepReport(
                        sleep_run_id=run.sleep_run_id,
                        status="no_op",
                        events_processed_count=0,
                        events_processed_tokens=0,
                        ops_applied_count=0,
                        ops_rejected_count=0,
                        pre_snapshot_ref=head_ref,
                        post_snapshot_ref=None,
                        warnings=tuple(warnings),
                        forgetting_ran=False,
                    )
                    self._emit_progress(
                        progress_callback,
                        {
                            "stage": "completed",
                            "phase": "done",
                            "batch_index": 1,
                            "batches_total": 1,
                            "events_processed": 0,
                            "events_remaining": 0,
                            "percent": 100,
                        },
                    )
                    return SleepSeriesReport(
                        runs=(noop_rep,),
                        batches_executed=1,
                        pending_remaining=0,
                        total_events_processed=0,
                        total_events_tokens=0,
                        forgetting_ran=False,
                        warnings=tuple(warnings),
                    )

                # --recompress and/or --force-forgetting at 0 pending events
                series_created: set[str] = set()

                def _maint_phase(ph: str) -> None:
                    pct = min(99, max(1, round(100.0 * phase_weights.get(ph, 0.5))))
                    self._emit_progress(
                        progress_callback,
                        {
                            "stage": "maintenance",
                            "phase": ph,
                            "batch_index": 1,
                            "batches_total": 1,
                            "events_processed": 0,
                            "events_remaining": 0,
                            "percent": pct,
                        },
                    )

                try:
                    rep, _changed = self._execute_single_batch(
                        batch_events=(),
                        compression_cfg=compression_cfg,
                        run_forgetting=effective_force_forgetting,
                        recompress_all_non_l0=(recompress_preset is not None),
                        series_created_node_ids=series_created,
                        series_l1_changed_before=False,
                        phase_progress_fn=_maint_phase,
                    )
                except _PhaseValidationExhaustedError as exc:
                    rep = exc.report
                self._emit_progress(
                    progress_callback,
                    {
                        "stage": "completed",
                        "phase": "done",
                        "batch_index": 1,
                        "batches_total": 1,
                        "events_processed": 0,
                        "events_remaining": 0,
                        "percent": 100,
                    },
                )
                return SleepSeriesReport(
                    runs=(rep,),
                    batches_executed=1,
                    pending_remaining=0,
                    total_events_processed=0,
                    total_events_tokens=0,
                    forgetting_ran=rep.forgetting_ran,
                    warnings=tuple(warnings),
                )

            # Multi-batch consolidation over pending queue (Variant 2A)
            all_turns = group_pending_into_logical_turns(pending)
            batches = pack_logical_turns_into_batches(
                all_turns,
                max_events=self._config.sleep.batch_max_events,
                max_tokens=self._config.sleep.batch_max_tokens,
            )
            batches_to_run = batches[:effective_max_batches]
            batches_total = len(batches_to_run)
            total_pending_initial = len(pending)
            queue_exhausted_by_plan = len(batches) <= effective_max_batches

            runs_out: list[SleepReport] = []
            series_created_node_ids: set[str] = set()
            series_state: dict[str, Any] = {
                "l1_changed": False,
                "forgetting_ran": False,
            }
            events_processed_so_far = 0

            for b_idx, batch_turns in enumerate(batches_to_run):
                # Cooperative stop strictly BETWEEN atomic batches (never mid-batch!)
                if should_stop is not None and should_stop():
                    warnings.append("stopped_by_user_between_batches")
                    break

                is_last_planned = b_idx == batches_total - 1
                run_forgetting_here = (
                    False
                    if suppress_forgetting
                    else (
                        is_last_planned
                        and (queue_exhausted_by_plan or effective_force_forgetting)
                    )
                )
                recompress_here = is_last_planned and (recompress_preset is not None)

                def _batch_phase(
                    ph: str,
                    *,
                    _b_idx: int = b_idx,
                    _proc_before: int = events_processed_so_far,
                ) -> None:
                    frac = (_b_idx + phase_weights.get(ph, 0.5)) / max(1, batches_total)
                    pct = min(99, max(1, round(100.0 * frac)))
                    self._emit_progress(
                        progress_callback,
                        {
                            "stage": "consolidating",
                            "phase": ph,
                            "batch_index": _b_idx + 1,
                            "batches_total": batches_total,
                            "events_processed": _proc_before,
                            "events_remaining": max(
                                0, total_pending_initial - _proc_before
                            ),
                            "percent": pct,
                        },
                    )

                before_runs_len = len(runs_out)
                ok = self._run_turns_with_bisect(
                    logical_turns=batch_turns,
                    compression_cfg=compression_cfg,
                    is_final_forgetting_batch=run_forgetting_here,
                    recompress_on_final=recompress_here,
                    series_created_node_ids=series_created_node_ids,
                    series_state=series_state,
                    runs_out=runs_out,
                    phase_progress_fn=_batch_phase,
                )
                events_processed_so_far += sum(
                    r.events_processed_count for r in runs_out[before_runs_len:]
                )
                self._emit_progress(
                    progress_callback,
                    {
                        "stage": "batch_done",
                        "phase": "P4",
                        "batch_index": b_idx + 1,
                        "batches_total": batches_total,
                        "events_processed": events_processed_so_far,
                        "events_remaining": max(
                            0, total_pending_initial - events_processed_so_far
                        ),
                        "percent": min(
                            99 if b_idx + 1 < batches_total else 100,
                            round(100.0 * (b_idx + 1) / max(1, batches_total)),
                        ),
                    },
                )
                if not ok:
                    warnings.append(
                        f"batch_{b_idx + 1}_failed_stopping_remaining_batches"
                    )
                    break

            remaining_pending = len(self._storage.get_unprocessed_events())
            total_events = sum(r.events_processed_count for r in runs_out)
            total_tokens = sum(r.events_processed_tokens for r in runs_out)
            return SleepSeriesReport(
                runs=tuple(runs_out),
                batches_executed=len(runs_out),
                pending_remaining=remaining_pending,
                total_events_processed=total_events,
                total_events_tokens=total_tokens,
                forgetting_ran=bool(series_state["forgetting_ran"]),
                warnings=tuple(warnings),
            )
