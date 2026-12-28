"""Online dialogue TurnPipeline with per-turn locking, KV-cache layout, and expand_node.

Implements docs/ARCHITECTURE.md Block 4 (§4.1–§4.6):
- Per-turn exclusive <data_dir>/.lock (released in finally before next REPL input).
- Pre-flight LLM-free crash recovery via `pipelines/recovery.py` BEFORE reading L1 or writing L2.
- Dynamic runtime settings from `kv_state` (`max_history_tokens`, `max_l0_tokens`,
  `total_dynamic_token_budget`, `max_pending_fallback_tokens`, `projection_mode`).
- Strictly read-only L1 retrieval + Zero-Inject Gate + spreading activation +
  `events_fts` pending fallback.
- Prefix/KV-cache-preserving message assembly:
  [Static System + Full L0 N1] -> [Clean History <= 64K] -> [Dynamic Tail].
- Sole MVP tool `expand_node(node_id)` with transparent `merged_into_node_id` redirect
  (cycle & >16-hop guard), anti-echo L2 logging (`sleep_status='skipped'`, NOT in `events_fts`),
  and <= 1 conscious activation per resolved node per turn.
- Saves clean assistant reply (without `<think>`) + immutable `shown_n1_n2_ids` in `metadata_json`.
- Separate directed `transition_count` and symmetric `co_activation_count` (online only
  between pairs where BOTH nodes were consciously activated online).
- Full `ContextStatus` telemetry (fill %, soft L0 budget flag, overflow + `~estimated_sleep_minutes`)
  and `TurnTrace`.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from ai_memory.config import ALLOWED_PROJECTION_MODES, MemoryConfig
from ai_memory.core.locks import DataDirLock
from ai_memory.core.models import (
    ContextStatus,
    Event,
    Node,
    TurnResult,
    TurnTrace,
)
from ai_memory.core.ports import (
    CandidateChannel,
    LLMClient,
    SnapshotStore,
    StoragePort,
    TextAnalyzer,
)
from ai_memory.core.retrieval import (
    ActivationEngine,
    Fts5CandidateChannel,
    ProjectionBuilder,
    ProjectionResult,
    evaluate_channels_and_gate,
    retrieve_pending_fallback,
)
from ai_memory.errors import SnapshotError, ValidationError
from ai_memory.llm.prompts import (
    EXPAND_NODE_TOOL,
    build_dynamic_user_message,
    build_solver_system_prompt,
    estimate_tokens,
)
from ai_memory.pipelines.recovery import recover_interrupted_sleep_runs


def _group_dialogue_turns(events: Sequence[Event]) -> list[list[Event]]:
    """Group clean chronological user/assistant events into logical turns."""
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


def _pack_history_events(
    prior_events: Sequence[Event],
    *,
    max_history_tokens: int,
    max_history_turns: int | None,
) -> tuple[list[Event], int]:
    """Pack newest whole turns within `max_history_tokens` (and optional `max_history_turns`)."""
    turns = _group_dialogue_turns(prior_events)
    if not turns:
        return [], 0

    selected_reversed: list[list[Event]] = []
    tokens_used = 0
    for turn in reversed(turns):
        if max_history_turns is not None and len(selected_reversed) >= max_history_turns:
            break
        turn_tokens = sum(estimate_tokens(ev.content) for ev in turn)
        if tokens_used + turn_tokens > max_history_tokens:
            break
        selected_reversed.append(turn)
        tokens_used += turn_tokens

    packed: list[Event] = []
    for turn in reversed(selected_reversed):
        packed.extend(turn)
    return packed, tokens_used


def _parse_iso_timestamp(ts: str | None) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    normalized = ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(normalized).timestamp()
    except ValueError:
        return None


def _estimate_sleep_minutes(
    storage: StoragePort,
    config: MemoryConfig,
) -> float:
    """Estimate sleep duration from pending tokens and last 5 committed/no_op runs (§4.6 п. 2)."""
    pending_events = storage.get_unprocessed_events()
    pending_tokens = sum(estimate_tokens(ev.content) for ev in pending_events)
    if pending_tokens <= 0:
        return 0.0

    qualifying: list[tuple[int, float]] = []
    for run in storage.list_sleep_runs():
        if run.status not in ("committed", "no_op"):
            continue
        if not run.report_json:
            continue
        try:
            report = json.loads(run.report_json)
        except json.JSONDecodeError:
            continue
        if not isinstance(report, dict):
            continue
        tok = report.get("events_processed_tokens")
        if not isinstance(tok, int) or isinstance(tok, bool) or tok <= 0:
            continue

        dur_min: float | None = None
        raw_dur = report.get("duration_minutes")
        if (
            isinstance(raw_dur, (int, float))
            and not isinstance(raw_dur, bool)
            and float(raw_dur) > 0.0
        ):
            dur_min = float(raw_dur)
        else:
            t_start = _parse_iso_timestamp(run.started_at)
            t_end = _parse_iso_timestamp(run.finished_at)
            if t_start is not None and t_end is not None and t_end > t_start:
                dur_min = (t_end - t_start) / 60.0

        if dur_min is not None and dur_min > 0.0:
            qualifying.append((tok, dur_min))

    recent = qualifying[-5:]
    if recent:
        total_tok = sum(t for t, _ in recent)
        total_min = sum(d for _, d in recent)
        tokens_per_min = total_tok / total_min if total_min > 0.0 else config.sleep.default_tokens_per_minute
    else:
        tokens_per_min = config.sleep.default_tokens_per_minute

    est = pending_tokens / max(1.0, tokens_per_min)
    return max(0.1, round(est, 1))


def _find_cited_shown_ids(text: str, shown_n1_n2_ids: Sequence[str]) -> list[str]:
    """Detect explicit whole-identifier mentions of shown N1/N2 node_ids in final answer."""
    if not text or not shown_n1_n2_ids:
        return []
    cited: list[str] = []
    seen: set[str] = set()
    for nid in shown_n1_n2_ids:
        if not nid or nid in seen:
            continue
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(nid)}(?![A-Za-z0-9_])", text):
            seen.add(nid)
            cited.append(nid)
    return cited


class TurnPipeline:
    """Orchestrates one online user chat turn strictly per Block 4."""

    def __init__(
        self,
        *,
        config: MemoryConfig,
        storage: StoragePort,
        analyzer: TextAnalyzer,
        llm_client: LLMClient,
        snapshots: SnapshotStore | None = None,
        channels: Sequence[CandidateChannel] | None = None,
        base_system_instructions: str | None = None,
    ) -> None:
        self._config = config
        self._storage = storage
        self._analyzer = analyzer
        self._llm = llm_client
        self._snapshots = snapshots
        self._channels: tuple[CandidateChannel, ...] = (
            tuple(channels)
            if channels is not None
            else (Fts5CandidateChannel(storage, analyzer, config.retrieval),)
        )
        self._activation = ActivationEngine(
            storage, config.retrieval, config.forgetting
        )
        self._projector = ProjectionBuilder()
        self._base_instructions = base_system_instructions

    def _resolve_expand_node(
        self,
        requested_node_id: str,
        *,
        warnings: list[str],
    ) -> tuple[Node | None, str | None]:
        """Resolve `requested_node_id`, following `merged_into_node_id` with cycle/hop guard (§4.5 п. 2).

        Returns `(active_node, error_code)`.
        """
        node = self._storage.get_node(requested_node_id)
        if node is None:
            return None, "node_not_found"

        visited: set[str] = {node.node_id}
        hops = 0
        max_hops = self._config.projection.max_merge_redirect_hops

        while node.status == "merged":
            target_id = node.merged_into_node_id
            if not target_id:
                warnings.append(
                    f"expand_node: merged node {node.node_id!r} has empty merged_into_node_id"
                )
                return None, "broken_merge_redirect"
            hops += 1
            if target_id in visited or hops > max_hops:
                warnings.append(
                    f"expand_node: merge redirect cycle or >{max_hops} hops starting from {requested_node_id!r}"
                )
                return None, "merge_redirect_cycle_or_depth_exceeded"
            visited.add(target_id)
            next_node = self._storage.get_node(target_id)
            if next_node is None:
                warnings.append(
                    f"expand_node: merge redirect target {target_id!r} not found (from {requested_node_id!r})"
                )
                return None, "merge_redirect_target_not_found"
            node = next_node

        if node.status != "active":
            return None, f"node_not_active:{node.status}"
        return node, None

    def _execute_expand_node_tool(
        self,
        *,
        raw_arguments_json: str,
        session_id: str,
        event_seq: int,
        tool_call_id: str,
        context_anchors: set[str],
        expanded_resolved_ids: list[str],
        expanded_resolved_set: set[str],
        transition_pairs: list[tuple[str, str]],
        warnings: list[str],
    ) -> str:
        """Execute `expand_node(node_id)` with anti-echo L2 logging (`sleep_status='skipped'`)."""
        req_id: str | None = None
        try:
            args = json.loads(raw_arguments_json) if raw_arguments_json else {}
        except json.JSONDecodeError:
            args = None

        if not isinstance(args, dict):
            payload: dict[str, Any] = {"error": "invalid_tool_arguments_json"}
        else:
            raw_nid = args.get("node_id")
            if not isinstance(raw_nid, str) or not raw_nid.strip():
                payload = {"error": "missing_or_invalid_node_id"}
            else:
                req_id = raw_nid.strip()
                active_node, err_code = self._resolve_expand_node(
                    req_id, warnings=warnings
                )
                if err_code is not None or active_node is None:
                    payload = {
                        "error": err_code or "node_not_found",
                        "requested_node_id": req_id,
                    }
                else:
                    resolved_id = active_node.node_id
                    nwn = self._storage.get_node_with_neighbors(resolved_id)
                    assert nwn is not None
                    nb_map = {n.node_id: n for n in nwn.neighbor_nodes}
                    neighbors_payload: list[dict[str, Any]] = []
                    for e in nwn.outgoing_edges:
                        nb = nb_map.get(e.dst_id)
                        if nb is not None:
                            neighbors_payload.append(
                                {
                                    "node_id": nb.node_id,
                                    "trust_tier": nb.trust_tier,
                                    "node_type": nb.node_type,
                                    "relation_type": e.relation_type,
                                    "direction": "outgoing",
                                    "beacon": nb.beacon,
                                }
                            )
                    for e in nwn.incoming_edges:
                        nb = nb_map.get(e.src_id)
                        if nb is not None:
                            neighbors_payload.append(
                                {
                                    "node_id": nb.node_id,
                                    "trust_tier": nb.trust_tier,
                                    "node_type": nb.node_type,
                                    "relation_type": e.relation_type,
                                    "direction": "incoming",
                                    "beacon": nb.beacon,
                                }
                            )

                    payload = {
                        "node_id": resolved_id,
                        "node_type": active_node.node_type,
                        "title": active_node.title,
                        "trust_tier": active_node.trust_tier,
                        "epistemic_status": active_node.epistemic_status,
                        "n1_full": active_node.n1_full,
                        "rationale": active_node.rationale,
                        "neighbors": neighbors_payload,
                    }
                    if resolved_id != req_id:
                        payload["merged_from"] = req_id
                        payload["resolved_node_id"] = resolved_id

                    # Record directed transitions from current context anchors -> resolved_id
                    for anchor_id in sorted(context_anchors):
                        if anchor_id != resolved_id:
                            transition_pairs.append((anchor_id, resolved_id))
                    context_anchors.add(resolved_id)

                    if resolved_id not in expanded_resolved_set:
                        expanded_resolved_set.add(resolved_id)
                        expanded_resolved_ids.append(resolved_id)

        result_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        # Anti-echo L2 logging: event_seq=S_now (no seq increment), sleep_status='skipped', NOT in events_fts!
        self._storage.append_event(
            session_id=session_id,
            role="tool",
            content=result_json,
            source="cli_chat",
            event_seq=event_seq,
            increment_seq=False,
            sleep_status="skipped",
            tool_name="expand_node",
            tool_call_id=tool_call_id,
            metadata={
                "requested_node_id": req_id,
                "resolved_node_id": payload.get("node_id"),
            },
        )
        return result_json

    def run_turn(
        self,
        *,
        session_id: str,
        user_text: str,
        no_memory: bool = False,
        projection_mode_override: str | None = None,
    ) -> TurnResult:
        """Execute one complete online turn under per-turn <data_dir>/.lock."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValidationError("session_id must be a non-empty string")
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValidationError("user_text must be a non-empty string")
        if (
            projection_mode_override is not None
            and projection_mode_override not in ALLOWED_PROJECTION_MODES
        ):
            raise ValidationError(
                f"Invalid projection_mode_override {projection_mode_override!r}; "
                f"allowed: {sorted(ALLOWED_PROJECTION_MODES)}"
            )

        t_turn_start = time.perf_counter()
        timings_ms: dict[str, float] = {}
        warnings: list[str] = []

        with DataDirLock(
            self._config.data_dir,
            op_name="chat_turn",
            timeout_sec=self._config.sleep.lock_timeout_sec,
        ):
            # 0. Pre-flight crash recovery strictly BEFORE reading L1 or writing L2 (§4.1 п. 0)
            t0 = time.perf_counter()
            if self._snapshots is not None:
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
            else:
                running = self._storage.get_running_sleep_runs()
                if running:
                    raise SnapshotError(
                        "Interrupted sleep_run(s) in status='running' detected, "
                        "but no SnapshotStore was provided to TurnPipeline for pre-flight recovery"
                    )
            timings_ms["pre_flight_recovery"] = round(
                (time.perf_counter() - t0) * 1000.0, 2
            )

            # 1. Load dynamic runtime settings & ensure session
            settings = self._storage.get_runtime_settings(self._config)
            effective_projection_mode = (
                projection_mode_override or settings.projection_mode
            )
            self._storage.ensure_session(session_id)

            # 2. Write raw incoming user utterance to L2 (event_seq += 1)
            t0 = time.perf_counter()
            user_event, _ = self._storage.append_event(
                session_id=session_id,
                role="user",
                content=user_text,
                source="cli_chat",
                increment_seq=True,
                sleep_status="pending",
            )
            s_now = user_event.event_seq
            timings_ms["l2_write_user"] = round((time.perf_counter() - t0) * 1000.0, 2)

            # 3. Clean history window packing + overflow calculation
            prior_events = self._storage.get_session_dialogue_events(
                session_id, before_event_id=user_event.id
            )
            history_events, history_tokens_used = _pack_history_events(
                prior_events,
                max_history_tokens=settings.max_history_tokens,
                max_history_turns=self._config.projection.max_history_turns,
            )
            window_start_id = (
                history_events[0].id if history_events else user_event.id
            )
            dropped_pending_turns = self._storage.count_dropped_pending_turns(
                session_id, window_start_id
            )
            is_overflow = dropped_pending_turns > 0

            # 4. Static system prefix + full un-degraded L0 pinned memory
            l0_nodes = () if no_memory else self._storage.get_l0_nodes()
            l0_node_ids = frozenset(n.node_id for n in l0_nodes)
            system_prompt, l0_tokens_used = build_solver_system_prompt(
                l0_nodes,
                base_instructions=self._base_instructions,
            )
            l0_budget_exceeded = l0_tokens_used > settings.max_l0_tokens
            if l0_budget_exceeded:
                warnings.append(
                    f"l0_budget_exceeded:{l0_tokens_used}>{settings.max_l0_tokens}"
                )

            # 5. Analyze query once & run strictly read-only L1 retrieval + Gate + Wave + Projection
            t0 = time.perf_counter()
            analyzed = self._analyzer.analyze(
                user_text, max_terms=self._config.retrieval.max_query_terms
            )
            if no_memory:
                gate_score = 0.0
                gate_passed = False
                gate_reason = "memory_disabled"
                candidate_hits = ()
                projection = ProjectionResult(
                    xml="",
                    n1_ids=(),
                    n2_ids=(),
                    beacon_ids=(),
                    shown_n1_n2_ids=(),
                    tokens_used=0,
                )
            elif settings.total_dynamic_token_budget == 0:
                gate_score = 0.0
                gate_passed = False
                gate_reason = "dynamic_budget_zero"
                candidate_hits = ()
                projection = ProjectionResult(
                    xml="",
                    n1_ids=(),
                    n2_ids=(),
                    beacon_ids=(),
                    shown_n1_n2_ids=(),
                    tokens_used=0,
                )
            else:
                gate_res = evaluate_channels_and_gate(
                    self._channels, analyzed, self._config.retrieval
                )
                gate_score = gate_res.gate_score
                gate_passed = gate_res.passed
                gate_reason = gate_res.reason
                candidate_hits = gate_res.hits
                if gate_passed:
                    act_res = self._activation.spread(candidate_hits, s_now=s_now)
                    projection = self._projector.build(
                        act_res,
                        l0_node_ids=l0_node_ids,
                        cfg=self._config.projection,
                        projection_mode=effective_projection_mode,
                        total_dynamic_token_budget=settings.total_dynamic_token_budget,
                    )
                else:
                    projection = ProjectionResult(
                        xml="",
                        n1_ids=(),
                        n2_ids=(),
                        beacon_ids=(),
                        shown_n1_n2_ids=(),
                        tokens_used=0,
                    )
            timings_ms["retrieval_and_projection"] = round(
                (time.perf_counter() - t0) * 1000.0, 2
            )

            # 6. Read-only events_fts pending fallback (§4.4)
            t0 = time.perf_counter()
            if no_memory or settings.max_pending_fallback_tokens == 0:
                pending_fallback_xml = ""
                pending_fallback_ids: tuple[int, ...] = ()
            else:
                pf_res = retrieve_pending_fallback(
                    self._storage,
                    self._analyzer,
                    analyzed,
                    session_id=session_id,
                    window_start_id=window_start_id,
                    max_pending_fallback_tokens=settings.max_pending_fallback_tokens,
                    cfg=self._config.retrieval,
                    max_event_id=user_event.id,
                )
                pending_fallback_xml = pf_res.xml
                pending_fallback_ids = pf_res.event_ids
            timings_ms["pending_fallback"] = round(
                (time.perf_counter() - t0) * 1000.0, 2
            )

            # 7. Assemble Prefix/KV-cache-preserving messages
            dynamic_user_msg = build_dynamic_user_message(
                user_text=user_text,
                recalled_memory_xml=projection.xml or None,
                pending_events_xml=pending_fallback_xml or None,
            )
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": system_prompt},
                *[{"role": ev.role, "content": ev.content} for ev in history_events],
                {"role": "user", "content": dynamic_user_msg},
            ]

            # 8. LLM tool loop (expand_node only; max_tool_rounds & max_expands_per_turn)
            t0 = time.perf_counter()
            tools = None if no_memory else [EXPAND_NODE_TOOL]
            expand_calls_count = 0
            expanded_resolved_ids: list[str] = []
            expanded_resolved_set: set[str] = set()
            transition_pairs: list[tuple[str, str]] = []
            context_anchors: set[str] = set(projection.shown_n1_n2_ids) | set(l0_node_ids)

            final_response = None
            for _round in range(self._config.projection.max_tool_rounds):
                resp = self._llm.chat_with_tools(messages, tools=tools)
                if not resp.tool_calls:
                    final_response = resp
                    break

                messages.append(
                    {
                        "role": "assistant",
                        "content": resp.content,
                        "tool_calls": [
                            {
                                "id": tc.call_id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments_json,
                                },
                            }
                            for tc in resp.tool_calls
                        ],
                    }
                )

                for tc in resp.tool_calls:
                    if no_memory:
                        tool_out = json.dumps(
                            {"error": "memory_disabled"},
                            ensure_ascii=False,
                        )
                    elif tc.name != "expand_node":
                        tool_out = json.dumps(
                            {"error": f"unknown_tool:{tc.name}"},
                            ensure_ascii=False,
                        )
                    elif (
                        expand_calls_count
                        >= self._config.projection.max_expands_per_turn
                    ):
                        tool_out = json.dumps(
                            {"error": "max_expands_per_turn_exceeded"},
                            ensure_ascii=False,
                        )
                    else:
                        expand_calls_count += 1
                        tool_out = self._execute_expand_node_tool(
                            raw_arguments_json=tc.arguments_json,
                            session_id=session_id,
                            event_seq=s_now,
                            tool_call_id=tc.call_id,
                            context_anchors=context_anchors,
                            expanded_resolved_ids=expanded_resolved_ids,
                            expanded_resolved_set=expanded_resolved_set,
                            transition_pairs=transition_pairs,
                            warnings=warnings,
                        )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.call_id,
                            "name": tc.name,
                            "content": tool_out,
                        }
                    )

            if final_response is None:
                warnings.append("max_tool_rounds_exhausted_forced_final_answer")
                final_response = self._llm.chat_with_tools(messages, tools=None)

            timings_ms["llm_and_tools"] = round((time.perf_counter() - t0) * 1000.0, 2)

            # 9. Persist clean final assistant reply + immutable shown_n1_n2_ids in L2
            assistant_event, _ = self._storage.append_event(
                session_id=session_id,
                role="assistant",
                content=final_response.content,
                source="cli_chat",
                event_seq=s_now,
                increment_seq=False,
                sleep_status="pending",
                metadata={
                    "shown_n1_n2_ids": list(projection.shown_n1_n2_ids),
                    "shown_beacon_ids": list(projection.beacon_ids),
                    "think_stripped": final_response.think_stripped,
                },
            )

            # 10. Online conscious activation transaction (expand_node + explicit citations only)
            cited_ids = _find_cited_shown_ids(
                final_response.content, projection.shown_n1_n2_ids
            )
            if expanded_resolved_ids or cited_ids or transition_pairs:
                self._storage.record_online_turn_activations(
                    event_seq=s_now,
                    assistant_event_id=assistant_event.id,
                    expanded_node_ids=expanded_resolved_ids,
                    cited_node_ids=cited_ids,
                    transition_pairs=transition_pairs,
                )

            # 11. Build ContextStatus & TurnTrace (§4.6 п. 2)
            est_sleep_min = _estimate_sleep_minutes(self._storage, self._config)
            fill_pct = round(
                100.0 * history_tokens_used / settings.max_history_tokens, 1
            )
            overflow_warning = (
                f"Контекст переполнен, возможно частичное забывание фактов до сна. "
                f"Сон займёт ~{est_sleep_min:.1f} мин"
                if is_overflow
                else None
            )
            context_status = ContextStatus(
                history_tokens_used=history_tokens_used,
                history_token_budget=settings.max_history_tokens,
                fill_percent=fill_pct,
                l0_tokens_used=l0_tokens_used,
                l0_budget_exceeded=l0_budget_exceeded,
                is_overflow=is_overflow,
                dropped_pending_turns=dropped_pending_turns,
                estimated_sleep_minutes=est_sleep_min,
                overflow_warning=overflow_warning,
            )

            timings_ms["total"] = round(
                (time.perf_counter() - t_turn_start) * 1000.0, 2
            )
            trace = TurnTrace(
                session_id=session_id,
                event_seq=s_now,
                user_event_id=user_event.id,
                assistant_event_id=assistant_event.id,
                fts_query=analyzed.fts_query,
                gate_score=round(gate_score, 4),
                gate_passed=gate_passed,
                gate_reason=gate_reason,
                candidate_hits=candidate_hits,
                shown_n1_n2_ids=projection.shown_n1_n2_ids,
                shown_beacon_ids=projection.beacon_ids,
                pending_fallback_event_ids=pending_fallback_ids,
                expanded_node_ids=tuple(expanded_resolved_ids),
                context_status=context_status,
                warnings=tuple(warnings),
                timings_ms=timings_ms,
            )
            return TurnResult(
                answer=final_response.content,
                trace=trace,
                context_status=context_status,
            )
