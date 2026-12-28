"""Port protocols (typing.Protocol) separating pure domain core from I/O adapters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from ai_memory.config import CompressionConfig, ForgettingConfig, MemoryConfig
from ai_memory.core.models import (
    ActivationKind,
    AnalyzedText,
    CandidateHit,
    ChatTurnResponse,
    Conflict,
    ConflictCandidate,
    Edge,
    Event,
    FtsNodeRow,
    L1SnapshotState,
    Node,
    NodeActivation,
    NodeCreateInput,
    NodeWithNeighbors,
    PendingEventHit,
    Role,
    RuntimeSettings,
    SleepRun,
    SleepRunStatus,
    SleepStatus,
    SnapshotDiff,
    SnapshotInfo,
    StructuredResponse,
    TokenForms,
    Trigger,
)


@runtime_checkable
class TextAnalyzer(Protocol):
    """Morphological analyzer and FTS5 normalizer/sanitizer."""

    def analyze(self, text: str, *, max_terms: int = 24) -> AnalyzedText: ...

    def lemmatize_token(self, token: str) -> TokenForms: ...

    def build_fts_document(self, text: str) -> str: ...

    def build_fts_query(self, raw: str, *, max_terms: int = 24) -> str: ...

    def normalize_phrase(self, text: str) -> str: ...

    def lemmatize_phrase(self, text: str) -> str: ...


@runtime_checkable
class CandidateChannel(Protocol):
    """Modular seed retrieval channel for L1 (MVP has exactly one FTS5 channel)."""

    name: str

    def retrieve(self, analyzed_query: AnalyzedText, limit: int) -> list[CandidateHit]: ...


@runtime_checkable
class LLMClient(Protocol):
    """OpenAI-compatible LLM adapter with physically separated tool vs schema calls."""

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ChatTurnResponse: ...

    def chat_structured(
        self,
        messages: list[dict[str, Any]],
        schema_name: str,
        json_schema: dict[str, Any],
        *,
        temperature: float | None = None,
    ) -> StructuredResponse: ...

    def close(self) -> None: ...


@runtime_checkable
class SnapshotStore(Protocol):
    """Versioned L1 snapshot store (Git JSONL in MVP)."""

    def ensure_initialized(
        self,
        initial_state: L1SnapshotState | None = None,
        meta: dict[str, Any] | None = None,
    ) -> SnapshotInfo: ...

    def has_uncommitted_diff(self, state: L1SnapshotState) -> bool: ...

    def save(
        self,
        label: str,
        meta: dict[str, Any],
        state: L1SnapshotState,
    ) -> SnapshotInfo: ...

    def diff(
        self,
        from_ref: str,
        to_ref: str,
        *,
        working_state: L1SnapshotState | None = None,
    ) -> SnapshotDiff: ...

    def read_snapshot(self, ref: str) -> L1SnapshotState: ...

    def commit_rollback(
        self,
        target_ref: str,
        meta: dict[str, Any],
        state: L1SnapshotState,
    ) -> SnapshotInfo: ...

    def history(self, limit: int = 20) -> list[SnapshotInfo]: ...

    def get_head_ref(self) -> str: ...

    def get_root_ref(self) -> str: ...

    def resolve_ref(self, ref: str) -> str: ...

    def ref_exists(self, ref: str) -> bool: ...

    def is_strict_ancestor(self, ancestor_sha: str, descendant_sha: str) -> bool: ...

    def is_ancestor_or_equal(self, ancestor_sha: str, descendant_sha: str) -> bool: ...

    def read_head_meta(self) -> tuple[str, dict[str, Any]] | None: ...

    def reset_index_best_effort(self) -> bool: ...


@runtime_checkable
class StoragePort(Protocol):
    """SQLite storage port (L0/L1/L2 + FTS5 + typed kv_state)."""

    def ensure_session(
        self,
        session_id: str,
        *,
        title: str | None = None,
        source: str = "cli_chat",
        metadata: dict[str, Any] | None = None,
    ) -> None: ...

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]: ...

    def append_event(
        self,
        *,
        session_id: str,
        role: Role,
        content: str,
        source: str = "cli_chat",
        event_seq: int | None = None,
        increment_seq: bool = False,
        sleep_status: SleepStatus = "pending",
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        external_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        ignore_duplicate: bool = False,
    ) -> tuple[Event, bool]: ...

    def get_unprocessed_events(self, limit: int | None = None) -> list[Event]: ...

    def get_events_by_ids(self, event_ids: Sequence[int]) -> dict[int, Event]: ...

    def find_existing_external_ids(
        self, source: str, external_ids: Sequence[str]
    ) -> set[str]: ...

    def import_events_batch_atomic(
        self,
        *,
        sessions: Sequence[Mapping[str, Any]],
        turns_with_events: Sequence[Sequence[Mapping[str, Any]]],
        seq_mode: str,
        reuse_session_seq: bool = False,
    ) -> dict[str, int]: ...

    def mark_events_processed(
        self,
        event_ids: Sequence[int],
        sleep_run_id: int,
        processed_at: str | None = None,
    ) -> int: ...

    def create_node(self, node_input: NodeCreateInput) -> Node: ...

    def get_node(self, node_id: str) -> Node | None: ...

    def get_nodes_by_ids(self, node_ids: Sequence[str]) -> dict[str, Node]: ...

    def get_active_edges_for_nodes(self, node_ids: Sequence[str]) -> list[Edge]: ...

    def get_node_activations_for_nodes(
        self, node_ids: Sequence[str]
    ) -> dict[str, list[NodeActivation]]: ...

    def has_pending_outside_window(
        self,
        session_id: str,
        window_start_id: int,
        *,
        max_event_id: int | None = None,
    ) -> bool: ...

    def get_session_dialogue_events(
        self, session_id: str, *, before_event_id: int | None = None
    ) -> list[Event]: ...

    def count_dropped_pending_turns(
        self, session_id: str, window_start_id: int
    ) -> int: ...

    def record_online_turn_activations(
        self,
        *,
        event_seq: int,
        assistant_event_id: int,
        expanded_node_ids: Sequence[str],
        cited_node_ids: Sequence[str],
        transition_pairs: Sequence[tuple[str, str]],
    ) -> dict[str, int]: ...

    def get_node_triggers(
        self, node_ids: Sequence[str]
    ) -> dict[str, list[Trigger]]: ...

    def search_nodes_fts(
        self,
        fts_query: str,
        *,
        w_title: float = 3.0,
        w_triggers: float = 4.0,
        w_summary: float = 1.5,
        w_body: float = 1.0,
        limit: int = 30,
    ) -> list[FtsNodeRow]: ...

    def search_events_fts(
        self,
        fts_query: str,
        *,
        pending_only: bool = False,
        exclude_session_id: str | None = None,
        before_event_id: int | None = None,
        max_event_id: int | None = None,
        limit: int = 10,
    ) -> list[PendingEventHit]: ...

    def get_events_fts_term_df(
        self,
        terms: Sequence[str],
        *,
        max_event_id: int | None = None,
    ) -> tuple[int, dict[str, int]]: ...

    def get_trigger_node_df(
        self,
        normalized_phrases: Sequence[str],
    ) -> dict[str, int]: ...

    def get_node_with_neighbors(self, node_id: str) -> NodeWithNeighbors | None: ...

    def get_l0_nodes(self) -> list[Node]: ...

    def list_l0_candidates(self) -> list[Node]: ...

    def list_nodes(
        self,
        *,
        status: str = "active",
        trust_tier: str | None = None,
        l0_status: str | None = None,
        query: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, list[Node]]: ...

    def get_runtime_settings(self, defaults: MemoryConfig) -> RuntimeSettings: ...

    def list_runtime_setting_overrides(self) -> set[str]: ...

    def set_runtime_setting(self, key: str, value: int | str) -> int | str: ...

    def get_profile_summary(self) -> dict[str, Any]: ...

    def get_event_seq(self) -> int: ...

    def get_sleep_cycle_count(self) -> int: ...

    def get_snapshot_base_sleep_run_id(self) -> int: ...

    def create_sleep_run(
        self,
        *,
        pre_snapshot_ref: str | None,
        report_payload: dict[str, Any] | None = None,
    ) -> SleepRun: ...

    def get_sleep_run(self, sleep_run_id: int) -> SleepRun | None: ...

    def list_sleep_runs(self, limit: int | None = None) -> list[SleepRun]: ...

    def get_running_sleep_runs(self) -> list[SleepRun]: ...

    def get_active_sleep_runs_above(self, base_run_id: int) -> list[SleepRun]: ...

    def get_rolled_back_sleep_runs_above(self, base_run_id: int) -> list[SleepRun]: ...

    def count_processed_events_for_runs(self, run_ids: Sequence[int]) -> int: ...

    def finalize_sleep_run(
        self,
        sleep_run_id: int,
        *,
        status: SleepRunStatus,
        post_snapshot_ref: str | None = None,
        error_message: str | None = None,
        report_patch: dict[str, Any] | None = None,
    ) -> None: ...

    def set_l0_candidate(self, node_id: str, reason: str) -> Node: ...

    def pin_node_l0(
        self, node_id: str, *, session_id: str = "manual_l0", reason: str | None = None
    ) -> Node: ...

    def unpin_node_l0(self, node_id: str, *, dismiss: bool = False) -> Node: ...

    def dismiss_l0_candidate(self, node_id: str) -> Node: ...

    def set_node_eviction_protected(self, node_id: str, protected: bool) -> Node: ...

    def restore_archived_node(
        self, node_id: str, *, forgetting_cfg: ForgettingConfig | None = None
    ) -> Node: ...

    def list_conflicts(self, status: str | None = "open") -> list[Conflict]: ...

    def get_conflict(self, conflict_id: str) -> Conflict | None: ...

    def resolve_conflict(
        self,
        conflict_id: str,
        *,
        note: str | None = None,
        compression_cfg: CompressionConfig | None = None,
        forgetting_cfg: ForgettingConfig | None = None,
    ) -> Conflict: ...

    def dismiss_conflict(
        self, conflict_id: str, *, note: str | None = None
    ) -> Conflict: ...

    def export_l1_snapshot(self) -> L1SnapshotState: ...

    def restore_l1_snapshot(
        self,
        state: L1SnapshotState,
        *,
        forgetting_cfg: ForgettingConfig | None = None,
        rolled_back_run_ids: Sequence[int] = (),
        requeue_events: bool = True,
        batch_requeue_event_ids: Sequence[int] | None = None,
        restore_sleep_cycle_count: int | None = None,
    ) -> tuple[int, int]: ...

    def apply_l1_mutations_atomic(
        self,
        *,
        sleep_run_id: int,
        batch_event_ids: Sequence[int],
        phase0_used_items: Sequence[Mapping[str, Any]] = (),
        add_nodes: Sequence[Mapping[str, Any]] = (),
        update_nodes: Sequence[Mapping[str, Any]] = (),
        supersede_nodes: Sequence[Mapping[str, Any]] = (),
        reconsider_rejected: Sequence[Mapping[str, Any]] = (),
        add_edges: Sequence[Mapping[str, Any]] = (),
        deprecate_edges: Sequence[Mapping[str, Any]] = (),
        archive_nodes: Sequence[Mapping[str, Any]] = (),
        propose_l0_candidates: Sequence[Mapping[str, Any]] = (),
        distinct_marks: Sequence[Mapping[str, Any]] = (),
        merge_nodes_ops: Sequence[Mapping[str, Any]] = (),
        compress_by_id: Mapping[str, Mapping[str, Any]] | None = None,
        conflicts: Sequence[ConflictCandidate] = (),
        run_forgetting: bool = False,
        forgetting_cfg: ForgettingConfig | None = None,
        series_created_node_ids: Sequence[str] = (),
        series_l1_changed_before: bool = False,
        ops_rejected_count: int = 0,
        report_extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def record_activation(
        self,
        node_id: str,
        *,
        event_seq: int,
        event_id: int | None,
        activation_kind: ActivationKind,
    ) -> bool: ...

    def close(self) -> None: ...
