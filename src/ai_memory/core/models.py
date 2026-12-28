"""Immutable domain models for ai-memory (pure stdlib, Zero I/O)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant", "tool", "system"]
TrustTier = Literal["U", "T", "A"]
SleepStatus = Literal["pending", "processed", "skipped"]
SleepRunStatus = Literal["running", "committed", "no_op", "failed", "rolled_back"]
NodeType = Literal[
    "entity",
    "fact",
    "decision",
    "preference",
    "rejected_option",
    "procedure",
]
EpistemicStatus = Literal["confirmed", "hypothesis", "contested", "superseded"]
NodeStatus = Literal["active", "archived", "merged", "reconsidered"]
L0Status = Literal["none", "candidate", "pinned", "dismissed"]
TriggerKind = Literal["canonical", "alias", "synonym", "keyword"]
RelationType = Literal[
    "relates_to",
    "depends_on",
    "part_of",
    "contradicts",
    "supersedes",
    "caused_by",
    "rejected_alternative",
]
EdgeStatus = Literal["active", "deprecated"]
ActivationKind = Literal[
    "expand_node",
    "used_in_answer",
    "sleep_created",
    "user_pinned",
    "manual_restore",
]
ConflictType = Literal["contradiction", "blocked_by_trust", "ambiguous_merge"]
ConflictStatus = Literal["open", "resolved", "dismissed"]
SnapshotKind = Literal["init", "attach", "manual_checkpoint", "sleep", "rollback"]

ROLE_TO_TRUST_TIER: dict[Role, TrustTier] = {
    "user": "U",
    "tool": "T",
    "assistant": "A",
    "system": "U",
}

TRUST_RANK: dict[TrustTier, int] = {"A": 1, "T": 2, "U": 3}


def estimate_tokens(text: str) -> int:
    """Conservative mixed RU/EN token estimator from docs/ARCHITECTURE.md §4.5 п. 1."""
    if not text:
        return 0
    return math.ceil(len(text) / 3.0)


@dataclass(frozen=True, slots=True)
class TokenForms:
    """Normalized surface token, lemmatized forms, and lexical salience metadata."""

    raw_norm: str
    lemmas: tuple[str, ...]
    forms: tuple[str, ...]
    pos_weight: float = 1.0
    zipf: float = 0.0
    is_functional_pos: bool = False


@dataclass(frozen=True, slots=True)
class AnalyzedText:
    """Result of morphological analysis and FTS5 query preparation."""

    raw: str
    groups: tuple[TokenForms, ...]
    fts_document: str
    fts_query: str


@dataclass(frozen=True, slots=True)
class SessionRecord:
    """Row from `sessions`."""

    session_id: str
    title: str | None
    source: str
    created_at: str
    updated_at: str
    metadata_json: str = "{}"


@dataclass(frozen=True, slots=True)
class Event:
    """Immutable L2 event row from `events`."""

    id: int
    session_id: str
    event_seq: int
    role: Role
    trust_tier: TrustTier
    content: str
    tool_name: str | None
    tool_call_id: str | None
    source: str
    external_id: str | None
    content_hash: str
    sleep_status: SleepStatus
    sleep_run_id: int | None
    processed_at: str | None
    created_at: str
    metadata_json: str = "{}"

    @property
    def metadata(self) -> dict[str, Any]:
        loaded = json.loads(self.metadata_json)
        return loaded if isinstance(loaded, dict) else {}


@dataclass(frozen=True, slots=True)
class SleepRun:
    """Audit row from `sleep_runs`."""

    sleep_run_id: int
    started_at: str
    finished_at: str | None
    status: SleepRunStatus
    events_processed_count: int
    ops_applied_count: int
    ops_rejected_count: int
    pre_snapshot_ref: str | None
    post_snapshot_ref: str | None
    report_json: str | None
    error_message: str | None


@dataclass(frozen=True, slots=True)
class Node:
    """L1/L0 knowledge node from `nodes` (surrogate `id` is internal for FTS5 rowid)."""

    node_id: str
    node_type: NodeType
    title: str
    beacon: str
    n2_summary: str
    n1_full: str
    trust_tier: TrustTier
    created_event_seq: int
    last_activated_event_seq: int
    created_at: str
    updated_at: str
    id: int | None = None
    extra_levels_json: str = "{}"
    compression_profile: str = "default_k3"
    rationale: str | None = None
    epistemic_status: EpistemicStatus = "confirmed"
    status: NodeStatus = "active"
    merged_into_node_id: str | None = None
    l0_status: L0Status = "none"
    l0_candidate_reason: str | None = None
    l0_pinned_event_id: int | None = None
    is_eviction_protected: bool = False
    cluster_id: str | None = None
    activation_count: int = 0
    decay_score: float = 1.0
    sleep_cycles_survived: int = 0

    @property
    def extra_levels(self) -> dict[str, str]:
        parsed = json.loads(self.extra_levels_json)
        if not isinstance(parsed, dict):
            return {}
        return {str(k): str(v) for k, v in parsed.items()}

    def get_level(self, level: int | Literal["beacon"]) -> str:
        """Unified level accessor decoupled from physical SQLite columns (§2.5 п. 4)."""
        if level == "beacon":
            return self.beacon
        if isinstance(level, bool) or not isinstance(level, int) or level < 1:
            raise ValueError(f"Unsupported compression level: {level!r}")
        if level == 1:
            return self.n1_full
        if level == 2:
            return self.n2_summary
        extra = self.extra_levels
        val = extra.get(str(level))
        if val and val.strip():
            return val
        return self.beacon


@dataclass(frozen=True, slots=True)
class NodeSource:
    """Provenance link row from `node_sources`."""

    node_id: str
    event_id: int
    evidence_quote: str | None
    added_at: str


@dataclass(frozen=True, slots=True)
class Trigger:
    """Alias / domain synonym row from `triggers`."""

    node_id: str
    raw_phrase: str
    normalized_phrase: str
    lemmatized_phrase: str
    trigger_kind: TriggerKind = "alias"
    weight: float = 1.0
    created_at: str = ""
    trigger_id: int | None = None


@dataclass(frozen=True, slots=True)
class Edge:
    """Directed weighted edge row from `edges`."""

    src_id: str
    dst_id: str
    relation_type: RelationType
    trust_tier: TrustTier
    created_at: str
    updated_at: str
    prior_weight: float = 0.35
    co_activation_count: int = 0
    transition_count: int = 0
    source_event_id: int | None = None
    evidence_quote: str | None = None
    status: EdgeStatus = "active"
    last_co_activated_seq: int | None = None


@dataclass(frozen=True, slots=True)
class DistinctPair:
    """Canonical anti-merge pair row from `distinct_pairs` (node_a < node_b)."""

    node_a: str
    node_b: str
    reason: str
    created_at: str


@dataclass(frozen=True, slots=True)
class NodeActivation:
    """Activation log row from `node_activations`."""

    node_id: str
    event_seq: int
    event_id: int | None
    activation_kind: ActivationKind
    created_at: str
    activation_id: int | None = None


@dataclass(frozen=True, slots=True)
class Conflict:
    """Trust Ring / ambiguous merge / contradiction row from `conflicts`."""

    conflict_id: str
    node_a_id: str
    node_b_id: str | None
    source_event_id: int | None
    conflict_type: ConflictType
    fingerprint: str
    status: ConflictStatus
    description: str
    proposed_payload_json: str | None
    resolution_note: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class NodeSourceInput:
    """Input payload for attaching an L2 source to a node."""

    event_id: int
    evidence_quote: str | None = None


@dataclass(frozen=True, slots=True)
class TriggerInput:
    """Input payload for attaching a trigger phrase to a node."""

    raw_phrase: str
    trigger_kind: TriggerKind = "alias"
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class NodeCreateInput:
    """Input payload for creating a complete L1 node with sources and triggers."""

    node_id: str
    node_type: NodeType
    title: str
    beacon: str
    n2_summary: str
    n1_full: str
    trust_tier: TrustTier
    created_event_seq: int
    sources: tuple[NodeSourceInput, ...]
    triggers: tuple[TriggerInput, ...]
    extra_levels: dict[str, str] = field(default_factory=dict)
    compression_profile: str = "default_k3"
    rationale: str | None = None
    epistemic_status: EpistemicStatus = "confirmed"
    status: NodeStatus = "active"
    l0_status: L0Status = "none"
    l0_candidate_reason: str | None = None
    l0_pinned_event_id: int | None = None
    is_eviction_protected: bool = False
    cluster_id: str | None = None
    last_activated_event_seq: int | None = None


@dataclass(frozen=True, slots=True)
class NodeWithNeighbors:
    """Node together with its direct active neighbors, edges, triggers, and sources."""

    node: Node
    triggers: tuple[Trigger, ...]
    sources: tuple[NodeSource, ...]
    outgoing_edges: tuple[Edge, ...]
    incoming_edges: tuple[Edge, ...]
    neighbor_nodes: tuple[Node, ...]


@dataclass(frozen=True, slots=True)
class FtsNodeRow:
    """Raw candidate row returned by StoragePort.search_nodes_fts."""

    node_id: str
    raw_bm25: float
    fts_title: str
    fts_triggers: str
    fts_summary: str
    fts_body: str
    triggers: tuple[tuple[str, str], ...] = ()  # (normalized_phrase, lemmatized_phrase)
    title: str = ""


@dataclass(frozen=True, slots=True)
class CandidateHit:
    """Scored candidate emitted by a CandidateChannel."""

    node_id: str
    channel: str
    raw_score: float
    norm_score: float
    matched_terms: tuple[str, ...] = ()
    matched_triggers: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PendingEventHit:
    """Read-only pending L2 match from events_fts fallback."""

    event: Event
    raw_bm25: float
    norm_score: float


@dataclass(frozen=True, slots=True)
class L1SnapshotState:
    """Canonical serializable state of the 7 versioned L1/L0 tables (no surrogate IDs)."""

    nodes: tuple[Node, ...] = ()
    node_sources: tuple[NodeSource, ...] = ()
    triggers: tuple[Trigger, ...] = ()
    edges: tuple[Edge, ...] = ()
    distinct_pairs: tuple[DistinctPair, ...] = ()
    node_activations: tuple[NodeActivation, ...] = ()
    conflicts: tuple[Conflict, ...] = ()


@dataclass(frozen=True, slots=True)
class SnapshotInfo:
    """Result metadata of a Git snapshot commit or empty no-op check."""

    ref: str | None
    is_empty: bool
    label: str
    timestamp: str
    committed: bool = True


@dataclass(frozen=True, slots=True)
class SnapshotDiff:
    """Structured diff between two L1 snapshots (or HEAD vs WORKING)."""

    from_ref: str
    to_ref: str
    raw_diff: str
    changed_files: tuple[str, ...] = ()
    is_empty: bool = False
    nodes_added: tuple[str, ...] = ()
    nodes_updated: tuple[tuple[str, tuple[str, ...]], ...] = ()
    nodes_archived: tuple[str, ...] = ()
    nodes_merged: tuple[str, ...] = ()
    edges_changed: tuple[tuple[str, str, str], ...] = ()
    triggers_added: tuple[tuple[str, str], ...] = ()
    conflicts_added: tuple[str, ...] = ()
    distinct_pairs_added: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class RuntimeSettings:
    """Resolved dynamic runtime settings from config defaults + kv_state overrides."""

    max_history_tokens: int
    max_l0_tokens: int
    total_dynamic_token_budget: int
    max_pending_fallback_tokens: int
    projection_mode: str
    compression_profile: str


@dataclass(frozen=True, slots=True)
class ContextStatus:
    """Online context telemetry returned in TurnTrace and turn output DTO."""

    history_tokens_used: int
    history_token_budget: int
    fill_percent: float
    l0_tokens_used: int
    l0_budget_exceeded: bool
    is_overflow: bool
    dropped_pending_turns: int
    estimated_sleep_minutes: float
    overflow_warning: str | None = None


@dataclass(frozen=True, slots=True)
class TurnTrace:
    """Structured diagnostic trace for one online chat turn."""

    session_id: str
    event_seq: int
    user_event_id: int
    assistant_event_id: int | None
    fts_query: str
    gate_score: float
    gate_passed: bool
    gate_reason: str
    candidate_hits: tuple[CandidateHit, ...]
    shown_n1_n2_ids: tuple[str, ...]
    shown_beacon_ids: tuple[str, ...]
    pending_fallback_event_ids: tuple[int, ...]
    expanded_node_ids: tuple[str, ...]
    context_status: ContextStatus
    warnings: tuple[str, ...] = ()
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TurnResult:
    """Top-level output DTO of one online chat turn."""

    answer: str
    trace: TurnTrace
    context_status: ContextStatus


@dataclass(frozen=True, slots=True)
class SleepReport:
    """Structured report for a single sleep run."""

    sleep_run_id: int
    status: SleepRunStatus
    events_processed_count: int
    events_processed_tokens: int
    ops_applied_count: int
    ops_rejected_count: int
    pre_snapshot_ref: str | None
    post_snapshot_ref: str | None
    conflicts_added: int = 0
    archived_u_nodes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    error_message: str | None = None
    phase_retries: dict[str, int] = field(default_factory=dict)
    ops_by_type: dict[str, int] = field(default_factory=dict)
    dropped_ops: tuple[dict[str, Any], ...] = ()
    forgetting_ran: bool = False


@dataclass(frozen=True, slots=True)
class SleepSeriesReport:
    """Aggregated report for a multi-batch `SleepPipeline.run_sleep()` invocation."""

    runs: tuple[SleepReport, ...]
    batches_executed: int
    pending_remaining: int
    total_events_processed: int
    total_events_tokens: int
    forgetting_ran: bool
    dry_run: bool = False
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ImportReport:
    """Structured report for `ImportPipeline.import_file()` (§7.1)."""

    source_path: str
    detected_format: str
    session_ids: tuple[str, ...]
    seq_mode: Literal["turns", "session"]
    dry_run: bool
    total_parsed: int
    inserted_count: int
    duplicate_count: int
    skipped_system_count: int
    logical_turns_parsed: int
    event_seq_ticks_added: int
    estimated_tokens: int
    estimated_sleep_batches: int
    roles_breakdown: dict[str, int] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    sleep_report: SleepSeriesReport | None = None


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Normalized tool call returned by LLMClient.chat_with_tools."""

    call_id: str
    name: str
    arguments_json: str


@dataclass(frozen=True, slots=True)
class ChatTurnResponse:
    """Normalized response from LLMClient.chat_with_tools."""

    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    think_stripped: bool = False
    usage: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StructuredResponse:
    """Normalized response from LLMClient.chat_structured."""

    data: dict[str, Any]
    raw_text: str
    think_stripped: bool = False
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str | None = None


# ----------------------------------------------------------------------
# Stage 2 domain models: Forgetting, Dedup, Validation, Recovery/Rollback
# ----------------------------------------------------------------------

ValidationOutcome = Literal["ALLOW", "REJECT_RETRY", "BLOCK_BY_TRUST", "AMBIGUOUS_MERGE"]


@dataclass(frozen=True, slots=True)
class ForgettingReport:
    """Deterministic output of Model 3 (cluster-protected event-based ACT-R)."""

    b_scores: dict[str, float]
    freshness_by_node: dict[str, float]
    bridge_node_ids: frozenset[str]
    evicted_node_ids: tuple[str, ...]
    evicted_u_node_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MergeCandidatePair:
    """Candidate pair emitted by the 2-channel deduplication generator (§5.4)."""

    node_a_id: str
    node_b_id: str
    pair_score: float
    w_dup_a: float
    exact_rare_trigger: bool
    lemma_jaccard_b: float
    matched_rare_triggers: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ValidationErrorDetail:
    """Structured feedback returned to Archivist LLM on REJECT_RETRY."""

    op_type: str
    op_index: int
    field: str
    error_code: str
    hint: str


@dataclass(frozen=True, slots=True)
class ConflictCandidate:
    """Validated BLOCK_BY_TRUST or AMBIGUOUS_MERGE conflict ready for Phase 4 persistence."""

    conflict_type: ConflictType
    node_a_id: str
    node_b_id: str | None
    source_event_id: int | None
    fingerprint: str
    description: str
    proposed_payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RecoveryAction:
    """Outcome for one interrupted running sleep_run handled by recover_interrupted_sleep_runs."""

    sleep_run_id: int
    action: Literal["marked_failed_pre_commit", "rolled_forward_committed", "rolled_back_after_commit"]
    snapshot_ref: str | None = None
    requeued_events: int = 0
    note: str = ""


@dataclass(frozen=True, slots=True)
class RecoveryReport:
    """Summary of pre-flight crash recovery."""

    actions: tuple[RecoveryAction, ...] = ()

    @property
    def had_interrupted_runs(self) -> bool:
        return len(self.actions) > 0


@dataclass(frozen=True, slots=True)
class RollbackPlan:
    """Deterministic dry-run plan computed before executing rollback (§2.5 п. 1)."""

    target_ref: str
    target_sha: str
    matched_rule: Literal[1, 2, 3, 4]
    sleep_run_ids_to_rollback: tuple[int, ...]
    events_to_requeue_count: int
    has_manual_changes: bool
    warnings: tuple[str, ...] = ()
    requires_confirmation: bool = False


@dataclass(frozen=True, slots=True)
class RollbackResult:
    """Result of executing a non-destructive L1 rollback."""

    plan: RollbackPlan
    checkpoint_ref: str | None
    rollback_commit_ref: str
    rolled_back_run_ids: tuple[int, ...]
    requeued_events_count: int
    rebuilt_fts_count: int

