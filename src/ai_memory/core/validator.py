"""Deterministic Tier-2 Validator & ShadowState (docs/ARCHITECTURE.md Block 3).

Pure Zero I/O domain module enforcing:
- Strict Type Guards (list != str, int != bool, finite floats, clean IDs).
- Provenance trust derivation: effective_op_tier = min(tier(sources)) from L2,
  banning role='system' and sleep_status='skipped'.
- Normalized substring evidence_quote verification with adaptive minimum length.
- Full ShadowState sequential overlay across Phase 1 and Phase 2 (created_nodes,
  updated_nodes, edges_overlay, quarantined_drafts, merged_drops, archived_nodes,
  added_distinct_pairs with transitive projection on ALLOW merge).
- Trust Ring (U > T > A), L0 pinned protection, rejected_option isolation,
  deterministic add_edge upsert / deprecate_edge monotonicity, merge_nodes 1B+S1,
  and deterministic conflict fingerprints.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ai_memory.config import CompressionConfig, ForgettingConfig
from ai_memory.core.forgetting import min_age_events_for_node
from ai_memory.core.models import (
    TRUST_RANK,
    ConflictCandidate,
    Edge,
    Event,
    Node,
    NodeSource,
    TrustTier,
    ValidationErrorDetail,
    ValidationOutcome,
)

ALLOWED_NODE_TYPES: frozenset[str] = frozenset(
    {"entity", "fact", "decision", "preference", "rejected_option", "procedure"}
)
ALLOWED_EPISTEMIC_STATUSES: frozenset[str] = frozenset(
    {"confirmed", "hypothesis", "contested", "superseded"}
)
ALLOWED_RELATION_TYPES: frozenset[str] = frozenset(
    {
        "relates_to",
        "depends_on",
        "part_of",
        "contradicts",
        "supersedes",
        "caused_by",
        "rejected_alternative",
    }
)
ASSOCIATIVE_RELATION_TYPES: frozenset[str] = ALLOWED_RELATION_TYPES - {"supersedes"}

_NON_WORD_RE = re.compile(r"[^0-9a-zа-яе]+")
_ID_FORBIDDEN_RE = re.compile(r"[\s\x00-\x1f]")
_RANK_TO_TIER: dict[int, TrustTier] = {1: "A", 2: "T", 3: "U"}


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_positive_int(value: Any) -> bool:
    return _is_strict_int(value) and value > 0


def _is_finite_float(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_valid_id(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) > 0
        and _ID_FORBIDDEN_RE.search(value) is None
    )


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and len(value.strip()) > 0


def _canonical_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def normalize_for_quote(text: str) -> str:
    """Normalize text for substring quote check (§3.1 п. 3, Variant 2A)."""
    lowered = text.lower().replace("ё", "е")
    spaced = _NON_WORD_RE.sub(" ", lowered)
    return " ".join(spaced.split())


def verify_evidence_quote(quote: Any, event_content: str) -> tuple[bool, str]:
    """Check normalized substring quote with adaptive minimum len >= min(8, len(content))."""
    if not isinstance(quote, str) or not quote.strip():
        return False, "evidence_quote must be a non-empty string for U/T operations"
    norm_content = normalize_for_quote(event_content)
    norm_quote = normalize_for_quote(quote)
    if not norm_quote:
        return False, "evidence_quote has no alphanumeric tokens after normalization"
    min_len = min(8, len(norm_content))
    if len(norm_quote) < min_len:
        return (
            False,
            f"Normalized evidence_quote too short ({len(norm_quote)} < {min_len})",
        )
    if norm_quote not in norm_content:
        return False, "Normalized evidence_quote is not a substring of the L2 event content"
    return True, ""


def compute_conflict_fingerprint(
    conflict_type: str,
    *,
    op_type: str,
    node_a_id: str,
    node_b_id: str | None = None,
    relation_type: str | None = None,
    source_event_ids: Sequence[int] = (),
) -> str:
    """Deterministic SHA-256 conflict fingerprint (§3.5)."""
    if conflict_type == "ambiguous_merge" or op_type == "merge_nodes":
        if node_b_id is None:
            raise ValueError("Pair conflict requires node_b_id")
        canon_a, canon_b = sorted((node_a_id, node_b_id))
        op_scope = op_type
        event_scope = "pair"
    elif op_type in ("add_edge", "deprecate_edge"):
        if node_b_id is None or not relation_type:
            raise ValueError("Edge conflict requires node_b_id and relation_type")
        canon_a = node_a_id
        canon_b = node_b_id
        op_scope = f"{op_type}:{relation_type}"
        event_scope = ",".join(str(eid) for eid in sorted(set(source_event_ids)))
    else:
        canon_a = node_a_id
        canon_b = ""
        op_scope = op_type
        event_scope = ",".join(str(eid) for eid in sorted(set(source_event_ids)))

    raw = f"{conflict_type}|{canon_a}|{canon_b}|{op_scope}|{event_scope}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def protection_rank_of(trust_tier: TrustTier, l0_status: str) -> int:
    """Effective protection rank: pinned L0 always has rank U (3) (§3.1 п. 4)."""
    if l0_status == "pinned":
        return TRUST_RANK["U"]
    return TRUST_RANK[trust_tier]


@dataclass(slots=True)
class EffectiveNodeView:
    """Mutable in-memory view of a DB node or batch draft inside ShadowState."""

    node_id: str
    node_type: str
    title: str
    n1_full: str
    rationale: str | None
    trust_tier: TrustTier
    epistemic_status: str
    status: str
    l0_status: str
    is_eviction_protected: bool
    cluster_id: str | None
    created_event_seq: int
    sleep_cycles_survived: int
    is_draft: bool = False
    source_event_ids: set[int] = field(default_factory=set)
    triggers: list[str] = field(default_factory=list)

    @property
    def protection_rank(self) -> int:
        return protection_rank_of(self.trust_tier, self.l0_status)

    def copy(self) -> EffectiveNodeView:
        return EffectiveNodeView(
            node_id=self.node_id,
            node_type=self.node_type,
            title=self.title,
            n1_full=self.n1_full,
            rationale=self.rationale,
            trust_tier=self.trust_tier,
            epistemic_status=self.epistemic_status,
            status=self.status,
            l0_status=self.l0_status,
            is_eviction_protected=self.is_eviction_protected,
            cluster_id=self.cluster_id,
            created_event_seq=self.created_event_seq,
            sleep_cycles_survived=self.sleep_cycles_survived,
            is_draft=self.is_draft,
            source_event_ids=set(self.source_event_ids),
            triggers=list(self.triggers),
        )

    @classmethod
    def from_node(
        cls, node: Node, source_event_ids: Iterable[int] = ()
    ) -> EffectiveNodeView:
        return cls(
            node_id=node.node_id,
            node_type=node.node_type,
            title=node.title,
            n1_full=node.n1_full,
            rationale=node.rationale,
            trust_tier=node.trust_tier,
            epistemic_status=node.epistemic_status,
            status=node.status,
            l0_status=node.l0_status,
            is_eviction_protected=node.is_eviction_protected,
            cluster_id=node.cluster_id,
            created_event_seq=node.created_event_seq,
            sleep_cycles_survived=node.sleep_cycles_survived,
            is_draft=False,
            source_event_ids=set(source_event_ids),
        )


@dataclass(slots=True)
class EffectiveEdgeView:
    """Mutable in-memory view of an edge inside ShadowState."""

    src_id: str
    dst_id: str
    relation_type: str
    status: str
    trust_tier: TrustTier
    prior_weight: float
    source_event_id: int | None
    evidence_quote: str | None


@dataclass(slots=True)
class ShadowState:
    """Intra-batch sequential overlay maintained by Tier2Validator (§3.2)."""

    created_nodes: dict[str, EffectiveNodeView] = field(default_factory=dict)
    created_payloads: dict[str, dict[str, Any]] = field(default_factory=dict)
    updated_nodes: dict[str, EffectiveNodeView] = field(default_factory=dict)
    edges_overlay: dict[tuple[str, str, str], EffectiveEdgeView] = field(
        default_factory=dict
    )
    quarantined_drafts: dict[str, str] = field(default_factory=dict)
    quarantined_conflicts: dict[str, dict[str, Any]] = field(default_factory=dict)
    merged_drops: set[str] = field(default_factory=set)
    archived_nodes: set[str] = field(default_factory=set)
    added_distinct_pairs: set[tuple[str, str]] = field(default_factory=set)
    seen_conflict_fingerprints: set[str] = field(default_factory=set)
    used_drafts_in_replace: set[str] = field(default_factory=set)
    dropped_cross_quarantine_edges: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ValidatedPhase1Result:
    """Result of validating Phase 1 (Extract) payload."""

    errors: tuple[ValidationErrorDetail, ...]
    allowed_add_nodes: tuple[dict[str, Any], ...]
    allowed_update_nodes: tuple[dict[str, Any], ...]
    allowed_supersede_nodes: tuple[dict[str, Any], ...]
    allowed_reconsider_rejected: tuple[dict[str, Any], ...]
    allowed_add_edges: tuple[dict[str, Any], ...]
    allowed_deprecate_edges: tuple[dict[str, Any], ...]
    allowed_archive_nodes: tuple[dict[str, Any], ...]
    allowed_propose_l0: tuple[dict[str, Any], ...]
    conflicts: tuple[ConflictCandidate, ...]
    dropped_cross_quarantine_edges: tuple[dict[str, Any], ...]

    @property
    def has_retry_errors(self) -> bool:
        return len(self.errors) > 0


@dataclass(frozen=True, slots=True)
class ValidatedPhase2Result:
    """Result of validating Phase 2 (Resolve) payload."""

    errors: tuple[ValidationErrorDetail, ...]
    allowed_distinct_marks: tuple[dict[str, Any], ...]
    allowed_merges: tuple[dict[str, Any], ...]
    conflicts: tuple[ConflictCandidate, ...]

    @property
    def has_retry_errors(self) -> bool:
        return len(self.errors) > 0


@dataclass(frozen=True, slots=True)
class ValidatedPhase0Result:
    """Result of validating Phase 0 (RecordUsed) payload."""

    errors: tuple[ValidationErrorDetail, ...]
    allowed_items: tuple[dict[str, Any], ...]

    @property
    def has_retry_errors(self) -> bool:
        return len(self.errors) > 0


@dataclass(frozen=True, slots=True)
class ValidatedPhase3Result:
    """Result of validating Phase 3 (Compress) payload."""

    errors: tuple[ValidationErrorDetail, ...]
    compressed_by_id: dict[str, dict[str, Any]]

    @property
    def has_retry_errors(self) -> bool:
        return len(self.errors) > 0


class Tier2Validator:
    """Deterministic Trust Ring & structural validator for Archivist sleep phases."""

    def __init__(
        self,
        *,
        db_nodes: Mapping[str, Node],
        db_node_sources: Mapping[str, Sequence[NodeSource]],
        db_edges: Mapping[tuple[str, str, str], Edge],
        db_events: Mapping[int, Event],
        db_distinct_pairs: Iterable[tuple[str, str]],
        existing_conflict_fingerprints: Iterable[str],
        open_conflict_pairs: Iterable[tuple[str, str]],
        s_now: int,
        forgetting_cfg: ForgettingConfig | None = None,
    ) -> None:
        self._db_nodes = db_nodes
        self._db_source_ids: dict[str, set[int]] = {
            nid: {s.event_id for s in srcs} for nid, srcs in db_node_sources.items()
        }
        self._db_edges = db_edges
        self._db_events = db_events
        self._db_distinct_pairs: set[tuple[str, str]] = {
            _canonical_pair(a, b) for a, b in db_distinct_pairs if a != b
        }
        self._existing_fingerprints: set[str] = set(existing_conflict_fingerprints)
        self._open_conflict_pairs: set[tuple[str, str]] = {
            _canonical_pair(a, b) for a, b in open_conflict_pairs if a != b
        }
        self._s_now = s_now
        self._forgetting_cfg = forgetting_cfg or ForgettingConfig()

    # ------------------------------------------------------------------
    # Effective state readers (DB + ShadowState)
    # ------------------------------------------------------------------

    def get_effective_node(
        self, node_id: str, shadow: ShadowState
    ) -> EffectiveNodeView | None:
        if node_id in shadow.updated_nodes:
            return shadow.updated_nodes[node_id]
        if node_id in shadow.created_nodes:
            return shadow.created_nodes[node_id]
        db_node = self._db_nodes.get(node_id)
        if db_node is None:
            return None
        return EffectiveNodeView.from_node(
            db_node, self._db_source_ids.get(node_id, ())
        )

    def _is_active_existing_db_node(
        self, node_id: str, shadow: ShadowState
    ) -> EffectiveNodeView | None:
        if node_id not in self._db_nodes:
            return None
        if node_id in shadow.archived_nodes or node_id in shadow.merged_drops:
            return None
        view = self.get_effective_node(node_id, shadow)
        if view is None or view.status != "active":
            return None
        return view

    def _get_effective_edge(
        self,
        src_id: str,
        dst_id: str,
        relation_type: str,
        shadow: ShadowState,
    ) -> EffectiveEdgeView | None:
        key = (src_id, dst_id, relation_type)
        if key in shadow.edges_overlay:
            return shadow.edges_overlay[key]
        db_edge = self._db_edges.get(key)
        if db_edge is None:
            return None
        return EffectiveEdgeView(
            src_id=db_edge.src_id,
            dst_id=db_edge.dst_id,
            relation_type=db_edge.relation_type,
            status=db_edge.status,
            trust_tier=db_edge.trust_tier,
            prior_weight=db_edge.prior_weight,
            source_event_id=db_edge.source_event_id,
            evidence_quote=db_edge.evidence_quote,
        )

    def _is_distinct_pair(self, a: str, b: str, shadow: ShadowState) -> bool:
        pair = _canonical_pair(a, b)
        return pair in self._db_distinct_pairs or pair in shadow.added_distinct_pairs

    def _register_conflict(
        self,
        shadow: ShadowState,
        conflicts_out: list[ConflictCandidate],
        candidate: ConflictCandidate,
    ) -> bool:
        """Deduplicate conflict by fingerprint; returns True if newly emitted."""
        if (
            candidate.fingerprint in self._existing_fingerprints
            or candidate.fingerprint in shadow.seen_conflict_fingerprints
        ):
            return False
        shadow.seen_conflict_fingerprints.add(candidate.fingerprint)
        conflicts_out.append(candidate)
        return True

    # ------------------------------------------------------------------
    # L2 provenance & evidence_quote helpers
    # ------------------------------------------------------------------

    def _validate_sources(
        self,
        raw_sources: Any,
        *,
        op_type: str,
        op_index: int,
        require_quote_for_ut: bool = True,
    ) -> tuple[TrustTier | None, list[dict[str, Any]], list[ValidationErrorDetail]]:
        """Validate sources=[{event_id, quote}] and compute effective_op_tier = min(tier)."""
        errors: list[ValidationErrorDetail] = []
        if not isinstance(raw_sources, list) or len(raw_sources) == 0:
            errors.append(
                ValidationErrorDetail(
                    op_type=op_type,
                    op_index=op_index,
                    field="sources",
                    error_code="INVALID_SOURCES",
                    hint="sources must be a non-empty list of {event_id, quote}",
                )
            )
            return None, [], errors

        normalized_sources: list[dict[str, Any]] = []
        ranks: list[int] = []
        for s_idx, item in enumerate(raw_sources):
            if not isinstance(item, dict):
                errors.append(
                    ValidationErrorDetail(
                        op_type=op_type,
                        op_index=op_index,
                        field=f"sources[{s_idx}]",
                        error_code="TYPE_ERROR",
                        hint="Each source must be an object {event_id, quote}",
                    )
                )
                continue
            eid = item.get("event_id")
            if not _is_positive_int(eid):
                errors.append(
                    ValidationErrorDetail(
                        op_type=op_type,
                        op_index=op_index,
                        field=f"sources[{s_idx}].event_id",
                        error_code="INVALID_EVENT_ID",
                        hint="event_id must be a positive integer (not bool)",
                    )
                )
                continue
            ev = self._db_events.get(eid)
            if ev is None:
                errors.append(
                    ValidationErrorDetail(
                        op_type=op_type,
                        op_index=op_index,
                        field=f"sources[{s_idx}].event_id",
                        error_code="EVENT_NOT_FOUND",
                        hint=f"Event {eid} does not exist in L2",
                    )
                )
                continue
            if ev.role == "system" or ev.sleep_status == "skipped":
                errors.append(
                    ValidationErrorDetail(
                        op_type=op_type,
                        op_index=op_index,
                        field=f"sources[{s_idx}].event_id",
                        error_code="FORBIDDEN_PROVENANCE_EVENT",
                        hint=(
                            f"Event {eid} (role={ev.role}, sleep_status={ev.sleep_status}) "
                            "cannot be used as L1 provenance"
                        ),
                    )
                )
                continue
            ranks.append(TRUST_RANK[ev.trust_tier])
            quote = item.get("quote")
            if quote is not None and not isinstance(quote, str):
                errors.append(
                    ValidationErrorDetail(
                        op_type=op_type,
                        op_index=op_index,
                        field=f"sources[{s_idx}].quote",
                        error_code="TYPE_ERROR",
                        hint="quote must be a string or null",
                    )
                )
                continue
            normalized_sources.append({"event_id": int(eid), "quote": quote})

        if errors:
            return None, [], errors

        effective_tier = _RANK_TO_TIER[min(ranks)]
        if require_quote_for_ut and effective_tier in ("U", "T"):
            for s_idx, src in enumerate(normalized_sources):
                ev = self._db_events[src["event_id"]]
                ok, reason = verify_evidence_quote(src.get("quote"), ev.content)
                if not ok:
                    errors.append(
                        ValidationErrorDetail(
                            op_type=op_type,
                            op_index=op_index,
                            field=f"sources[{s_idx}].quote",
                            error_code="INVALID_EVIDENCE_QUOTE",
                            hint=f"{reason} (event_id={ev.id})",
                        )
                    )
        if errors:
            return None, [], errors
        return effective_tier, normalized_sources, []

    def _validate_single_source_quote(
        self,
        event_id: Any,
        quote: Any,
        *,
        op_type: str,
        op_index: int,
    ) -> tuple[TrustTier | None, list[ValidationErrorDetail]]:
        errors: list[ValidationErrorDetail] = []
        if not _is_positive_int(event_id):
            errors.append(
                ValidationErrorDetail(
                    op_type=op_type,
                    op_index=op_index,
                    field="source_event_id",
                    error_code="INVALID_EVENT_ID",
                    hint="source_event_id must be a positive integer",
                )
            )
            return None, errors
        ev = self._db_events.get(event_id)
        if ev is None:
            errors.append(
                ValidationErrorDetail(
                    op_type=op_type,
                    op_index=op_index,
                    field="source_event_id",
                    error_code="EVENT_NOT_FOUND",
                    hint=f"Event {event_id} does not exist in L2",
                )
            )
            return None, errors
        if ev.role == "system" or ev.sleep_status == "skipped":
            errors.append(
                ValidationErrorDetail(
                    op_type=op_type,
                    op_index=op_index,
                    field="source_event_id",
                    error_code="FORBIDDEN_PROVENANCE_EVENT",
                    hint="system/skipped events cannot be used as L1 provenance",
                )
            )
            return None, errors
        if quote is not None and not isinstance(quote, str):
            errors.append(
                ValidationErrorDetail(
                    op_type=op_type,
                    op_index=op_index,
                    field="evidence_quote",
                    error_code="TYPE_ERROR",
                    hint="evidence_quote must be a string or null",
                )
            )
            return None, errors
        if ev.trust_tier in ("U", "T"):
            ok, reason = verify_evidence_quote(quote, ev.content)
            if not ok:
                errors.append(
                    ValidationErrorDetail(
                        op_type=op_type,
                        op_index=op_index,
                        field="evidence_quote",
                        error_code="INVALID_EVIDENCE_QUOTE",
                        hint=f"{reason} (event_id={ev.id})",
                    )
                )
                return None, errors
        return ev.trust_tier, []

    # ------------------------------------------------------------------
    # Phase 0: RecordUsed
    # ------------------------------------------------------------------

    def validate_phase0_used_in_answer(
        self,
        payload: Mapping[str, Any],
        *,
        shown_n1_n2_by_assistant_event_id: Mapping[int, set[str]],
    ) -> ValidatedPhase0Result:
        """Validate Phase 0 output supporting both canonical §6.3 `turns` and flat `used_nodes`."""
        errors: list[ValidationErrorDetail] = []
        allowed: list[dict[str, Any]] = []
        seen_pairs: set[tuple[int, str]] = set()

        def _validate_pair(asst_eid: Any, node_id: Any, idx: int, field_prefix: str) -> None:
            if not _is_positive_int(asst_eid):
                errors.append(
                    ValidationErrorDetail(
                        op_type="record_used_in_answer",
                        op_index=idx,
                        field=f"{field_prefix}assistant_event_id",
                        error_code="INVALID_EVENT_ID",
                        hint="assistant_event_id must be a positive int",
                    )
                )
                return
            if not _is_valid_id(node_id):
                errors.append(
                    ValidationErrorDetail(
                        op_type="record_used_in_answer",
                        op_index=idx,
                        field=f"{field_prefix}node_id",
                        error_code="INVALID_NODE_ID",
                        hint="node_id must be a non-empty identifier",
                    )
                )
                return
            whitelist = shown_n1_n2_by_assistant_event_id.get(asst_eid)
            if whitelist is None or node_id not in whitelist:
                errors.append(
                    ValidationErrorDetail(
                        op_type="record_used_in_answer",
                        op_index=idx,
                        field=f"{field_prefix}node_id",
                        error_code="NOT_IN_SHOWN_WHITELIST",
                        hint=(
                            f"node_id={node_id!r} was not in shown_n1_n2_ids "
                            f"of assistant_event_id={asst_eid}"
                        ),
                    )
                )
                return
            ev = self._db_events.get(asst_eid)
            if ev is None:
                errors.append(
                    ValidationErrorDetail(
                        op_type="record_used_in_answer",
                        op_index=idx,
                        field=f"{field_prefix}assistant_event_id",
                        error_code="EVENT_NOT_FOUND",
                        hint=f"Event {asst_eid} not found in L2",
                    )
                )
                return
            pair_key = (int(asst_eid), str(node_id))
            if pair_key in seen_pairs:
                return
            seen_pairs.add(pair_key)
            allowed.append(
                {
                    "assistant_event_id": int(asst_eid),
                    "event_seq": ev.event_seq,
                    "node_id": str(node_id),
                }
            )

        if "turns" in payload:
            turns = payload.get("turns")
            if not isinstance(turns, list):
                return ValidatedPhase0Result(
                    errors=(
                        ValidationErrorDetail(
                            op_type="record_used_in_answer",
                            op_index=0,
                            field="turns",
                            error_code="TYPE_ERROR",
                            hint="turns must be a list of {assistant_event_id, used_node_ids}",
                        ),
                    ),
                    allowed_items=(),
                )
            for idx, turn_item in enumerate(turns):
                if not isinstance(turn_item, dict):
                    errors.append(
                        ValidationErrorDetail(
                            op_type="record_used_in_answer",
                            op_index=idx,
                            field=f"turns[{idx}]",
                            error_code="TYPE_ERROR",
                            hint="Each turn entry must be an object",
                        )
                    )
                    continue
                asst_eid = turn_item.get("assistant_event_id")
                used_ids = turn_item.get("used_node_ids")
                if not _is_positive_int(asst_eid):
                    errors.append(
                        ValidationErrorDetail(
                            op_type="record_used_in_answer",
                            op_index=idx,
                            field="assistant_event_id",
                            error_code="INVALID_EVENT_ID",
                            hint="assistant_event_id must be a positive int",
                        )
                    )
                    continue
                if asst_eid not in shown_n1_n2_by_assistant_event_id:
                    errors.append(
                        ValidationErrorDetail(
                            op_type="record_used_in_answer",
                            op_index=idx,
                            field="assistant_event_id",
                            error_code="UNKNOWN_ASSISTANT_EVENT",
                            hint=f"assistant_event_id={asst_eid} is not in Phase 0 candidate turns",
                        )
                    )
                    continue
                if not isinstance(used_ids, list):
                    errors.append(
                        ValidationErrorDetail(
                            op_type="record_used_in_answer",
                            op_index=idx,
                            field="used_node_ids",
                            error_code="TYPE_ERROR",
                            hint="used_node_ids must be a list of node_id strings",
                        )
                    )
                    continue
                for n_idx, nid in enumerate(used_ids):
                    _validate_pair(asst_eid, nid, idx, f"used_node_ids[{n_idx}].")
            return ValidatedPhase0Result(errors=tuple(errors), allowed_items=tuple(allowed))

        items = payload.get("used_nodes")
        if not isinstance(items, list):
            return ValidatedPhase0Result(
                errors=(
                    ValidationErrorDetail(
                        op_type="record_used_in_answer",
                        op_index=0,
                        field="turns",
                        error_code="TYPE_ERROR",
                        hint="Payload must contain 'turns' (list of {assistant_event_id, used_node_ids})",
                    ),
                ),
                allowed_items=(),
            )

        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(
                    ValidationErrorDetail(
                        op_type="record_used_in_answer",
                        op_index=idx,
                        field="",
                        error_code="TYPE_ERROR",
                        hint="Each entry must be an object",
                    )
                )
                continue
            _validate_pair(item.get("assistant_event_id"), item.get("node_id"), idx, "")

        return ValidatedPhase0Result(errors=tuple(errors), allowed_items=tuple(allowed))

    # ------------------------------------------------------------------
    # Phase 1: Extract (strict array order §6.2)
    # ------------------------------------------------------------------

    def validate_phase1_extract(
        self,
        payload: Mapping[str, Any],
        shadow: ShadowState,
    ) -> ValidatedPhase1Result:
        errors: list[ValidationErrorDetail] = []
        conflicts: list[ConflictCandidate] = []

        array_keys = (
            "add_nodes",
            "update_nodes",
            "supersede_nodes",
            "reconsider_rejected",
            "add_edges",
            "deprecate_edges",
            "archive_nodes",
            "propose_l0_candidates",
        )
        for key in array_keys:
            val = payload.get(key, [])
            if not isinstance(val, list):
                errors.append(
                    ValidationErrorDetail(
                        op_type=key,
                        op_index=0,
                        field=key,
                        error_code="TYPE_ERROR",
                        hint=f"{key} must be a list",
                    )
                )
        if errors:
            return ValidatedPhase1Result(
                errors=tuple(errors),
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

        allowed_adds: list[dict[str, Any]] = []
        allowed_updates: list[dict[str, Any]] = []
        allowed_supersedes: list[dict[str, Any]] = []
        allowed_reconsiders: list[dict[str, Any]] = []
        allowed_add_edges: list[dict[str, Any]] = []
        allowed_dep_edges: list[dict[str, Any]] = []
        allowed_archives: list[dict[str, Any]] = []
        allowed_l0: list[dict[str, Any]] = []

        # 1. add_nodes
        seen_draft_ids: set[str] = set()
        for idx, op in enumerate(payload.get("add_nodes", [])):
            if not isinstance(op, dict):
                errors.append(
                    ValidationErrorDetail("add_node", idx, "", "TYPE_ERROR", "Must be an object")
                )
                continue
            draft_id = op.get("draft_id")
            if not _is_valid_id(draft_id):
                errors.append(
                    ValidationErrorDetail(
                        "add_node", idx, "draft_id", "INVALID_DRAFT_ID", "Non-empty ID required"
                    )
                )
                continue
            if draft_id in seen_draft_ids or draft_id in self._db_nodes or draft_id in shadow.created_nodes or draft_id in shadow.quarantined_drafts:
                errors.append(
                    ValidationErrorDetail(
                        "add_node",
                        idx,
                        "draft_id",
                        "DUPLICATE_OR_COLLIDING_DRAFT_ID",
                        f"draft_id {draft_id!r} must be unique and not collide with existing node_id",
                    )
                )
                continue
            node_type = op.get("node_type")
            if node_type not in ALLOWED_NODE_TYPES:
                errors.append(
                    ValidationErrorDetail(
                        "add_node", idx, "node_type", "INVALID_NODE_TYPE", f"Invalid {node_type!r}"
                    )
                )
                continue
            epistemic = op.get("epistemic_status", "confirmed")
            if epistemic not in ALLOWED_EPISTEMIC_STATUSES:
                errors.append(
                    ValidationErrorDetail(
                        "add_node",
                        idx,
                        "epistemic_status",
                        "INVALID_EPISTEMIC_STATUS",
                        f"Invalid {epistemic!r}",
                    )
                )
                continue
            title = op.get("title")
            n1_full = op.get("n1_full")
            if not _is_non_empty_str(title):
                errors.append(
                    ValidationErrorDetail("add_node", idx, "title", "EMPTY_FIELD", "title required")
                )
                continue
            if not _is_non_empty_str(n1_full):
                errors.append(
                    ValidationErrorDetail("add_node", idx, "n1_full", "EMPTY_FIELD", "n1_full required")
                )
                continue
            rationale = op.get("rationale")
            if rationale is not None and not isinstance(rationale, str):
                errors.append(
                    ValidationErrorDetail("add_node", idx, "rationale", "TYPE_ERROR", "string or null")
                )
                continue
            if node_type == "rejected_option" and not _is_non_empty_str(rationale):
                errors.append(
                    ValidationErrorDetail(
                        "add_node",
                        idx,
                        "rationale",
                        "MISSING_RATIONALE",
                        "rejected_option requires non-empty rationale",
                    )
                )
                continue
            triggers = op.get("triggers")
            if (
                not isinstance(triggers, list)
                or len(triggers) == 0
                or not all(_is_non_empty_str(t) for t in triggers)
            ):
                errors.append(
                    ValidationErrorDetail(
                        "add_node",
                        idx,
                        "triggers",
                        "INVALID_TRIGGERS",
                        "triggers must be a non-empty list of non-empty strings",
                    )
                )
                continue
            propose_l0_reason = op.get("propose_l0_reason")
            if propose_l0_reason is not None and not _is_non_empty_str(propose_l0_reason):
                errors.append(
                    ValidationErrorDetail(
                        "add_node",
                        idx,
                        "propose_l0_reason",
                        "EMPTY_PROPOSE_L0_REASON",
                        "propose_l0_reason must be null or a non-empty string",
                    )
                )
                continue
            # Sleep may never directly pin L0
            if op.get("l0_status") == "pinned":
                errors.append(
                    ValidationErrorDetail(
                        "add_node",
                        idx,
                        "l0_status",
                        "L0_AUTO_PIN_FORBIDDEN",
                        "Archivist sleep cannot set l0_status='pinned'",
                    )
                )
                continue
            cluster_id = op.get("cluster_id")
            if cluster_id is not None and not isinstance(cluster_id, str):
                errors.append(
                    ValidationErrorDetail("add_node", idx, "cluster_id", "TYPE_ERROR", "string or null")
                )
                continue

            tier, sources, src_errs = self._validate_sources(
                op.get("sources"), op_type="add_node", op_index=idx
            )
            if src_errs or tier is None:
                errors.extend(src_errs)
                continue

            seen_draft_ids.add(draft_id)
            l0_status = "candidate" if propose_l0_reason is not None else "none"
            max_src_seq = max(self._db_events[s["event_id"]].event_seq for s in sources)
            norm_op = {
                "draft_id": draft_id,
                "node_type": node_type,
                "title": title.strip(),
                "n1_full": n1_full.strip(),
                "rationale": rationale.strip() if isinstance(rationale, str) and rationale.strip() else None,
                "trust_tier": tier,
                "epistemic_status": epistemic,
                "cluster_id": cluster_id.strip() if isinstance(cluster_id, str) and cluster_id.strip() else None,
                "l0_status": l0_status,
                "l0_candidate_reason": propose_l0_reason.strip() if isinstance(propose_l0_reason, str) else None,
                "triggers": [t.strip() for t in triggers],
                "sources": sources,
                "created_event_seq": max_src_seq,
            }
            shadow.created_nodes[draft_id] = EffectiveNodeView(
                node_id=draft_id,
                node_type=node_type,
                title=norm_op["title"],
                n1_full=norm_op["n1_full"],
                rationale=norm_op["rationale"],
                trust_tier=tier,
                epistemic_status=epistemic,
                status="active",
                l0_status=l0_status,
                is_eviction_protected=False,
                cluster_id=norm_op["cluster_id"],
                created_event_seq=max_src_seq,
                sleep_cycles_survived=0,
                is_draft=True,
                source_event_ids={s["event_id"] for s in sources},
                triggers=list(norm_op["triggers"]),
            )
            shadow.created_payloads[draft_id] = norm_op
            allowed_adds.append(norm_op)

        # 2. update_nodes
        for idx, op in enumerate(payload.get("update_nodes", [])):
            if not isinstance(op, dict):
                errors.append(
                    ValidationErrorDetail("update_node", idx, "", "TYPE_ERROR", "Must be an object")
                )
                continue
            node_id = op.get("node_id")
            if not _is_valid_id(node_id):
                errors.append(
                    ValidationErrorDetail("update_node", idx, "node_id", "INVALID_NODE_ID", "Invalid node_id")
                )
                continue
            if node_id in shadow.created_nodes or node_id in shadow.quarantined_drafts:
                errors.append(
                    ValidationErrorDetail(
                        "update_node",
                        idx,
                        "node_id",
                        "DRAFT_ID_FORBIDDEN",
                        "update_node cannot target a draft_id from the current batch",
                    )
                )
                continue
            eff = self._is_active_existing_db_node(node_id, shadow)
            if eff is None:
                errors.append(
                    ValidationErrorDetail(
                        "update_node",
                        idx,
                        "node_id",
                        "NODE_NOT_ACTIVE",
                        f"Node {node_id!r} does not exist or is not active",
                    )
                )
                continue

            # Validate optional fields
            new_title = op.get("title")
            new_n1 = op.get("n1_full")
            new_rationale = op.get("rationale")
            new_epistemic = op.get("epistemic_status")
            new_cluster = op.get("cluster_id")
            add_triggers = op.get("add_triggers", [])

            if new_title is not None and not _is_non_empty_str(new_title):
                errors.append(
                    ValidationErrorDetail("update_node", idx, "title", "EMPTY_FIELD", "title cannot be blank")
                )
                continue
            if new_n1 is not None and not _is_non_empty_str(new_n1):
                errors.append(
                    ValidationErrorDetail("update_node", idx, "n1_full", "EMPTY_FIELD", "n1_full cannot be blank")
                )
                continue
            if new_epistemic is not None and new_epistemic not in ALLOWED_EPISTEMIC_STATUSES:
                errors.append(
                    ValidationErrorDetail(
                        "update_node", idx, "epistemic_status", "INVALID_EPISTEMIC_STATUS", f"Invalid {new_epistemic!r}"
                    )
                )
                continue
            if not isinstance(add_triggers, list) or not all(
                _is_non_empty_str(t) for t in add_triggers
            ):
                errors.append(
                    ValidationErrorDetail(
                        "update_node", idx, "add_triggers", "INVALID_TRIGGERS", "Must be list of non-empty strings"
                    )
                )
                continue
            if "node_type" in op and op["node_type"] is not None and op["node_type"] != eff.node_type:
                if eff.node_type == "rejected_option":
                    errors.append(
                        ValidationErrorDetail(
                            "update_node",
                            idx,
                            "node_type",
                            "REJECTED_OPTION_IMMUTABLE_TYPE",
                            "Cannot change node_type of rejected_option",
                        )
                    )
                    continue
            if new_rationale is not None and not isinstance(new_rationale, str):
                errors.append(
                    ValidationErrorDetail("update_node", idx, "rationale", "TYPE_ERROR", "rationale must be string or null")
                )
                continue
            if new_cluster is not None and not isinstance(new_cluster, str):
                errors.append(
                    ValidationErrorDetail("update_node", idx, "cluster_id", "TYPE_ERROR", "cluster_id must be string or null")
                )
                continue
            if eff.node_type == "rejected_option" and new_rationale is not None and not _is_non_empty_str(new_rationale):
                errors.append(
                    ValidationErrorDetail(
                        "update_node",
                        idx,
                        "rationale",
                        "CANNOT_CLEAR_RATIONALE",
                        "Cannot erase rationale on rejected_option",
                    )
                )
                continue

            tier, sources, src_errs = self._validate_sources(
                op.get("sources"), op_type="update_node", op_index=idx
            )
            if src_errs or tier is None:
                errors.extend(src_errs)
                continue

            src_eids = [s["event_id"] for s in sources]
            norm_op = {
                "node_id": node_id,
                "title": new_title.strip() if isinstance(new_title, str) else None,
                "n1_full": new_n1.strip() if isinstance(new_n1, str) else None,
                "rationale": new_rationale.strip() if isinstance(new_rationale, str) and new_rationale.strip() else None,
                "epistemic_status": new_epistemic,
                "cluster_id": new_cluster.strip() if isinstance(new_cluster, str) and new_cluster.strip() else None,
                "add_triggers": [t.strip() for t in add_triggers],
                "sources": sources,
                "effective_op_tier": tier,
            }

            # H1.2: L0 pinned cannot be auto-modified in sleep even at effective_op_tier == 'U'
            if eff.l0_status == "pinned" or TRUST_RANK[tier] < eff.protection_rank:
                fp = compute_conflict_fingerprint(
                    "blocked_by_trust",
                    op_type="update_node",
                    node_a_id=node_id,
                    source_event_ids=src_eids,
                )
                reason = (
                    "Automatic update_node on L0 pinned node is forbidden in sleep"
                    if eff.l0_status == "pinned"
                    else f"Tier {tier} cannot modify protected node {node_id} (rank={eff.protection_rank})"
                )
                self._register_conflict(
                    shadow,
                    conflicts,
                    ConflictCandidate(
                        conflict_type="blocked_by_trust",
                        node_a_id=node_id,
                        node_b_id=None,
                        source_event_id=src_eids[0],
                        fingerprint=fp,
                        description=reason,
                        proposed_payload={"op_type": "update_node", "op": norm_op},
                    ),
                )
                continue

            # ALLOW: monotonic trust promotion + sequential update in ShadowState.updated_nodes
            updated_view = eff.copy()
            new_tier = _RANK_TO_TIER[max(TRUST_RANK[eff.trust_tier], TRUST_RANK[tier])]
            updated_view.trust_tier = new_tier
            if norm_op["title"] is not None:
                updated_view.title = norm_op["title"]
            if norm_op["n1_full"] is not None:
                updated_view.n1_full = norm_op["n1_full"]
            if norm_op["rationale"] is not None:
                updated_view.rationale = norm_op["rationale"]
            if norm_op["epistemic_status"] is not None:
                updated_view.epistemic_status = norm_op["epistemic_status"]
            if norm_op["cluster_id"] is not None:
                updated_view.cluster_id = norm_op["cluster_id"]
            updated_view.source_event_ids.update(src_eids)
            updated_view.triggers.extend(norm_op["add_triggers"])
            shadow.updated_nodes[node_id] = updated_view

            norm_op["new_trust_tier"] = new_tier
            allowed_updates.append(norm_op)

        # 3. supersede_nodes
        for idx, op in enumerate(payload.get("supersede_nodes", [])):
            self._validate_replace_op(
                op=op,
                idx=idx,
                op_type="supersede_node",
                old_field="old_node_id",
                shadow=shadow,
                errors=errors,
                conflicts=conflicts,
                allowed_out=allowed_supersedes,
            )

        # 4. reconsider_rejected
        for idx, op in enumerate(payload.get("reconsider_rejected", [])):
            self._validate_replace_op(
                op=op,
                idx=idx,
                op_type="reconsider_rejected",
                old_field="old_rejected_node_id",
                shadow=shadow,
                errors=errors,
                conflicts=conflicts,
                allowed_out=allowed_reconsiders,
            )

        # Filter quarantined drafts out of allowed_adds (they stay inside conflict proposed_payload)
        allowed_adds = [
            a for a in allowed_adds if a["draft_id"] not in shadow.quarantined_drafts
        ]

        # 5. add_edges
        for idx, op in enumerate(payload.get("add_edges", [])):
            if not isinstance(op, dict):
                errors.append(
                    ValidationErrorDetail("add_edge", idx, "", "TYPE_ERROR", "Must be an object")
                )
                continue
            src_id = op.get("src_id")
            dst_id = op.get("dst_id")
            rel = op.get("relation_type")
            prior_weight = op.get("prior_weight", 0.35)

            if not _is_valid_id(src_id) or not _is_valid_id(dst_id):
                errors.append(
                    ValidationErrorDetail("add_edge", idx, "src_id/dst_id", "INVALID_NODE_ID", "Valid IDs required")
                )
                continue
            if src_id == dst_id:
                errors.append(
                    ValidationErrorDetail("add_edge", idx, "dst_id", "SELF_LOOP_FORBIDDEN", "src_id != dst_id")
                )
                continue
            if rel not in ALLOWED_RELATION_TYPES:
                errors.append(
                    ValidationErrorDetail("add_edge", idx, "relation_type", "INVALID_RELATION", f"Invalid {rel!r}")
                )
                continue
            if not _is_finite_float(prior_weight) or not (0.0 <= float(prior_weight) <= 1.0):
                errors.append(
                    ValidationErrorDetail(
                        "add_edge", idx, "prior_weight", "INVALID_WEIGHT", "prior_weight must be in [0.0, 1.0]"
                    )
                )
                continue

            # Guard json_object_fallback: 'supersedes' with any draft_id -> immediate REJECT_RETRY
            src_is_draft = src_id in shadow.created_nodes or src_id in shadow.quarantined_drafts
            dst_is_draft = dst_id in shadow.created_nodes or dst_id in shadow.quarantined_drafts
            if rel == "supersedes" and (src_is_draft or dst_is_draft):
                errors.append(
                    ValidationErrorDetail(
                        "add_edge",
                        idx,
                        "relation_type",
                        "SUPERSEDES_WITH_DRAFT_FORBIDDEN",
                        "Use supersede_nodes or reconsider_rejected instead of add_edge(supersedes) with draft_id",
                    )
                )
                continue

            tier, src_errs = self._validate_single_source_quote(
                op.get("source_event_id"),
                op.get("evidence_quote"),
                op_type="add_edge",
                op_index=idx,
            )
            if src_errs or tier is None:
                errors.extend(src_errs)
                continue

            src_quarantined = src_id in shadow.quarantined_drafts
            dst_quarantined = dst_id in shadow.quarantined_drafts

            # Validate existence of non-quarantined endpoints
            if not src_quarantined and not src_is_draft:
                if self._is_active_existing_db_node(src_id, shadow) is None:
                    errors.append(
                        ValidationErrorDetail("add_edge", idx, "src_id", "NODE_NOT_ACTIVE", f"Unknown/inactive {src_id!r}")
                    )
                    continue
            if not dst_quarantined and not dst_is_draft:
                if self._is_active_existing_db_node(dst_id, shadow) is None:
                    errors.append(
                        ValidationErrorDetail("add_edge", idx, "dst_id", "NODE_NOT_ACTIVE", f"Unknown/inactive {dst_id!r}")
                    )
                    continue

            norm_edge = {
                "src_id": src_id,
                "dst_id": dst_id,
                "relation_type": rel,
                "prior_weight": float(prior_weight),
                "trust_tier": tier,
                "source_event_id": int(op["source_event_id"]),
                "evidence_quote": op.get("evidence_quote"),
            }

            # H1.6: Cross-quarantine edges dropped cleanly to protect FK on manual resolve_conflict
            if src_quarantined and dst_quarantined:
                shadow.dropped_cross_quarantine_edges.append(norm_edge)
                continue
            if src_quarantined or dst_quarantined:
                q_draft = src_id if src_quarantined else dst_id
                q_payload = shadow.quarantined_conflicts.get(q_draft)
                if q_payload is not None:
                    q_payload.setdefault("dependent_edges", []).append(norm_edge)
                continue

            # Destructive add_edge(supersedes) between existing nodes against U/L0 pinned -> BLOCK_BY_TRUST
            if rel == "supersedes":
                dst_view = self.get_effective_node(dst_id, shadow)
                if dst_view is not None and (
                    dst_view.l0_status == "pinned"
                    or TRUST_RANK[tier] < dst_view.protection_rank
                ):
                    fp = compute_conflict_fingerprint(
                        "blocked_by_trust",
                        op_type="add_edge",
                        node_a_id=src_id,
                        node_b_id=dst_id,
                        relation_type=rel,
                        source_event_ids=[norm_edge["source_event_id"]],
                    )
                    self._register_conflict(
                        shadow,
                        conflicts,
                        ConflictCandidate(
                            conflict_type="blocked_by_trust",
                            node_a_id=src_id,
                            node_b_id=dst_id,
                            source_event_id=norm_edge["source_event_id"],
                            fingerprint=fp,
                            description=f"Cannot add supersedes edge onto protected node {dst_id}",
                            proposed_payload={"op_type": "add_edge", "op": norm_edge},
                        ),
                    )
                    continue

            # H2.4: Check collision against DB + ShadowState.edges_overlay
            existing_edge = self._get_effective_edge(src_id, dst_id, rel, shadow)
            if existing_edge is not None:
                if existing_edge.status == "deprecated":
                    if TRUST_RANK[tier] < TRUST_RANK[existing_edge.trust_tier]:
                        fp = compute_conflict_fingerprint(
                            "blocked_by_trust",
                            op_type="add_edge",
                            node_a_id=src_id,
                            node_b_id=dst_id,
                            relation_type=rel,
                            source_event_ids=[norm_edge["source_event_id"]],
                        )
                        self._register_conflict(
                            shadow,
                            conflicts,
                            ConflictCandidate(
                                conflict_type="blocked_by_trust",
                                node_a_id=src_id,
                                node_b_id=dst_id,
                                source_event_id=norm_edge["source_event_id"],
                                fingerprint=fp,
                                description=(
                                    f"Tier {tier} cannot reactivate deprecated {rel} edge "
                                    f"of tier {existing_edge.trust_tier}"
                                ),
                                proposed_payload={"op_type": "add_edge", "op": norm_edge},
                            ),
                        )
                        continue
                    # Reactivate deprecated edge with monotonic tier
                    new_tier = _RANK_TO_TIER[
                        max(TRUST_RANK[existing_edge.trust_tier], TRUST_RANK[tier])
                    ]
                    shadow.edges_overlay[(src_id, dst_id, rel)] = EffectiveEdgeView(
                        src_id=src_id,
                        dst_id=dst_id,
                        relation_type=rel,
                        status="active",
                        trust_tier=new_tier,
                        prior_weight=norm_edge["prior_weight"],
                        source_event_id=norm_edge["source_event_id"],
                        evidence_quote=norm_edge["evidence_quote"],
                    )
                    allowed_add_edges.append(norm_edge)
                    continue

                # existing_edge.status == 'active'
                if TRUST_RANK[tier] < TRUST_RANK[existing_edge.trust_tier]:
                    # Safe no-op: do not downgrade tier or overwrite higher-rank metadata
                    continue
                if TRUST_RANK[tier] == TRUST_RANK[existing_edge.trust_tier]:
                    new_weight = max(existing_edge.prior_weight, norm_edge["prior_weight"])
                    new_src_eid = (
                        existing_edge.source_event_id
                        if existing_edge.source_event_id is not None
                        else norm_edge["source_event_id"]
                    )
                    new_quote = (
                        existing_edge.evidence_quote
                        if existing_edge.evidence_quote
                        else norm_edge["evidence_quote"]
                    )
                    shadow.edges_overlay[(src_id, dst_id, rel)] = EffectiveEdgeView(
                        src_id=src_id,
                        dst_id=dst_id,
                        relation_type=rel,
                        status="active",
                        trust_tier=existing_edge.trust_tier,
                        prior_weight=new_weight,
                        source_event_id=new_src_eid,
                        evidence_quote=new_quote,
                    )
                else:
                    # Strictly higher rank promotes trust_tier and updates metadata
                    shadow.edges_overlay[(src_id, dst_id, rel)] = EffectiveEdgeView(
                        src_id=src_id,
                        dst_id=dst_id,
                        relation_type=rel,
                        status="active",
                        trust_tier=tier,
                        prior_weight=norm_edge["prior_weight"],
                        source_event_id=norm_edge["source_event_id"],
                        evidence_quote=norm_edge["evidence_quote"],
                    )
                allowed_add_edges.append(norm_edge)
                continue

            # Brand new edge
            shadow.edges_overlay[(src_id, dst_id, rel)] = EffectiveEdgeView(
                src_id=src_id,
                dst_id=dst_id,
                relation_type=rel,
                status="active",
                trust_tier=tier,
                prior_weight=norm_edge["prior_weight"],
                source_event_id=norm_edge["source_event_id"],
                evidence_quote=norm_edge["evidence_quote"],
            )
            allowed_add_edges.append(norm_edge)

        # 6. deprecate_edges
        for idx, op in enumerate(payload.get("deprecate_edges", [])):
            if not isinstance(op, dict):
                errors.append(
                    ValidationErrorDetail("deprecate_edge", idx, "", "TYPE_ERROR", "Must be an object")
                )
                continue
            src_id = op.get("src_id")
            dst_id = op.get("dst_id")
            rel = op.get("relation_type")
            if not _is_valid_id(src_id) or not _is_valid_id(dst_id):
                errors.append(
                    ValidationErrorDetail("deprecate_edge", idx, "src_id/dst_id", "INVALID_NODE_ID", "Valid IDs required")
                )
                continue
            if (
                src_id in shadow.created_nodes
                or src_id in shadow.quarantined_drafts
                or dst_id in shadow.created_nodes
                or dst_id in shadow.quarantined_drafts
            ):
                errors.append(
                    ValidationErrorDetail(
                        "deprecate_edge", idx, "src_id/dst_id", "DRAFT_ID_FORBIDDEN", "Cannot deprecate edge on draft_id"
                    )
                )
                continue
            if rel not in ALLOWED_RELATION_TYPES:
                errors.append(
                    ValidationErrorDetail("deprecate_edge", idx, "relation_type", "INVALID_RELATION", f"Invalid {rel!r}")
                )
                continue
            existing_edge = self._get_effective_edge(src_id, dst_id, rel, shadow)
            if existing_edge is None:
                errors.append(
                    ValidationErrorDetail(
                        "deprecate_edge", idx, "", "EDGE_NOT_FOUND", f"Edge ({src_id}, {dst_id}, {rel}) not found"
                    )
                )
                continue

            tier, sources, src_errs = self._validate_sources(
                op.get("sources"), op_type="deprecate_edge", op_index=idx
            )
            if src_errs or tier is None:
                errors.extend(src_errs)
                continue

            src_eids = [s["event_id"] for s in sources]
            norm_dep = {
                "src_id": src_id,
                "dst_id": dst_id,
                "relation_type": rel,
                "sources": sources,
                "effective_op_tier": tier,
            }
            if TRUST_RANK[tier] < TRUST_RANK[existing_edge.trust_tier]:
                fp = compute_conflict_fingerprint(
                    "blocked_by_trust",
                    op_type="deprecate_edge",
                    node_a_id=src_id,
                    node_b_id=dst_id,
                    relation_type=rel,
                    source_event_ids=src_eids,
                )
                self._register_conflict(
                    shadow,
                    conflicts,
                    ConflictCandidate(
                        conflict_type="blocked_by_trust",
                        node_a_id=src_id,
                        node_b_id=dst_id,
                        source_event_id=src_eids[0],
                        fingerprint=fp,
                        description=(
                            f"Tier {tier} cannot deprecate {rel} edge of tier {existing_edge.trust_tier}"
                        ),
                        proposed_payload={"op_type": "deprecate_edge", "op": norm_dep},
                    ),
                )
                continue

            new_tier = _RANK_TO_TIER[
                max(TRUST_RANK[existing_edge.trust_tier], TRUST_RANK[tier])
            ]
            norm_dep["new_trust_tier"] = new_tier
            shadow.edges_overlay[(src_id, dst_id, rel)] = EffectiveEdgeView(
                src_id=src_id,
                dst_id=dst_id,
                relation_type=rel,
                status="deprecated",
                trust_tier=new_tier,
                prior_weight=existing_edge.prior_weight,
                source_event_id=sources[0]["event_id"],
                evidence_quote=sources[0].get("quote"),
            )
            allowed_dep_edges.append(norm_dep)

        # 7. archive_nodes (LLM-initiated)
        for idx, op in enumerate(payload.get("archive_nodes", [])):
            if not isinstance(op, dict):
                errors.append(
                    ValidationErrorDetail("archive_node", idx, "", "TYPE_ERROR", "Must be an object")
                )
                continue
            node_id = op.get("node_id")
            reason = op.get("reason")
            if not _is_valid_id(node_id):
                errors.append(
                    ValidationErrorDetail("archive_node", idx, "node_id", "INVALID_NODE_ID", "Invalid node_id")
                )
                continue
            if node_id in shadow.created_nodes or node_id in shadow.quarantined_drafts:
                errors.append(
                    ValidationErrorDetail(
                        "archive_node", idx, "node_id", "DRAFT_ID_FORBIDDEN", "Cannot archive draft_id"
                    )
                )
                continue
            if not _is_non_empty_str(reason):
                errors.append(
                    ValidationErrorDetail("archive_node", idx, "reason", "EMPTY_FIELD", "reason required")
                )
                continue
            eff = self._is_active_existing_db_node(node_id, shadow)
            if eff is None:
                errors.append(
                    ValidationErrorDetail("archive_node", idx, "node_id", "NODE_NOT_ACTIVE", f"Inactive/unknown {node_id!r}")
                )
                continue

            tier, sources, src_errs = self._validate_sources(
                op.get("sources"), op_type="archive_node", op_index=idx
            )
            if src_errs or tier is None:
                errors.extend(src_errs)
                continue

            src_eids = [s["event_id"] for s in sources]
            norm_arch = {
                "node_id": node_id,
                "reason": reason.strip(),
                "sources": sources,
                "effective_op_tier": tier,
            }

            if eff.node_type == "rejected_option":
                errors.append(
                    ValidationErrorDetail(
                        "archive_node",
                        idx,
                        "node_id",
                        "REJECTED_OPTION_ARCHIVE_FORBIDDEN",
                        "Use reconsider_rejected to supersede a rejected_option",
                    )
                )
                continue

            if eff.l0_status == "pinned" or eff.is_eviction_protected or TRUST_RANK[tier] < eff.protection_rank:
                fp = compute_conflict_fingerprint(
                    "blocked_by_trust",
                    op_type="archive_node",
                    node_a_id=node_id,
                    source_event_ids=src_eids,
                )
                self._register_conflict(
                    shadow,
                    conflicts,
                    ConflictCandidate(
                        conflict_type="blocked_by_trust",
                        node_a_id=node_id,
                        node_b_id=None,
                        source_event_id=src_eids[0],
                        fingerprint=fp,
                        description=f"Tier {tier} cannot archive protected node {node_id}",
                        proposed_payload={"op_type": "archive_node", "op": norm_arch},
                    ),
                )
                continue

            # Immunity check for LLM-initiated archive_node (§3.4) using effective tier from ShadowState
            eff_node_for_age = replace(
                self._db_nodes[node_id],
                trust_tier=eff.trust_tier,
                epistemic_status=eff.epistemic_status,  # type: ignore[arg-type]
                l0_status=eff.l0_status,  # type: ignore[arg-type]
                is_eviction_protected=eff.is_eviction_protected,
            )
            age_events = self._s_now - eff.created_event_seq
            if (
                eff.sleep_cycles_survived < self._forgetting_cfg.min_sleep_cycles
                or age_events < min_age_events_for_node(eff_node_for_age, self._forgetting_cfg)
            ):
                errors.append(
                    ValidationErrorDetail(
                        "archive_node",
                        idx,
                        "node_id",
                        "NODE_UNDER_IMMUNITY",
                        f"Node {node_id!r} is still under immunity and cannot be archived by LLM",
                    )
                )
                continue

            shadow.archived_nodes.add(node_id)
            allowed_archives.append(norm_arch)

        # 8. propose_l0_candidates
        for idx, op in enumerate(payload.get("propose_l0_candidates", [])):
            if not isinstance(op, dict):
                errors.append(
                    ValidationErrorDetail("propose_l0_candidate", idx, "", "TYPE_ERROR", "Must be an object")
                )
                continue
            node_id = op.get("node_id")
            reason = op.get("reason")
            if not _is_valid_id(node_id):
                errors.append(
                    ValidationErrorDetail("propose_l0_candidate", idx, "node_id", "INVALID_NODE_ID", "Invalid node_id")
                )
                continue
            if not _is_non_empty_str(reason):
                errors.append(
                    ValidationErrorDetail("propose_l0_candidate", idx, "reason", "EMPTY_FIELD", "reason required")
                )
                continue
            if node_id in shadow.quarantined_drafts:
                q_payload = shadow.quarantined_conflicts.get(node_id)
                if q_payload is not None:
                    q_payload["propose_l0_reason"] = reason.strip()
                continue
            eff = self.get_effective_node(node_id, shadow)
            if (
                eff is None
                or eff.status != "active"
                or node_id in shadow.archived_nodes
                or node_id in shadow.merged_drops
            ):
                errors.append(
                    ValidationErrorDetail(
                        "propose_l0_candidate", idx, "node_id", "NODE_NOT_ACTIVE", f"Inactive/unknown {node_id!r}"
                    )
                )
                continue
            if eff.l0_status in ("pinned", "dismissed"):
                # Safe no-op: never reopen dismissed or alter pinned
                continue
            allowed_l0.append({"node_id": node_id, "reason": reason.strip()})

        return ValidatedPhase1Result(
            errors=tuple(errors),
            allowed_add_nodes=tuple(allowed_adds),
            allowed_update_nodes=tuple(allowed_updates),
            allowed_supersede_nodes=tuple(allowed_supersedes),
            allowed_reconsider_rejected=tuple(allowed_reconsiders),
            allowed_add_edges=tuple(allowed_add_edges),
            allowed_deprecate_edges=tuple(allowed_dep_edges),
            allowed_archive_nodes=tuple(allowed_archives),
            allowed_propose_l0=tuple(allowed_l0),
            conflicts=tuple(conflicts),
            dropped_cross_quarantine_edges=tuple(shadow.dropped_cross_quarantine_edges),
        )

    def _validate_replace_op(
        self,
        *,
        op: Any,
        idx: int,
        op_type: str,
        old_field: str,
        shadow: ShadowState,
        errors: list[ValidationErrorDetail],
        conflicts: list[ConflictCandidate],
        allowed_out: list[dict[str, Any]],
    ) -> None:
        if not isinstance(op, dict):
            errors.append(
                ValidationErrorDetail(op_type, idx, "", "TYPE_ERROR", "Must be an object")
            )
            return
        old_id = op.get(old_field)
        new_draft_id = op.get("new_node_draft_id")
        if not _is_valid_id(old_id):
            errors.append(
                ValidationErrorDetail(op_type, idx, old_field, "INVALID_NODE_ID", "Invalid old node_id")
            )
            return
        if not _is_valid_id(new_draft_id):
            errors.append(
                ValidationErrorDetail(op_type, idx, "new_node_draft_id", "INVALID_DRAFT_ID", "Invalid draft_id")
            )
            return
        if new_draft_id in shadow.used_drafts_in_replace:
            errors.append(
                ValidationErrorDetail(
                    op_type,
                    idx,
                    "new_node_draft_id",
                    "DUPLICATE_DRAFT_USAGE",
                    f"draft_id {new_draft_id!r} can be used at most once across supersede_nodes + reconsider_rejected",
                )
            )
            return
        if new_draft_id not in shadow.created_nodes:
            errors.append(
                ValidationErrorDetail(
                    op_type,
                    idx,
                    "new_node_draft_id",
                    "DRAFT_NOT_FOUND",
                    f"new_node_draft_id {new_draft_id!r} must reference an add_node draft in this batch",
                )
            )
            return

        eff_old = self._is_active_existing_db_node(old_id, shadow)
        if eff_old is None:
            errors.append(
                ValidationErrorDetail(op_type, idx, old_field, "NODE_NOT_ACTIVE", f"Inactive/unknown {old_id!r}")
            )
            return

        if op_type == "supersede_node" and eff_old.node_type == "rejected_option":
            errors.append(
                ValidationErrorDetail(
                    op_type,
                    idx,
                    old_field,
                    "USE_RECONSIDER_REJECTED",
                    "supersede_node is forbidden on rejected_option; use reconsider_rejected",
                )
            )
            return
        if op_type == "reconsider_rejected" and eff_old.node_type != "rejected_option":
            errors.append(
                ValidationErrorDetail(
                    op_type,
                    idx,
                    old_field,
                    "NOT_REJECTED_OPTION",
                    "reconsider_rejected requires target node_type == 'rejected_option'",
                )
            )
            return

        tier, sources, src_errs = self._validate_sources(
            op.get("sources"), op_type=op_type, op_index=idx
        )
        if src_errs or tier is None:
            errors.extend(src_errs)
            return

        # Mark draft as consumed by replace operation (prevents reuse even if quarantined)
        shadow.used_drafts_in_replace.add(new_draft_id)
        src_eids = [s["event_id"] for s in sources]
        norm_op = {
            old_field: old_id,
            "new_node_draft_id": new_draft_id,
            "sources": sources,
            "effective_op_tier": tier,
        }

        blocked = False
        reason = ""
        if eff_old.l0_status == "pinned":
            blocked = True
            reason = f"Automatic {op_type} on L0 pinned node {old_id} is forbidden in sleep"
        elif op_type == "reconsider_rejected" and tier != "U":
            blocked = True
            reason = f"reconsider_rejected requires tier U, got {tier}"
        elif TRUST_RANK[tier] < eff_old.protection_rank:
            blocked = True
            reason = f"Tier {tier} cannot {op_type} node {old_id} (rank={eff_old.protection_rank})"

        if blocked:
            fp = compute_conflict_fingerprint(
                "blocked_by_trust",
                op_type=op_type,
                node_a_id=old_id,
                source_event_ids=src_eids,
            )
            # H1.6: Move new_node_draft_id from created_nodes into quarantined_drafts BEFORE add_edges
            shadow.created_nodes.pop(new_draft_id, None)
            draft_payload = shadow.created_payloads.pop(new_draft_id, None)
            shadow.quarantined_drafts[new_draft_id] = fp
            conflict_payload: dict[str, Any] = {
                "op_type": op_type,
                "op": norm_op,
                "quarantined_draft": draft_payload,
                "dependent_edges": [],
            }
            registered = self._register_conflict(
                shadow,
                conflicts,
                ConflictCandidate(
                    conflict_type="blocked_by_trust",
                    node_a_id=old_id,
                    node_b_id=None,
                    source_event_id=src_eids[0],
                    fingerprint=fp,
                    description=reason,
                    proposed_payload=conflict_payload,
                ),
            )
            if registered:
                shadow.quarantined_conflicts[new_draft_id] = conflict_payload
            return

        # ALLOW
        shadow.archived_nodes.add(old_id)
        shadow.edges_overlay[(new_draft_id, old_id, "supersedes")] = EffectiveEdgeView(
            src_id=new_draft_id,
            dst_id=old_id,
            relation_type="supersedes",
            status="active",
            trust_tier=tier,
            prior_weight=0.5,
            source_event_id=src_eids[0],
            evidence_quote=sources[0].get("quote"),
        )
        allowed_out.append(norm_op)

    # ------------------------------------------------------------------
    # Phase 2: Resolve (strict order: distinct_marks -> merges)
    # ------------------------------------------------------------------

    def validate_phase2_resolve(
        self,
        payload: Mapping[str, Any],
        shadow: ShadowState,
        *,
        allowed_structural_merge_pairs: Iterable[tuple[str, str]],
    ) -> ValidatedPhase2Result:
        errors: list[ValidationErrorDetail] = []
        conflicts: list[ConflictCandidate] = []
        allowed_distinct: list[dict[str, Any]] = []
        allowed_merges: list[dict[str, Any]] = []

        allowed_pair_set: set[tuple[str, str]] = {
            _canonical_pair(a, b) for a, b in allowed_structural_merge_pairs if a != b
        }

        distinct_raw = payload.get("distinct_marks", [])
        merges_raw = payload.get("merges", [])
        if not isinstance(distinct_raw, list):
            errors.append(
                ValidationErrorDetail("distinct_marks", 0, "distinct_marks", "TYPE_ERROR", "Must be a list")
            )
        if not isinstance(merges_raw, list):
            errors.append(
                ValidationErrorDetail("merges", 0, "merges", "TYPE_ERROR", "Must be a list")
            )
        if errors:
            return ValidatedPhase2Result(
                errors=tuple(errors),
                allowed_distinct_marks=(),
                allowed_merges=(),
                conflicts=(),
            )

        # 1. distinct_marks (strictly BEFORE merges!)
        for idx, op in enumerate(distinct_raw):
            if not isinstance(op, dict):
                errors.append(
                    ValidationErrorDetail("mark_distinct", idx, "", "TYPE_ERROR", "Must be an object")
                )
                continue
            a = op.get("node_a")
            b = op.get("node_b")
            reason = op.get("reason")
            if not _is_valid_id(a) or not _is_valid_id(b) or a == b:
                errors.append(
                    ValidationErrorDetail("mark_distinct", idx, "node_a/node_b", "INVALID_PAIR", "Distinct valid IDs required")
                )
                continue
            if a not in self._db_nodes or b not in self._db_nodes:
                errors.append(
                    ValidationErrorDetail("mark_distinct", idx, "node_a/node_b", "NODE_NOT_FOUND", "Both nodes must exist")
                )
                continue
            if not _is_non_empty_str(reason):
                errors.append(
                    ValidationErrorDetail("mark_distinct", idx, "reason", "EMPTY_FIELD", "reason required")
                )
                continue
            ca, cb = _canonical_pair(a, b)
            shadow.added_distinct_pairs.add((ca, cb))
            allowed_distinct.append({"node_a": ca, "node_b": cb, "reason": reason.strip()})

        # 2. merges
        for idx, op in enumerate(merges_raw):
            if not isinstance(op, dict):
                errors.append(
                    ValidationErrorDetail("merge_nodes", idx, "", "TYPE_ERROR", "Must be an object")
                )
                continue
            keep_id = op.get("keep_id")
            drop_id = op.get("drop_id")
            if not _is_valid_id(keep_id) or not _is_valid_id(drop_id) or keep_id == drop_id:
                errors.append(
                    ValidationErrorDetail("merge_nodes", idx, "keep_id/drop_id", "INVALID_PAIR", "keep_id != drop_id required")
                )
                continue

            keep_view = self._is_active_existing_db_node(keep_id, shadow)
            drop_view = self._is_active_existing_db_node(drop_id, shadow)
            if keep_view is None or drop_view is None:
                errors.append(
                    ValidationErrorDetail(
                        "merge_nodes",
                        idx,
                        "keep_id/drop_id",
                        "NODE_NOT_ACTIVE",
                        f"Both keep_id={keep_id!r} and drop_id={drop_id!r} must be active existing DB nodes",
                    )
                )
                continue

            canon = _canonical_pair(keep_id, drop_id)
            if self._is_distinct_pair(keep_id, drop_id, shadow):
                errors.append(
                    ValidationErrorDetail(
                        "merge_nodes",
                        idx,
                        "keep_id/drop_id",
                        "DISTINCT_PAIR_FORBIDDEN",
                        f"Pair {canon} is in distinct_pairs (including projected pairs in ShadowState)",
                    )
                )
                continue
            if canon in self._open_conflict_pairs:
                errors.append(
                    ValidationErrorDetail(
                        "merge_nodes",
                        idx,
                        "keep_id/drop_id",
                        "OPEN_CONFLICT_EXISTS",
                        f"Pair {canon} already has an open conflict",
                    )
                )
                continue

            # Rule 3: rejected_option isolation
            both_rejected = (
                keep_view.node_type == "rejected_option"
                and drop_view.node_type == "rejected_option"
            )
            if (keep_view.node_type == "rejected_option") != (
                drop_view.node_type == "rejected_option"
            ):
                errors.append(
                    ValidationErrorDetail(
                        "merge_nodes",
                        idx,
                        "keep_id/drop_id",
                        "INCOMPATIBLE_NODE_TYPES",
                        "Cannot merge rejected_option with a regular node",
                    )
                )
                continue

            # Validate optional text fields + add_triggers type guards
            merged_title = op.get("merged_title")
            merged_n1 = op.get("merged_n1_full")
            merged_rationale = op.get("merged_rationale")
            add_triggers = op.get("add_triggers", [])
            if not isinstance(add_triggers, list) or not all(
                _is_non_empty_str(t) for t in add_triggers
            ):
                errors.append(
                    ValidationErrorDetail(
                        "merge_nodes", idx, "add_triggers", "INVALID_TRIGGERS", "Must be list of non-empty strings"
                    )
                )
                continue
            for fname, fval in (
                ("merged_title", merged_title),
                ("merged_n1_full", merged_n1),
                ("merged_rationale", merged_rationale),
            ):
                if fval is not None and not _is_non_empty_str(fval):
                    errors.append(
                        ValidationErrorDetail(
                            "merge_nodes", idx, fname, "EMPTY_FIELD", f"{fname} must be null or non-empty string"
                        )
                    )
                    break
            else:
                pass
            if errors and errors[-1].op_type == "merge_nodes" and errors[-1].op_index == idx:
                continue

            # Optional sources (structural merge vs sourced merge — Option S1)
            raw_sources = op.get("sources")
            has_new_sources = raw_sources is not None and (
                not isinstance(raw_sources, list) or len(raw_sources) > 0
            )
            op_tier: TrustTier | None = None
            validated_sources: list[dict[str, Any]] = []
            if has_new_sources:
                op_tier, validated_sources, src_errs = self._validate_sources(
                    raw_sources,
                    op_type="merge_nodes",
                    op_index=idx,
                    require_quote_for_ut=True,  # New L2 sources on U/T merge require verbatim quote (§3.1 п. 3)
                )
                if src_errs or op_tier is None:
                    errors.extend(src_errs)
                    continue
            else:
                if canon not in allowed_pair_set:
                    errors.append(
                        ValidationErrorDetail(
                            "merge_nodes",
                            idx,
                            "sources",
                            "PAIR_NOT_IN_DEDUP_QUEUE",
                            "Structural merge with empty sources is allowed ONLY for pairs in allowed_structural_merge_pairs",
                        )
                    )
                    continue

            norm_merge = {
                "keep_id": keep_id,
                "drop_id": drop_id,
                "merged_title": merged_title.strip() if isinstance(merged_title, str) else None,
                "merged_n1_full": merged_n1.strip() if isinstance(merged_n1, str) else None,
                "merged_rationale": merged_rationale.strip() if isinstance(merged_rationale, str) else None,
                "add_triggers": [t.strip() for t in add_triggers],
                "sources": validated_sources,
            }

            keep_rank = keep_view.protection_rank
            drop_rank = drop_view.protection_rank

            # Rule 4: Trust direction (drop > keep -> BLOCK_BY_TRUST)
            if drop_rank > keep_rank:
                fp = compute_conflict_fingerprint(
                    "blocked_by_trust",
                    op_type="merge_nodes",
                    node_a_id=keep_id,
                    node_b_id=drop_id,
                )
                self._register_conflict(
                    shadow,
                    conflicts,
                    ConflictCandidate(
                        conflict_type="blocked_by_trust",
                        node_a_id=canon[0],
                        node_b_id=canon[1],
                        source_event_id=validated_sources[0]["event_id"] if validated_sources else None,
                        fingerprint=fp,
                        description=(
                            f"Cannot drop higher-protected node {drop_id} (rank={drop_rank}) "
                            f"into {keep_id} (rank={keep_rank})"
                        ),
                        proposed_payload={"op_type": "merge_nodes", "op": norm_merge},
                    ),
                )
                continue

            # Rule 5 (Curatorial gate — STRICTLY BEFORE Rule 6 text-freeze check, H3.1!):
            # L0 pinned OR U+U OR two rejected_option with rank(keep) > rank(drop) -> AMBIGUOUS_MERGE
            if (
                keep_view.l0_status == "pinned"
                or drop_view.l0_status == "pinned"
                or (keep_view.trust_tier == "U" and drop_view.trust_tier == "U")
                or (both_rejected and keep_rank > drop_rank)
            ):
                fp = compute_conflict_fingerprint(
                    "ambiguous_merge",
                    op_type="merge_nodes",
                    node_a_id=keep_id,
                    node_b_id=drop_id,
                )
                self._register_conflict(
                    shadow,
                    conflicts,
                    ConflictCandidate(
                        conflict_type="ambiguous_merge",
                        node_a_id=canon[0],
                        node_b_id=canon[1],
                        source_event_id=validated_sources[0]["event_id"] if validated_sources else None,
                        fingerprint=fp,
                        description=(
                            f"Manual confirmation required to merge {keep_id} and {drop_id}"
                        ),
                        proposed_payload={"op_type": "merge_nodes", "op": norm_merge},
                    ),
                )
                continue

            # Rule 6: Symmetric text freeze for keep > drop (U <- T/A, T <- A on regular nodes)
            texts_frozen = keep_rank > drop_rank
            if texts_frozen:
                if (
                    norm_merge["merged_title"] is not None
                    or norm_merge["merged_n1_full"] is not None
                    or norm_merge["merged_rationale"] is not None
                ):
                    errors.append(
                        ValidationErrorDetail(
                            "merge_nodes",
                            idx,
                            "merged_title/merged_n1_full/merged_rationale",
                            "FROZEN_KEEP_TEXTS",
                            "When protection_rank(keep) > protection_rank(drop), all merged_* text fields must be null",
                        )
                    )
                    continue
            else:
                # Equal non-U ranks: A + A or T + T
                if not has_new_sources and keep_view.trust_tier == "T" and drop_view.trust_tier == "T":
                    # Option S1: structural T + T must verify real T/U L2 provenance on both nodes
                    if not (
                        self._has_proven_tier(keep_view, TRUST_RANK["T"])
                        and self._has_proven_tier(drop_view, TRUST_RANK["T"])
                    ):
                        errors.append(
                            ValidationErrorDetail(
                                "merge_nodes",
                                idx,
                                "sources",
                                "UNPROVEN_T_PROVENANCE",
                                "Structural T+T merge requires confirmed T/U L2 sources on both nodes",
                            )
                        )
                        continue
                if both_rejected:
                    k_rat = normalize_for_quote(keep_view.rationale or "")
                    d_rat = normalize_for_quote(drop_view.rationale or "")
                    if k_rat != d_rat and norm_merge["merged_rationale"] is None:
                        errors.append(
                            ValidationErrorDetail(
                                "merge_nodes",
                                idx,
                                "merged_rationale",
                                "MISSING_MERGED_RATIONALE",
                                "Merging two rejected_option nodes with different rationales requires non-empty merged_rationale",
                            )
                        )
                        continue

            # Rule 8 (sourced merge tier check)
            if has_new_sources and op_tier is not None:
                required_rank = drop_rank if texts_frozen else keep_rank
                if TRUST_RANK[op_tier] < required_rank:
                    fp = compute_conflict_fingerprint(
                        "blocked_by_trust",
                        op_type="merge_nodes",
                        node_a_id=keep_id,
                        node_b_id=drop_id,
                    )
                    self._register_conflict(
                        shadow,
                        conflicts,
                        ConflictCandidate(
                            conflict_type="blocked_by_trust",
                            node_a_id=canon[0],
                            node_b_id=canon[1],
                            source_event_id=validated_sources[0]["event_id"],
                            fingerprint=fp,
                            description=f"Tier {op_tier} insufficient for merge_nodes({keep_id}, {drop_id})",
                            proposed_payload={"op_type": "merge_nodes", "op": norm_merge},
                        ),
                    )
                    continue

            # ALLOW: update ShadowState sequentially (H2.1 + H3.2)
            shadow.merged_drops.add(drop_id)
            merged_view = keep_view.copy()
            merged_view.trust_tier = _RANK_TO_TIER[
                max(TRUST_RANK[keep_view.trust_tier], TRUST_RANK[drop_view.trust_tier])
            ]
            merged_view.source_event_ids.update(drop_view.source_event_ids)
            merged_view.source_event_ids.update(s["event_id"] for s in validated_sources)
            if not texts_frozen:
                if norm_merge["merged_title"] is not None:
                    merged_view.title = norm_merge["merged_title"]
                if norm_merge["merged_n1_full"] is not None:
                    merged_view.n1_full = norm_merge["merged_n1_full"]
                if norm_merge["merged_rationale"] is not None:
                    merged_view.rationale = norm_merge["merged_rationale"]
            merged_view.triggers.extend(drop_view.triggers)
            merged_view.triggers.extend(norm_merge["add_triggers"])
            shadow.updated_nodes[keep_id] = merged_view

            # H3.2: Project all DB + ShadowState distinct_pairs involving drop_id onto keep_id!
            projected: list[tuple[str, str]] = []
            for pa, pb in set(self._db_distinct_pairs) | set(shadow.added_distinct_pairs):
                if pa == drop_id or pb == drop_id:
                    other = pb if pa == drop_id else pa
                    if other != keep_id:
                        projected.append(_canonical_pair(keep_id, other))
            shadow.added_distinct_pairs.update(projected)

            norm_merge["texts_frozen"] = texts_frozen
            norm_merge["new_trust_tier"] = merged_view.trust_tier
            allowed_merges.append(norm_merge)

        return ValidatedPhase2Result(
            errors=tuple(errors),
            allowed_distinct_marks=tuple(allowed_distinct),
            allowed_merges=tuple(allowed_merges),
            conflicts=tuple(conflicts),
        )

    def _has_proven_tier(self, view: EffectiveNodeView, min_rank: int) -> bool:
        for eid in view.source_event_ids:
            ev = self._db_events.get(eid)
            if (
                ev is not None
                and ev.role != "system"
                and ev.sleep_status != "skipped"
                and TRUST_RANK[ev.trust_tier] >= min_rank
            ):
                return True
        return False

    # ------------------------------------------------------------------
    # Phase 3: Compress (star compression + exact ID completeness check)
    # ------------------------------------------------------------------

    def validate_phase3_compress(
        self,
        payload: Mapping[str, Any],
        *,
        expected_ids: Iterable[str],
        compression_cfg: CompressionConfig,
    ) -> ValidatedPhase3Result:
        errors: list[ValidationErrorDetail] = []
        expected_set = set(expected_ids)
        items = payload.get("compressed_nodes")
        if not isinstance(items, list):
            return ValidatedPhase3Result(
                errors=(
                    ValidationErrorDetail(
                        "recompress_node", 0, "compressed_nodes", "TYPE_ERROR", "Must be a list"
                    ),
                ),
                compressed_by_id={},
            )

        compressed_by_id: dict[str, dict[str, Any]] = {}
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(
                    ValidationErrorDetail("recompress_node", idx, "", "TYPE_ERROR", "Must be an object")
                )
                continue
            for forbidden_field in ("n1_full", "rationale", "trust_tier", "status", "l0_status"):
                if forbidden_field in item:
                    errors.append(
                        ValidationErrorDetail(
                            "recompress_node",
                            idx,
                            forbidden_field,
                            "FORBIDDEN_FIELD_IN_COMPRESS",
                            f"Phase 3 Compress must not touch {forbidden_field}",
                        )
                    )
            nid = item.get("node_id")
            if not _is_valid_id(nid):
                errors.append(
                    ValidationErrorDetail("recompress_node", idx, "node_id", "INVALID_NODE_ID", "Invalid node_id")
                )
                continue
            if nid not in expected_set:
                errors.append(
                    ValidationErrorDetail(
                        "recompress_node", idx, "node_id", "UNKNOWN_COMPRESS_ID", f"Unexpected node_id {nid!r}"
                    )
                )
                continue
            if nid in compressed_by_id:
                errors.append(
                    ValidationErrorDetail(
                        "recompress_node", idx, "node_id", "DUPLICATE_COMPRESS_ID", f"Duplicate node_id {nid!r}"
                    )
                )
                continue
            n2 = item.get("n2_summary")
            beacon = item.get("beacon")
            if not _is_non_empty_str(n2):
                errors.append(
                    ValidationErrorDetail("recompress_node", idx, "n2_summary", "EMPTY_FIELD", "n2_summary required")
                )
                continue
            if not _is_non_empty_str(beacon):
                errors.append(
                    ValidationErrorDetail("recompress_node", idx, "beacon", "EMPTY_FIELD", "beacon required")
                )
                continue
            beacon_words = beacon.strip().split()
            if len(beacon_words) > compression_cfg.beacon_max_words:
                errors.append(
                    ValidationErrorDetail(
                        "recompress_node",
                        idx,
                        "beacon",
                        "BEACON_TOO_LONG",
                        f"beacon has {len(beacon_words)} words; max is {compression_cfg.beacon_max_words}",
                    )
                )
                continue
            raw_extra = item.get("extra_levels", [])
            if not isinstance(raw_extra, list):
                errors.append(
                    ValidationErrorDetail("recompress_node", idx, "extra_levels", "TYPE_ERROR", "Must be a list")
                )
                continue
            extra_dict: dict[str, str] = {}
            bad_extra = False
            for e_idx, lvl_entry in enumerate(raw_extra):
                if not isinstance(lvl_entry, dict):
                    errors.append(
                        ValidationErrorDetail(
                            "recompress_node", idx, f"extra_levels[{e_idx}]", "TYPE_ERROR", "Must be an object"
                        )
                    )
                    bad_extra = True
                    continue
                lvl = lvl_entry.get("level")
                txt = lvl_entry.get("text")
                if not _is_strict_int(lvl) or lvl < 3:
                    errors.append(
                        ValidationErrorDetail(
                            "recompress_node", idx, f"extra_levels[{e_idx}].level", "INVALID_LEVEL", "level must be int >= 3"
                        )
                    )
                    bad_extra = True
                    continue
                if not _is_non_empty_str(txt):
                    errors.append(
                        ValidationErrorDetail(
                            "recompress_node", idx, f"extra_levels[{e_idx}].text", "EMPTY_FIELD", "text required"
                        )
                    )
                    bad_extra = True
                    continue
                extra_dict[str(lvl)] = txt.strip()
            if bad_extra:
                continue

            compressed_by_id[nid] = {
                "node_id": nid,
                "n2_summary": n2.strip(),
                "beacon": beacon.strip(),
                "extra_levels": extra_dict,
                "compression_profile": compression_cfg.preset,
            }

        missing = sorted(expected_set - set(compressed_by_id))
        if missing:
            errors.append(
                ValidationErrorDetail(
                    "recompress_node",
                    0,
                    "compressed_nodes",
                    "INCOMPLETE_COMPRESS_RESULT",
                    f"Missing compressed_nodes entries for IDs: {missing}",
                )
            )

        return ValidatedPhase3Result(
            errors=tuple(errors),
            compressed_by_id=compressed_by_id,
        )
