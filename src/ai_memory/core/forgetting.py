"""Memory dynamics engine (Block 5, pure Zero I/O):
- Model 3: cluster-protected event-based ACT-R with Petrov tail approximation,
  inter-cluster bridge protection, cluster retention floor (= 15 strongest U/T),
  and 4-stage autonomous A-hypothesis lifecycle.
- 2-channel deduplication queue (`allowed_structural_merge_pairs`):
  Channel A (smoothed co-activation Jaccard) + Channel B (rare trigger / lemma Jaccard).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

from ai_memory.config import ForgettingConfig
from ai_memory.core.models import (
    Edge,
    ForgettingReport,
    MergeCandidatePair,
    Node,
    NodeActivation,
    Trigger,
)
from ai_memory.core.ports import TextAnalyzer

_ACTR_ACTIVATION_KINDS: frozenset[str] = frozenset(
    {"expand_node", "used_in_answer", "user_pinned", "manual_restore"}
)


def compute_bridge_node_ids(
    active_nodes: Sequence[Node],
    active_edges: Sequence[Edge],
) -> frozenset[str]:
    """Compute inter-cluster bridges on a single active-graph snapshot (§5.1, §5.3).

    An active node is a bridge iff it has active edges (either direction) to
    active nodes belonging to >= 2 distinct non-empty cluster_id values.
    """
    cluster_by_node: dict[str, str | None] = {}
    for node in active_nodes:
        if node.status != "active":
            continue
        cid = node.cluster_id.strip() if isinstance(node.cluster_id, str) else ""
        cluster_by_node[node.node_id] = cid if cid else None

    neighbor_clusters: dict[str, set[str]] = defaultdict(set)
    for edge in active_edges:
        if edge.status != "active":
            continue
        if edge.src_id not in cluster_by_node or edge.dst_id not in cluster_by_node:
            continue
        dst_cluster = cluster_by_node[edge.dst_id]
        src_cluster = cluster_by_node[edge.src_id]
        if dst_cluster is not None:
            neighbor_clusters[edge.src_id].add(dst_cluster)
        if src_cluster is not None:
            neighbor_clusters[edge.dst_id].add(src_cluster)

    return frozenset(
        nid for nid, clusters in neighbor_clusters.items() if len(clusters) >= 2
    )


def effective_decay_rate(
    node: Node,
    *,
    is_bridge: bool,
    cfg: ForgettingConfig,
) -> float:
    """Compute d_eff for a node according to Model 3 (§5.1–§5.2)."""
    if (
        node.node_type == "rejected_option"
        and node.trust_tier in ("T", "A")
        and not node.is_eviction_protected
    ):
        return cfg.d_rejected_ta

    if node.trust_tier == "U":
        return cfg.d_u
    if node.trust_tier == "T":
        return cfg.d_t
    # trust_tier == 'A'
    if is_bridge:
        return max(cfg.d_u, cfg.d_a - cfg.d_a_bridge_bonus)
    return cfg.d_a


def min_age_events_for_node(node: Node, cfg: ForgettingConfig) -> int:
    """Age immunity threshold in event_seq ticks (§5.2–§5.3)."""
    if (
        node.node_type == "rejected_option"
        and node.trust_tier in ("T", "A")
        and not node.is_eviction_protected
    ):
        return cfg.min_age_events_rejected_ta
    if node.trust_tier == "U":
        return cfg.min_age_events_u
    if node.trust_tier == "T":
        return cfg.min_age_events_t
    return cfg.min_age_events_a


def compute_actr_base_activation(
    node: Node,
    activations: Sequence[NodeActivation],
    *,
    s_now: int,
    d_eff: float,
    petrov_k: int = 50,
) -> float:
    """Compute event-based ACT-R base activation B_i(S_now) with Petrov tail (§5.2).

    Includes exactly one creation impulse from `node.created_event_seq` (without
    inflating activation_count) plus activation records of kinds
    ('expand_node', 'used_in_answer', 'user_pinned', 'manual_restore').
    """
    creation_dt = max(1, s_now - node.created_event_seq)
    total_sum = float(creation_dt) ** (-d_eff)

    valid_seqs = sorted(
        (
            a.event_seq
            for a in activations
            if a.activation_kind in _ACTR_ACTIVATION_KINDS
        ),
        reverse=True,
    )
    n = len(valid_seqs)
    recent_limit = min(n, petrov_k)
    for idx in range(recent_limit):
        dt = max(1, s_now - valid_seqs[idx])
        total_sum += float(dt) ** (-d_eff)

    if n > petrov_k:
        t_k = float(max(1, s_now - valid_seqs[petrov_k - 1]))
        t_n = float(max(1, s_now - valid_seqs[-1]))
        extra_count = n - petrov_k
        if t_n > t_k:
            one_minus_d = 1.0 - d_eff
            r_tail = (
                extra_count * (t_n**one_minus_d - t_k**one_minus_d)
            ) / (one_minus_d * (t_n - t_k))
        else:
            # Zero-division guard when dense activations share the same event_seq.
            r_tail = extra_count * (t_k ** (-d_eff))
        total_sum += r_tail

    return math.log(total_sum)


def compute_freshness_mult(b_i: float) -> float:
    """Map ACT-R base activation B_i to online freshness multiplier in [0.85, 1.15]."""
    z = -0.5 * (b_i + 1.0)
    if z >= 60.0:
        sigmoid = 0.0
    elif z <= -60.0:
        sigmoid = 1.0
    else:
        sigmoid = 1.0 / (1.0 + math.exp(z))
    return 0.85 + 0.30 * sigmoid


def compute_node_freshness(
    node: Node,
    activations: Sequence[NodeActivation],
    *,
    s_now: int,
    is_bridge: bool,
    cfg: ForgettingConfig,
) -> tuple[float, float]:
    """Compute (B_i, freshness_mult) for a single node (used by restore & rollback)."""
    d_eff = effective_decay_rate(node, is_bridge=is_bridge, cfg=cfg)
    b_i = compute_actr_base_activation(
        node,
        activations,
        s_now=s_now,
        d_eff=d_eff,
        petrov_k=cfg.petrov_k,
    )
    return b_i, compute_freshness_mult(b_i)


def evaluate_forgetting(
    active_nodes: Sequence[Node],
    active_edges: Sequence[Edge],
    activations_by_node: Mapping[str, Sequence[NodeActivation]],
    *,
    s_now: int,
    cfg: ForgettingConfig,
) -> ForgettingReport:
    """Evaluate Model 3 forgetting & freshness cache over a snapshot of the active graph."""
    only_active = [n for n in active_nodes if n.status == "active"]
    bridges = compute_bridge_node_ids(only_active, active_edges)

    b_scores: dict[str, float] = {}
    freshness_by_node: dict[str, float] = {}
    unclustered_or_a_candidates: list[Node] = []
    clustered_ut_candidates: dict[str, list[Node]] = defaultdict(list)
    cluster_ut_totals: dict[str, int] = defaultdict(int)

    for node in only_active:
        is_bridge = node.node_id in bridges
        acts = activations_by_node.get(node.node_id, ())
        b_i, freshness = compute_node_freshness(
            node, acts, s_now=s_now, is_bridge=is_bridge, cfg=cfg
        )
        b_scores[node.node_id] = b_i
        freshness_by_node[node.node_id] = freshness

        cid = node.cluster_id.strip() if isinstance(node.cluster_id, str) else ""
        if cid and node.trust_tier in ("U", "T"):
            cluster_ut_totals[cid] += 1

        # 1. Immunity (Variant 3B + min_sleep_cycles guard)
        age_events = s_now - node.created_event_seq
        if (
            node.sleep_cycles_survived < cfg.min_sleep_cycles
            or age_events < min_age_events_for_node(node, cfg)
        ):
            continue

        # 2. Absolute protection guards (§5.3 п. 3)
        if node.l0_status == "pinned":
            continue
        if node.node_type == "rejected_option" and node.trust_tier == "U":
            continue
        if node.is_eviction_protected:
            continue
        if node.trust_tier in ("U", "T") and is_bridge:
            continue

        # 3. Activation threshold
        if b_i >= cfg.b_evict:
            continue

        if cid and node.trust_tier in ("U", "T"):
            clustered_ut_candidates[cid].append(node)
        else:
            unclustered_or_a_candidates.append(node)

    evicted_nodes: list[Node] = list(unclustered_or_a_candidates)

    # 4. Cluster retention floor (= 15 strongest U/T per non-null cluster_id)
    for cid, candidates in clustered_ut_candidates.items():
        total_ut = cluster_ut_totals[cid]
        max_evictable = max(0, total_ut - cfg.cluster_retention_floor)
        if max_evictable == 0:
            continue
        candidates_sorted = sorted(
            candidates, key=lambda n: (b_scores[n.node_id], n.node_id)
        )
        evicted_nodes.extend(candidates_sorted[:max_evictable])

    evicted_nodes.sort(key=lambda n: (b_scores[n.node_id], n.node_id))
    evicted_ids = tuple(n.node_id for n in evicted_nodes)
    evicted_u_ids = tuple(n.node_id for n in evicted_nodes if n.trust_tier == "U")

    return ForgettingReport(
        b_scores=b_scores,
        freshness_by_node=freshness_by_node,
        bridge_node_ids=bridges,
        evicted_node_ids=evicted_ids,
        evicted_u_node_ids=evicted_u_ids,
    )


def _canonical_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def generate_dedup_candidates(
    active_nodes: Sequence[Node],
    active_edges: Sequence[Edge],
    triggers_by_node: Mapping[str, Sequence[Trigger]],
    *,
    distinct_pairs: Iterable[tuple[str, str]],
    open_conflict_pairs: Iterable[tuple[str, str]],
    analyzer: TextAnalyzer,
    cfg: ForgettingConfig,
) -> tuple[MergeCandidatePair, ...]:
    """Generate 2-channel `allowed_structural_merge_pairs` queue (§5.4).

    Filters incompatible / distinct / open-conflict pairs STRICTLY BEFORE
    applying `cfg.max_merge_candidates_per_sleep` (15).
    """
    node_map: dict[str, Node] = {
        n.node_id: n for n in active_nodes if n.status == "active"
    }
    if len(node_map) < 2:
        return ()

    blocked_pairs: set[tuple[str, str]] = {
        _canonical_pair(a, b) for a, b in distinct_pairs if a != b
    } | {
        _canonical_pair(a, b) for a, b in open_conflict_pairs if a != b
    }

    def _is_pair_allowed(a_id: str, b_id: str) -> bool:
        if a_id == b_id or a_id not in node_map or b_id not in node_map:
            return False
        pair = _canonical_pair(a_id, b_id)
        if pair in blocked_pairs:
            return False
        na, nb = node_map[a_id], node_map[b_id]
        # Incompatible: rejected_option cannot merge with non-rejected_option.
        if (na.node_type == "rejected_option") != (nb.node_type == "rejected_option"):
            return False
        return True

    # Channel A: Smoothed co-activation Jaccard over active edges
    max_co_by_pair: dict[tuple[str, str], int] = {}
    for edge in active_edges:
        if edge.status != "active":
            continue
        if not _is_pair_allowed(edge.src_id, edge.dst_id):
            continue
        pair = _canonical_pair(edge.src_id, edge.dst_id)
        prev = max_co_by_pair.get(pair, 0)
        if edge.co_activation_count > prev:
            max_co_by_pair[pair] = edge.co_activation_count

    w_dup_a_map: dict[tuple[str, str], float] = {}
    for pair, co in max_co_by_pair.items():
        if co < cfg.jaccard_min_co:
            continue
        na, nb = node_map[pair[0]], node_map[pair[1]]
        a_cnt = na.activation_count
        b_cnt = nb.activation_count
        denom = max(a_cnt, co) + max(b_cnt, co) - co + cfg.jaccard_lambda
        if denom <= 0:
            continue
        w_dup = co / denom
        if w_dup >= cfg.jaccard_tau:
            w_dup_a_map[pair] = w_dup

    # Channel B.1: Exact rare trigger match (len >= 3 AND doc_freq <= 3 active nodes)
    nodes_by_trigger: dict[str, set[str]] = defaultdict(set)
    for nid in node_map:
        for trig in triggers_by_node.get(nid, ()):
            phrase = trig.normalized_phrase.strip()
            if len(phrase) >= cfg.min_rare_trigger_len:
                nodes_by_trigger[phrase].add(nid)

    rare_triggers_by_pair: dict[tuple[str, str], list[str]] = defaultdict(list)
    for phrase, nids in nodes_by_trigger.items():
        if 2 <= len(nids) <= cfg.max_trigger_doc_freq:
            sorted_nids = sorted(nids)
            for i in range(len(sorted_nids)):
                for j in range(i + 1, len(sorted_nids)):
                    a_id, b_id = sorted_nids[i], sorted_nids[j]
                    if _is_pair_allowed(a_id, b_id):
                        rare_triggers_by_pair[(a_id, b_id)].append(phrase)

    # Channel B.2: Lemma Jaccard on (title U triggers) >= 0.65 with >= 2 shared lemmas
    lemma_sets: dict[str, set[str]] = {}
    inverted_lemmas: dict[str, list[str]] = defaultdict(list)
    for nid, node in node_map.items():
        lemmas: set[str] = set()
        title_analyzed = analyzer.analyze(node.title, max_terms=64)
        for grp in title_analyzed.groups:
            primary = grp.lemmas[0] if grp.lemmas else grp.raw_norm
            if primary:
                lemmas.add(primary)
        for trig in triggers_by_node.get(nid, ()):
            trig_analyzed = analyzer.analyze(trig.raw_phrase, max_terms=64)
            for grp in trig_analyzed.groups:
                primary = grp.lemmas[0] if grp.lemmas else grp.raw_norm
                if primary:
                    lemmas.add(primary)
        lemma_sets[nid] = lemmas
        for lem in lemmas:
            inverted_lemmas[lem].append(nid)

    shared_counts: dict[tuple[str, str], int] = defaultdict(int)
    for nids in inverted_lemmas.values():
        if len(nids) < 2:
            continue
        sorted_nids = sorted(nids)
        for i in range(len(sorted_nids)):
            a_id = sorted_nids[i]
            for j in range(i + 1, len(sorted_nids)):
                b_id = sorted_nids[j]
                if _is_pair_allowed(a_id, b_id):
                    shared_counts[(a_id, b_id)] += 1

    lemma_jaccard_map: dict[tuple[str, str], float] = {}
    for pair, shared in shared_counts.items():
        if shared < cfg.lemma_jaccard_min_shared:
            continue
        union_len = len(lemma_sets[pair[0]]) + len(lemma_sets[pair[1]]) - shared
        if union_len <= 0:
            continue
        jacc = shared / union_len
        if jacc >= cfg.lemma_jaccard_tau:
            lemma_jaccard_map[pair] = jacc

    # Combine all candidate pairs, sort deterministically, then apply cap
    all_pairs = set(w_dup_a_map) | set(rare_triggers_by_pair) | set(lemma_jaccard_map)
    candidates: list[MergeCandidatePair] = []
    for a_id, b_id in all_pairs:
        if not _is_pair_allowed(a_id, b_id):
            continue
        w_a = w_dup_a_map.get((a_id, b_id), 0.0)
        rare_list = tuple(sorted(rare_triggers_by_pair.get((a_id, b_id), ())))
        has_rare = len(rare_list) > 0
        jacc_b = lemma_jaccard_map.get((a_id, b_id), 0.0)
        score = max(w_a, 0.95 if has_rare else 0.0, jacc_b)
        candidates.append(
            MergeCandidatePair(
                node_a_id=a_id,
                node_b_id=b_id,
                pair_score=score,
                w_dup_a=w_a,
                exact_rare_trigger=has_rare,
                lemma_jaccard_b=jacc_b,
                matched_rare_triggers=rare_list,
            )
        )

    candidates.sort(key=lambda c: (-c.pair_score, c.node_a_id, c.node_b_id))
    return tuple(candidates[: cfg.max_merge_candidates_per_sleep])
