"""Read-only L1 retrieval, Zero-Inject Gate, spreading activation, projection, and pending fallback.

Implements docs/ARCHITECTURE.md §§4.2, 4.3, 4.4, and 4.5:
- Modular CandidateChannel architecture with strictly one MVP channel (Fts5CandidateChannel).
- 5-weight bm25() + lexical_floor (individual trigger_floor=0.75, title_floor=0.65,
  overlap_floor=0.55*coverage) protecting small corpora without weakening Zero-Inject Gate.
- 1-2 hop spreading activation with smooth Laplace+Bayes edge weight, differentiated
  reverse_factor (1.0 symmetric/warning vs 0.45 asymmetric), 1/sqrt(deg) hub damping,
  strictly non-seed wave interference, and live Model-3 freshness_mult.
- ProjectionBuilder with gradient / A-B modes, rejected_option rake protection (min N2
  with forced rationale), and graceful bottom-up token budget degradation.
- Read-only events_fts pending fallback with fast-path SELECT 1 check.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from ai_memory.config import ForgettingConfig, ProjectionConfig, RetrievalConfig
from ai_memory.core.forgetting import (
    compute_actr_base_activation,
    compute_bridge_node_ids,
    compute_freshness_mult,
    effective_decay_rate,
)
from ai_memory.core.models import (
    AnalyzedText,
    CandidateHit,
    Edge,
    Event,
    Node,
    estimate_tokens,
)
from ai_memory.core.ports import CandidateChannel, StoragePort, TextAnalyzer

RELATION_MULT: dict[str, float] = {
    "contradicts": 1.15,
    "rejected_alternative": 1.15,
    "depends_on": 1.0,
    "part_of": 1.0,
    "caused_by": 1.0,
    "relates_to": 0.85,
    "supersedes": 0.50,
}

SYMMETRIC_REVERSE_RELATIONS: frozenset[str] = frozenset(
    {"contradicts", "rejected_alternative", "relates_to"}
)

ASYMMETRIC_REVERSE_RELATIONS: frozenset[str] = frozenset(
    {"depends_on", "part_of", "caused_by", "supersedes"}
)


@dataclass(frozen=True, slots=True)
class GateResult:
    """Output of multi-channel candidate merging and Zero-Inject Gate."""

    passed: bool
    gate_score: float
    reason: str
    hits: tuple[CandidateHit, ...]


@dataclass(frozen=True, slots=True)
class ActivatedNode:
    """Node scored after seed retrieval + spreading activation + live freshness."""

    node: Node
    hop: int  # 0 = seed, 1 = hop-1, 2 = hop-2
    base_score: float
    freshness_mult: float
    rank_score: float
    seed_count: int  # distinct seeds reaching this node (1 for seeds)


@dataclass(frozen=True, slots=True)
class ActivationResult:
    """Subgraph activation result passed to ProjectionBuilder."""

    seed_ids: tuple[str, ...]
    activated: dict[str, ActivatedNode]
    nodes_by_id: dict[str, Node]
    edges: tuple[Edge, ...]


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    """Rendered `<recalled_memory>` XML block and tier breakdowns."""

    xml: str
    n1_ids: tuple[str, ...]
    n2_ids: tuple[str, ...]
    beacon_ids: tuple[str, ...]
    shown_n1_n2_ids: tuple[str, ...]
    tokens_used: int


@dataclass(frozen=True, slots=True)
class PendingFallbackResult:
    """Read-only `<recent_unconsolidated_events>` fallback output."""

    xml: str
    events: tuple[Event, ...]
    event_ids: tuple[int, ...]
    tokens_used: int


class Fts5CandidateChannel:
    """Sole MVP CandidateChannel: lemmatized FTS5 over active nodes + triggers (§4.2)."""

    name: str = "fts5"

    def __init__(
        self,
        storage: StoragePort,
        analyzer: TextAnalyzer,
        cfg: RetrievalConfig | None = None,
    ) -> None:
        self._storage = storage
        self._analyzer = analyzer
        self._cfg = cfg or RetrievalConfig()

    def retrieve(self, analyzed_query: AnalyzedText, limit: int) -> list[CandidateHit]:
        if not analyzed_query.groups or not analyzed_query.fts_query or limit < 1:
            return []

        rows = self._storage.search_nodes_fts(
            analyzed_query.fts_query,
            w_title=self._cfg.w_title,
            w_triggers=self._cfg.w_triggers,
            w_summary=self._cfg.w_summary,
            w_body=self._cfg.w_body,
            limit=limit,
        )
        if not rows:
            return []

        query_groups = analyzed_query.groups
        query_all_forms: set[str] = {
            form for grp in query_groups for form in grp.forms if form
        }
        num_query_groups = len(query_groups)

        hits: list[CandidateHit] = []
        for row in rows:
            raw_pos = max(0.0, -float(row.raw_bm25))
            bm25_norm = raw_pos / (raw_pos + self._cfg.k_sat)

            node_tokens: set[str] = (
                set(row.fts_title.split())
                | set(row.fts_triggers.split())
                | set(row.fts_summary.split())
                | set(row.fts_body.split())
            )
            matched_terms: list[str] = [
                grp.raw_norm
                for grp in query_groups
                if any(f in node_tokens for f in grp.forms)
            ]
            query_coverage = len(matched_terms) / num_query_groups

            # 1) trigger_floor: checked strictly per individual trigger row (never merged fts_triggers!)
            matched_triggers: list[str] = []
            for norm_phrase, _lem_phrase in row.triggers:
                trig_groups = self._analyzer.analyze(norm_phrase).groups
                if trig_groups and all(
                    any(f in query_all_forms for f in tg.forms) for tg in trig_groups
                ):
                    matched_triggers.append(norm_phrase)
            trigger_floor = self._cfg.trigger_floor if matched_triggers else 0.0

            # 2) title_floor: all meaningful tokens of node.title matched query
            if row.title:
                title_groups = self._analyzer.analyze(row.title).groups
                title_matched = bool(title_groups) and all(
                    any(f in query_all_forms for f in tg.forms) for tg in title_groups
                )
            else:
                title_toks = set(row.fts_title.split())
                title_matched = bool(title_toks) and title_toks.issubset(query_all_forms)
            title_floor = self._cfg.title_floor if title_matched else 0.0

            # 3) overlap_floor: active when >=2 query groups matched OR 1-term query matched
            if len(matched_terms) >= 2 or (
                num_query_groups == 1 and len(matched_terms) == 1
            ):
                overlap_floor = self._cfg.overlap_floor_weight * query_coverage
            else:
                overlap_floor = 0.0

            lexical_floor = max(trigger_floor, title_floor, overlap_floor)
            abs_score = min(1.0, max(bm25_norm, lexical_floor))

            hits.append(
                CandidateHit(
                    node_id=row.node_id,
                    channel=self.name,
                    raw_score=float(row.raw_bm25),
                    norm_score=abs_score,
                    matched_terms=tuple(matched_terms),
                    matched_triggers=tuple(matched_triggers),
                )
            )

        hits.sort(key=lambda h: (-h.norm_score, h.raw_score, h.node_id))
        return hits


def evaluate_channels_and_gate(
    channels: Sequence[CandidateChannel],
    analyzed_query: AnalyzedText,
    cfg: RetrievalConfig | None = None,
) -> GateResult:
    """Run all CandidateChannels, merge via RRF + max(abs_score), and evaluate Zero-Inject Gate."""
    rcfg = cfg or RetrievalConfig()
    if not analyzed_query.groups:
        return GateResult(
            passed=False,
            gate_score=0.0,
            reason="no_meaningful_tokens",
            hits=(),
        )
    if not channels:
        return GateResult(
            passed=False,
            gate_score=0.0,
            reason="no_channels",
            hits=(),
        )

    best_hit_by_node: dict[str, CandidateHit] = {}
    rrf_by_node: dict[str, float] = defaultdict(float)
    terms_by_node: dict[str, list[str]] = defaultdict(list)
    triggers_by_node: dict[str, list[str]] = defaultdict(list)

    for channel in channels:
        ch_hits = channel.retrieve(analyzed_query, rcfg.candidate_limit)
        for rank_idx, hit in enumerate(ch_hits, start=1):
            rrf_by_node[hit.node_id] += 1.0 / (rcfg.rrf_k + rank_idx)
            prev = best_hit_by_node.get(hit.node_id)
            if prev is None or hit.norm_score > prev.norm_score:
                best_hit_by_node[hit.node_id] = hit
            for t in hit.matched_terms:
                if t not in terms_by_node[hit.node_id]:
                    terms_by_node[hit.node_id].append(t)
            for tr in hit.matched_triggers:
                if tr not in triggers_by_node[hit.node_id]:
                    triggers_by_node[hit.node_id].append(tr)

    if not best_hit_by_node:
        return GateResult(
            passed=False,
            gate_score=0.0,
            reason="no_candidates",
            hits=(),
        )

    merged_hits: list[CandidateHit] = [
        CandidateHit(
            node_id=nid,
            channel=best.channel,
            raw_score=best.raw_score,
            norm_score=best.norm_score,
            matched_terms=tuple(terms_by_node[nid]),
            matched_triggers=tuple(triggers_by_node[nid]),
        )
        for nid, best in best_hit_by_node.items()
    ]

    if len(channels) > 1:
        merged_hits.sort(
            key=lambda h: (-rrf_by_node[h.node_id], -h.norm_score, h.node_id)
        )
    else:
        merged_hits.sort(key=lambda h: (-h.norm_score, h.raw_score, h.node_id))

    gate_score = max(h.norm_score for h in merged_hits)
    passed = gate_score >= rcfg.tau_gate
    return GateResult(
        passed=passed,
        gate_score=gate_score,
        reason="passed" if passed else "below_tau_gate",
        hits=tuple(merged_hits),
    )


def _reverse_dir_factor(relation_type: str, cfg: RetrievalConfig) -> float:
    if relation_type in SYMMETRIC_REVERSE_RELATIONS:
        return 1.0
    if relation_type in ASYMMETRIC_REVERSE_RELATIONS:
        return cfg.reverse_asymmetric_factor
    return cfg.reverse_asymmetric_factor


def _edge_effective_weight(
    edge: Edge,
    *,
    cur_activation_count: int,
    deg_traversable: int,
    is_reverse: bool,
    cfg: RetrievalConfig,
) -> float:
    co = edge.co_activation_count
    if co > 0:
        denom = max(cur_activation_count, co) + cfg.alpha_lap * max(1, deg_traversable)
        p_emp = min(1.0, (co + cfg.alpha_lap) / denom)
        w_base = (co / (co + cfg.bayes_m)) * p_emp + (
            cfg.bayes_m / (co + cfg.bayes_m)
        ) * edge.prior_weight
    else:
        w_base = edge.prior_weight

    rel_mult = RELATION_MULT.get(edge.relation_type, 0.85)
    dir_factor = 1.0 if not is_reverse else _reverse_dir_factor(edge.relation_type, cfg)
    return w_base * rel_mult * dir_factor


class ActivationEngine:
    """1-2 hop spreading activation with hub damping, interference, and live freshness (§4.3)."""

    def __init__(
        self,
        storage: StoragePort,
        retrieval_cfg: RetrievalConfig | None = None,
        forgetting_cfg: ForgettingConfig | None = None,
    ) -> None:
        self._storage = storage
        self._rcfg = retrieval_cfg or RetrievalConfig()
        self._fcfg = forgetting_cfg or ForgettingConfig()

    def spread(
        self,
        candidate_hits: Sequence[CandidateHit],
        *,
        s_now: int,
    ) -> ActivationResult:
        # 1. Select up to max_seeds active seeds with abs_score >= seed_min_score
        #    (L0 pinned nodes act as seeds ONLY if they appeared in candidate_hits!)
        eligible_seed_hits = [
            h for h in candidate_hits if h.norm_score >= self._rcfg.seed_min_score
        ][: self._rcfg.max_seeds]
        if not eligible_seed_hits:
            return ActivationResult(
                seed_ids=(), activated={}, nodes_by_id={}, edges=()
            )

        seed_scores_raw = {h.node_id: h.norm_score for h in eligible_seed_hits}
        seed_nodes_map = self._storage.get_nodes_by_ids(list(seed_scores_raw.keys()))
        active_seed_ids = [
            h.node_id
            for h in eligible_seed_hits
            if h.node_id in seed_nodes_map
            and seed_nodes_map[h.node_id].status == "active"
        ]
        if not active_seed_ids:
            return ActivationResult(
                seed_ids=(), activated={}, nodes_by_id={}, edges=()
            )
        seed_set = set(active_seed_ids)

        # 2. Load 1-hop and 2-hop active edges (both endpoints active)
        edges_by_key: dict[tuple[str, str, str], Edge] = {}
        hop1_edges = self._storage.get_active_edges_for_nodes(active_seed_ids)
        hop1_neighbor_ids: set[str] = set()
        for e in hop1_edges:
            edges_by_key[(e.src_id, e.dst_id, e.relation_type)] = e
            if e.src_id in seed_set and e.dst_id not in seed_set:
                hop1_neighbor_ids.add(e.dst_id)
            if e.dst_id in seed_set and e.src_id not in seed_set:
                if _reverse_dir_factor(e.relation_type, self._rcfg) > 0.0:
                    hop1_neighbor_ids.add(e.src_id)

        hop2_edges = (
            self._storage.get_active_edges_for_nodes(sorted(hop1_neighbor_ids))
            if hop1_neighbor_ids
            else []
        )
        all_node_ids: set[str] = set(active_seed_ids) | set(hop1_neighbor_ids)
        for e in hop2_edges:
            edges_by_key[(e.src_id, e.dst_id, e.relation_type)] = e
            all_node_ids.add(e.src_id)
            all_node_ids.add(e.dst_id)

        all_edges = tuple(edges_by_key.values())
        nodes_by_id = {
            nid: n
            for nid, n in self._storage.get_nodes_by_ids(sorted(all_node_ids)).items()
            if n.status == "active"
        }

        # Build traversable adjacency list per node
        adj: dict[str, list[tuple[Edge, str, bool]]] = defaultdict(list)
        for e in all_edges:
            if e.src_id not in nodes_by_id or e.dst_id not in nodes_by_id:
                continue
            adj[e.src_id].append((e, e.dst_id, False))
            if _reverse_dir_factor(e.relation_type, self._rcfg) > 0.0:
                adj[e.dst_id].append((e, e.src_id, True))

        # 3. Propagate Hop 1 and Hop 2 (strictly excluding seeds from wave accumulation!)
        # Track impulses per (target_node, origin_seed_id) so k = distinct origins is exact
        hop1_by_node_origin: dict[str, dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        total_by_node_origin: dict[str, dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        min_hop: dict[str, int] = {}

        for sid in active_seed_ids:
            s_node = nodes_by_id[sid]
            s_adj = adj.get(sid, ())
            deg = max(1, len(s_adj))
            denom_deg = math.sqrt(deg)
            act_in = seed_scores_raw[sid]
            for edge, nxt, is_rev in s_adj:
                if nxt in seed_set:
                    continue
                w_eff = _edge_effective_weight(
                    edge,
                    cur_activation_count=s_node.activation_count,
                    deg_traversable=deg,
                    is_reverse=is_rev,
                    cfg=self._rcfg,
                )
                sig1 = act_in * self._rcfg.gamma_hop1 * (w_eff / denom_deg)
                if sig1 <= 0.0:
                    continue
                hop1_by_node_origin[nxt][sid] += sig1
                total_by_node_origin[nxt][sid] += sig1
                min_hop[nxt] = 1

        for u_id, origin_map in hop1_by_node_origin.items():
            u_node = nodes_by_id.get(u_id)
            if u_node is None:
                continue
            u_adj = adj.get(u_id, ())
            deg = max(1, len(u_adj))
            denom_deg = math.sqrt(deg)
            for edge, nxt, is_rev in u_adj:
                if nxt in seed_set or nxt == u_id:
                    continue
                w_eff = _edge_effective_weight(
                    edge,
                    cur_activation_count=u_node.activation_count,
                    deg_traversable=deg,
                    is_reverse=is_rev,
                    cfg=self._rcfg,
                )
                factor = self._rcfg.gamma_hop2 * (w_eff / denom_deg)
                if factor <= 0.0:
                    continue
                for origin_sid, sig1_val in origin_map.items():
                    sig2 = sig1_val * factor
                    if sig2 <= 0.0:
                        continue
                    total_by_node_origin[nxt][origin_sid] += sig2
                    min_hop.setdefault(nxt, 2)

        # 4. Compute wave_score with interference (strictly non-seed nodes with k >= 2)
        wave_base_scores: dict[str, tuple[float, int, int]] = {}
        for nid, origin_map in total_by_node_origin.items():
            if nid in seed_set or nid not in nodes_by_id:
                continue
            k = len(origin_map)
            raw_sum = sum(origin_map.values())
            if k >= 2:
                mult = 1.0 + self._rcfg.interference_beta * min(
                    k - 1, self._rcfg.interference_max_extra
                )
                score = raw_sum * mult
            else:
                score = raw_sum
            wave_base_scores[nid] = (score, min_hop[nid], k)

        # 5. Live exact freshness_mult ∈ [0.85, 1.15] on the active subgraph (§5.2 п. 2)
        activated_ids = sorted(set(active_seed_ids) | set(wave_base_scores.keys()))
        acts_by_node = self._storage.get_node_activations_for_nodes(activated_ids)
        bridge_ids = compute_bridge_node_ids(tuple(nodes_by_id.values()), all_edges)

        activated: dict[str, ActivatedNode] = {}
        for nid in activated_ids:
            node = nodes_by_id[nid]
            d_eff = effective_decay_rate(
                node, is_bridge=(nid in bridge_ids), cfg=self._fcfg
            )
            b_val = compute_actr_base_activation(
                node,
                acts_by_node.get(nid, ()),
                s_now=s_now,
                d_eff=d_eff,
                petrov_k=self._fcfg.petrov_k,
            )
            freshness = compute_freshness_mult(b_val)
            if nid in seed_set:
                base_sc = seed_scores_raw[nid]
                hop = 0
                seed_cnt = 1
            else:
                base_sc, hop, seed_cnt = wave_base_scores[nid]
            activated[nid] = ActivatedNode(
                node=node,
                hop=hop,
                base_score=base_sc,
                freshness_mult=freshness,
                rank_score=base_sc * freshness,
                seed_count=seed_cnt,
            )

        return ActivationResult(
            seed_ids=tuple(active_seed_ids),
            activated=activated,
            nodes_by_id=nodes_by_id,
            edges=all_edges,
        )


def _format_n1_entry(node: Node) -> str:
    lines = [
        f"- [{node.node_id} | {node.trust_tier} | {node.node_type}] {node.title}",
        f"  {node.n1_full}",
    ]
    if node.rationale and node.rationale.strip():
        lines.append(f"  Причина отказа (rationale): {node.rationale.strip()}")
    return "\n".join(lines)


def _format_n2_entry(node: Node) -> str:
    lines = [
        f"- [{node.node_id} | {node.trust_tier} | {node.node_type}] {node.title}: {node.n2_summary}"
    ]
    # Mandatory rationale output for rejected_option at N2 (§3.4 & §4.5 п. 1)
    if node.node_type == "rejected_option" and node.rationale and node.rationale.strip():
        lines.append(f"  Причина отказа (rationale): {node.rationale.strip()}")
    return "\n".join(lines)


def _format_beacon_entry(node: Node) -> str:
    return f"- [{node.node_id} | {node.trust_tier}] {node.beacon}"


def _render_recalled_memory(
    n1_nodes: Sequence[Node],
    n2_nodes: Sequence[Node],
    beacon_nodes: Sequence[Node],
) -> str:
    if not n1_nodes and not n2_nodes and not beacon_nodes:
        return ""
    sections: list[str] = ["<recalled_memory>"]
    if n1_nodes:
        sections.append("[N1 — Полные карточки]")
        for node in n1_nodes:
            sections.append(_format_n1_entry(node))
    if n2_nodes:
        sections.append("[N2 — Краткие сводки]")
        for node in n2_nodes:
            sections.append(_format_n2_entry(node))
    if beacon_nodes:
        sections.append("[Beacons — Маяки (для подробностей вызови expand_node)]")
        for node in beacon_nodes:
            sections.append(_format_beacon_entry(node))
    sections.append("</recalled_memory>")
    return "\n".join(sections)


class ProjectionBuilder:
    """Build dynamic L1 `<recalled_memory>` gradient within token budget (§4.5 п. 1)."""

    def build(
        self,
        activation: ActivationResult,
        *,
        l0_node_ids: frozenset[str],
        cfg: ProjectionConfig,
        projection_mode: str | None = None,
        total_dynamic_token_budget: int | None = None,
    ) -> ProjectionResult:
        budget = (
            cfg.total_dynamic_token_budget
            if total_dynamic_token_budget is None
            else total_dynamic_token_budget
        )
        mode = projection_mode or cfg.projection_mode

        if budget <= 0 or not activation.activated:
            return ProjectionResult(
                xml="",
                n1_ids=(),
                n2_ids=(),
                beacon_ids=(),
                shown_n1_n2_ids=(),
                tokens_used=0,
            )

        # Exclude L0 pinned nodes from dynamic L1 (already rendered in static prefix, never consume max_n1_nodes)
        candidates = [
            act
            for nid, act in activation.activated.items()
            if nid not in l0_node_ids and act.node.l0_status != "pinned"
        ]
        if not candidates:
            return ProjectionResult(
                xml="",
                n1_ids=(),
                n2_ids=(),
                beacon_ids=(),
                shown_n1_n2_ids=(),
                tokens_used=0,
            )

        def _sort_key(a: ActivatedNode) -> tuple[float, float, str]:
            return (-a.rank_score, -a.base_score, a.node.node_id)

        n1_nodes: list[Node] = []
        n2_nodes: list[Node] = []
        beacon_nodes: list[Node] = []
        protected_n2_ids: set[str] = set()

        if mode == "gradient":
            # 1) N1 tier: hop==0 >= n1_seed_min_score OR hop==1 bridge (k>=2) >= n1_bridge_min_score
            n1_eligible = sorted(
                [
                    a
                    for a in candidates
                    if (a.hop == 0 and a.base_score >= cfg.n1_seed_min_score)
                    or (
                        a.hop == 1
                        and a.seed_count >= 2
                        and a.base_score >= cfg.n1_bridge_min_score
                    )
                ],
                key=_sort_key,
            )
            selected_n1 = n1_eligible[: cfg.max_n1_nodes]
            n1_nodes = [a.node for a in selected_n1]
            chosen_ids = {n.node_id for n in n1_nodes}

            # 2) Rake protection: direct active rejected_option neighbor of any N1 node -> guaranteed >= N2
            direct_neighbors_of_n1: set[str] = set()
            for e in activation.edges:
                if e.src_id in chosen_ids and e.dst_id not in chosen_ids:
                    direct_neighbors_of_n1.add(e.dst_id)
                elif e.dst_id in chosen_ids and e.src_id not in chosen_ids:
                    direct_neighbors_of_n1.add(e.src_id)

            rake_nodes: list[Node] = []
            for nid in sorted(direct_neighbors_of_n1):
                if nid in l0_node_ids:
                    continue
                nb = activation.nodes_by_id.get(nid)
                if (
                    nb is not None
                    and nb.status == "active"
                    and nb.l0_status != "pinned"
                    and nb.node_type == "rejected_option"
                ):
                    rake_nodes.append(nb)
                    protected_n2_ids.add(nid)

            # Sort rake_nodes by activated rank if activated, else by node_id
            rake_nodes.sort(
                key=lambda n: (
                    -(activation.activated[n.node_id].rank_score)
                    if n.node_id in activation.activated
                    else 0.0,
                    n.node_id,
                )
            )

            # 3) N2 tier: protected rejected_option neighbors first, then hop<=1 >= n2_min_score
            n2_pool: list[Node] = []
            for rn in rake_nodes:
                if rn.node_id not in chosen_ids:
                    n2_pool.append(rn)
                    chosen_ids.add(rn.node_id)

            regular_n2 = sorted(
                [
                    a
                    for a in candidates
                    if a.node.node_id not in chosen_ids
                    and a.hop <= 1
                    and a.base_score >= cfg.n2_min_score
                ],
                key=_sort_key,
            )
            remaining_n2_slots = max(0, cfg.max_n2_nodes - len(n2_pool))
            # If rake_nodes alone exceed max_n2_nodes, keep rake_nodes up to max(max_n2_nodes, len(rake_nodes))
            # only if max_n2_nodes > 0 (guaranteed minimum N2 for rejected_option next to N1).
            if cfg.max_n2_nodes == 0:
                n2_nodes = []
                # Return rake_nodes to eligible pool if max_n2_nodes explicitly 0
                chosen_ids -= {rn.node_id for rn in rake_nodes}
                protected_n2_ids.clear()
            else:
                n2_nodes = n2_pool + [a.node for a in regular_n2[:remaining_n2_slots]]
                chosen_ids |= {n.node_id for n in n2_nodes}

            # 4) Beacon tier: remaining hop<=2 >= beacon_min_score (including overflow from N1/N2)
            beacon_eligible = sorted(
                [
                    a
                    for a in candidates
                    if a.node.node_id not in chosen_ids
                    and a.hop <= 2
                    and a.base_score >= cfg.beacon_min_score
                ],
                key=_sort_key,
            )
            beacon_nodes = [a.node for a in beacon_eligible[: cfg.max_beacons]]

            # 5) Bottom-up graceful budget degradation: beacon->drop, N2->beacon, N1->N2
            rendered = _render_recalled_memory(n1_nodes, n2_nodes, beacon_nodes)
            while rendered and estimate_tokens(rendered) > budget:
                if beacon_nodes:
                    beacon_nodes.pop()
                else:
                    # Prefer demoting a non-protected N2 -> beacon first
                    non_prot_idx = next(
                        (
                            idx
                            for idx in range(len(n2_nodes) - 1, -1, -1)
                            if n2_nodes[idx].node_id not in protected_n2_ids
                        ),
                        None,
                    )
                    if non_prot_idx is not None:
                        demoted = n2_nodes.pop(non_prot_idx)
                        beacon_nodes.append(demoted)
                    elif n1_nodes:
                        demoted = n1_nodes.pop()
                        n2_nodes.append(demoted)
                    elif n2_nodes:
                        demoted = n2_nodes.pop()
                        beacon_nodes.append(demoted)
                    else:
                        break
                rendered = _render_recalled_memory(n1_nodes, n2_nodes, beacon_nodes)
        else:
            # A/B comparison modes: n1_only | n2_only | beacons_only
            total_cap = max(1, cfg.max_n1_nodes + cfg.max_n2_nodes + cfg.max_beacons)
            eligible = sorted(
                [a for a in candidates if a.hop <= 2 and a.base_score >= cfg.beacon_min_score],
                key=_sort_key,
            )[:total_cap]
            nodes_flat = [a.node for a in eligible]
            if mode == "n1_only":
                n1_nodes = nodes_flat
                target_list = n1_nodes
            elif mode == "n2_only":
                n2_nodes = nodes_flat
                target_list = n2_nodes
            else:  # beacons_only
                beacon_nodes = nodes_flat
                target_list = beacon_nodes

            rendered = _render_recalled_memory(n1_nodes, n2_nodes, beacon_nodes)
            while rendered and estimate_tokens(rendered) > budget and target_list:
                target_list.pop()
                rendered = _render_recalled_memory(n1_nodes, n2_nodes, beacon_nodes)

        n1_ids = tuple(n.node_id for n in n1_nodes)
        n2_ids = tuple(n.node_id for n in n2_nodes)
        beacon_ids = tuple(n.node_id for n in beacon_nodes)
        return ProjectionResult(
            xml=rendered,
            n1_ids=n1_ids,
            n2_ids=n2_ids,
            beacon_ids=beacon_ids,
            shown_n1_n2_ids=n1_ids + n2_ids,
            tokens_used=estimate_tokens(rendered),
        )


def retrieve_pending_fallback(
    storage: StoragePort,
    analyzer: TextAnalyzer,
    analyzed_query: AnalyzedText,
    *,
    session_id: str,
    window_start_id: int,
    max_pending_fallback_tokens: int,
    cfg: RetrievalConfig | None = None,
    max_event_id: int | None = None,
) -> PendingFallbackResult:
    """Read-only blind-spot protection via events_fts for unconsolidated pending events (§4.4)."""
    rcfg = cfg or RetrievalConfig()
    if (
        max_pending_fallback_tokens <= 0
        or not analyzed_query.groups
        or not analyzed_query.fts_query
    ):
        return PendingFallbackResult(xml="", events=(), event_ids=(), tokens_used=0)

    # Fast-path SELECT 1 check (0 FTS5 cost when no pending events exist outside window)
    if not storage.has_pending_outside_window(
        session_id, window_start_id, max_event_id=max_event_id
    ):
        return PendingFallbackResult(xml="", events=(), event_ids=(), tokens_used=0)

    raw_hits = storage.search_events_fts(
        analyzed_query.fts_query,
        pending_only=True,
        exclude_session_id=session_id,
        before_event_id=window_start_id,
        max_event_id=max_event_id,
        limit=max(10, rcfg.pending_max_fragments * 3),
    )
    if not raw_hits:
        return PendingFallbackResult(xml="", events=(), event_ids=(), tokens_used=0)

    query_groups = analyzed_query.groups
    num_query_groups = len(query_groups)
    scored: list[tuple[float, Event]] = []

    for hit in raw_hits:
        raw_pos = max(0.0, -float(hit.raw_bm25))
        bm25_norm = raw_pos / (raw_pos + rcfg.k_sat)
        event_tokens = set(analyzer.build_fts_document(hit.event.content).split())
        matched_count = sum(
            1 for grp in query_groups if any(f in event_tokens for f in grp.forms)
        )
        query_coverage = matched_count / num_query_groups
        if matched_count >= 2 or (num_query_groups == 1 and matched_count == 1):
            pending_overlap_floor = rcfg.pending_overlap_floor_weight * query_coverage
        else:
            pending_overlap_floor = 0.0
        score = min(1.0, max(bm25_norm, pending_overlap_floor))
        if score >= rcfg.tau_pending:
            scored.append((score, hit.event))

    if not scored:
        return PendingFallbackResult(xml="", events=(), event_ids=(), tokens_used=0)

    scored.sort(key=lambda item: (-item[0], item[1].id))

    header = (
        "<recent_unconsolidated_events>\n"
        "[Сырые неконсолидированные реплики до сна — у них НЕТ node_id, "
        "НЕ вызывай для них expand_node]"
    )
    footer = "</recent_unconsolidated_events>"
    wrapper_tokens = estimate_tokens(f"{header}\n\n{footer}")
    if wrapper_tokens >= max_pending_fallback_tokens:
        return PendingFallbackResult(xml="", events=(), event_ids=(), tokens_used=0)

    chosen_events: list[Event] = []
    chosen_lines: list[str] = []

    for _score, ev in scored:
        if len(chosen_events) >= rcfg.pending_max_fragments:
            break
        prefix = f"- [session={ev.session_id} | role={ev.role} | seq={ev.event_seq}] "
        content_clean = ev.content.strip()
        candidate_line = prefix + content_clean
        candidate_xml = "\n".join([header, *chosen_lines, candidate_line, footer])
        if estimate_tokens(candidate_xml) <= max_pending_fallback_tokens:
            chosen_events.append(ev)
            chosen_lines.append(candidate_line)
            continue

        # If this is the very first fragment and exceeds budget, truncate cleanly to fit
        if not chosen_events:
            base_xml = "\n".join([header, prefix + "...", footer])
            remaining_tokens = max_pending_fallback_tokens - estimate_tokens(base_xml)
            if remaining_tokens >= 8:
                max_chars = max(16, remaining_tokens * 3 - 4)
                truncated_line = prefix + content_clean[:max_chars].rstrip() + "..."
                candidate_xml = "\n".join([header, truncated_line, footer])
                if estimate_tokens(candidate_xml) <= max_pending_fallback_tokens:
                    chosen_events.append(ev)
                    chosen_lines.append(truncated_line)
            break

    if not chosen_events:
        return PendingFallbackResult(xml="", events=(), event_ids=(), tokens_used=0)

    final_xml = "\n".join([header, *chosen_lines, footer])
    return PendingFallbackResult(
        xml=final_xml,
        events=tuple(chosen_events),
        event_ids=tuple(ev.id for ev in chosen_events),
        tokens_used=estimate_tokens(final_xml),
    )
