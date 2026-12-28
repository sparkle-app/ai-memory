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
    TokenForms,
    estimate_tokens,
)
from ai_memory.core.ports import CandidateChannel, StoragePort, TextAnalyzer
from ai_memory.nlp.zipf import zipf_to_ic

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


@dataclass(frozen=True, slots=True)
class _QueryIcPlan:
    """Per-group continuous Information Content (Zipf + smoothed L2-DF + POS) & filtered FTS query."""

    effective_fts_query: str
    group_ics: tuple[float, ...]
    total_ic: float
    content_group_count: int
    form_ic_map: dict[str, float]
    total_docs: int
    df_map: dict[str, int]


def _quote_fts_term(term: str) -> str:
    clean = term.replace('"', "").strip()
    return f'"{clean}"'


def _format_fts_query_from_groups(groups: Sequence[TokenForms]) -> str:
    if not groups:
        return ""
    parts: list[str] = []
    for grp in groups:
        quoted = [
            _quote_fts_term(f) for f in grp.forms if f.replace('"', "").strip()
        ]
        if not quoted:
            continue
        if len(quoted) == 1:
            parts.append(quoted[0])
        else:
            parts.append("(" + " OR ".join(quoted) + ")")
    return " OR ".join(parts)


def _phrase_groups(analyzer: TextAnalyzer, phrase: str) -> tuple[TokenForms, ...]:
    fn = getattr(analyzer, "phrase_token_groups", None)
    if callable(fn):
        return fn(phrase)
    return analyzer.analyze(phrase).groups


def _local_df_to_ic(df: int, total_docs: int, prior: float) -> tuple[float, float]:
    """Return `(p_local, ic_local)` with Dirichlet smoothing against small-N cold-start collapse."""
    if total_docs <= 0 or df <= 0:
        return 0.0, 1.0
    p_local = df / (total_docs + prior)
    if p_local <= 0.02:
        return p_local, 1.0
    # Linear in Shannon self-information (-log10(p)) from p=0.02 (1.70) to p=0.30 (0.52)
    ic_local = 0.10 + 0.90 * ((-math.log10(p_local) - 0.52) / (1.70 - 0.52))
    return p_local, max(0.10, min(1.0, ic_local))


def _compute_query_ic_plan(
    storage: StoragePort,
    analyzed_query: AnalyzedText,
    cfg: RetrievalConfig,
    *,
    max_event_id: int | None = None,
) -> _QueryIcPlan:
    """Compute continuous per-group IC (Zipf + L2-DF + POS) and conservative MATCH query."""
    groups = analyzed_query.groups
    if not groups:
        return _QueryIcPlan(
            effective_fts_query="",
            group_ics=(),
            total_ic=0.0,
            content_group_count=0,
            form_ic_map={},
            total_docs=0,
            df_map={},
        )

    lookup_keys = [
        (grp.lemmas[0] if grp.lemmas else grp.raw_norm) for grp in groups
    ]
    df_fn = getattr(storage, "get_events_fts_term_df", None)
    if callable(df_fn):
        total_docs, df_map = df_fn(lookup_keys, max_event_id=max_event_id)
    else:
        total_docs, df_map = 0, {}

    group_ics: list[float] = []
    match_groups: list[TokenForms] = []
    form_ic_map: dict[str, float] = {}
    content_count = 0
    for grp, key in zip(groups, lookup_keys):
        ic_zipf = zipf_to_ic(grp.zipf)
        df = df_map.get(key, 0)
        p_local, ic_local = _local_df_to_ic(df, total_docs, cfg.df_smoothing_prior)
        ic = max(0.05, min(ic_zipf, ic_local) * grp.pos_weight)
        group_ics.append(ic)
        if ic >= cfg.content_ic_threshold:
            content_count += 1
        for form in grp.forms:
            prev = form_ic_map.get(form)
            if prev is None or ic > prev:
                form_ic_map[form] = ic

        is_low_ic_filler = (
            grp.is_functional_pos
            or (grp.zipf >= cfg.fts_filler_zipf_threshold)
            or (total_docs > 0 and p_local >= cfg.fts_filler_df_ratio)
        )
        if not is_low_ic_filler:
            match_groups.append(grp)

    if match_groups:
        effective_fts_query = _format_fts_query_from_groups(match_groups)
    else:
        # Safe fallback: when the entire query consists of high-frequency/functional tokens,
        # keep original MATCH query and let low IC weights damp scoring below tau_gate.
        effective_fts_query = analyzed_query.fts_query

    return _QueryIcPlan(
        effective_fts_query=effective_fts_query,
        group_ics=tuple(group_ics),
        total_ic=sum(group_ics),
        content_group_count=content_count,
        form_ic_map=form_ic_map,
        total_docs=total_docs,
        df_map=df_map,
    )


def _coordination_factor(
    *,
    content_group_count: int,
    matched_content_count: int,
    ic_coverage: float,
    single_term_coord_min: float,
) -> float:
    """Standard Lucene-style coordination factor against 1-term accidental hits on multi-term queries."""
    if content_group_count <= 1 or matched_content_count >= 2:
        return 1.0
    if matched_content_count == 1:
        return max(single_term_coord_min, min(1.0, ic_coverage))
    # Only low-IC filler tokens matched
    return single_term_coord_min * ic_coverage


def _phrase_token_ic(tg: TokenForms, ic_plan: _QueryIcPlan) -> float:
    """Look up a matched phrase token's IC from the query IC plan (fallback to Zipf*POS)."""
    best: float | None = None
    for form in tg.forms:
        val = ic_plan.form_ic_map.get(form)
        if val is not None and (best is None or val > best):
            best = val
    if best is not None:
        return best
    return max(0.05, zipf_to_ic(tg.zipf) * tg.pos_weight)


def _trigger_df_specificity(phrase_len: int, trigger_node_df: int) -> float:
    """Compute active-node trigger IDF specificity factor (shared by phrase and union floors)."""
    df_extra = max(0, trigger_node_df - 1)
    if phrase_len >= 2:
        # Multi-word phrase match: gentle IDF damping only across broad topic clusters.
        return 1.0 / (1.0 + 0.05 * df_extra)
    return 1.0 / (1.0 + 0.50 * df_extra)


def _differentiated_phrase_floor(
    base_floor: float,
    phrase_groups: Sequence[TokenForms],
    ic_plan: _QueryIcPlan,
    *,
    trigger_node_df: int = 1,
) -> float:
    """Compute specificity-aware trigger/title floor (token IC + query share + L1 trigger IDF)."""
    if not phrase_groups:
        return 0.0
    total_query_ic = max(1e-6, ic_plan.total_ic)
    phrase_ic = sum(_phrase_token_ic(tg, ic_plan) for tg in phrase_groups)
    df_spec = _trigger_df_specificity(len(phrase_groups), trigger_node_df)
    if len(phrase_groups) >= 2:
        return base_floor * min(1.0, phrase_ic) * df_spec
    # Single-word trigger/title: scales with term IC, active-node specificity (IDF), and
    # share of query explained (rare proper/technical terms with ic >= 0.95 keep full share
    # even inside long conversational questions, while everyday nouns damp by query share).
    base_share = 0.20 + 0.80 * min(1.0, (phrase_ic / total_query_ic) / 0.50)
    rarity_bonus = max(0.0, min(1.0, (phrase_ic - 0.70) / 0.25))
    share_factor = base_share + (1.0 - base_share) * rarity_bonus
    return base_floor * min(1.0, phrase_ic) * share_factor * df_spec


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

        ic_plan = _compute_query_ic_plan(self._storage, analyzed_query, self._cfg)
        if not ic_plan.effective_fts_query:
            return []

        rows = self._storage.search_nodes_fts(
            ic_plan.effective_fts_query,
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
        total_ic = max(1e-6, ic_plan.total_ic)

        # Pre-collect matched triggers per candidate row so we can batch-query active-node DF once.
        matched_trigs_per_row: list[list[tuple[str, tuple[TokenForms, ...]]]] = []
        all_matched_trig_phrases: list[str] = []
        for row in rows:
            row_trigs: list[tuple[str, tuple[TokenForms, ...]]] = []
            for norm_phrase, _lem_phrase in row.triggers:
                trig_groups = _phrase_groups(self._analyzer, norm_phrase)
                if trig_groups and all(
                    any(f in query_all_forms for f in tg.forms) for tg in trig_groups
                ):
                    row_trigs.append((norm_phrase, trig_groups))
                    all_matched_trig_phrases.append(norm_phrase)
            matched_trigs_per_row.append(row_trigs)

        trig_df_fn = getattr(self._storage, "get_trigger_node_df", None)
        if all_matched_trig_phrases and callable(trig_df_fn):
            trig_df_map: dict[str, int] = trig_df_fn(all_matched_trig_phrases)
        else:
            trig_df_map = {}

        hits: list[CandidateHit] = []
        for row, row_trigs in zip(rows, matched_trigs_per_row):
            raw_pos = max(0.0, -float(row.raw_bm25))
            bm25_raw_norm = raw_pos / (raw_pos + self._cfg.k_sat)

            node_tokens: set[str] = (
                set(row.fts_title.split())
                | set(row.fts_triggers.split())
                | set(row.fts_summary.split())
                | set(row.fts_body.split())
            )
            matched_terms: list[str] = []
            matched_ic = 0.0
            matched_content_count = 0
            for grp, g_ic in zip(query_groups, ic_plan.group_ics):
                if any(f in node_tokens for f in grp.forms):
                    matched_terms.append(grp.raw_norm)
                    matched_ic += g_ic
                    if g_ic >= self._cfg.content_ic_threshold:
                        matched_content_count += 1

            ic_coverage = matched_ic / total_ic
            ic_damping = min(1.0, matched_ic / self._cfg.ic_match_full_weight)
            coord = _coordination_factor(
                content_group_count=ic_plan.content_group_count,
                matched_content_count=matched_content_count,
                ic_coverage=ic_coverage,
                single_term_coord_min=self._cfg.single_term_coord_min,
            )
            bm25_norm = bm25_raw_norm * ic_damping * coord

            # 1) Differentiated trigger_floor: checked strictly per individual trigger row
            matched_triggers: list[str] = []
            trigger_floor = 0.0
            matched_trig_token_ics: dict[tuple[str, ...], float] = {}
            for norm_phrase, trig_groups in row_trigs:
                matched_triggers.append(norm_phrase)
                t_df = max(1, trig_df_map.get(norm_phrase, 1))
                tr_score = _differentiated_phrase_floor(
                    self._cfg.trigger_floor,
                    trig_groups,
                    ic_plan,
                    trigger_node_df=t_df,
                )
                if tr_score > trigger_floor:
                    trigger_floor = tr_score
                df_spec = _trigger_df_specificity(len(trig_groups), t_df)
                for tg in trig_groups:
                    t_ic = _phrase_token_ic(tg, ic_plan) * df_spec
                    prev = matched_trig_token_ics.get(tg.forms)
                    if prev is None or t_ic > prev:
                        matched_trig_token_ics[tg.forms] = t_ic
            if len(matched_trig_token_ics) >= 2:
                # Multiple distinct trigger tokens corroborated on the same node (e.g., БД + WAL + ёжик)
                union_ic = sum(matched_trig_token_ics.values())
                union_floor = self._cfg.trigger_floor * min(1.0, union_ic / 1.5)
                if union_floor > trigger_floor:
                    trigger_floor = union_floor

            # 2) Differentiated title_floor: all meaningful tokens of node.title matched query
            title_floor = 0.0
            if row.title:
                title_groups = _phrase_groups(self._analyzer, row.title)
                if title_groups and all(
                    any(f in query_all_forms for f in tg.forms) for tg in title_groups
                ):
                    title_floor = _differentiated_phrase_floor(
                        self._cfg.title_floor, title_groups, ic_plan
                    )
            else:
                title_toks = set(row.fts_title.split())
                if title_toks and title_toks.issubset(query_all_forms):
                    title_floor = self._cfg.title_floor * ic_damping

            # 3) overlap_floor: active when >=2 content groups matched OR short <=1-content query matched
            if matched_content_count >= 2 or (
                ic_plan.content_group_count <= 1
                and (num_query_groups == 1 or matched_content_count == 1)
                and len(matched_terms) >= 1
            ):
                overlap_floor = (
                    self._cfg.overlap_floor_weight * ic_coverage * ic_damping
                )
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
            top_rank_score = max(a.rank_score for a in candidates)
            primary_rel_floor = cfg.tail_cutoff_ratio * top_rank_score
            # Hop-2 beacons naturally decay by gamma_hop1 * gamma_hop2 / sqrt(deg) (~0.16-0.22),
            # so scale beacon tail cutoff proportionally (0.20x) to preserve genuine 2-hop beacons.
            beacon_rel_floor = (cfg.tail_cutoff_ratio * 0.20) * top_rank_score

            # 1) N1 tier: hop==0 >= n1_seed_min_score OR hop==1 bridge (k>=2) >= n1_bridge_min_score
            n1_eligible = sorted(
                [
                    a
                    for a in candidates
                    if a.rank_score >= primary_rel_floor
                    and (
                        (a.hop == 0 and a.base_score >= cfg.n1_seed_min_score)
                        or (
                            a.hop == 1
                            and a.seed_count >= 2
                            and a.base_score >= cfg.n1_bridge_min_score
                        )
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

            # 3) N2 tier: protected rejected_option neighbors first, then hop<=1 >= n2_min_score & tail_cutoff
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
                    and a.rank_score >= primary_rel_floor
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

            # 4) Beacon tier: remaining hop<=2 >= beacon_min_score & scaled tail_cutoff
            beacon_eligible = sorted(
                [
                    a
                    for a in candidates
                    if a.node.node_id not in chosen_ids
                    and a.hop <= 2
                    and a.base_score >= cfg.beacon_min_score
                    and a.rank_score >= beacon_rel_floor
                ],
                key=_sort_key,
            )
            beacon_nodes = [a.node for a in beacon_eligible[: cfg.max_beacons]]

            # 5) Balanced graceful budget degradation: trim weakest excess tail (beacons > 2,
            #    non-protected N2 > 2), then demote secondary N1 -> N2 BEFORE wiping out the
            #    remaining N2/Beacon gradient, preserving rake-protected rejected_option nodes.
            min_reserved_beacons = min(2, cfg.max_beacons)
            min_reserved_n2 = min(2, cfg.max_n2_nodes)

            def _insert_demoted_n1(node: Node) -> None:
                if cfg.max_n2_nodes > 0:
                    insert_pos = sum(
                        1 for n in n2_nodes if n.node_id in protected_n2_ids
                    )
                    n2_nodes.insert(insert_pos, node)
                elif cfg.max_beacons > 0:
                    beacon_nodes.insert(0, node)

            def _last_non_protected_n2_idx() -> int | None:
                return next(
                    (
                        idx
                        for idx in range(len(n2_nodes) - 1, -1, -1)
                        if n2_nodes[idx].node_id not in protected_n2_ids
                    ),
                    None,
                )

            rendered = _render_recalled_memory(n1_nodes, n2_nodes, beacon_nodes)
            while rendered and estimate_tokens(rendered) > budget:
                # Phase A: trim weakest excess beacons down to reserved floor
                if len(beacon_nodes) > min_reserved_beacons:
                    beacon_nodes.pop()
                # Phase B: trim weakest excess non-protected N2 down to reserved floor
                elif (
                    len(n2_nodes) > min_reserved_n2
                    and _last_non_protected_n2_idx() is not None
                ):
                    idx_drop = _last_non_protected_n2_idx()
                    assert idx_drop is not None
                    n2_nodes.pop(idx_drop)
                # Phase C: demote secondary N1 -> N2 BEFORE wiping out reserved N2/Beacons
                elif len(n1_nodes) > 1:
                    _insert_demoted_n1(n1_nodes.pop())
                # Phase D: trim remaining beacons
                elif beacon_nodes:
                    beacon_nodes.pop()
                else:
                    # Phase E: demote remaining non-protected N2 -> beacon, then top N1 -> N2, then protected N2
                    non_prot_idx = _last_non_protected_n2_idx()
                    if non_prot_idx is not None:
                        demoted = n2_nodes.pop(non_prot_idx)
                        if cfg.max_beacons > 0:
                            beacon_nodes.append(demoted)
                    elif n1_nodes:
                        _insert_demoted_n1(n1_nodes.pop())
                    elif n2_nodes:
                        demoted = n2_nodes.pop()
                        if cfg.max_beacons > 0:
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

    ic_plan = _compute_query_ic_plan(
        storage, analyzed_query, rcfg, max_event_id=max_event_id
    )
    if not ic_plan.effective_fts_query:
        return PendingFallbackResult(xml="", events=(), event_ids=(), tokens_used=0)

    raw_hits = storage.search_events_fts(
        ic_plan.effective_fts_query,
        pending_only=True,
        exclude_session_id=session_id,
        before_event_id=window_start_id,
        max_event_id=max_event_id,
        limit=max(rcfg.pending_candidate_limit, rcfg.pending_max_fragments * 3),
    )
    if not raw_hits:
        return PendingFallbackResult(xml="", events=(), event_ids=(), tokens_used=0)

    query_groups = analyzed_query.groups
    num_query_groups = len(query_groups)
    total_ic = max(1e-6, ic_plan.total_ic)
    scored: list[tuple[float, Event]] = []

    for hit in raw_hits:
        raw_pos = max(0.0, -float(hit.raw_bm25))
        bm25_raw_norm = raw_pos / (raw_pos + rcfg.pending_k_sat)
        event_tokens = set(analyzer.build_fts_document(hit.event.content).split())
        matched_count = 0
        matched_content_count = 0
        matched_ic = 0.0
        for grp, g_ic in zip(query_groups, ic_plan.group_ics):
            if any(f in event_tokens for f in grp.forms):
                matched_count += 1
                matched_ic += g_ic
                if g_ic >= rcfg.content_ic_threshold:
                    matched_content_count += 1
        ic_coverage = matched_ic / total_ic
        ic_damping = min(1.0, matched_ic / rcfg.ic_match_full_weight)
        coord = _coordination_factor(
            content_group_count=ic_plan.content_group_count,
            matched_content_count=matched_content_count,
            ic_coverage=ic_coverage,
            single_term_coord_min=rcfg.single_term_coord_min,
        )
        bm25_norm = bm25_raw_norm * ic_damping * coord
        if matched_content_count >= 2 or (
            ic_plan.content_group_count <= 1
            and (num_query_groups == 1 or matched_content_count == 1)
            and matched_count >= 1
        ):
            pending_overlap_floor = (
                rcfg.pending_overlap_floor_weight * ic_coverage * ic_damping
            )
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
