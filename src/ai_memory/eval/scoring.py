"""Deterministic two-pillar scoring, gap-free Failure Attribution, and A/B run diffing (§5)."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

from ai_memory.config import ProjectionConfig
from ai_memory.core.models import CandidateHit, Edge, Node, estimate_tokens
from ai_memory.core.ports import TextAnalyzer
from ai_memory.core.retrieval import ActivationResult, ProjectionResult
from ai_memory.eval.dataset import CaseDistanceInfo, EvalCase
from ai_memory.nlp.analyzer import RuEnTextAnalyzer

SOFT_NOISE_TOKEN_CAP = 120
MAX_MERGE_CHAIN_HOPS = 16

# Heuristic refusal cues ONLY used for non-deterministic +Solver `FP_HALLUCINATION` flagging.
_REFUSAL_CUES_RE = re.compile(
    r"(в\s+памяти\s+(?:нет|чисто|пусто|не\s+наш|отсутств)|"
    r"у\s+меня\s+нет\s+(?:запис|информац|данн|упоминан|сведен)|"
    r"нет\s+(?:записей|информации|данных|упоминаний|сведений)|"
    r"не\s+(?:обсуждали|упоминал|рассказывал|говорил|наш[её]л|нашла|вижу\s+в\s+памяти)|"
    r"этого\s+нет|не\s+знаю|не\s+располагаю|no\s+record|don't\s+have\s+any\s+record|"
    r"not\s+in\s+(?:my\s+)?memory|never\s+discussed|no\s+information)",
    re.IGNORECASE,
)

# Outcome rank for A/B transition classification (higher = better)
_POSITIVE_OUTCOME_RANK: dict[str, int] = {
    "HIT_L0": 100,
    "HIT_N1": 100,
    "HIT_N2": 85,
    "HIT_PENDING_FALLBACK": 80,
    "HIT_BEACON_EXPANDABLE": 60,
    "HIT_BEACON_BLIND": 25,
    "HIT_HISTORY_ONLY": 15,
    "MISS_COMPRESSION_LOSS": 10,
    "MISS_BUDGET_DROPPED": 8,
    "MISS_WAVE_TOO_WEAK": 6,
    "MISS_SEED_CUTOFF": 5,
    "MISS_GATE_REJECTED": 4,
    "MISS_RETRIEVAL_FTS": 3,
    "MISS_PENDING_FTS": 3,
    "MISS_CONSOLIDATION_SUPERSEDED": 2,
    "MISS_CONSOLIDATION_EVICTED": 2,
    "MISS_CONSOLIDATION_NOT_EXTRACTED": 1,
}

_NEGATIVE_OUTCOME_RANK: dict[str, int] = {
    "TN_CLEAN_ZERO_INJECT": 100,
    "TN_SOFT_NOISE": 50,
    "FP_FALSE_INJECT": 0,
}


_DEFAULT_RU_EN_ANALYZER = RuEnTextAnalyzer()


@lru_cache(maxsize=8192)
def _ru_en_text_token_set_cached(text: str) -> frozenset[str]:
    return frozenset(_DEFAULT_RU_EN_ANALYZER.build_fts_document(text).split())


def _text_token_set(text: str, analyzer: TextAnalyzer) -> frozenset[str]:
    if not text or not text.strip():
        return frozenset()
    if type(analyzer) is RuEnTextAnalyzer:
        return _ru_en_text_token_set_cached(text)
    return frozenset(analyzer.build_fts_document(text).split())


def _alias_matches(alias: str, doc_tokens: frozenset[str], analyzer: TextAnalyzer) -> bool:
    """Multi-word alias matches iff ALL meaningful tokens of the alias appear in `doc_tokens`."""
    if not alias or not alias.strip() or not doc_tokens:
        return False
    analyzed = analyzer.analyze(alias, max_terms=16)
    if analyzed.groups:
        return all(any(f in doc_tokens for f in grp.forms) for grp in analyzed.groups)
    # Fallback when alias consists solely of stopwords/punctuation (e.g., short literal)
    raw_toks = _text_token_set(alias, analyzer)
    return bool(raw_toks) and raw_toks.issubset(doc_tokens)


def compute_fact_coverage(
    text: str,
    required_facts: Sequence[Sequence[str]],
    analyzer: TextAnalyzer,
) -> tuple[float, list[bool]]:
    """Compute deterministic Fact-Key coverage in [0.0, 1.0] and per-group match flags."""
    if not required_facts:
        return 1.0, []
    doc_tokens = _text_token_set(text, analyzer)
    if not doc_tokens:
        return 0.0, [False] * len(required_facts)
    flags: list[bool] = []
    for group in required_facts:
        matched = any(_alias_matches(alias, doc_tokens, analyzer) for alias in group)
        flags.append(matched)
    cov = sum(1 for f in flags if f) / len(flags)
    return round(cov, 4), flags


def _beacon_has_cue(
    beacon_text: str,
    *,
    required_facts: Sequence[Sequence[str]],
    query_prompt: str,
    node_title: str,
    analyzer: TextAnalyzer,
) -> bool:
    """Determine whether a 2-6 word beacon gives Solver a clear cue to call expand_node."""
    b_tokens = _text_token_set(beacon_text, analyzer)
    if not b_tokens:
        return False
    # 1) Any alias group from required_facts matches the beacon text
    for group in required_facts:
        if any(_alias_matches(alias, b_tokens, analyzer) for alias in group):
            return True
    # 2) Any meaningful lemma from the user query overlaps the beacon text
    q_analyzed = analyzer.analyze(query_prompt, max_terms=24)
    if any(any(f in b_tokens for f in grp.forms) for grp in q_analyzed.groups):
        return True
    # 3) Meaningful non-generic overlap with node title (at least 1 meaningful term)
    t_analyzed = analyzer.analyze(node_title, max_terms=12)
    if t_analyzed.groups and any(
        any(f in b_tokens for f in grp.forms) for grp in t_analyzed.groups
    ):
        # Only counts as cue if title itself also overlaps query or required_facts
        t_tokens = _text_token_set(node_title, analyzer)
        title_rel = any(
            any(f in t_tokens for f in grp.forms) for grp in q_analyzed.groups
        ) or any(
            any(_alias_matches(alias, t_tokens, analyzer) for alias in grp)
            for grp in required_facts
        )
        if title_rel:
            return True
    return False


def _resolve_canonical_node_id(
    node_id: str,
    nodes_by_id: Mapping[str, Node],
) -> str:
    """Follow `merged_into_node_id` chain with cycle & hop guard."""
    cur = node_id
    visited: set[str] = {cur}
    hops = 0
    while hops < MAX_MERGE_CHAIN_HOPS:
        node = nodes_by_id.get(cur)
        if node is None or node.status != "merged" or not node.merged_into_node_id:
            break
        nxt = node.merged_into_node_id
        if nxt in visited or nxt not in nodes_by_id:
            break
        visited.add(nxt)
        cur = nxt
        hops += 1
    return cur


def _nodes_within_2_hops(
    start_ids: Sequence[str],
    active_edges: Sequence[Edge],
    active_node_ids: set[str],
) -> set[str]:
    """Compute undirected 1-2 hop neighborhood on active nodes/edges."""
    adj: dict[str, set[str]] = defaultdict(set)
    for e in active_edges:
        if e.status != "active":
            continue
        if e.src_id in active_node_ids and e.dst_id in active_node_ids:
            adj[e.src_id].add(e.dst_id)
            adj[e.dst_id].add(e.src_id)
    hop1: set[str] = set()
    for s in start_ids:
        if s in active_node_ids:
            hop1 |= adj.get(s, set())
    hop2: set[str] = set(hop1)
    for n in hop1:
        hop2 |= adj.get(n, set())
    return hop2 | (set(start_ids) & active_node_ids)


def _node_full_text(node: Node) -> str:
    parts = [node.title, node.n1_full]
    if node.rationale and node.rationale.strip():
        parts.append(node.rationale.strip())
    return "\n".join(parts)


def _node_n2_text(node: Node) -> str:
    parts = [node.title, node.n2_summary]
    if node.node_type == "rejected_option" and node.rationale and node.rationale.strip():
        parts.append(node.rationale.strip())
    return "\n".join(parts)


def _estimate_node_rendered_tokens(node: Node, tier: str) -> int:
    if tier == "N1":
        return estimate_tokens(_node_full_text(node))
    if tier == "N2":
        return estimate_tokens(_node_n2_text(node))
    return estimate_tokens(node.beacon)


def evaluate_case_result(
    *,
    case: EvalCase,
    bucket: str,
    distance_info: CaseDistanceInfo,
    analyzer: TextAnalyzer,
    projection_cfg: ProjectionConfig,
    gold_evidence_event_ids: set[int],
    all_nodes_by_id: Mapping[str, Node],
    all_edges: Sequence[Edge],
    node_source_event_ids: Mapping[str, set[int]],
    l0_nodes: Sequence[Node],
    gate_passed: bool,
    gate_score: float,
    candidate_hits: Sequence[CandidateHit],
    activation: ActivationResult | None,
    projection: ProjectionResult,
    pending_fallback_event_ids: Sequence[int],
    pending_fallback_xml: str,
    in_history_window: bool,
    solver_answer: str | None = None,
    solver_expanded_node_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Deterministically score a single evaluated case with exhaustive Failure Attribution."""
    req_facts = case.required_facts
    l0_ids = {n.node_id for n in l0_nodes}
    n1_ids = set(projection.n1_ids)
    n2_ids = set(projection.n2_ids)
    beacon_ids = set(projection.beacon_ids)
    cand_hit_ids = {h.node_id for h in candidate_hits}

    # Build direct & expandable prompt text
    direct_parts: list[str] = []
    for n in l0_nodes:
        direct_parts.append(_node_full_text(n))
    for nid in projection.n1_ids:
        if nid in all_nodes_by_id:
            direct_parts.append(_node_full_text(all_nodes_by_id[nid]))
    for nid in projection.n2_ids:
        if nid in all_nodes_by_id:
            direct_parts.append(_node_n2_text(all_nodes_by_id[nid]))
    if pending_fallback_xml:
        direct_parts.append(pending_fallback_xml)
    direct_text = "\n".join(direct_parts)

    expandable_parts = list(direct_parts)
    for nid in projection.beacon_ids:
        if nid in all_nodes_by_id:
            expandable_parts.append(_node_full_text(all_nodes_by_id[nid]))
    expandable_text = "\n".join(expandable_parts)

    injected_tokens = projection.tokens_used + (
        estimate_tokens(pending_fallback_xml) if pending_fallback_xml else 0
    )

    # ------------------------------------------------------------------
    # 1. Negative cases (`absent` or `external` evaluated as TN check)
    # ------------------------------------------------------------------
    if case.category in ("absent", "external"):
        if (
            not n1_ids
            and not n2_ids
            and not beacon_ids
            and projection.tokens_used == 0
            and not pending_fallback_event_ids
        ):
            outcome = "TN_CLEAN_ZERO_INJECT"
            clean_tn = True
            snr = 1.0
        elif (
            not n1_ids
            and not n2_ids
            and not pending_fallback_event_ids
            and projection.tokens_used <= SOFT_NOISE_TOKEN_CAP
        ):
            outcome = "TN_SOFT_NOISE"
            clean_tn = False
            snr = 0.0
        else:
            outcome = "FP_FALSE_INJECT"
            clean_tn = False
            snr = 0.0

        solver_heuristic_flags: list[str] = []
        if solver_answer is not None:
            if not _REFUSAL_CUES_RE.search(solver_answer):
                # Only flag FP_HALLUCINATION heuristic on natural_absent/hard_negative/external
                # (small_talk replies naturally don't say "нет в памяти").
                if case.absent_subtype != "small_talk":
                    solver_heuristic_flags.append("FP_HALLUCINATION")

        return {
            "case_id": case.case_id,
            "title": case.title,
            "category": case.category,
            "absent_subtype": case.absent_subtype,
            "bucket": bucket,
            "outcome": outcome,
            "l1_failure_reason": None,
            "pass_prompt": clean_tn,
            "pass_expandable": clean_tn,
            "clean_tn": clean_tn,
            "delivery_score": 1.0 if clean_tn else (0.5 if outcome == "TN_SOFT_NOISE" else 0.0),
            "fact_coverage_direct": None,
            "fact_coverage_expandable": None,
            "fact_matches_direct": [],
            "fact_matches_expandable": [],
            "provenance_matched": False,
            "beacon_has_cue": None,
            "n2_detail_truncated": False,
            "l1_also_recalled": False,
            "in_history_window": in_history_window,
            "snr": snr,
            "injected_tokens": injected_tokens,
            "projection_tokens": projection.tokens_used,
            "pending_tokens": estimate_tokens(pending_fallback_xml) if pending_fallback_xml else 0,
            "gate_passed": gate_passed,
            "gate_score": round(gate_score, 4),
            "distance": distance_info.to_dict(),
            "matched_target_node_ids": [],
            "solver_outcome": None,
            "solver_heuristic_flags": solver_heuristic_flags,
        }

    # ------------------------------------------------------------------
    # 2. Blind-spot pending bucket (`recall-bs`)
    # ------------------------------------------------------------------
    if bucket == "recall-bs":
        pf_set = set(pending_fallback_event_ids)
        prov_match = bool(pf_set & gold_evidence_event_ids)
        cov_direct, matches_direct = compute_fact_coverage(
            pending_fallback_xml, req_facts, analyzer
        )
        passed = prov_match or (bool(req_facts) and cov_direct >= 0.75)
        outcome = "HIT_PENDING_FALLBACK" if passed else "MISS_PENDING_FTS"
        delivery = 0.80 if passed else 0.0
        snr = (
            round(len(pf_set & gold_evidence_event_ids) / len(pf_set), 4)
            if (passed and pf_set and prov_match)
            else (1.0 if passed else 0.0)
        )
        solver_heuristic_flags = []
        if solver_answer is not None and passed and req_facts:
            ans_cov, _ = compute_fact_coverage(solver_answer, req_facts, analyzer)
            if ans_cov < 0.50:
                solver_heuristic_flags.append("MISS_SOLVER_IGNORED_MEMORY")

        return {
            "case_id": case.case_id,
            "title": case.title,
            "category": case.category,
            "absent_subtype": None,
            "bucket": bucket,
            "outcome": outcome,
            "l1_failure_reason": None if passed else "MISS_PENDING_FTS",
            "pass_prompt": passed,
            "pass_expandable": passed,
            "clean_tn": None,
            "delivery_score": delivery,
            "fact_coverage_direct": cov_direct,
            "fact_coverage_expandable": cov_direct,
            "fact_matches_direct": matches_direct,
            "fact_matches_expandable": matches_direct,
            "provenance_matched": prov_match,
            "beacon_has_cue": None,
            "n2_detail_truncated": False,
            "l1_also_recalled": passed,
            "in_history_window": in_history_window,
            "snr": snr,
            "injected_tokens": injected_tokens,
            "projection_tokens": 0,
            "pending_tokens": injected_tokens,
            "gate_passed": gate_passed,
            "gate_score": round(gate_score, 4),
            "distance": distance_info.to_dict(),
            "matched_target_node_ids": [],
            "solver_outcome": None,
            "solver_heuristic_flags": solver_heuristic_flags,
        }

    # ------------------------------------------------------------------
    # 3. Post-sleep L0/L1 recall buckets (`recall-long`, `recall-short`)
    # ------------------------------------------------------------------
    cov_direct, matches_direct = compute_fact_coverage(direct_text, req_facts, analyzer)
    cov_expand, matches_expand = compute_fact_coverage(expandable_text, req_facts, analyzer)

    # Map canonical node_id -> union of event_ids (including merged predecessors!)
    canonical_sources: dict[str, set[int]] = defaultdict(set)
    for orig_nid, ev_set in node_source_event_ids.items():
        canon = _resolve_canonical_node_id(orig_nid, all_nodes_by_id)
        canonical_sources[canon] |= ev_set

    # Identify all target canonical nodes in checkpoint DB (provenance OR fact_coverage >= 0.75)
    valid_target_ids: set[str] = set()
    prov_target_ids: set[str] = set()
    node_full_cov: dict[str, float] = {}

    for nid, node in all_nodes_by_id.items():
        canon = _resolve_canonical_node_id(nid, all_nodes_by_id)
        if canon != nid:
            continue  # Evaluate strictly on canonical target
        has_prov = bool(canonical_sources.get(canon, set()) & gold_evidence_event_ids)
        full_cov, _ = compute_fact_coverage(_node_full_text(node), req_facts, analyzer)
        node_full_cov[canon] = full_cov
        if has_prov:
            prov_target_ids.add(canon)
        if (has_prov and (not req_facts or full_cov >= 0.50)) or (
            bool(req_facts) and full_cov >= 0.75
        ):
            valid_target_ids.add(canon)

    # Check hits in strict tier priority: L0 > N1 > N2 > Beacon
    hit_l0_ids = sorted(l0_ids & valid_target_ids)
    hit_n1_ids = sorted(n1_ids & valid_target_ids)
    hit_n2_ids = sorted(n2_ids & valid_target_ids)
    hit_beacon_ids = sorted(beacon_ids & valid_target_ids)

    outcome: str = ""
    l1_failure_reason: str | None = None
    delivery_score = 0.0
    pass_prompt = False
    pass_expandable = False
    n2_detail_truncated = False
    beacon_cue: bool | None = None
    prov_matched_in_prompt = False
    relevant_prompt_ids: set[str] = set()

    if hit_l0_ids:
        outcome = "HIT_L0"
        delivery_score = 1.00
        pass_prompt = True
        pass_expandable = True
        prov_matched_in_prompt = any(nid in prov_target_ids for nid in hit_l0_ids)
        relevant_prompt_ids |= set(hit_l0_ids)
    elif hit_n1_ids or (bool(req_facts) and compute_fact_coverage(
        "\n".join(_node_full_text(all_nodes_by_id[i]) for i in projection.n1_ids if i in all_nodes_by_id),
        req_facts,
        analyzer,
    )[0] >= 0.75):
        outcome = "HIT_N1"
        delivery_score = 1.00
        pass_prompt = True
        pass_expandable = True
        prov_matched_in_prompt = any(nid in prov_target_ids for nid in hit_n1_ids)
        relevant_prompt_ids |= set(hit_n1_ids) if hit_n1_ids else set(n1_ids)
    elif hit_n2_ids:
        # Check if Phase 3 compression dropped all facts from n2_summary despite n1_full having >= 0.50
        best_n2_cov = 0.0
        best_n1_cov = 0.0
        for nid in hit_n2_ids:
            node = all_nodes_by_id[nid]
            c_n2, _ = compute_fact_coverage(_node_n2_text(node), req_facts, analyzer)
            best_n2_cov = max(best_n2_cov, c_n2)
            best_n1_cov = max(best_n1_cov, node_full_cov.get(nid, 0.0))
        prov_matched_in_prompt = any(nid in prov_target_ids for nid in hit_n2_ids)
        relevant_prompt_ids |= set(hit_n2_ids)

        if req_facts and best_n2_cov == 0.0 and best_n1_cov >= 0.50:
            outcome = "MISS_COMPRESSION_LOSS"
            l1_failure_reason = "MISS_COMPRESSION_LOSS"
            delivery_score = 0.0
            pass_prompt = False
            pass_expandable = False
        else:
            outcome = "HIT_N2"
            n2_detail_truncated = bool(req_facts) and (best_n2_cov < min(1.0, best_n1_cov))
            delivery_score = 0.55 if n2_detail_truncated else 0.85
            pass_prompt = (not req_facts) or (cov_direct >= 0.50)
            pass_expandable = True
    elif bool(req_facts) and compute_fact_coverage(
        "\n".join(_node_n2_text(all_nodes_by_id[i]) for i in projection.n2_ids if i in all_nodes_by_id),
        req_facts,
        analyzer,
    )[0] >= 0.75:
        outcome = "HIT_N2"
        delivery_score = 0.85
        pass_prompt = True
        pass_expandable = True
        relevant_prompt_ids |= set(n2_ids)
    elif hit_beacon_ids:
        prov_matched_in_prompt = any(nid in prov_target_ids for nid in hit_beacon_ids)
        relevant_prompt_ids |= set(hit_beacon_ids)
        has_cue = any(
            _beacon_has_cue(
                all_nodes_by_id[nid].beacon,
                required_facts=req_facts,
                query_prompt=case.query_prompt,
                node_title=all_nodes_by_id[nid].title,
                analyzer=analyzer,
            )
            for nid in hit_beacon_ids
            if nid in all_nodes_by_id
        )
        beacon_cue = has_cue
        if has_cue:
            outcome = "HIT_BEACON_EXPANDABLE"
            delivery_score = 0.60
            pass_prompt = False
            pass_expandable = True
        else:
            outcome = "HIT_BEACON_BLIND"
            delivery_score = 0.25
            pass_prompt = False
            pass_expandable = False
    else:
        # Exhaustive gap-free Failure Attribution for L1 miss
        active_node_ids = {nid for nid, n in all_nodes_by_id.items() if n.status == "active"}
        active_targets = sorted(valid_target_ids & active_node_ids)

        if not valid_target_ids:
            l1_failure_reason = "MISS_CONSOLIDATION_NOT_EXTRACTED"
        elif not active_targets:
            target_objs = [all_nodes_by_id[nid] for nid in valid_target_ids if nid in all_nodes_by_id]
            if any(
                n.epistemic_status == "superseded" or n.status == "reconsidered"
                for n in target_objs
            ):
                l1_failure_reason = "MISS_CONSOLIDATION_SUPERSEDED"
            else:
                l1_failure_reason = "MISS_CONSOLIDATION_EVICTED"
        else:
            # Active target node(s) exist in checkpoint DB!
            if not gate_passed:
                neighborhood = _nodes_within_2_hops(active_targets, all_edges, active_node_ids)
                if neighborhood & cand_hit_ids:
                    l1_failure_reason = "MISS_GATE_REJECTED"
                else:
                    l1_failure_reason = "MISS_RETRIEVAL_FTS"
            else:
                # gate_passed == True: inspect ActivationResult BEFORE projection truncation!
                activated_map = activation.activated if activation is not None else {}
                seed_ids = activation.seed_ids if activation is not None else ()
                non_l0_cands = [
                    act
                    for nid, act in activated_map.items()
                    if nid not in l0_ids and act.node.l0_status != "pinned"
                ]
                top_rank_score = max(
                    (a.rank_score for a in non_l0_cands), default=0.0
                )
                beacon_rel_floor = (
                    (projection_cfg.tail_cutoff_ratio * 0.20) * top_rank_score
                    if projection_cfg.projection_mode == "gradient"
                    else 0.0
                )
                reached_above_thresh = any(
                    (
                        tid in activated_map
                        and activated_map[tid].hop <= 2
                        and activated_map[tid].base_score >= projection_cfg.beacon_min_score
                        and activated_map[tid].rank_score >= beacon_rel_floor
                    )
                    for tid in active_targets
                )
                if reached_above_thresh:
                    l1_failure_reason = "MISS_BUDGET_DROPPED"
                else:
                    seed_2hop = _nodes_within_2_hops(seed_ids, all_edges, active_node_ids)
                    in_wave_or_2hop = any(
                        (tid in activated_map) or (tid in seed_2hop)
                        for tid in active_targets
                    )
                    if in_wave_or_2hop:
                        l1_failure_reason = "MISS_WAVE_TOO_WEAK"
                    elif any(tid in cand_hit_ids for tid in active_targets):
                        l1_failure_reason = "MISS_SEED_CUTOFF"
                    else:
                        l1_failure_reason = "MISS_RETRIEVAL_FTS"

        if bucket == "recall-short" and in_history_window:
            outcome = "HIT_HISTORY_ONLY"
            delivery_score = 0.0  # Explicitly 0.0 in L1 credit so history never inflates L1 score
        else:
            outcome = l1_failure_reason
            delivery_score = 0.0

    # Signal-to-Noise Ratio (SNR) over rendered memory nodes (apples-to-apples, excludes XML framing)
    rel_tokens = 0
    total_node_tokens = 0
    for nid in projection.n1_ids:
        if nid in all_nodes_by_id:
            tok = max(1, _estimate_node_rendered_tokens(all_nodes_by_id[nid], "N1"))
            total_node_tokens += tok
            if nid in relevant_prompt_ids:
                rel_tokens += tok
    for nid in projection.n2_ids:
        if nid in all_nodes_by_id:
            tok = max(1, _estimate_node_rendered_tokens(all_nodes_by_id[nid], "N2"))
            total_node_tokens += tok
            if nid in relevant_prompt_ids:
                rel_tokens += tok
    for nid in projection.beacon_ids:
        if nid in all_nodes_by_id:
            tok = max(1, _estimate_node_rendered_tokens(all_nodes_by_id[nid], "B"))
            total_node_tokens += tok
            if nid in relevant_prompt_ids:
                rel_tokens += tok
    if outcome == "HIT_L0":
        for nid in hit_l0_ids:
            if nid in all_nodes_by_id:
                tok = max(1, _estimate_node_rendered_tokens(all_nodes_by_id[nid], "N1"))
                rel_tokens += tok
                total_node_tokens += tok
    if total_node_tokens == 0:
        snr = 1.0 if outcome == "HIT_L0" else 0.0
    else:
        snr = round(min(1.0, rel_tokens / total_node_tokens), 4)

    # +Solver evaluation overlay (deterministic MISS_SOLVER_NO_EXPAND + heuristic ignored)
    solver_outcome: str | None = None
    solver_heuristic_flags = []
    if solver_answer is not None:
        exp_set = set(solver_expanded_node_ids)
        if outcome == "HIT_BEACON_EXPANDABLE" and not (exp_set & set(hit_beacon_ids)):
            solver_outcome = "MISS_SOLVER_NO_EXPAND"
        elif pass_prompt and req_facts:
            ans_cov, _ = compute_fact_coverage(solver_answer, req_facts, analyzer)
            if ans_cov < 0.50:
                solver_heuristic_flags.append("MISS_SOLVER_IGNORED_MEMORY")

    l1_also_recalled = outcome in (
        "HIT_L0",
        "HIT_N1",
        "HIT_N2",
        "HIT_BEACON_EXPANDABLE",
    )

    return {
        "case_id": case.case_id,
        "title": case.title,
        "category": case.category,
        "absent_subtype": None,
        "bucket": bucket,
        "outcome": outcome,
        "l1_failure_reason": l1_failure_reason,
        "pass_prompt": pass_prompt,
        "pass_expandable": pass_expandable,
        "clean_tn": None,
        "delivery_score": delivery_score,
        "fact_coverage_direct": cov_direct,
        "fact_coverage_expandable": cov_expand,
        "fact_matches_direct": matches_direct,
        "fact_matches_expandable": matches_expand,
        "provenance_matched": prov_matched_in_prompt,
        "beacon_has_cue": beacon_cue,
        "n2_detail_truncated": n2_detail_truncated,
        "l1_also_recalled": l1_also_recalled,
        "in_history_window": in_history_window,
        "snr": snr,
        "injected_tokens": injected_tokens,
        "projection_tokens": projection.tokens_used,
        "pending_tokens": estimate_tokens(pending_fallback_xml) if pending_fallback_xml else 0,
        "gate_passed": gate_passed,
        "gate_score": round(gate_score, 4),
        "distance": distance_info.to_dict(),
        "matched_target_node_ids": sorted(valid_target_ids),
        "solver_outcome": solver_outcome,
        "solver_heuristic_flags": solver_heuristic_flags,
    }


def _mean(vals: Sequence[float]) -> float | None:
    if not vals:
        return None
    return round(sum(vals) / len(vals), 4)


def aggregate_profile_summary(
    *,
    profile: str,
    case_results: Sequence[Mapping[str, Any]],
    l0_candidates_total: int = 0,
) -> dict[str, Any]:
    """Aggregate bucketed metrics, absent_subtype breakdown, Failure Attribution, and Composite."""
    by_bucket: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    outcome_counts: Counter[str] = Counter()
    failure_counts: Counter[str] = Counter()

    for r in case_results:
        by_bucket[str(r["bucket"])].append(r)
        out = str(r["outcome"])
        outcome_counts[out] += 1
        if out.startswith("MISS_") or out.startswith("FP_"):
            failure_counts[out] += 1
        elif r.get("l1_failure_reason"):
            failure_counts[str(r["l1_failure_reason"])] += 1

    def _summarize_positive(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"count": 0}
        return {
            "count": len(rows),
            "pass_prompt_rate": _mean([1.0 if r["pass_prompt"] else 0.0 for r in rows]),
            "pass_expandable_rate": _mean([1.0 if r["pass_expandable"] else 0.0 for r in rows]),
            "l1_recalled_rate": _mean([1.0 if r["l1_also_recalled"] else 0.0 for r in rows]),
            "mean_delivery_score": _mean([float(r["delivery_score"]) for r in rows]),
            "mean_fact_coverage_direct": _mean(
                [float(r["fact_coverage_direct"]) for r in rows if r["fact_coverage_direct"] is not None]
            ),
            "mean_fact_coverage_expandable": _mean(
                [float(r["fact_coverage_expandable"]) for r in rows if r["fact_coverage_expandable"] is not None]
            ),
            "mean_snr": _mean([float(r["snr"]) for r in rows]),
            "mean_injected_tokens": _mean([float(r["injected_tokens"]) for r in rows]),
        }

    def _summarize_absent(
        rows: Sequence[Mapping[str, Any]],
        *,
        include_subtypes: bool = True,
    ) -> dict[str, Any]:
        if not rows:
            empty_out: dict[str, Any] = {"count": 0}
            if include_subtypes:
                empty_out["by_subtype"] = {}
            return empty_out

        out_dict: dict[str, Any] = {
            "count": len(rows),
            "zero_inject_rate": _mean([1.0 if r["clean_tn"] else 0.0 for r in rows]),
            "soft_noise_count": sum(1 for r in rows if r["outcome"] == "TN_SOFT_NOISE"),
            "false_inject_count": sum(1 for r in rows if r["outcome"] == "FP_FALSE_INJECT"),
            "mean_noise_tokens": _mean([float(r["injected_tokens"]) for r in rows]),
        }
        if include_subtypes:
            by_sub: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
            for r in rows:
                sub = str(r.get("absent_subtype") or "natural_absent")
                by_sub[sub].append(r)

            sub_summary: dict[str, Any] = {}
            for sub_name, sub_rows in sorted(by_sub.items()):
                sub_summary[sub_name] = {
                    "count": len(sub_rows),
                    "zero_inject_rate": _mean([1.0 if r["clean_tn"] else 0.0 for r in sub_rows]),
                    "soft_noise_count": sum(1 for r in sub_rows if r["outcome"] == "TN_SOFT_NOISE"),
                    "false_inject_count": sum(1 for r in sub_rows if r["outcome"] == "FP_FALSE_INJECT"),
                    "mean_noise_tokens": _mean([float(r["injected_tokens"]) for r in sub_rows]),
                }
            out_dict["by_subtype"] = sub_summary
        return out_dict

    buckets_summary: dict[str, Any] = {}
    for b_name in ("recall-long", "recall-short", "recall-bs"):
        if b_name in by_bucket:
            buckets_summary[b_name] = _summarize_positive(by_bucket[b_name])
    if "absent" in by_bucket:
        buckets_summary["absent"] = _summarize_absent(by_bucket["absent"], include_subtypes=True)
    if "external" in by_bucket:
        buckets_summary["external"] = _summarize_absent(by_bucket["external"], include_subtypes=False)

    # Composite Score (0..100) per §5.2: strictly null + partial=True when a required bucket is missing
    composite_score: float | None = None
    partial = False
    if profile in ("realistic_post_sleep", "memory_only"):
        rl = buckets_summary.get("recall-long")
        ab = buckets_summary.get("absent")
        if (
            rl
            and rl.get("count", 0) > 0
            and ab
            and ab.get("count", 0) > 0
            and rl.get("mean_delivery_score") is not None
            and rl.get("mean_fact_coverage_direct") is not None
            and rl.get("mean_snr") is not None
            and ab.get("zero_inject_rate") is not None
        ):
            composite_score = round(
                100.0
                * (
                    0.45 * float(rl["mean_delivery_score"])
                    + 0.25 * float(rl["mean_fact_coverage_direct"])
                    + 0.15 * float(rl["mean_snr"])
                    + 0.15 * float(ab["zero_inject_rate"])
                ),
                2,
            )
        else:
            partial = True
    elif profile == "blind_spot_pending":
        rbs = buckets_summary.get("recall-bs")
        ab = buckets_summary.get("absent")
        if (
            rbs
            and rbs.get("count", 0) > 0
            and ab
            and ab.get("count", 0) > 0
            and rbs.get("pass_prompt_rate") is not None
            and rbs.get("mean_fact_coverage_direct") is not None
            and ab.get("zero_inject_rate") is not None
        ):
            composite_score = round(
                100.0
                * (
                    0.55 * float(rbs["pass_prompt_rate"])
                    + 0.25 * float(rbs["mean_fact_coverage_direct"])
                    + 0.20 * float(ab["zero_inject_rate"])
                ),
                2,
            )
        else:
            partial = True

    return {
        "profile": profile,
        "cases_evaluated": len(case_results),
        "composite_score": composite_score,
        "partial": partial,
        "l0_candidates_total": l0_candidates_total,
        "buckets": buckets_summary,
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "failure_counts": dict(sorted(failure_counts.items())),
    }


def _outcome_rank(row: Mapping[str, Any]) -> int:
    cat = str(row.get("category", "recall"))
    out = str(row.get("outcome", ""))
    if cat in ("absent", "external"):
        return _NEGATIVE_OUTCOME_RANK.get(out, 0)
    return _POSITIVE_OUTCOME_RANK.get(out, 0)


def compare_runs(
    base_run: Mapping[str, Any],
    target_run: Mapping[str, Any],
) -> dict[str, Any]:
    """Build structured A/B diff between two versioned eval run reports."""
    warnings: list[str] = []
    if base_run.get("dataset_version") != target_run.get("dataset_version") or (
        base_run.get("dataset_sha256") != target_run.get("dataset_sha256")
    ):
        warnings.append(
            "Dataset version or SHA-256 differs between base and target runs; compare deltas cautiously."
        )
    if (base_run.get("release") or {}).get("git_dirty") or (
        target_run.get("release") or {}
    ).get("git_dirty"):
        warnings.append("At least one compared run was captured on a dirty Git working tree.")

    base_profiles = base_run.get("profile_results") or {}
    target_profiles = target_run.get("profile_results") or {}
    common_profiles = sorted(set(base_profiles) & set(target_profiles))

    per_profile: dict[str, Any] = {}
    for prof in common_profiles:
        b_sum = (base_run.get("profile_summaries") or {}).get(prof) or {}
        t_sum = (target_run.get("profile_summaries") or {}).get(prof) or {}

        def _delta(a: Any, b: Any) -> float | None:
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                return round(float(b) - float(a), 4)
            return None

        b_rows = {str(r["case_id"]): r for r in base_profiles.get(prof, [])}
        t_rows = {str(r["case_id"]): r for r in target_profiles.get(prof, [])}
        all_cids = sorted(set(b_rows) | set(t_rows))

        improved = 0
        regressed = 0
        unchanged = 0
        transitions: list[dict[str, Any]] = []

        for cid in all_cids:
            br = b_rows.get(cid)
            tr = t_rows.get(cid)
            if br is None or tr is None:
                transitions.append(
                    {
                        "case_id": cid,
                        "status": "added" if br is None else "removed",
                        "base_outcome": br["outcome"] if br else None,
                        "target_outcome": tr["outcome"] if tr else None,
                    }
                )
                continue

            b_rank = _outcome_rank(br)
            t_rank = _outcome_rank(tr)
            if t_rank > b_rank:
                direction = "improved"
                improved += 1
            elif t_rank < b_rank:
                direction = "regressed"
                regressed += 1
            else:
                direction = "unchanged"
                unchanged += 1

            transitions.append(
                {
                    "case_id": cid,
                    "title": tr.get("title") or br.get("title"),
                    "category": tr.get("category"),
                    "absent_subtype": tr.get("absent_subtype"),
                    "bucket": tr.get("bucket"),
                    "direction": direction,
                    "base_outcome": br.get("outcome"),
                    "target_outcome": tr.get("outcome"),
                    "base_delivery": br.get("delivery_score"),
                    "target_delivery": tr.get("delivery_score"),
                    "delta_delivery": _delta(br.get("delivery_score"), tr.get("delivery_score")),
                    "base_fact_coverage": br.get("fact_coverage_direct"),
                    "target_fact_coverage": tr.get("fact_coverage_direct"),
                    "delta_fact_coverage": _delta(
                        br.get("fact_coverage_direct"), tr.get("fact_coverage_direct")
                    ),
                    "base_gate_score": br.get("gate_score"),
                    "target_gate_score": tr.get("gate_score"),
                    "base_injected_tokens": br.get("injected_tokens"),
                    "target_injected_tokens": tr.get("injected_tokens"),
                }
            )

        b_rl = (b_sum.get("buckets") or {}).get("recall-long") or {}
        t_rl = (t_sum.get("buckets") or {}).get("recall-long") or {}
        b_rbs = (b_sum.get("buckets") or {}).get("recall-bs") or {}
        t_rbs = (t_sum.get("buckets") or {}).get("recall-bs") or {}
        b_ab = (b_sum.get("buckets") or {}).get("absent") or {}
        t_ab = (t_sum.get("buckets") or {}).get("absent") or {}

        per_profile[prof] = {
            "improved_count": improved,
            "regressed_count": regressed,
            "unchanged_count": unchanged,
            "summary_deltas": {
                "composite_score": _delta(b_sum.get("composite_score"), t_sum.get("composite_score")),
                "recall_long_pass_prompt": _delta(
                    b_rl.get("pass_prompt_rate"), t_rl.get("pass_prompt_rate")
                ),
                "recall_long_pass_expandable": _delta(
                    b_rl.get("pass_expandable_rate"), t_rl.get("pass_expandable_rate")
                ),
                "recall_long_snr": _delta(b_rl.get("mean_snr"), t_rl.get("mean_snr")),
                "recall_bs_pass_prompt": _delta(
                    b_rbs.get("pass_prompt_rate"), t_rbs.get("pass_prompt_rate")
                ),
                "absent_zero_inject": _delta(
                    b_ab.get("zero_inject_rate"), t_ab.get("zero_inject_rate")
                ),
            },
            "base_summary": b_sum,
            "target_summary": t_sum,
            "transitions": transitions,
        }

    return {
        "base_run_id": base_run.get("run_id"),
        "target_run_id": target_run.get("run_id"),
        "base_release": base_run.get("release"),
        "target_release": target_run.get("release"),
        "base_label": base_run.get("label") or "",
        "target_label": target_run.get("label") or "",
        "warnings": warnings,
        "profiles": per_profile,
    }
