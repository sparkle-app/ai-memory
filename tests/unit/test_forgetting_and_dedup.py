"""Stage 2 gate tests: Model 3 ACT-R forgetting, Petrov tail, retention floor, 2-channel dedup."""

from __future__ import annotations

import math

from ai_memory.config import ForgettingConfig
from ai_memory.core.forgetting import (
    compute_actr_base_activation,
    compute_bridge_node_ids,
    compute_freshness_mult,
    effective_decay_rate,
    evaluate_forgetting,
    generate_dedup_candidates,
)
from ai_memory.core.models import Edge, Node, NodeActivation, Trigger
from ai_memory.nlp.analyzer import RuEnTextAnalyzer


def _node(
    nid: str,
    *,
    trust_tier: str = "U",
    node_type: str = "fact",
    title: str = "Default Title",
    l0_status: str = "none",
    cluster_id: str | None = None,
    created_event_seq: int = 1,
    sleep_cycles_survived: int = 1,
    activation_count: int = 0,
    is_eviction_protected: bool = False,
    rationale: str | None = None,
) -> Node:
    return Node(
        node_id=nid,
        node_type=node_type,  # type: ignore[arg-type]
        title=title,
        beacon="Beacon",
        n2_summary="Summary",
        n1_full="Full body",
        rationale=rationale,
        trust_tier=trust_tier,  # type: ignore[arg-type]
        l0_status=l0_status,  # type: ignore[arg-type]
        l0_pinned_event_id=1 if l0_status == "pinned" else None,
        is_eviction_protected=is_eviction_protected,
        cluster_id=cluster_id,
        activation_count=activation_count,
        created_event_seq=created_event_seq,
        last_activated_event_seq=created_event_seq,
        sleep_cycles_survived=sleep_cycles_survived,
        created_at="2026-12-26T00:00:00Z",
        updated_at="2026-12-26T00:00:00Z",
    )


def _edge(
    src: str,
    dst: str,
    *,
    co_act: int = 0,
    rel: str = "relates_to",
) -> Edge:
    return Edge(
        src_id=src,
        dst_id=dst,
        relation_type=rel,  # type: ignore[arg-type]
        trust_tier="U",
        co_activation_count=co_act,
        created_at="2026-12-26T00:00:00Z",
        updated_at="2026-12-26T00:00:00Z",
    )


def _act(nid: str, seq: int, kind: str = "expand_node") -> NodeActivation:
    return NodeActivation(
        node_id=nid,
        event_seq=seq,
        event_id=None,
        activation_kind=kind,  # type: ignore[arg-type]
        created_at="2026-12-26T00:00:00Z",
    )


def _trig(nid: str, raw: str, analyzer: RuEnTextAnalyzer) -> Trigger:
    return Trigger(
        node_id=nid,
        raw_phrase=raw,
        normalized_phrase=analyzer.normalize_phrase(raw),
        lemmatized_phrase=analyzer.lemmatize_phrase(raw),
        created_at="2026-12-26T00:00:00Z",
    )


def test_actr_creation_impulse_and_petrov_tail_zero_division_guard() -> None:
    node = _node("n1", trust_tier="U", created_event_seq=1)
    # 0 rows in node_activations still yields finite B_i (creation impulse), not -inf!
    b_zero = compute_actr_base_activation(node, (), s_now=10, d_eff=0.35)
    assert math.isfinite(b_zero)
    assert math.isclose(b_zero, math.log(9.0 ** (-0.35)), rel_tol=1e-9)

    # sleep_created rows must NOT double-count creation impulse
    b_with_sleep_created = compute_actr_base_activation(
        node, (_act("n1", 1, "sleep_created"),), s_now=10, d_eff=0.35
    )
    assert math.isclose(b_zero, b_with_sleep_created, rel_tol=1e-9)

    # Petrov tail with n > 50 and spread timestamps (t_n > t_K)
    spread_acts = [_act("n1", seq) for seq in range(1, 65)]
    b_spread = compute_actr_base_activation(
        node, spread_acts, s_now=100, d_eff=0.35, petrov_k=50
    )
    assert math.isfinite(b_spread) and b_spread > 0.0

    # Petrov tail zero-division guard when all >50 activations fall on identical event_seq (t_n == t_K)
    dense_acts = [_act("n1", 95) for _ in range(60)]
    b_dense = compute_actr_base_activation(
        node, dense_acts, s_now=100, d_eff=0.35, petrov_k=50
    )
    assert math.isfinite(b_dense)
    f_mult = compute_freshness_mult(b_dense)
    assert 0.85 <= f_mult <= 1.15


def test_s12_forgetting_model3_retention_floor_bridges_and_guards() -> None:
    """S12 core: 18-node stale U cluster -> 3 weakest evicted, 15 strongest survive;
    A-noise evicted; L0 pinned, U-rejected, U/T bridge survive; A-bridge decays slower.
    """
    cfg = ForgettingConfig()
    s_now = 600  # Very stale for unactivated nodes created at seq=1

    nodes: list[Node] = []
    edges: list[Edge] = []
    acts: dict[str, list[NodeActivation]] = {}

    # 18 stale U-nodes in cluster "arch", differentiated by activation recency so 15 are stronger
    for i in range(18):
        nid = f"n_u_{i:02d}"
        # First 3 (00, 01, 02) have NO extra activations (B_i = ln(599^-0.35) = -2.238 < -2.20)
        # Remaining 15 have slight activation boost or younger age
        created_seq = 1 if i < 3 else 5 + i
        nodes.append(_node(nid, trust_tier="U", cluster_id="arch", created_event_seq=created_seq))
        if i >= 3:
            # Even if all 18 are below B_evict (-2.20), floor keeps 15 strongest!
            acts[nid] = []

    # Push ALL 18 below B_evict=-2.20 by putting s_now=1000 so retention floor is strictly tested!
    s_now = 1000
    # Give n_u_03..n_u_17 slightly higher creation seq so B_i(n_u_00..02) < B_i(n_u_03..17) < -2.20
    # ln(999^-0.35) = -2.417 < -2.20; ln(980^-0.35) = -2.411 < -2.20 -> ALL 18 eligible!

    # A-noise node (unclustered, old) -> evicted
    nodes.append(_node("n_a_noise", trust_tier="A", created_event_seq=1))
    # L0 pinned node (very old) -> NEVER evicted
    nodes.append(_node("n_l0_pin", trust_tier="A", l0_status="pinned", created_event_seq=1))
    # U rejected_option (very old) -> NEVER evicted
    nodes.append(
        _node("n_u_rej", trust_tier="U", node_type="rejected_option", rationale="Never again", created_event_seq=1)
    )
    # T rejected_option (age 999 > 100, d=0.35 -> B=-2.417 < -2.20) -> CAN eventually evict (no immortality)
    nodes.append(
        _node("n_t_rej", trust_tier="T", node_type="rejected_option", rationale="Failed sim", created_event_seq=1)
    )
    # Protected flag -> NEVER evicted
    nodes.append(_node("n_prot", trust_tier="A", is_eviction_protected=True, created_event_seq=1))
    # Fresh node on immunity (sleep_cycles_survived=0) -> NEVER evicted
    nodes.append(_node("n_fresh", trust_tier="A", created_event_seq=1, sleep_cycles_survived=0))

    # Inter-cluster bridge setup: cluster "db" + cluster "ml"
    nodes.append(_node("n_c_db", trust_tier="U", cluster_id="db", created_event_seq=995))
    nodes.append(_node("n_c_ml", trust_tier="U", cluster_id="ml", created_event_seq=995))
    nodes.append(_node("n_ut_bridge", trust_tier="T", cluster_id=None, created_event_seq=1))
    nodes.append(_node("n_a_bridge", trust_tier="A", cluster_id=None, created_event_seq=950))
    edges.extend(
        [
            _edge("n_ut_bridge", "n_c_db"),
            _edge("n_ut_bridge", "n_c_ml"),
            _edge("n_a_bridge", "n_c_db"),
            _edge("n_a_bridge", "n_c_ml"),
        ]
    )

    bridges = compute_bridge_node_ids(nodes, edges)
    assert "n_ut_bridge" in bridges
    assert "n_a_bridge" in bridges
    assert math.isclose(
        effective_decay_rate(_node("n_a_bridge", trust_tier="A"), is_bridge=True, cfg=cfg),
        0.45,
        rel_tol=1e-9,
    )

    report = evaluate_forgetting(nodes, edges, acts, s_now=s_now, cfg=cfg)

    # Retention floor: exactly 3 weakest U nodes evicted from 18-node cluster!
    evicted_arch_u = [nid for nid in report.evicted_node_ids if nid.startswith("n_u_")]
    assert sorted(evicted_arch_u) == ["n_u_00", "n_u_01", "n_u_02"]
    assert set(report.evicted_u_node_ids) == {"n_u_00", "n_u_01", "n_u_02"}

    # A-noise and very old T-rejected evicted; all guarded/immune nodes survive!
    assert "n_a_noise" in report.evicted_node_ids
    assert "n_t_rej" in report.evicted_node_ids
    for survivor in ("n_l0_pin", "n_u_rej", "n_prot", "n_fresh", "n_ut_bridge", "n_a_bridge"):
        assert survivor not in report.evicted_node_ids


def test_two_channel_dedup_queue_rare_trigger_filter_and_pre_cap_exclusions() -> None:
    analyzer = RuEnTextAnalyzer()
    cfg = ForgettingConfig()

    # Channel A pair: co=4, a=4, b=4 -> W = 4 / (4 + 4 - 4 + 1) = 4/5 = 0.80 >= 0.72
    n_a1 = _node("n_a1", title="Alpha", activation_count=4)
    n_a2 = _node("n_a2", title="Beta", activation_count=4)

    # Channel B.1 rare trigger pair (doc_freq=2 <= 3)
    n_r1 = _node("n_r1", title="One")
    n_r2 = _node("n_r2", title="Two")

    # Common trigger "api" in 4 nodes (> max_trigger_doc_freq=3) must NOT produce noisy candidates!
    commons = [_node(f"n_c{i}", title=f"UniqueTopic{i}") for i in range(4)]

    # Incompatible pair (rejected_option + regular node) sharing rare trigger must be filtered out
    n_rej = _node("n_rej", node_type="rejected_option", rationale="No", title="Conflict")
    n_reg = _node("n_reg", node_type="fact", title="Conflict")

    # Distinct pair sharing rare trigger must be filtered out BEFORE cap
    n_d1 = _node("n_d1", title="Dist1")
    n_d2 = _node("n_d2", title="Dist2")

    all_nodes = [n_a1, n_a2, n_r1, n_r2, *commons, n_rej, n_reg, n_d1, n_d2]
    edges = [_edge("n_a1", "n_a2", co_act=4)]
    triggers = {
        "n_r1": [_trig("n_r1", "xgrammar_gbnf", analyzer)],
        "n_r2": [_trig("n_r2", "xgrammar_gbnf", analyzer)],
        "n_rej": [_trig("n_rej", "shared_rare", analyzer)],
        "n_reg": [_trig("n_reg", "shared_rare", analyzer)],
        "n_d1": [_trig("n_d1", "distinct_rare", analyzer)],
        "n_d2": [_trig("n_d2", "distinct_rare", analyzer)],
        **{f"n_c{i}": [_trig(f"n_c{i}", "api", analyzer)] for i in range(4)},
    }

    candidates = generate_dedup_candidates(
        all_nodes,
        edges,
        triggers,
        distinct_pairs=[("n_d1", "n_d2")],
        open_conflict_pairs=(),
        analyzer=analyzer,
        cfg=cfg,
    )
    pair_ids = [(c.node_a_id, c.node_b_id) for c in candidates]
    # Rare trigger pair (0.95) ranks above Jaccard pair (0.80)
    assert pair_ids == [("n_r1", "n_r2"), ("n_a1", "n_a2")]
    assert candidates[0].exact_rare_trigger is True
    assert math.isclose(candidates[1].w_dup_a, 0.80, rel_tol=1e-9)

    # MINOR-2: stopwords in multi-word triggers must NOT inflate Channel B.2 lemma Jaccard!
    n_sw1 = _node("n_sw1", title="Квантование")
    n_sw2 = _node("n_sw2", title="Репликация")
    sw_cands = generate_dedup_candidates(
        [n_sw1, n_sw2],
        (),
        {
            "n_sw1": [_trig("n_sw1", "для или без под про", analyzer)],
            "n_sw2": [_trig("n_sw2", "для или без под про квантование", analyzer)],
        },
        distinct_pairs=(),
        open_conflict_pairs=(),
        analyzer=analyzer,
        cfg=cfg,
    )
    assert sw_cands == ()
