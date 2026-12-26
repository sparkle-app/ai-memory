"""Stage 2 gate tests: Tier2Validator, ShadowState, Trust Ring, L0, rejected_option, dedup merges."""

from __future__ import annotations

from ai_memory.config import CompressionConfig, ForgettingConfig
from ai_memory.core.models import Edge, Event, Node, NodeSource
from ai_memory.core.validator import (
    ShadowState,
    Tier2Validator,
    compute_conflict_fingerprint,
    verify_evidence_quote,
)


def _ev(
    eid: int,
    role: str,
    content: str,
    *,
    event_seq: int = 1,
    sleep_status: str = "pending",
) -> Event:
    tier = {"user": "U", "tool": "T", "assistant": "A", "system": "U"}[role]
    return Event(
        id=eid,
        session_id="s1",
        event_seq=event_seq,
        role=role,  # type: ignore[arg-type]
        trust_tier=tier,  # type: ignore[arg-type]
        content=content,
        tool_name=None,
        tool_call_id=None,
        source="cli_chat",
        external_id=None,
        content_hash="h",
        sleep_status=sleep_status,  # type: ignore[arg-type]
        sleep_run_id=None,
        processed_at=None,
        created_at="2026-12-26T00:00:00Z",
    )


def _node(
    nid: str,
    *,
    trust_tier: str = "U",
    node_type: str = "decision",
    l0_status: str = "none",
    rationale: str | None = None,
    created_event_seq: int = 1,
    sleep_cycles_survived: int = 1,
    is_eviction_protected: bool = False,
) -> Node:
    return Node(
        node_id=nid,
        node_type=node_type,  # type: ignore[arg-type]
        title=f"Title {nid}",
        beacon=f"Beacon {nid}",
        n2_summary=f"Summary {nid}",
        n1_full=f"Full body of {nid}",
        rationale=rationale,
        trust_tier=trust_tier,  # type: ignore[arg-type]
        l0_status=l0_status,  # type: ignore[arg-type]
        l0_pinned_event_id=1 if l0_status == "pinned" else None,
        is_eviction_protected=is_eviction_protected,
        created_event_seq=created_event_seq,
        last_activated_event_seq=created_event_seq,
        sleep_cycles_survived=sleep_cycles_survived,
        created_at="2026-12-26T00:00:00Z",
        updated_at="2026-12-26T00:00:00Z",
    )


def _edge(
    src: str,
    dst: str,
    rel: str = "relates_to",
    *,
    trust_tier: str = "U",
    status: str = "active",
) -> Edge:
    return Edge(
        src_id=src,
        dst_id=dst,
        relation_type=rel,  # type: ignore[arg-type]
        trust_tier=trust_tier,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        created_at="2026-12-26T00:00:00Z",
        updated_at="2026-12-26T00:00:00Z",
    )


def test_evidence_quote_normalization_and_short_user_confirmation() -> None:
    # Adaptive min len = min(8, len(content)) allows short confirmations like "ок" / "да"
    ok, _ = verify_evidence_quote("да", "Да!")
    assert ok is True
    ok_short_confirm, _ = verify_evidence_quote("да, фиксируем", "Да, фиксируем!")
    assert ok_short_confirm is True

    # Blocks single-letter preposition against long content
    ok_bad, _ = verify_evidence_quote("в", "Мы используем SQLite в режиме WAL для надёжности")
    assert ok_bad is False

    # Punctuation / yo->e / JSON snippets match cleanly
    ok_json, _ = verify_evidence_quote(
        'status ok note ёжик', '{"status": "ok", "note": "ежик в тумане"}'
    )
    assert ok_json is True


def test_strict_type_guards_provenance_min_tier_and_forbidden_events() -> None:
    events = {
        1: _ev(1, "user", "Мы используем SQLite в режиме WAL"),
        2: _ev(2, "assistant", "Отлично, фиксирую SQLite WAL"),
        3: _ev(3, "system", "System prompt text", sleep_status="skipped"),
        4: _ev(4, "tool", "expand_node echo text", sleep_status="skipped"),
    }
    v = Tier2Validator(
        db_nodes={},
        db_node_sources={},
        db_edges={},
        db_events=events,
        db_distinct_pairs=(),
        existing_conflict_fingerprints=(),
        open_conflict_pairs=(),
        s_now=10,
    )

    # Mixed [user, assistant] yields min(tier) = 'A'
    res = v.validate_phase1_extract(
        {
            "add_nodes": [
                {
                    "draft_id": "d1",
                    "node_type": "fact",
                    "title": "WAL",
                    "n1_full": "SQLite WAL",
                    "triggers": ["WAL"],
                    "sources": [
                        {"event_id": 1, "quote": "SQLite в режиме WAL"},
                        {"event_id": 2, "quote": "фиксирую"},
                    ],
                }
            ]
        },
        ShadowState(),
    )
    assert not res.has_retry_errors
    assert res.allowed_add_nodes[0]["trust_tier"] == "A"

    # String instead of list for triggers -> REJECT_RETRY; system/skipped events -> REJECT_RETRY
    res_bad = v.validate_phase1_extract(
        {
            "add_nodes": [
                {
                    "draft_id": "d_str",
                    "node_type": "fact",
                    "title": "Bad",
                    "n1_full": "Bad",
                    "triggers": "sqlite",
                    "sources": [{"event_id": 1, "quote": "SQLite в режиме WAL"}],
                },
                {
                    "draft_id": "d_sys",
                    "node_type": "fact",
                    "title": "Sys",
                    "n1_full": "Sys",
                    "triggers": ["sys"],
                    "sources": [{"event_id": 3, "quote": "System prompt"}],
                },
                {
                    "draft_id": "d_skip",
                    "node_type": "fact",
                    "title": "Skip",
                    "n1_full": "Skip",
                    "triggers": ["skip"],
                    "sources": [{"event_id": 4, "quote": "expand_node echo"}],
                },
            ]
        },
        ShadowState(),
    )
    assert len(res_bad.errors) == 3
    codes = {e.error_code for e in res_bad.errors}
    assert "INVALID_TRIGGERS" in codes
    assert "FORBIDDEN_PROVENANCE_EVENT" in codes


def test_h1_2_l0_pinned_protected_from_sleep_update_and_supersedes_even_at_u() -> None:
    events = {10: _ev(10, "user", "Временное исключение для правила L0 сегодня")}
    nodes = {
        "n_pin": _node("n_pin", trust_tier="U", l0_status="pinned"),
        "n_other": _node("n_other", trust_tier="U"),
    }
    v = Tier2Validator(
        db_nodes=nodes,
        db_node_sources={},
        db_edges={},
        db_events=events,
        db_distinct_pairs=(),
        existing_conflict_fingerprints=(),
        open_conflict_pairs=(),
        s_now=20,
    )
    res = v.validate_phase1_extract(
        {
            "update_nodes": [
                {
                    "node_id": "n_pin",
                    "n1_full": "Переписанное правило L0",
                    "sources": [{"event_id": 10, "quote": "Временное исключение для правила"}],
                }
            ],
            "add_edges": [
                {
                    "src_id": "n_other",
                    "dst_id": "n_pin",
                    "relation_type": "supersedes",
                    "prior_weight": 0.5,
                    "source_event_id": 10,
                    "evidence_quote": "Временное исключение для правила",
                }
            ],
        },
        ShadowState(),
    )
    assert not res.has_retry_errors
    assert res.allowed_update_nodes == ()
    assert res.allowed_add_edges == ()
    assert len(res.conflicts) == 2
    assert all(c.conflict_type == "blocked_by_trust" for c in res.conflicts)


def test_h1_6_draft_id_uniqueness_quarantine_and_cross_quarantine_edge_drop() -> None:
    events = {
        1: _ev(1, "assistant", "Предлагаю заменить оба U-узла"),
    }
    nodes = {
        "n_u1": _node("n_u1", trust_tier="U"),
        "n_u2": _node("n_u2", trust_tier="U"),
        "n_a1": _node("n_a1", trust_tier="A"),
    }
    v = Tier2Validator(
        db_nodes=nodes,
        db_node_sources={},
        db_edges={},
        db_events=events,
        db_distinct_pairs=(),
        existing_conflict_fingerprints=(),
        open_conflict_pairs=(),
        s_now=10,
    )
    # 1) Quarantining d1 and d2 via BLOCK_BY_TRUST drops cross-quarantine edge (d1, d2)
    #    and attaches (d1, n_a1) to d1's conflict payload!
    shadow = ShadowState()
    res = v.validate_phase1_extract(
        {
            "add_nodes": [
                {
                    "draft_id": "d1",
                    "node_type": "fact",
                    "title": "D1",
                    "n1_full": "Draft 1",
                    "triggers": ["d1"],
                    "sources": [{"event_id": 1, "quote": "заменить"}],
                },
                {
                    "draft_id": "d2",
                    "node_type": "fact",
                    "title": "D2",
                    "n1_full": "Draft 2",
                    "triggers": ["d2"],
                    "sources": [{"event_id": 1, "quote": "заменить"}],
                },
            ],
            "supersede_nodes": [
                {"old_node_id": "n_u1", "new_node_draft_id": "d1", "sources": [{"event_id": 1, "quote": "заменить"}]},
                {"old_node_id": "n_u2", "new_node_draft_id": "d2", "sources": [{"event_id": 1, "quote": "заменить"}]},
            ],
            "add_edges": [
                {
                    "src_id": "d1",
                    "dst_id": "d2",
                    "relation_type": "relates_to",
                    "prior_weight": 0.4,
                    "source_event_id": 1,
                    "evidence_quote": "заменить",
                },
                {
                    "src_id": "d1",
                    "dst_id": "n_a1",
                    "relation_type": "depends_on",
                    "prior_weight": 0.5,
                    "source_event_id": 1,
                    "evidence_quote": "заменить",
                },
            ],
        },
        shadow,
    )
    assert not res.has_retry_errors
    assert res.allowed_add_nodes == ()
    assert "d1" not in shadow.created_nodes and "d1" in shadow.quarantined_drafts
    assert "d2" not in shadow.created_nodes and "d2" in shadow.quarantined_drafts
    assert len(res.dropped_cross_quarantine_edges) == 1
    assert len(res.conflicts) == 2
    c_u1 = next(c for c in res.conflicts if c.node_a_id == "n_u1")
    assert len(c_u1.proposed_payload["dependent_edges"]) == 1
    assert c_u1.proposed_payload["dependent_edges"][0]["dst_id"] == "n_a1"

    # 2) Reusing the same draft_id twice in supersede_nodes -> REJECT_RETRY
    res_reuse = v.validate_phase1_extract(
        {
            "add_nodes": [
                {
                    "draft_id": "d_once",
                    "node_type": "fact",
                    "title": "Once",
                    "n1_full": "Once",
                    "triggers": ["once"],
                    "sources": [{"event_id": 1, "quote": "заменить"}],
                }
            ],
            "supersede_nodes": [
                {"old_node_id": "n_a1", "new_node_draft_id": "d_once", "sources": [{"event_id": 1, "quote": "заменить"}]},
                {"old_node_id": "n_u1", "new_node_draft_id": "d_once", "sources": [{"event_id": 1, "quote": "заменить"}]},
            ],
        },
        ShadowState(),
    )
    assert any(e.error_code == "DUPLICATE_DRAFT_USAGE" for e in res_reuse.errors)

    # 3) add_edge(supersedes) with draft_id -> immediate REJECT_RETRY (json_object_fallback guard)
    res_sup_edge = v.validate_phase1_extract(
        {
            "add_nodes": [
                {
                    "draft_id": "d_edge",
                    "node_type": "fact",
                    "title": "DE",
                    "n1_full": "DE",
                    "triggers": ["de"],
                    "sources": [{"event_id": 1, "quote": "заменить"}],
                }
            ],
            "add_edges": [
                {
                    "src_id": "d_edge",
                    "dst_id": "n_u1",
                    "relation_type": "supersedes",
                    "prior_weight": 0.5,
                    "source_event_id": 1,
                    "evidence_quote": "заменить",
                }
            ],
        },
        ShadowState(),
    )
    assert any(e.error_code == "SUPERSEDES_WITH_DRAFT_FORBIDDEN" for e in res_sup_edge.errors)


def test_h2_1_shadow_state_updated_nodes_blocks_trust_bypass_in_phase1_and_phase2() -> None:
    events = {
        1: _ev(1, "user", "Подтверждаю правило X как строгое пользовательское"),
        2: _ev(2, "assistant", "Можно заархивировать X"),
    }
    nodes = {
        "n_x": _node("n_x", trust_tier="A", created_event_seq=1, sleep_cycles_survived=2),
        "n_u": _node("n_u", trust_tier="U"),
        "n_t": _node("n_t", trust_tier="T"),
    }
    v = Tier2Validator(
        db_nodes=nodes,
        db_node_sources={},
        db_edges={},
        db_events=events,
        db_distinct_pairs=(),
        existing_conflict_fingerprints=(),
        open_conflict_pairs=(),
        s_now=50,
    )
    shadow = ShadowState()
    # Phase 1: update_node promotes n_x A -> U; subsequent archive_node at tier A MUST be blocked!
    p1 = v.validate_phase1_extract(
        {
            "update_nodes": [
                {
                    "node_id": "n_x",
                    "n1_full": "Подтверждённое правило X",
                    "sources": [{"event_id": 1, "quote": "Подтверждаю правило X как строгое"}],
                }
            ],
            "archive_nodes": [
                {
                    "node_id": "n_x",
                    "reason": "assistant wants to archive",
                    "sources": [{"event_id": 2, "quote": "заархивировать"}],
                }
            ],
        },
        shadow,
    )
    assert not p1.has_retry_errors
    assert len(p1.allowed_update_nodes) == 1
    assert p1.allowed_archive_nodes == ()
    assert len(p1.conflicts) == 1
    assert p1.conflicts[0].conflict_type == "blocked_by_trust"
    assert shadow.updated_nodes["n_x"].trust_tier == "U"

    # Phase 2: merging (n_u, n_x) now sees n_x as U -> U+U AMBIGUOUS_MERGE (NOT U<-A)!
    # Merging (n_t, n_x) sees drop=U > keep=T -> BLOCK_BY_TRUST!
    p2 = v.validate_phase2_resolve(
        {
            "merges": [
                {
                    "keep_id": "n_u",
                    "drop_id": "n_x",
                    "merged_title": None,
                    "merged_n1_full": None,
                    "merged_rationale": None,
                    "add_triggers": [],
                },
                {
                    "keep_id": "n_t",
                    "drop_id": "n_x",
                    "merged_title": None,
                    "merged_n1_full": None,
                    "merged_rationale": None,
                    "add_triggers": [],
                },
            ]
        },
        shadow,
        allowed_structural_merge_pairs=[("n_u", "n_x"), ("n_t", "n_x")],
    )
    assert not p2.has_retry_errors
    assert p2.allowed_merges == ()
    types = {c.conflict_type for c in p2.conflicts}
    assert types == {"ambiguous_merge", "blocked_by_trust"}


def test_h2_4_edge_upsert_and_deprecate_trust_ring_in_validator() -> None:
    events = {
        1: _ev(1, "user", "Эта связь устарела и больше не нужна"),
        2: _ev(2, "assistant", "Попробуем вернуть связь обратно"),
    }
    nodes = {"n1": _node("n1", trust_tier="U"), "n2": _node("n2", trust_tier="U")}
    edges = {
        ("n1", "n2", "depends_on"): _edge("n1", "n2", "depends_on", trust_tier="U", status="active"),
        ("n2", "n1", "relates_to"): _edge("n2", "n1", "relates_to", trust_tier="U", status="deprecated"),
    }
    v = Tier2Validator(
        db_nodes=nodes,
        db_node_sources={},
        db_edges=edges,
        db_events=events,
        db_distinct_pairs=(),
        existing_conflict_fingerprints=(),
        open_conflict_pairs=(),
        s_now=10,
    )
    res = v.validate_phase1_extract(
        {
            "add_edges": [
                # Lower tier A on active U-edge -> safe no-op (not allowed_add_edges, no conflict)
                {
                    "src_id": "n1",
                    "dst_id": "n2",
                    "relation_type": "depends_on",
                    "prior_weight": 0.9,
                    "source_event_id": 2,
                    "evidence_quote": "вернуть",
                },
                # Lower tier A trying to resurrect deprecated U-edge -> BLOCK_BY_TRUST!
                {
                    "src_id": "n2",
                    "dst_id": "n1",
                    "relation_type": "relates_to",
                    "prior_weight": 0.5,
                    "source_event_id": 2,
                    "evidence_quote": "вернуть",
                },
            ],
            "deprecate_edges": [
                # Lower tier A trying to deprecate U-edge -> BLOCK_BY_TRUST!
                {
                    "src_id": "n1",
                    "dst_id": "n2",
                    "relation_type": "depends_on",
                    "sources": [{"event_id": 2, "quote": "вернуть"}],
                }
            ],
        },
        ShadowState(),
    )
    assert not res.has_retry_errors
    assert res.allowed_add_edges == ()
    assert res.allowed_deprecate_edges == ()
    assert len(res.conflicts) == 2
    assert all(c.conflict_type == "blocked_by_trust" for c in res.conflicts)


def test_h3_1_rejected_option_unequal_ranks_routes_to_ambiguous_merge_before_freeze() -> None:
    nodes = {
        "n_rej_t": _node("n_rej_t", trust_tier="T", node_type="rejected_option", rationale="Too slow"),
        "n_rej_a": _node("n_rej_a", trust_tier="A", node_type="rejected_option", rationale="High memory"),
        "n_rej_a2": _node("n_rej_a2", trust_tier="A", node_type="rejected_option", rationale="No Windows wheels"),
    }
    v = Tier2Validator(
        db_nodes=nodes,
        db_node_sources={},
        db_edges={},
        db_events={},
        db_distinct_pairs=(),
        existing_conflict_fingerprints=(),
        open_conflict_pairs=(),
        s_now=10,
    )
    # T + A rejected_option with merged_rationale -> AMBIGUOUS_MERGE (NOT REJECT_RETRY from text freeze!)
    res1 = v.validate_phase2_resolve(
        {
            "merges": [
                {
                    "keep_id": "n_rej_t",
                    "drop_id": "n_rej_a",
                    "merged_title": None,
                    "merged_n1_full": None,
                    "merged_rationale": "Too slow; High memory",
                    "add_triggers": [],
                }
            ]
        },
        ShadowState(),
        allowed_structural_merge_pairs=[("n_rej_t", "n_rej_a")],
    )
    assert not res1.has_retry_errors
    assert res1.allowed_merges == ()
    assert len(res1.conflicts) == 1
    assert res1.conflicts[0].conflict_type == "ambiguous_merge"

    # A + A rejected_option with differing rationales and merged_rationale=None -> REJECT_RETRY
    res2 = v.validate_phase2_resolve(
        {
            "merges": [
                {
                    "keep_id": "n_rej_a",
                    "drop_id": "n_rej_a2",
                    "merged_title": None,
                    "merged_n1_full": None,
                    "merged_rationale": None,
                    "add_triggers": [],
                }
            ]
        },
        ShadowState(),
        allowed_structural_merge_pairs=[("n_rej_a", "n_rej_a2")],
    )
    assert any(e.error_code == "MISSING_MERGED_RATIONALE" for e in res2.errors)


def test_h3_2_transitive_distinct_pairs_projection_and_distinct_marks_order() -> None:
    nodes = {
        "n_a": _node("n_a", trust_tier="A"),
        "n_b": _node("n_b", trust_tier="A"),
        "n_c": _node("n_c", trust_tier="A"),
        "n_d": _node("n_d", trust_tier="A"),
    }
    v = Tier2Validator(
        db_nodes=nodes,
        db_node_sources={},
        db_edges={},
        db_events={},
        db_distinct_pairs=[("n_b", "n_c")],
        existing_conflict_fingerprints=(),
        open_conflict_pairs=(),
        s_now=10,
    )
    # 1-hop transitive conflict: distinct(B, C) + merge(A, B) -> projects distinct(A, C) -> merge(A, C) REJECT_RETRY!
    res = v.validate_phase2_resolve(
        {
            "distinct_marks": [
                {"node_a": "n_a", "node_b": "n_d", "reason": "different topics"}
            ],
            "merges": [
                {
                    "keep_id": "n_a",
                    "drop_id": "n_b",
                    "merged_title": None,
                    "merged_n1_full": None,
                    "merged_rationale": None,
                    "add_triggers": [],
                },
                {
                    "keep_id": "n_a",
                    "drop_id": "n_c",
                    "merged_title": None,
                    "merged_n1_full": None,
                    "merged_rationale": None,
                    "add_triggers": [],
                },
                # Also blocked by distinct_marks(A, D) evaluated strictly before merges
                {
                    "keep_id": "n_a",
                    "drop_id": "n_d",
                    "merged_title": None,
                    "merged_n1_full": None,
                    "merged_rationale": None,
                    "add_triggers": [],
                },
            ],
        },
        ShadowState(),
        allowed_structural_merge_pairs=[("n_a", "n_b"), ("n_a", "n_c"), ("n_a", "n_d")],
    )
    assert len(res.allowed_merges) == 1
    assert len(res.errors) == 2
    assert all(e.error_code == "DISTINCT_PAIR_FORBIDDEN" for e in res.errors)


def test_phase0_whitelist_and_phase3_completeness_checks() -> None:
    events = {10: _ev(10, "assistant", "Answer", event_seq=5)}
    v = Tier2Validator(
        db_nodes={},
        db_node_sources={},
        db_edges={},
        db_events=events,
        db_distinct_pairs=(),
        existing_conflict_fingerprints=(),
        open_conflict_pairs=(),
        s_now=10,
    )
    p0_ok = v.validate_phase0_used_in_answer(
        {"used_nodes": [{"assistant_event_id": 10, "node_id": "n_1"}]},
        shown_n1_n2_by_assistant_event_id={10: {"n_1", "n_2"}},
    )
    assert not p0_ok.has_retry_errors
    assert p0_ok.allowed_items[0]["event_seq"] == 5

    p0_bad = v.validate_phase0_used_in_answer(
        {"used_nodes": [{"assistant_event_id": 10, "node_id": "n_outside"}]},
        shown_n1_n2_by_assistant_event_id={10: {"n_1"}},
    )
    assert any(e.error_code == "NOT_IN_SHOWN_WHITELIST" for e in p0_bad.errors)

    # Phase 3 completeness check & forbidden n1_full
    comp_cfg = CompressionConfig.from_preset("default_k3")
    p3_bad = v.validate_phase3_compress(
        {
            "compressed_nodes": [
                {
                    "node_id": "d1",
                    "n2_summary": "Summary",
                    "beacon": "Short beacon",
                    "n1_full": "Should not be here!",
                    "extra_levels": [],
                }
            ]
        },
        expected_ids=["d1", "d2"],
        compression_cfg=comp_cfg,
    )
    codes = {e.error_code for e in p3_bad.errors}
    assert "FORBIDDEN_FIELD_IN_COMPRESS" in codes
    assert "INCOMPLETE_COMPRESS_RESULT" in codes


def test_conflict_fingerprint_determinism_and_directionality() -> None:
    # Pair conflict is symmetric
    fp1 = compute_conflict_fingerprint("ambiguous_merge", op_type="merge_nodes", node_a_id="n_b", node_b_id="n_a")
    fp2 = compute_conflict_fingerprint("ambiguous_merge", op_type="merge_nodes", node_a_id="n_a", node_b_id="n_b")
    assert fp1 == fp2

    # Edge conflict preserves direction & deduplicates source_event_ids
    efp1 = compute_conflict_fingerprint(
        "blocked_by_trust", op_type="deprecate_edge", node_a_id="n_1", node_b_id="n_2", relation_type="depends_on", source_event_ids=[5, 3, 5]
    )
    efp2 = compute_conflict_fingerprint(
        "blocked_by_trust", op_type="deprecate_edge", node_a_id="n_1", node_b_id="n_2", relation_type="depends_on", source_event_ids=[3, 5]
    )
    efp_rev = compute_conflict_fingerprint(
        "blocked_by_trust", op_type="deprecate_edge", node_a_id="n_2", node_b_id="n_1", relation_type="depends_on", source_event_ids=[3, 5]
    )
    assert efp1 == efp2
    assert efp1 != efp_rev


def test_major2_duplicate_quarantine_fingerprint_preserves_first_draft_dependents() -> None:
    """MAJOR-2 regression: colliding second blocked supersede must not overwrite first conflict's edges/L0."""
    events = {1: _ev(1, "assistant", "Предлагаю заменить узел U двумя вариантами")}
    nodes = {
        "n_u": _node("n_u", trust_tier="U"),
        "n_other": _node("n_other", trust_tier="A"),
    }
    v = Tier2Validator(
        db_nodes=nodes,
        db_node_sources={},
        db_edges={},
        db_events=events,
        db_distinct_pairs=(),
        existing_conflict_fingerprints=(),
        open_conflict_pairs=(),
        s_now=10,
    )
    res = v.validate_phase1_extract(
        {
            "add_nodes": [
                {
                    "draft_id": "d1",
                    "node_type": "fact",
                    "title": "D1",
                    "n1_full": "Draft 1",
                    "triggers": ["d1"],
                    "sources": [{"event_id": 1, "quote": "заменить"}],
                },
                {
                    "draft_id": "d2",
                    "node_type": "fact",
                    "title": "D2",
                    "n1_full": "Draft 2",
                    "triggers": ["d2"],
                    "sources": [{"event_id": 1, "quote": "заменить"}],
                },
            ],
            # Both hit the exact same (n_u, supersede_node, event_id=1) fingerprint!
            "supersede_nodes": [
                {"old_node_id": "n_u", "new_node_draft_id": "d1", "sources": [{"event_id": 1, "quote": "заменить"}]},
                {"old_node_id": "n_u", "new_node_draft_id": "d2", "sources": [{"event_id": 1, "quote": "заменить"}]},
            ],
            "add_edges": [
                {
                    "src_id": "d1",
                    "dst_id": "n_other",
                    "relation_type": "relates_to",
                    "prior_weight": 0.5,
                    "source_event_id": 1,
                    "evidence_quote": "заменить",
                },
                {
                    "src_id": "d2",
                    "dst_id": "n_other",
                    "relation_type": "depends_on",
                    "prior_weight": 0.5,
                    "source_event_id": 1,
                    "evidence_quote": "заменить",
                },
            ],
            "propose_l0_candidates": [
                {"node_id": "d1", "reason": "important rule"},
                {"node_id": "d2", "reason": "duplicate should be ignored"},
            ],
        },
        ShadowState(),
    )
    assert not res.has_retry_errors
    assert len(res.conflicts) == 1
    payload = res.conflicts[0].proposed_payload
    assert payload["quarantined_draft"]["draft_id"] == "d1"
    # D1's edge & L0 reason preserved; D2's edge did NOT leak onto D1's conflict!
    assert len(payload["dependent_edges"]) == 1
    assert payload["dependent_edges"][0]["src_id"] == "d1"
    assert payload["propose_l0_reason"] == "important rule"


def test_sourced_merge_nodes_requires_valid_evidence_quote_for_ut() -> None:
    """MAJOR-1 regression: sourced merge_nodes with U/T sources must verify evidence_quote."""
    events = {1: _ev(1, "user", "Объединяем эти два факта о SQLite WAL")}
    nodes = {
        "n_t1": _node("n_t1", trust_tier="T"),
        "n_t2": _node("n_t2", trust_tier="T"),
    }
    v = Tier2Validator(
        db_nodes=nodes,
        db_node_sources={},
        db_edges={},
        db_events=events,
        db_distinct_pairs=(),
        existing_conflict_fingerprints=(),
        open_conflict_pairs=(),
        s_now=10,
    )
    # Missing/null quote on U-source must be REJECT_RETRY (cannot bypass provenance!)
    bad_res = v.validate_phase2_resolve(
        {
            "merges": [
                {
                    "keep_id": "n_t1",
                    "drop_id": "n_t2",
                    "merged_title": "Merged",
                    "merged_n1_full": "Merged body",
                    "merged_rationale": None,
                    "add_triggers": [],
                    "sources": [{"event_id": 1, "quote": None}],
                }
            ]
        },
        ShadowState(),
        allowed_structural_merge_pairs=(),
    )
    assert any(e.error_code == "INVALID_EVIDENCE_QUOTE" for e in bad_res.errors)

    # With valid verbatim quote from U event -> ALLOW!
    ok_res = v.validate_phase2_resolve(
        {
            "merges": [
                {
                    "keep_id": "n_t1",
                    "drop_id": "n_t2",
                    "merged_title": "Merged",
                    "merged_n1_full": "Merged body",
                    "merged_rationale": None,
                    "add_triggers": [],
                    "sources": [{"event_id": 1, "quote": "Объединяем эти два факта"}],
                }
            ]
        },
        ShadowState(),
        allowed_structural_merge_pairs=(),
    )
    assert not ok_res.has_retry_errors
    assert len(ok_res.allowed_merges) == 1
