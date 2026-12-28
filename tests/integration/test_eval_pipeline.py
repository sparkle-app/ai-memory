"""Step 3a synthetic unit & integration tests for `ai-memory eval` (docs/EVAL_BENCHMARK.md).

Strictly synthetic fixtures — ZERO personal data.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pytest

from ai_memory.bench.runner import (
    ScriptedLLMHarness,
    make_chat_response,
    make_expand_tool_call,
)
from ai_memory.cli.main import build_parser, run_cli
from ai_memory.config import (
    ForgettingConfig,
    LLMProfileConfig,
    MemoryConfig,
    ProjectionConfig,
    RetrievalConfig,
    SleepConfig,
)
from ai_memory.core.models import (
    CandidateHit,
    Edge,
    Node,
    NodeCreateInput,
    NodeSourceInput,
    TriggerInput,
)
from ai_memory.core.retrieval import (
    ActivatedNode,
    ActivationResult,
    ProjectionResult,
    retrieve_pending_fallback,
)
from ai_memory.errors import ValidationError
from ai_memory.eval.checkpoints import (
    build_checkpoints,
    compute_archivist_fingerprint,
)
from ai_memory.eval.dataset import (
    CaseDistanceInfo,
    EvalCase,
    EvidenceRef,
    generate_cuts,
    load_dataset,
    validate_dataset_and_parse,
)
from ai_memory.eval.paths import validate_eval_id
from ai_memory.eval.runner import read_checkpoint_node_detail, run_eval
from ai_memory.eval.scoring import (
    aggregate_profile_summary,
    compare_runs,
    compute_fact_coverage,
    evaluate_case_result,
)
from ai_memory.nlp.analyzer import RuEnTextAnalyzer
from ai_memory.pipelines.sleep import SleepPipeline
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.sqlite_store import SQLiteStore


def _make_node(
    node_id: str,
    *,
    title: str = "Node",
    n1_full: str = "SQLite в режиме WAL используется для локального хранения.",
    n2_summary: str = "SQLite WAL локальное хранение.",
    beacon: str = "SQLite WAL",
    status: str = "active",
    epistemic_status: str = "confirmed",
    l0_status: str = "none",
    merged_into_node_id: str | None = None,
) -> Node:
    return Node(
        id=1,
        node_id=node_id,
        node_type="fact",
        title=title,
        beacon=beacon,
        n2_summary=n2_summary,
        n1_full=n1_full,
        extra_levels_json=None,
        compression_profile="default_k3",
        rationale=None,
        trust_tier="U",
        epistemic_status=epistemic_status,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        merged_into_node_id=merged_into_node_id,
        l0_status=l0_status,  # type: ignore[arg-type]
        l0_candidate_reason=None,
        l0_pinned_event_id=1 if l0_status == "pinned" else None,
        is_eviction_protected=False,
        cluster_id=None,
        activation_count=1,
        sleep_cycles_survived=0,
        decay_score=0.0,
        created_event_seq=1,
        last_activated_event_seq=1,
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )


def test_sleep_forgetting_mode_never_auto_force_and_conflict(tmp_path: Path) -> None:
    """Verify SleepPipeline.run_sleep(forgetting_mode=...) preserves ACT-R immunity on eval cuts."""
    cfg = MemoryConfig(
        data_dir=tmp_path / "data",
        sleep=SleepConfig(batch_max_events=40, batch_max_tokens=6000),
        forgetting=ForgettingConfig(
            min_age_events_u=1,
            min_age_events_t=1,
            min_age_events_a=1,
            b_evict=10.0,
            cluster_retention_floor=1,
        ),
    )
    analyzer = RuEnTextAnalyzer()

    with SQLiteStore(cfg.data_dir, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        store.ensure_session("s1")
        ev1, _ = store.append_event(
            session_id="s1", role="user", content="Утверждаем SQLite WAL.", increment_seq=True
        )
        # Seed a protected anchor node in same cluster so cluster_retention_floor=1 allows evicting n_old_a
        store.create_node(
            NodeCreateInput(
                node_id="n_anchor",
                node_type="fact",
                title="Опорный факт",
                beacon="Опорный",
                n2_summary="Опорный факт.",
                n1_full="Опорный факт в кластере.",
                trust_tier="U",
                created_event_seq=0,
                sources=(NodeSourceInput(ev1.id, "SQLite WAL"),),
                triggers=(TriggerInput("опорный"),),
            )
        )
        store.set_node_eviction_protected("n_anchor", True)
        # Seed an old A-node that would normally be evicted when forgetting runs
        store.create_node(
            NodeCreateInput(
                node_id="n_old_a",
                node_type="fact",
                title="Старая гипотеза",
                beacon="Гипотеза",
                n2_summary="Старая гипотеза.",
                n1_full="Старая гипотеза для проверки forgetting_mode.",
                trust_tier="A",
                created_event_seq=0,
                sources=(NodeSourceInput(ev1.id, "SQLite WAL"),),
                triggers=(TriggerInput("гипотеза"),),
            )
        )
        # Advance seq so n_old_a passes min_age_a=1
        store.append_event(
            session_id="s1", role="user", content="Второй ход.", increment_seq=True
        )
        store.append_event(
            session_id="s1", role="user", content="Третий ход.", increment_seq=True
        )
        # Mark n_old_a as having survived 1 cycle so forgetting WOULD evict it if P4 ran
        store.conn.execute("UPDATE nodes SET sleep_cycles_survived = 1 WHERE node_id = 'n_old_a'")
        store.conn.commit()

        empty_p1 = json.dumps(
            {
                "add_nodes": [],
                "update_nodes": [],
                "supersede_nodes": [],
                "reconsider_rejected": [],
                "add_edges": [],
                "deprecate_edges": [],
                "archive_nodes": [],
                "propose_l0_candidates": [],
            }
        )
        with ScriptedLLMHarness([make_chat_response(empty_p1)]) as llm:
            pipe = SleepPipeline(
                config=cfg,
                storage=store,
                snapshots=snaps,
                analyzer=analyzer,
                llm_client=llm.client,
            )

            # Conflicting flags raise ValidationError
            with pytest.raises(ValidationError):
                pipe.run_sleep(force_forgetting=True, forgetting_mode="never")

            # forgetting_mode="never" drains queue WITHOUT running P4 forgetting!
            rep_never = pipe.run_sleep(forgetting_mode="never")
            assert rep_never.forgetting_ran is False
            assert rep_never.pending_remaining == 0
            assert store.get_node("n_old_a").status == "active"

            # forgetting_mode="force" at 0 pending runs maintenance forgetting & evicts n_old_a
            rep_force = pipe.run_sleep(forgetting_mode="force")
            assert rep_force.forgetting_ran is True
            assert store.get_node("n_old_a").status == "archived"


def test_events_fts_max_event_id_prevents_future_session_leakage(tmp_path: Path) -> None:
    """Verify unconditional `e.id < max_event_id` strictly inside SQL before LIMIT."""
    cfg = MemoryConfig(data_dir=tmp_path / "data")
    analyzer = RuEnTextAnalyzer()

    with SQLiteStore(cfg.data_dir, analyzer=analyzer) as store:
        store.ensure_session("eval_src:chat_01")
        store.ensure_session("eval_src:chat_02")

        e1, _ = store.append_event(
            session_id="eval_src:chat_01",
            role="user",
            content="Мы выбрали протокол квазар для синхронизации.",
            increment_seq=True,
        )
        e2, _ = store.append_event(
            session_id="eval_src:chat_01",
            role="user",
            content="Напомни про протокол квазар?",
            increment_seq=True,
        )
        # Future session messages (id > e2.id) with exact heavy keyword overlap
        for i in range(5):
            store.append_event(
                session_id="eval_src:chat_02",
                role="assistant",
                content=f"Будущий ответ {i}: протокол квазар квазар квазар синхронизация.",
                increment_seq=True,
            )

        # Without max_event_id, future chat_02 WOULD leak into chat_01's check!
        assert store.has_pending_outside_window("eval_src:chat_01", window_start_id=e1.id) is True
        # With max_event_id=e1.id, ZERO events exist before e1.id (future chat_02 strictly blocked!)
        assert (
            store.has_pending_outside_window(
                "eval_src:chat_01", window_start_id=e1.id, max_event_id=e1.id
            )
            is False
        )

        # At cut_event_id = e2.id, window_start_id = e2.id -> ONLY e1 is eligible (NEVER chat_02!)
        analyzed = analyzer.analyze("протокол квазар синхронизация")
        pf = retrieve_pending_fallback(
            store,
            analyzer,
            analyzed,
            session_id="eval_src:chat_01",
            window_start_id=e2.id,
            max_pending_fallback_tokens=400,
            cfg=RetrievalConfig(),
            max_event_id=e2.id,
        )
        assert pf.event_ids == (e1.id,)
        assert "Будущий ответ" not in pf.xml


def test_dataset_validation_invariants_and_path_traversal_guards(tmp_path: Path) -> None:
    """Verify strict ID allowlist, path containment, 4 cut invariants, and >10K turn warning."""
    # Path traversal IDs rejected
    for bad_id in ("../evil", "a..b", ".hidden", "bad/slash", ""):
        with pytest.raises(ValidationError):
            validate_eval_id(bad_id)

    suite_dir = tmp_path / "suite_val"
    (suite_dir / "sources").mkdir(parents=True)
    src_file = suite_dir / "sources" / "01.md"
    huge_body = "слово " * 6000  # ~12,000 tokens
    src_file.write_text(
        "**User:** Мы выбрали SQLite WAL.\n\n"
        f"**Assistant:** Принято. {huge_body}\n\n"
        "**User:** Какой режим базы мы выбрали?\n\n"
        "**Assistant:** Не помню.\n",
        encoding="utf-8",
    )
    sha = hashlib.sha256(src_file.read_bytes()).hexdigest()

    def _write_ds(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        base = {
            "schema_version": 1,
            "suite_id": "suite_val",
            "dataset_version": "v1",
            "sources": [{"id": "c1", "path": "sources/01.md", "sha256": sha, "order": 1}],
            "cases": [
                {
                    "case_id": "r01",
                    "category": "recall",
                    "title": "SQLite WAL",
                    "source_id": "c1",
                    "cut_msg_index": 2,
                    "query_prompt": "Какой режим базы мы выбрали?",
                    "evidence_refs": [
                        {"source_id": "c1", "msg_index": 0, "role": "user", "quote": "выбрали SQLite WAL"}
                    ],
                    "required_facts": [["sqlite", "бд"], ["wal"]],
                }
            ],
        }
        if overrides:
            base.update(overrides)
        (suite_dir / "dataset.json").write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")
        return base

    # 1) Valid dataset + >10K token turn warning detected!
    _write_ds()
    ds = load_dataset(suite_dir)
    corpus, dists = validate_dataset_and_parse(suite_dir, ds)
    assert len(corpus.long_turn_warnings) == 1
    assert corpus.long_turn_warnings[0]["tokens"] > 10_000
    assert dists["r01"].same_session is True
    assert dists["r01"].distance_tokens > 10_000

    # 2) Path traversal in source.path rejected
    _write_ds({"sources": [{"id": "c1", "path": "../outside.md", "sha256": sha, "order": 1}]})
    with pytest.raises(ValidationError):
        load_dataset(suite_dir)

    # 3) cut_msg_index pointing to assistant rejected
    _write_ds(
        {
            "cases": [
                {
                    "case_id": "r01",
                    "category": "recall",
                    "title": "Bad role",
                    "source_id": "c1",
                    "cut_msg_index": 1,
                    "query_prompt": "Принято.",
                    "evidence_refs": [
                        {"source_id": "c1", "msg_index": 0, "role": "user", "quote": "выбрали SQLite WAL"}
                    ],
                }
            ]
        }
    )
    with pytest.raises(ValidationError, match="expected 'user'"):
        validate_dataset_and_parse(suite_dir, load_dataset(suite_dir))

    # 4) query_prompt shift rejected
    _write_ds(
        {
            "cases": [
                {
                    "case_id": "r01",
                    "category": "recall",
                    "title": "Drift",
                    "source_id": "c1",
                    "cut_msg_index": 2,
                    "query_prompt": "Совершенно другой текст запроса?",
                    "evidence_refs": [
                        {"source_id": "c1", "msg_index": 0, "role": "user", "quote": "выбрали SQLite WAL"}
                    ],
                }
            ]
        }
    )
    with pytest.raises(ValidationError, match="query_prompt does not match"):
        validate_dataset_and_parse(suite_dir, load_dataset(suite_dir))

    # 5) Chronological violation (evidence after cut) rejected
    _write_ds(
        {
            "cases": [
                {
                    "case_id": "r01",
                    "category": "recall",
                    "title": "Future ev",
                    "source_id": "c1",
                    "cut_msg_index": 0,
                    "query_prompt": "Мы выбрали SQLite WAL.",
                    "evidence_refs": [
                        {"source_id": "c1", "msg_index": 2, "role": "user", "quote": "Какой режим"}
                    ],
                }
            ]
        }
    )
    with pytest.raises(ValidationError, match="chronological violation"):
        validate_dataset_and_parse(suite_dir, load_dataset(suite_dir))


def test_scoring_exhaustive_failure_attribution_multitoken_aliases_and_merged_chains() -> None:
    """Verify multi-word alias matching, merged chains, all Failure Attribution codes, and absent_subtype."""
    analyzer = RuEnTextAnalyzer()
    proj_cfg = ProjectionConfig()

    # Multi-word alias requires ALL tokens; numbers & short technical tokens preserved
    cov_full, flags_full = compute_fact_coverage(
        "Сервер слушает порт 443 и использует режим wal в слое l0 на x5.",
        [["режим wal"], ["443"], ["l0"], ["x5"]],
        analyzer,
    )
    assert cov_full == 1.0 and flags_full == [True, True, True, True]
    cov_half, flags_half = compute_fact_coverage(
        "Сервер использует только слово режим без названия журнала.",
        [["режим wal"]],
        analyzer,
    )
    assert cov_half == 0.0 and flags_half == [False]

    base_case = EvalCase(
        case_id="c_test",
        category="recall",
        title="SQLite WAL",
        source_id="c2",
        cut_msg_index=5,
        query_prompt="Какой режим SQLite мы выбрали?",
        evidence_refs=(EvidenceRef("c1", 0, "user", "SQLite WAL"),),
        required_facts=(("sqlite",), ("wal",)),
    )
    dist_long = CaseDistanceInfo("c1", 0, False, 100, 90_000, ())
    dist_short = CaseDistanceInfo("c2", 0, True, 10, 5_000, ())
    empty_proj = ProjectionResult("", (), (), (), (), 0)

    def _eval(**kw: Any) -> dict[str, Any]:
        defaults: dict[str, Any] = {
            "case": base_case,
            "bucket": "recall-long",
            "distance_info": dist_long,
            "analyzer": analyzer,
            "projection_cfg": proj_cfg,
            "gold_evidence_event_ids": {10},
            "all_nodes_by_id": {},
            "all_edges": (),
            "node_source_event_ids": {},
            "l0_nodes": (),
            "gate_passed": False,
            "gate_score": 0.0,
            "candidate_hits": (),
            "activation": None,
            "projection": empty_proj,
            "pending_fallback_event_ids": (),
            "pending_fallback_xml": "",
            "in_history_window": False,
        }
        defaults.update(kw)
        return evaluate_case_result(**defaults)

    n_active = _make_node("n_wal")
    n_merged_drop = _make_node("n_drop", status="merged", merged_into_node_id="n_wal")
    n_evicted = _make_node("n_evict", status="archived", epistemic_status="confirmed")
    n_superseded = _make_node("n_sup", status="archived", epistemic_status="superseded")
    n_recons = _make_node("n_rec", status="reconsidered", epistemic_status="superseded")
    n_l0 = _make_node("n_l0", l0_status="pinned")
    n_bad_n2 = _make_node("n_bad_n2", title="База", n2_summary="Выбрано техническое решение.")
    n_blind_b = _make_node("n_blind", title="Заметка", beacon="Важное решение")

    # 1) HIT_L0 with projection.tokens_used == 0 -> SNR == 1.0
    r_l0 = _eval(
        all_nodes_by_id={"n_l0": n_l0},
        node_source_event_ids={"n_l0": {10}},
        l0_nodes=(n_l0,),
    )
    assert r_l0["outcome"] == "HIT_L0" and r_l0["snr"] == 1.0 and r_l0["pass_prompt"] is True

    # 2) HIT_N1 via merged_into_node_id chain resolution (source attached to merged predecessor!)
    r_n1 = _eval(
        all_nodes_by_id={"n_wal": n_active, "n_drop": n_merged_drop},
        node_source_event_ids={"n_drop": {10}},
        gate_passed=True,
        gate_score=0.85,
        projection=ProjectionResult("xml", ("n_wal",), (), (), ("n_wal",), 30),
    )
    assert r_n1["outcome"] == "HIT_N1" and r_n1["provenance_matched"] is True

    # 3) MISS_COMPRESSION_LOSS (n1_full has facts, n2_summary lost them!)
    r_comp = _eval(
        all_nodes_by_id={"n_bad_n2": n_bad_n2},
        node_source_event_ids={"n_bad_n2": {10}},
        gate_passed=True,
        gate_score=0.75,
        projection=ProjectionResult("xml", (), ("n_bad_n2",), (), ("n_bad_n2",), 15),
    )
    assert r_comp["outcome"] == "MISS_COMPRESSION_LOSS"

    # 4) HIT_BEACON_EXPANDABLE vs HIT_BEACON_BLIND + deterministic MISS_SOLVER_NO_EXPAND
    r_b_ok = _eval(
        all_nodes_by_id={"n_wal": n_active},
        node_source_event_ids={"n_wal": {10}},
        gate_passed=True,
        gate_score=0.65,
        projection=ProjectionResult("xml", (), (), ("n_wal",), (), 8),
        solver_answer="Не знаю.",
        solver_expanded_node_ids=(),
    )
    assert r_b_ok["outcome"] == "HIT_BEACON_EXPANDABLE"
    assert r_b_ok["pass_expandable"] is True
    assert r_b_ok["solver_outcome"] == "MISS_SOLVER_NO_EXPAND"

    r_b_blind = _eval(
        all_nodes_by_id={"n_blind": n_blind_b},
        node_source_event_ids={"n_blind": {10}},
        gate_passed=True,
        gate_score=0.65,
        projection=ProjectionResult("xml", (), (), ("n_blind",), (), 8),
    )
    assert r_b_blind["outcome"] == "HIT_BEACON_BLIND" and r_b_blind["pass_expandable"] is False

    # 5) Consolidation misses: NOT_EXTRACTED vs EVICTED vs SUPERSEDED (and reconsidered)
    assert _eval()["outcome"] == "MISS_CONSOLIDATION_NOT_EXTRACTED"
    assert (
        _eval(all_nodes_by_id={"n_evict": n_evicted}, node_source_event_ids={"n_evict": {10}})["outcome"]
        == "MISS_CONSOLIDATION_EVICTED"
    )
    assert (
        _eval(all_nodes_by_id={"n_sup": n_superseded}, node_source_event_ids={"n_sup": {10}})["outcome"]
        == "MISS_CONSOLIDATION_SUPERSEDED"
    )
    assert (
        _eval(all_nodes_by_id={"n_rec": n_recons}, node_source_event_ids={"n_rec": {10}})["outcome"]
        == "MISS_CONSOLIDATION_SUPERSEDED"
    )

    # 6) Retrieval / Gate / Seed / Wave / Budget misses
    hit_target = CandidateHit("n_wal", "fts5", -1.2, 0.35, ("sqlite",), ())
    assert (
        _eval(
            all_nodes_by_id={"n_wal": n_active},
            node_source_event_ids={"n_wal": {10}},
            gate_passed=False,
            gate_score=0.35,
            candidate_hits=(hit_target,),
        )["outcome"]
        == "MISS_GATE_REJECTED"
    )
    assert (
        _eval(
            all_nodes_by_id={"n_wal": n_active},
            node_source_event_ids={"n_wal": {10}},
            gate_passed=True,
            gate_score=0.80,
            candidate_hits=(hit_target,),
            activation=ActivationResult(seed_ids=("n_other",), activated={}, nodes_by_id={}, edges=()),
        )["outcome"]
        == "MISS_SEED_CUTOFF"
    )
    assert (
        _eval(
            all_nodes_by_id={"n_wal": n_active},
            node_source_event_ids={"n_wal": {10}},
            gate_passed=True,
            gate_score=0.80,
            activation=ActivationResult(
                seed_ids=("n_other",),
                activated={
                    "n_wal": ActivatedNode(n_active, hop=1, base_score=0.05, freshness_mult=1.0, rank_score=0.05, seed_count=1)
                },
                nodes_by_id={"n_wal": n_active},
                edges=(),
            ),
        )["outcome"]
        == "MISS_WAVE_TOO_WEAK"
    )
    assert (
        _eval(
            all_nodes_by_id={"n_wal": n_active},
            node_source_event_ids={"n_wal": {10}},
            gate_passed=True,
            gate_score=0.80,
            activation=ActivationResult(
                seed_ids=("n_wal",),
                activated={
                    "n_wal": ActivatedNode(n_active, hop=0, base_score=0.80, freshness_mult=1.0, rank_score=0.80, seed_count=1)
                },
                nodes_by_id={"n_wal": n_active},
                edges=(),
            ),
        )["outcome"]
        == "MISS_BUDGET_DROPPED"
    )
    assert (
        _eval(
            all_nodes_by_id={"n_wal": n_active},
            node_source_event_ids={"n_wal": {10}},
            gate_passed=True,
            gate_score=0.80,
            activation=ActivationResult(seed_ids=("n_other",), activated={}, nodes_by_id={}, edges=()),
        )["outcome"]
        == "MISS_RETRIEVAL_FTS"
    )

    # 7) recall-short HIT_HISTORY_ONLY preserves l1_failure_reason!
    r_hist = _eval(
        bucket="recall-short",
        distance_info=dist_short,
        in_history_window=True,
        all_nodes_by_id={"n_wal": n_active},
        node_source_event_ids={"n_wal": {10}},
    )
    assert r_hist["outcome"] == "HIT_HISTORY_ONLY"
    assert r_hist["l1_failure_reason"] == "MISS_RETRIEVAL_FTS"

    # 8) Absent subtypes breakdown + partial Composite Score when recall-long missing
    abs_nat = _eval(
        case=EvalCase("a1", "absent", "Nat", "c1", 1, "?", absent_subtype="natural_absent"),
        bucket="absent",
        gate_passed=False,
    )
    abs_hard = _eval(
        case=EvalCase("a2", "absent", "Hard", "c1", 1, "?", absent_subtype="hard_negative"),
        bucket="absent",
        gate_passed=True,
        gate_score=0.70,
        projection=ProjectionResult("x", ("n1",), (), (), ("n1",), 150),
    )
    abs_small = _eval(
        case=EvalCase("a3", "absent", "Small", "c1", 1, "?", absent_subtype="small_talk"),
        bucket="absent",
        gate_passed=True,
        gate_score=0.55,
        projection=ProjectionResult("x", (), (), ("b1",), (), 40),
    )
    abs_l0_only_zero_tok = _eval(
        case=EvalCase("a4", "absent", "L0Only", "c1", 1, "?", absent_subtype="natural_absent"),
        bucket="absent",
        gate_passed=True,
        gate_score=0.65,
        projection=ProjectionResult("", (), (), (), (), 0),
    )
    assert abs_nat["outcome"] == "TN_CLEAN_ZERO_INJECT"
    assert abs_l0_only_zero_tok["outcome"] == "TN_CLEAN_ZERO_INJECT"
    assert abs_l0_only_zero_tok["clean_tn"] is True
    assert abs_l0_only_zero_tok["snr"] == 1.0
    assert abs_hard["outcome"] == "FP_FALSE_INJECT"
    assert abs_small["outcome"] == "TN_SOFT_NOISE"

    ext_case = _eval(
        case=EvalCase("e1", "external", "Ext", "c1", 1, "?"),
        bucket="external",
        gate_passed=False,
    )
    partial_sum = aggregate_profile_summary(
        profile="realistic_post_sleep",
        case_results=[abs_nat, abs_hard, abs_small, ext_case],
    )
    assert partial_sum["partial"] is True and partial_sum["composite_score"] is None
    sub_map = partial_sum["buckets"]["absent"]["by_subtype"]
    assert sub_map["natural_absent"]["zero_inject_rate"] == 1.0
    assert sub_map["hard_negative"]["false_inject_count"] == 1
    assert sub_map["small_talk"]["soft_noise_count"] == 1
    assert "by_subtype" not in partial_sum["buckets"]["external"]


def test_end_to_end_checkpoints_resume_all_profiles_solver_compare_and_cli(
    tmp_path: Path,
) -> None:
    """Full synthetic lifecycle: cut -> build-checkpoints (--limit-batches + resume) ->
    run (--profile all, retrieval_only & retrieval_and_solver) -> compare -> CLI `ai-memory eval`.
    """
    bench_root = tmp_path / "benchmarks"
    suite_dir = bench_root / "synth"
    (suite_dir / "sources").mkdir(parents=True)

    p1 = suite_dir / "sources" / "01_part1.md"
    p2 = suite_dir / "sources" / "02_part2.md"

    p1.write_text(
        "*User prompt: Утверждаем базу данных SQLite в режиме WAL для локальной памяти.*\n\n"
        "Response: Принял, фиксирую SQLite WAL.\n\n"
        "---\n\n"
        "*User prompt: Наверное пойду выпью чаю и немного отдохну.*\n\n"
        "Response: Приятного отдыха!\n\n"
        "---\n\n"
        "*User prompt: Какую базу данных мы утвердили чуть ранее?*\n\n"
        "Response: Не помню.\n\n"
        "---\n\n"
        "*User prompt: Добавил внешний файл спецификации в стороннюю папку.*\n\n"
        "Response: Понял.\n",
        encoding="utf-8",
    )
    p2.write_text(
        "*User prompt: Какой режим базы данных SQLite мы утвердили для локальной памяти?*\n\n"
        "Response: В памяти чисто.\n\n"
        "---\n\n"
        "*User prompt: У меня разве настроен регион Антарктида в профиле?*\n\n"
        "Response: Таких данных нет.\n",
        encoding="utf-8",
    )

    sha1 = hashlib.sha256(p1.read_bytes()).hexdigest()
    sha2 = hashlib.sha256(p2.read_bytes()).hexdigest()

    ds_payload = {
        "schema_version": 1,
        "suite_id": "synth",
        "dataset_version": "v1",
        "sources": [
            {"id": "chat_01", "path": "sources/01_part1.md", "sha256": sha1, "order": 1},
            {"id": "chat_02", "path": "sources/02_part2.md", "sha256": sha2, "order": 2},
        ],
        "l0_seed_rules": [
            {
                "node_id": "n_l0_rule",
                "title": "Всегда отвечать кратко",
                "n1_full": "Правило пользователя: всегда отвечать кратко и структурно.",
                "n2_summary": "Отвечать кратко.",
                "beacon": "Краткий стиль",
                "triggers": ["кратко", "стиль ответа"],
                "trust_tier": "U",
            }
        ],
        "cases": [
            {
                "case_id": "a01_tea",
                "category": "absent",
                "absent_subtype": "small_talk",
                "title": "Бытовая реплика про чай",
                "source_id": "chat_01",
                "cut_msg_index": 2,
                "query_prompt": "Наверное пойду выпью чаю и немного отдохну.",
                "evidence_refs": [],
                "required_facts": [],
            },
            {
                "case_id": "r01_short_sqlite",
                "category": "recall",
                "title": "SQLite WAL внутри того же чата",
                "source_id": "chat_01",
                "cut_msg_index": 4,
                "query_prompt": "Какую базу данных мы утвердили чуть ранее?",
                "evidence_refs": [
                    {
                        "source_id": "chat_01",
                        "msg_index": 0,
                        "role": "user",
                        "quote": "базу данных SQLite в режиме WAL",
                    }
                ],
                "required_facts": [["sqlite"], ["wal"]],
            },
            {
                "case_id": "e01_external_spec",
                "category": "external",
                "title": "Внешний файл вне корпуса",
                "source_id": "chat_01",
                "cut_msg_index": 6,
                "query_prompt": "Добавил внешний файл спецификации в стороннюю папку.",
                "evidence_refs": [],
                "required_facts": [],
            },
            {
                "case_id": "r02_long_cross_sqlite",
                "category": "recall",
                "title": "Кросс-сессионный SQLite WAL",
                "source_id": "chat_02",
                "cut_msg_index": 0,
                "query_prompt": "Какой режим базы данных SQLite мы утвердили для локальной памяти?",
                "evidence_refs": [
                    {
                        "source_id": "chat_01",
                        "msg_index": 0,
                        "role": "user",
                        "quote": "базу данных SQLite в режиме WAL",
                    }
                ],
                "required_facts": [["sqlite"], ["wal"]],
            },
            {
                "case_id": "a02_antarctica",
                "category": "absent",
                "absent_subtype": "natural_absent",
                "title": "Отсутствующий факт про регион",
                "source_id": "chat_02",
                "cut_msg_index": 2,
                "query_prompt": "У меня разве настроен регион Антарктида в профиле?",
                "evidence_refs": [],
                "required_facts": [],
            },
        ],
    }
    (suite_dir / "dataset.json").write_text(
        json.dumps(ds_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 1) CLI `eval list` & `eval cut`
    out_buf = io.StringIO()
    rc = run_cli(
        ["eval", "list", "--benchmarks-dir", str(bench_root), "--json"],
        stdout=out_buf,
    )
    assert rc == 0
    listed = json.loads(out_buf.getvalue())
    assert len(listed["suites"]) == 1 and listed["suites"][0]["suite_id"] == "synth"

    out_buf = io.StringIO()
    rc = run_cli(
        ["eval", "cut", "--suite", "synth", "--benchmarks-dir", str(bench_root), "--json"],
        stdout=out_buf,
    )
    assert rc == 0
    cut_rep = json.loads(out_buf.getvalue())
    assert cut_rep["cuts_written"] == 4  # external e01 skipped by default!
    assert (suite_dir / "cuts" / "r02_long_cross_sqlite.md").is_file()
    assert not (suite_dir / "cuts" / "e01_external_spec.md").exists()

    # 2) Build checkpoints in 2 steps (--limit-batches 1 then resume) using dynamic scripted archivist
    secret_key = "sk-super-secret-eval-key-9999"
    cfg = MemoryConfig(
        data_dir=tmp_path / "unused_profile",
        solver_llm=LLMProfileConfig(api_key=secret_key),
        archivist_llm=LLMProfileConfig(api_key=secret_key),
    )

    created_wal = {"done": False}

    def _archivist_responder(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = (
            body.get("response_format", {})
            .get("json_schema", {})
            .get("name", "")
        )
        msgs_text = "\n".join(str(m.get("content", "")) for m in body.get("messages", []))
        if schema_name == "sleep_phase0_used_in_answer_v1":
            return make_chat_response(json.dumps({"turns": []}))
        if schema_name == "sleep_phase1_extract_v1":
            if "SQLite в режиме WAL" in msgs_text and not created_wal["done"]:
                created_wal["done"] = True
                import re
                m_ev = re.search(
                    r"\[(\d+)\s*\|\s*user\s*\|\s*U\]\s*Утверждаем базу данных SQLite",
                    msgs_text,
                )
                assert m_ev is not None, f"Could not find SQLite WAL event in prompt:\n{msgs_text}"
                ev_id = int(m_ev.group(1))
                return make_chat_response(
                    json.dumps(
                        {
                            "add_nodes": [
                                {
                                    "draft_id": "d_wal",
                                    "node_type": "decision",
                                    "title": "Режим журналирования SQLite WAL",
                                    "n1_full": "Утверждена локальная база данных SQLite в режиме WAL.",
                                    "rationale": None,
                                    "epistemic_status": "confirmed",
                                    "cluster_id": "storage",
                                    "triggers": ["sqlite", "режим wal", "журналирование sqlite"],
                                    "sources": [
                                        {
                                            "event_id": ev_id,
                                            "quote": "базу данных SQLite в режиме WAL",
                                        }
                                    ],
                                    "propose_l0_reason": None,
                                }
                            ],
                            "update_nodes": [],
                            "supersede_nodes": [],
                            "reconsider_rejected": [],
                            "add_edges": [],
                            "deprecate_edges": [],
                            "archive_nodes": [],
                            "propose_l0_candidates": [],
                        },
                        ensure_ascii=False,
                    )
                )
            return make_chat_response(
                json.dumps(
                    {
                        "add_nodes": [],
                        "update_nodes": [],
                        "supersede_nodes": [],
                        "reconsider_rejected": [],
                        "add_edges": [],
                        "deprecate_edges": [],
                        "archive_nodes": [],
                        "propose_l0_candidates": [],
                    }
                )
            )
        if schema_name == "sleep_phase2_resolve_v1":
            return make_chat_response(
                json.dumps({"merges": [], "distinct_marks": [], "keep_separate": []})
            )
        if schema_name == "sleep_phase3_compress_v1":
            return make_chat_response(
                json.dumps(
                    {
                        "compressed_nodes": [
                            {
                                "node_id": "d_wal",
                                "n2_summary": "Локальная БД SQLite в режиме WAL.",
                                "beacon": "SQLite WAL",
                                "extra_levels": [],
                            }
                        ]
                    },
                    ensure_ascii=False,
                )
            )
        raise AssertionError(f"Unexpected schema_name={schema_name!r}")

    analyzer = RuEnTextAnalyzer()
    ds = load_dataset(suite_dir)
    progress_events: list[dict[str, Any]] = []

    with ScriptedLLMHarness([_archivist_responder] * 40) as arch_harness:
        # Part A: scout run with limit_batches=1
        rep_part1 = build_checkpoints(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            archivist_llm=arch_harness.client,
            limit_batches=1,
            resume=True,
            progress_callback=progress_events.append,
        )
        assert rep_part1["complete"] is False
        assert rep_part1["stopped_reason"] == "limit_batches_reached"
        assert rep_part1["batches_executed_this_call"] == 1

        # Part B: resume to completion!
        rep_part2 = build_checkpoints(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            archivist_llm=arch_harness.client,
            resume=True,
            progress_callback=progress_events.append,
        )
        assert rep_part2["complete"] is True
        assert rep_part2["cases_done"] == 4  # external e01 skipped!
        assert any(ev.get("percent") == 100 for ev in progress_events)

    fp = rep_part2["fingerprint"]
    # Active user profile data_dir was NEVER touched!
    assert not (tmp_path / "unused_profile").exists()
    # Secret api_key NEVER leaked into manifest.json!
    manifest_raw = (suite_dir / "checkpoints" / fp / "manifest.json").read_text(encoding="utf-8")
    assert secret_key not in manifest_raw
    # Check read-only node inspection for Step 4 NodeDrawer works and never mutates cp file
    cp_r02 = suite_dir / "checkpoints" / fp / "cp_r02_long_cross_sqlite.db"
    cp_sha_before = hashlib.sha256(cp_r02.read_bytes()).hexdigest()
    l0_card = read_checkpoint_node_detail(
        suite_dir, fingerprint=fp, case_id="r02_long_cross_sqlite", node_id="n_l0_rule"
    )
    assert l0_card["node"].l0_status == "pinned"

    # 3) Run ALL 3 profiles in retrieval_only mode (0 LLM calls!)
    run1 = run_eval(
        suite_dir=suite_dir,
        dataset=ds,
        config=cfg,
        analyzer=analyzer,
        profile="all",
        mode="retrieval_only",
        label="baseline",
    )
    assert run1["profiles"] == ["realistic_post_sleep", "memory_only", "blind_spot_pending"]
    assert secret_key not in Path(run1["report_path"]).read_text(encoding="utf-8")

    # Verify realistic_post_sleep: r02 cross-session HIT_N1, r01 recall-short, absent clean TN!
    real_by_id = {r["case_id"]: r for r in run1["profile_results"]["realistic_post_sleep"]}
    assert real_by_id["r02_long_cross_sqlite"]["bucket"] == "recall-long"
    assert real_by_id["r02_long_cross_sqlite"]["outcome"] == "HIT_N1"
    assert real_by_id["r01_short_sqlite"]["bucket"] == "recall-short"
    assert real_by_id["a01_tea"]["outcome"] == "TN_CLEAN_ZERO_INJECT"
    assert real_by_id["a02_antarctica"]["outcome"] == "TN_CLEAN_ZERO_INJECT"
    assert run1["profile_summaries"]["realistic_post_sleep"]["composite_score"] == 100.0
    assert (
        run1["profile_summaries"]["realistic_post_sleep"]["buckets"]["absent"]["by_subtype"][
            "natural_absent"
        ]["zero_inject_rate"]
        == 1.0
    )

    # Verify memory_only evaluated BOTH recall cases in recall-long without violating max_history_tokens >= 1024
    mem_by_id = {r["case_id"]: r for r in run1["profile_results"]["memory_only"]}
    assert mem_by_id["r01_short_sqlite"]["bucket"] == "recall-long"
    assert mem_by_id["r01_short_sqlite"]["in_history_window"] is False

    # Verify blind_spot_pending caught cross-session r02 via events_fts with ZERO future leakage!
    bs_by_id = {r["case_id"]: r for r in run1["profile_results"]["blind_spot_pending"]}
    assert "r01_short_sqlite" not in bs_by_id  # short case excluded from recall-bs
    assert bs_by_id["r02_long_cross_sqlite"]["bucket"] == "recall-bs"
    assert bs_by_id["r02_long_cross_sqlite"]["outcome"] == "HIT_PENDING_FALLBACK"
    assert bs_by_id["a02_antarctica"]["outcome"] == "TN_CLEAN_ZERO_INJECT"

    # 4) Run retrieval_and_solver on BOTH realistic_post_sleep and blind_spot_pending + verify cp untouched!
    with ScriptedLLMHarness(
        [
            make_chat_response("Мы утвердили локальную базу данных SQLite в режиме WAL."),
            make_chat_response("Мы утвердили SQLite WAL для локального хранения."),
        ]
    ) as solver_h:
        run_solver = run_eval(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            profile="realistic_post_sleep",
            mode="retrieval_and_solver",
            solver_llm=solver_h.client,
            cases_filter=["r02_long_cross_sqlite"],
            label="solver-check",
        )
        assert run_solver["profile_results"]["realistic_post_sleep"][0]["solver"]["answer"].startswith(
            "Мы утвердили"
        )
        assert run_solver["profile_summaries"]["realistic_post_sleep"]["partial"] is True

        # Also test retrieval_and_solver on blind_spot_pending (proves append-only DELETE trigger respected!)
        run_solver_bs = run_eval(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            profile="blind_spot_pending",
            mode="retrieval_and_solver",
            solver_llm=solver_h.client,
            cases_filter=["r02_long_cross_sqlite"],
            label="solver-bs",
        )
        assert run_solver_bs["profile_results"]["blind_spot_pending"][0]["outcome"] == "HIT_PENDING_FALLBACK"

    # Original checkpoint file is 100% untouched byte-for-byte!
    assert hashlib.sha256(cp_r02.read_bytes()).hexdigest() == cp_sha_before

    # 5) Run second retrieval_only with overly strict tau_gate=0.99 to produce a regression, then CLI compare!
    cfg_strict = MemoryConfig(
        data_dir=tmp_path / "unused_profile",
        solver_llm=cfg.solver_llm,
        archivist_llm=cfg.archivist_llm,
        retrieval=RetrievalConfig(tau_gate=0.99),
    )
    run2 = run_eval(
        suite_dir=suite_dir,
        dataset=ds,
        config=cfg_strict,
        analyzer=analyzer,
        profile="realistic_post_sleep",
        mode="retrieval_only",
        checkpoint_fp=fp,
        label="база-строгий",
    )
    assert run2["label"] == "база-строгий"
    assert run2["run_id"].isascii()
    out_buf = io.StringIO()
    rc = run_cli(
        [
            "eval",
            "compare",
            "--suite",
            "synth",
            "--base",
            run1["run_id"],
            "--target",
            run2["run_id"],
            "--benchmarks-dir",
            str(bench_root),
            "--json",
        ],
        stdout=out_buf,
    )
    assert rc == 0
    cmp_rep = json.loads(out_buf.getvalue())
    prof_cmp = cmp_rep["profiles"]["realistic_post_sleep"]
    assert prof_cmp["regressed_count"] >= 1
    assert any(
        tr["case_id"] == "r02_long_cross_sqlite"
        and tr["direction"] == "regressed"
        and tr["base_outcome"] == "HIT_N1"
        and tr["target_outcome"] == "MISS_GATE_REJECTED"
        for tr in prof_cmp["transitions"]
    )

    # Verify compare_runs warns on dataset_version mismatch
    fake_v2 = dict(run2)
    fake_v2["dataset_version"] = "v2"
    diff_warn = compare_runs(run1, fake_v2)
    assert any("Dataset version" in w for w in diff_warn["warnings"])

    # Verify CLI accepts explicit --resume, --no-resume, and default resume=True
    parser = build_parser()
    assert parser.parse_args(["eval", "build-checkpoints", "--suite", "synth"]).resume is True
    assert parser.parse_args(["eval", "build-checkpoints", "--suite", "synth", "--resume"]).resume is True
    assert parser.parse_args(["eval", "build-checkpoints", "--suite", "synth", "--no-resume"]).resume is False


def test_build_checkpoints_continues_after_recovered_bisect(tmp_path: Path) -> None:
    """Recovered SleepPipeline bisect (parent failed, both halves committed) must NOT abort checkpoints."""
    suite_dir = tmp_path / "benchmarks" / "bisect_suite"
    (suite_dir / "sources").mkdir(parents=True)
    p1 = suite_dir / "sources" / "01.md"
    p1.write_text(
        "*User prompt: Используем локальный движок SQLite.*\n\n"
        "Response: Понял, SQLite.\n\n"
        "---\n\n"
        "*User prompt: Порт локального UI равен 8765.*\n\n"
        "Response: Зафиксировал 8765.\n\n"
        "---\n\n"
        "*User prompt: Напомни, какой локальный движок мы выбрали?*\n\n"
        "Response: Не помню.\n",
        encoding="utf-8",
    )
    sha1 = hashlib.sha256(p1.read_bytes()).hexdigest()
    ds_payload = {
        "schema_version": 1,
        "suite_id": "bisect_suite",
        "dataset_version": "v1",
        "sources": [{"id": "c1", "path": "sources/01.md", "sha256": sha1, "order": 1}],
        "cases": [
            {
                "case_id": "r01_bisect",
                "category": "recall",
                "title": "Проверка после успешного bisect",
                "source_id": "c1",
                "cut_msg_index": 4,
                "query_prompt": "Напомни, какой локальный движок мы выбрали?",
                "evidence_refs": [
                    {"source_id": "c1", "msg_index": 0, "role": "user", "quote": "локальный движок SQLite"}
                ],
                "required_facts": [["sqlite"]],
            }
        ],
    }
    (suite_dir / "dataset.json").write_text(
        json.dumps(ds_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    cfg = MemoryConfig(
        data_dir=tmp_path / "unused",
        sleep=SleepConfig(max_phase_retries=1, strict_batch_atomicity=True),
    )
    analyzer = RuEnTextAnalyzer()
    ds = load_dataset(suite_dir)

    def _bisect_archivist(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = (
            body.get("response_format", {})
            .get("json_schema", {})
            .get("name", "")
        )
        msgs_text = "\n".join(str(m.get("content", "")) for m in body.get("messages", []))
        if schema_name == "sleep_phase0_used_in_answer_v1":
            return make_chat_response(json.dumps({"turns": []}))
        if schema_name == "sleep_phase1_extract_v1":
            # Fail combined 2-turn batch (triggering bisect!), succeed on single-turn halves!
            if "SQLite" in msgs_text and "8765" in msgs_text:
                return make_chat_response(
                    json.dumps(
                        {
                            "add_nodes": [
                                {
                                    "draft_id": "d_bad",
                                    "node_type": "fact",
                                    "title": "Bad",
                                    "n1_full": "Bad quote triggers validation retry exhaustion.",
                                    "rationale": None,
                                    "epistemic_status": "confirmed",
                                    "cluster_id": None,
                                    "triggers": ["bad"],
                                    "sources": [{"event_id": 999999, "quote": "nonexistent"}],
                                    "propose_l0_reason": None,
                                }
                            ],
                            "update_nodes": [],
                            "supersede_nodes": [],
                            "reconsider_rejected": [],
                            "add_edges": [],
                            "deprecate_edges": [],
                            "archive_nodes": [],
                            "propose_l0_candidates": [],
                        }
                    )
                )
            return make_chat_response(
                json.dumps(
                    {
                        "add_nodes": [],
                        "update_nodes": [],
                        "supersede_nodes": [],
                        "reconsider_rejected": [],
                        "add_edges": [],
                        "deprecate_edges": [],
                        "archive_nodes": [],
                        "propose_l0_candidates": [],
                    }
                )
            )
        if schema_name == "sleep_phase2_resolve_v1":
            return make_chat_response(
                json.dumps({"merges": [], "distinct_marks": [], "keep_separate": []})
            )
        if schema_name == "sleep_phase3_compress_v1":
            return make_chat_response(json.dumps({"compressed_nodes": []}))
        raise AssertionError(f"Unexpected schema {schema_name!r}")

    with ScriptedLLMHarness([_bisect_archivist] * 20) as arch_h:
        rep = build_checkpoints(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            archivist_llm=arch_h.client,
            resume=False,
        )

    assert rep["complete"] is True
    assert rep["stopped_reason"] is None
    assert rep["cases_done"] == 1
    man = json.loads(
        (suite_dir / "checkpoints" / rep["fingerprint"] / "manifest.json").read_text(encoding="utf-8")
    )
    assert any(b["bisect_splits"] >= 2 and b["failed_runs"] >= 1 for b in man["batch_telemetry"])

    # Verify cooperative stop race inside SleepPipeline does NOT record a phantom 0-event batch
    stop_calls = {"n": 0}

    def _stop_inside_sleep() -> bool:
        stop_calls["n"] += 1
        # False on case-loop check (1) and _run_pending_batches check (2), True inside SleepPipeline (3+)
        return stop_calls["n"] >= 3

    with ScriptedLLMHarness([_bisect_archivist] * 5) as arch_h2:
        rep_stop = build_checkpoints(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            archivist_llm=arch_h2.client,
            resume=False,
            should_stop=_stop_inside_sleep,
        )
    assert rep_stop["complete"] is False
    assert rep_stop["stopped_reason"] == "stopped_by_user"
    assert rep_stop["batches_executed_this_call"] == 0
    assert rep_stop["batches_done"] == 0


def test_seq_mode_session_reuses_event_seq_per_session_and_guards_empty_session_id(
    tmp_path: Path,
) -> None:
    """MAJOR-1 regression: multiple cut points inside one source share 1 event_seq under seq_mode='session',
    while empty session_id never collapses across calls.
    """
    import sqlite3

    suite_dir = tmp_path / "benchmarks" / "sess_suite"
    (suite_dir / "sources").mkdir(parents=True)
    p1 = suite_dir / "sources" / "01.md"
    p2 = suite_dir / "sources" / "02.md"
    p1.write_text(
        "*User prompt: Утверждаем кэш на диске.*\n\n"
        "Response: Принял.\n\n"
        "---\n\n"
        "*User prompt: Срез один в первой сессии?*\n\n"
        "Response: Ответ один.\n\n"
        "---\n\n"
        "*User prompt: Срез два в первой сессии?*\n\n"
        "Response: Ответ два.\n",
        encoding="utf-8",
    )
    p2.write_text(
        "*User prompt: Срез в новой второй сессии?*\n\n"
        "Response: Ответ три.\n\n"
        "---\n\n"
        "*User prompt: Второй срез во второй сессии?*\n\n"
        "Response: Ответ четыре.\n",
        encoding="utf-8",
    )
    ds_payload = {
        "schema_version": 1,
        "suite_id": "sess_suite",
        "dataset_version": "v1",
        "sources": [
            {"id": "c1", "path": "sources/01.md", "sha256": hashlib.sha256(p1.read_bytes()).hexdigest(), "order": 1},
            {"id": "c2", "path": "sources/02.md", "sha256": hashlib.sha256(p2.read_bytes()).hexdigest(), "order": 2},
        ],
        "cases": [
            {
                "case_id": "a_c1_cut1",
                "category": "absent",
                "absent_subtype": "small_talk",
                "title": "Cut 1 in c1",
                "source_id": "c1",
                "cut_msg_index": 2,
                "query_prompt": "Срез один в первой сессии?",
            },
            {
                "case_id": "a_c1_cut2",
                "category": "absent",
                "absent_subtype": "small_talk",
                "title": "Cut 2 in c1",
                "source_id": "c1",
                "cut_msg_index": 4,
                "query_prompt": "Срез два в первой сессии?",
            },
            {
                "case_id": "a_c2_cut2",
                "category": "absent",
                "absent_subtype": "small_talk",
                "title": "Cut 2 in c2",
                "source_id": "c2",
                "cut_msg_index": 2,
                "query_prompt": "Второй срез во второй сессии?",
            },
        ],
    }
    (suite_dir / "dataset.json").write_text(
        json.dumps(ds_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    def _empty_archivist(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = body.get("response_format", {}).get("json_schema", {}).get("name", "")
        if schema_name == "sleep_phase0_used_in_answer_v1":
            return make_chat_response(json.dumps({"turns": []}))
        if schema_name == "sleep_phase1_extract_v1":
            return make_chat_response(
                json.dumps(
                    {
                        "add_nodes": [],
                        "update_nodes": [],
                        "supersede_nodes": [],
                        "reconsider_rejected": [],
                        "add_edges": [],
                        "deprecate_edges": [],
                        "archive_nodes": [],
                        "propose_l0_candidates": [],
                    }
                )
            )
        if schema_name == "sleep_phase2_resolve_v1":
            return make_chat_response(json.dumps({"merges": [], "distinct_marks": [], "keep_separate": []}))
        if schema_name == "sleep_phase3_compress_v1":
            return make_chat_response(json.dumps({"compressed_nodes": []}))
        raise AssertionError(f"Unexpected schema {schema_name!r}")

    cfg = MemoryConfig(data_dir=tmp_path / "unused")
    analyzer = RuEnTextAnalyzer()
    ds = load_dataset(suite_dir)
    with ScriptedLLMHarness([_empty_archivist] * 20) as arch_h:
        # Build 1st case, then resume to verify reuse persists across resume too
        r1 = build_checkpoints(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            archivist_llm=arch_h.client,
            seq_mode="session",
            limit_cases=1,
            resume=False,
        )
        assert r1["cases_done"] == 1
        r2 = build_checkpoints(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            archivist_llm=arch_h.client,
            seq_mode="session",
            resume=True,
        )
        assert r2["complete"] is True

    fp_dir = suite_dir / "checkpoints" / r2["fingerprint"]
    # Inside cp_a_c1_cut2.db: ALL events of eval_src:c1 share event_seq == 1 (not 2!)
    with sqlite3.connect(fp_dir / "cp_a_c1_cut2.db") as conn:
        c1_seqs = {
            r[0]
            for r in conn.execute(
                "SELECT event_seq FROM events WHERE session_id = 'eval_src:c1' AND sleep_status != 'skipped'"
            ).fetchall()
        }
        kv_seq = int(conn.execute("SELECT value FROM kv_state WHERE key = 'event_seq'").fetchone()[0])
    assert c1_seqs == {1}
    assert kv_seq == 1

    # Inside cp_a_c2_cut2.db: eval_src:c1 -> {1}, eval_src:c2 -> {2}, kv_state.event_seq == 2!
    with sqlite3.connect(fp_dir / "cp_a_c2_cut2.db") as conn:
        c1_seqs_2 = {
            r[0]
            for r in conn.execute(
                "SELECT event_seq FROM events WHERE session_id = 'eval_src:c1' AND sleep_status != 'skipped'"
            ).fetchall()
        }
        c2_seqs_2 = {
            r[0]
            for r in conn.execute(
                "SELECT event_seq FROM events WHERE session_id = 'eval_src:c2' AND sleep_status != 'skipped'"
            ).fetchall()
        }
        kv_seq_2 = int(conn.execute("SELECT value FROM kv_state WHERE key = 'event_seq'").fetchone()[0])
    assert c1_seqs_2 == {1}
    assert c2_seqs_2 == {2}
    assert kv_seq_2 == 2

    # Empty session_id guard: two calls with session_id='' must NOT collapse into 1 tick!
    with SQLiteStore(tmp_path / "anon_db", analyzer=analyzer) as anon_store:
        res_a = anon_store.import_events_batch_atomic(
            sessions=[{"session_id": "", "source": "eval_replay"}],
            turns_with_events=[
                [{"session_id": "", "role": "user", "content": "one", "source": "eval_replay", "sleep_status": "pending", "external_id": "anon:1"}]
            ],
            seq_mode="session",
            reuse_session_seq=True,
        )
        res_b = anon_store.import_events_batch_atomic(
            sessions=[{"session_id": "", "source": "eval_replay"}],
            turns_with_events=[
                [{"session_id": "", "role": "user", "content": "two", "source": "eval_replay", "sleep_status": "pending", "external_id": "anon:2"}]
            ],
            seq_mode="session",
            reuse_session_seq=True,
        )
        assert res_a["ticks_added"] == 1 and res_a["final_event_seq"] == 1
        assert res_b["ticks_added"] == 1 and res_b["final_event_seq"] == 2


def test_eval_cases_filter_rejects_empty_or_whitespace_separators(tmp_path: Path) -> None:
    """MINOR-1 regression: `--cases ""` or `--cases " , "` must raise ValidationError, never run all cases."""
    bench_root = tmp_path / "benchmarks"
    suite_dir = bench_root / "cases_suite"
    (suite_dir / "sources").mkdir(parents=True)
    p1 = suite_dir / "sources" / "01.md"
    p1.write_text("*User prompt: Привет.*\n\nResponse: Привет!\n", encoding="utf-8")
    ds_payload = {
        "schema_version": 1,
        "suite_id": "cases_suite",
        "dataset_version": "v1",
        "sources": [{"id": "c1", "path": "sources/01.md", "sha256": hashlib.sha256(p1.read_bytes()).hexdigest(), "order": 1}],
        "cases": [
            {
                "case_id": "a01_hi",
                "category": "absent",
                "absent_subtype": "small_talk",
                "title": "Hi",
                "source_id": "c1",
                "cut_msg_index": 0,
                "query_prompt": "Привет.",
            }
        ],
    }
    (suite_dir / "dataset.json").write_text(
        json.dumps(ds_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    cfg = MemoryConfig(data_dir=tmp_path / "unused")
    analyzer = RuEnTextAnalyzer()
    ds = load_dataset(suite_dir)

    with pytest.raises(ValidationError, match="at least one case_id"):
        run_eval(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            profile="blind_spot_pending",
            mode="retrieval_only",
            cases_filter=[],
        )
    with pytest.raises(ValidationError, match="at least one case_id"):
        run_eval(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            profile="blind_spot_pending",
            mode="retrieval_only",
            cases_filter=[" ", ""],
        )

    for bad_arg in ("", " , ", "   "):
        err_buf = io.StringIO()
        out_buf = io.StringIO()
        rc = run_cli(
            [
                "eval",
                "run",
                "--suite",
                "cases_suite",
                "--profile",
                "blind_spot_pending",
                "--cases",
                bad_arg,
                "--benchmarks-dir",
                str(bench_root),
            ],
            stdout=out_buf,
            stderr=err_buf,
        )
        assert rc != 0
        assert "at least one case_id" in err_buf.getvalue()


def test_eval_save_to_runs_false_and_1d_sweep_isolated_in_sweeps(tmp_path: Path) -> None:
    """A5: save_to_runs=False leaves runs/ untouched; run_1d_sweep saves strictly under sweeps/."""
    from ai_memory.eval.sweep import list_sweeps, load_sweep, run_1d_sweep

    bench_root = tmp_path / "benchmarks"
    suite_dir = bench_root / "sweep_suite"
    (suite_dir / "sources").mkdir(parents=True)
    p1 = suite_dir / "sources" / "01.md"
    p1.write_text(
        "*User prompt: Мы выбрали кодовое имя Гиперион-42.*\n\n"
        "Response: Зафиксировал Гиперион-42.\n\n"
        "*User prompt: Напомни кодовое имя Гиперион.*\n\n"
        "Response: Гиперион-42.\n\n"
        "*User prompt: Привет, как дела?*\n\n"
        "Response: Всё хорошо!\n",
        encoding="utf-8",
    )
    ds_payload = {
        "schema_version": 1,
        "suite_id": "sweep_suite",
        "dataset_version": "v1",
        "sources": [
            {
                "id": "c1",
                "path": "sources/01.md",
                "sha256": hashlib.sha256(p1.read_bytes()).hexdigest(),
                "order": 1,
            }
        ],
        "cases": [
            {
                "case_id": "r01_hyp",
                "category": "recall",
                "title": "Hyp",
                "source_id": "c1",
                "cut_msg_index": 2,
                "query_prompt": "Напомни кодовое имя Гиперион.",
                "evidence_refs": [
                    {
                        "source_id": "c1",
                        "msg_index": 0,
                        "role": "user",
                        "quote": "Гиперион-42",
                    }
                ],
                "required_facts": [["Гиперион-42", "Гиперион"]],
            },
            {
                "case_id": "a01_hi",
                "category": "absent",
                "absent_subtype": "small_talk",
                "title": "Hi",
                "source_id": "c1",
                "cut_msg_index": 4,
                "query_prompt": "Привет, как дела?",
            },
        ],
    }
    (suite_dir / "dataset.json").write_text(
        json.dumps(ds_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    cfg = MemoryConfig(data_dir=tmp_path / "unused")
    analyzer = RuEnTextAnalyzer()
    ds = load_dataset(suite_dir)

    # 1) save_to_runs=False does NOT create runs/ files
    mem_rep = run_eval(
        suite_dir=suite_dir,
        dataset=ds,
        config=cfg,
        analyzer=analyzer,
        profile="blind_spot_pending",
        mode="retrieval_only",
        save_to_runs=False,
    )
    assert mem_rep["report_path"] is None
    assert not (suite_dir / "runs").exists()

    # 2) run_1d_sweep saves strictly into sweeps/ and leaves runs/ untouched
    sw = run_1d_sweep(
        suite_dir=suite_dir,
        dataset=ds,
        config=cfg,
        analyzer=analyzer,
        param_name="tau_pending",
        values=[0.40, 0.55],
        profile="blind_spot_pending",
        label="test-tau-pending",
        save_to_sweeps=True,
    )
    assert sw["param_name"] == "tau_pending"
    assert len(sw["points"]) == 2
    assert sw["sweep_path"] is not None
    assert Path(sw["sweep_path"]).parent == suite_dir / "sweeps"
    assert not (suite_dir / "runs").exists()

    listed = list_sweeps(suite_dir)
    assert len(listed) == 1
    assert listed[0]["sweep_id"] == sw["sweep_id"]
    loaded = load_sweep(suite_dir, sw["sweep_id"])
    assert loaded["values"] == [0.4, 0.55]

    # 3) Validation guards
    with pytest.raises(ValidationError):
        run_1d_sweep(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            param_name="unknown_param",
            values=[0.5],
        )
    with pytest.raises(ValidationError):
        run_1d_sweep(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            param_name="tau_gate",
            values=[True],  # type: ignore[list-item]
        )
    with pytest.raises(ValidationError):
        load_sweep(suite_dir, "../escape")

    # 4) MINOR-2 regression: out-of-range value fails upfront BEFORE executing step 1
    from ai_memory.errors import ConfigError

    progress_calls: list[dict[str, Any]] = []
    with pytest.raises(ConfigError):
        run_1d_sweep(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            param_name="tau_gate",
            values=[0.45, 9.99],
            profile="blind_spot_pending",
            save_to_sweeps=False,
            progress_callback=progress_calls.append,
        )
    assert progress_calls == []


def test_scoring_tail_cutoff_pruned_node_classified_as_wave_too_weak() -> None:
    """MINOR-3 regression: an activated node pruned by tail_cutoff_ratio (rank_score < beacon_rel_floor)
    must be attributed to MISS_WAVE_TOO_WEAK, NOT MISS_BUDGET_DROPPED.
    """
    from ai_memory.core.retrieval import ActivatedNode, ActivationResult

    analyzer = RuEnTextAnalyzer()
    proj_cfg = ProjectionConfig(tail_cutoff_ratio=0.60, beacon_min_score=0.05)
    n_top = _make_node("n_top", title="Топ", n1_full="Главный узел.")
    n_weak = _make_node("n_weak", title="Слабый", n1_full="SQLite WAL.")
    base_case = EvalCase(
        case_id="c_tail",
        category="recall",
        title="SQLite WAL",
        source_id="c2",
        cut_msg_index=5,
        query_prompt="Какой режим SQLite?",
        evidence_refs=(EvidenceRef("c1", 0, "user", "SQLite WAL"),),
        required_facts=(("sqlite",), ("wal",)),
    )
    dist_long = CaseDistanceInfo("c1", 0, False, 100, 90_000, ())
    # beacon_rel_floor = (0.60 * 0.20) * 1.0 = 0.12
    # n_weak has base_score=0.08 (>= beacon_min_score=0.05) but rank_score=0.08 < 0.12 -> pruned by tail_cutoff
    act_pruned = ActivationResult(
        seed_ids=("n_top",),
        activated={
            "n_top": ActivatedNode(n_top, hop=0, base_score=1.0, freshness_mult=1.0, rank_score=1.0, seed_count=1),
            "n_weak": ActivatedNode(n_weak, hop=2, base_score=0.08, freshness_mult=1.0, rank_score=0.08, seed_count=1),
        },
        nodes_by_id={"n_top": n_top, "n_weak": n_weak},
        edges=(),
    )
    res_pruned = evaluate_case_result(
        case=base_case,
        bucket="recall-long",
        distance_info=dist_long,
        analyzer=analyzer,
        projection_cfg=proj_cfg,
        gold_evidence_event_ids={10},
        all_nodes_by_id={"n_top": n_top, "n_weak": n_weak},
        all_edges=(),
        node_source_event_ids={"n_weak": {10}},
        l0_nodes=(),
        gate_passed=True,
        gate_score=0.90,
        candidate_hits=(),
        activation=act_pruned,
        projection=ProjectionResult("xml", ("n_top",), (), (), ("n_top",), 20),
        pending_fallback_event_ids=(),
        pending_fallback_xml="",
        in_history_window=False,
    )
    assert res_pruned["outcome"] == "MISS_WAVE_TOO_WEAK"

    # By contrast, rank_score=0.20 >= 0.12 (would survive tail_cutoff, dropped only by budget/cap) -> MISS_BUDGET_DROPPED
    act_budget = ActivationResult(
        seed_ids=("n_top",),
        activated={
            "n_top": ActivatedNode(n_top, hop=0, base_score=1.0, freshness_mult=1.0, rank_score=1.0, seed_count=1),
            "n_weak": ActivatedNode(n_weak, hop=2, base_score=0.20, freshness_mult=1.0, rank_score=0.20, seed_count=1),
        },
        nodes_by_id={"n_top": n_top, "n_weak": n_weak},
        edges=(),
    )
    res_budget = evaluate_case_result(
        case=base_case,
        bucket="recall-long",
        distance_info=dist_long,
        analyzer=analyzer,
        projection_cfg=proj_cfg,
        gold_evidence_event_ids={10},
        all_nodes_by_id={"n_top": n_top, "n_weak": n_weak},
        all_edges=(),
        node_source_event_ids={"n_weak": {10}},
        l0_nodes=(),
        gate_passed=True,
        gate_score=0.90,
        candidate_hits=(),
        activation=act_budget,
        projection=ProjectionResult("xml", ("n_top",), (), (), ("n_top",), 20),
        pending_fallback_event_ids=(),
        pending_fallback_xml="",
        in_history_window=False,
    )
    assert res_budget["outcome"] == "MISS_BUDGET_DROPPED"


def test_step2_minor_fixes_anonymous_seq_runner_validation_and_stop_before_maintenance_forgetting(
    tmp_path: Path,
) -> None:
    """Step 2 (3 Step-3a MINORs):
    1) sqlite_store: anonymous_seq keeps interleaved empty-session events on their own tick;
    2) runner.run_eval: validates seq_mode and forgetting_interval_turns (>=1, not bool);
    3) checkpoints: should_stop() checked before maintenance forgetting at 0 pending.
    """
    analyzer = RuEnTextAnalyzer()

    # 1) Interleaved empty -> named -> empty session events in one call under reuse_session_seq=True
    with SQLiteStore(tmp_path / "anon_interleaved", analyzer=analyzer) as store:
        res = store.import_events_batch_atomic(
            sessions=[
                {"session_id": "", "source": "eval_replay"},
                {"session_id": "named_s1", "source": "eval_replay"},
            ],
            turns_with_events=[
                [{"session_id": "", "role": "user", "content": "anon first", "source": "eval_replay", "sleep_status": "pending", "external_id": "i:1"}],
                [{"session_id": "named_s1", "role": "user", "content": "named mid", "source": "eval_replay", "sleep_status": "pending", "external_id": "i:2"}],
                [{"session_id": "", "role": "user", "content": "anon second", "source": "eval_replay", "sleep_status": "pending", "external_id": "i:3"}],
            ],
            seq_mode="session",
            reuse_session_seq=True,
        )
        assert res["ticks_added"] == 2
        rows = store.conn.execute(
            "SELECT external_id, event_seq FROM events ORDER BY id ASC"
        ).fetchall()
        seqs = {str(r["external_id"]): int(r["event_seq"]) for r in rows}
        # Second anonymous event MUST stay on tick 1 (not steal named_s1's tick 2!)
        assert seqs == {"i:1": 1, "i:2": 2, "i:3": 1}

    # 2) run_eval validates seq_mode and forgetting_interval_turns upfront
    suite_dir = tmp_path / "benchmarks" / "val_suite"
    (suite_dir / "sources").mkdir(parents=True)
    p1 = suite_dir / "sources" / "01.md"
    p1.write_text(
        "*User prompt: Утверждаем правило один.*\n\n"
        "Response: Принял.\n\n"
        "*User prompt: Привет, как дела?*\n\n"
        "Response: Отлично.\n",
        encoding="utf-8",
    )
    ds_payload = {
        "schema_version": 1,
        "suite_id": "val_suite",
        "dataset_version": "v1",
        "sources": [
            {
                "id": "c1",
                "path": "sources/01.md",
                "sha256": hashlib.sha256(p1.read_bytes()).hexdigest(),
                "order": 1,
            }
        ],
        "cases": [
            {
                "case_id": "a01_hi",
                "category": "absent",
                "absent_subtype": "small_talk",
                "title": "Hi",
                "source_id": "c1",
                "cut_msg_index": 2,
                "query_prompt": "Привет, как дела?",
            }
        ],
    }
    (suite_dir / "dataset.json").write_text(
        json.dumps(ds_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ds = load_dataset(suite_dir)
    cfg = MemoryConfig(data_dir=tmp_path / "unused")

    with pytest.raises(ValidationError, match="seq_mode"):
        run_eval(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            profile="blind_spot_pending",
            seq_mode="invalid_mode",
            save_to_runs=False,
        )
    for bad_fit in (0, -5, True):
        with pytest.raises(ValidationError, match="forgetting_interval_turns"):
            run_eval(
                suite_dir=suite_dir,
                dataset=ds,
                config=cfg,
                analyzer=analyzer,
                profile="blind_spot_pending",
                forgetting_interval_turns=bad_fit,  # type: ignore[arg-type]
                save_to_runs=False,
            )

    # 3) checkpoints: should_stop() checked BEFORE maintenance forgetting when 0 pending remain
    def _empty_archivist(body: dict[str, Any]) -> dict[str, Any]:
        schema_name = body.get("response_format", {}).get("json_schema", {}).get("name", "")
        if schema_name == "sleep_phase0_used_in_answer_v1":
            return make_chat_response(json.dumps({"turns": []}))
        if schema_name == "sleep_phase1_extract_v1":
            return make_chat_response(
                json.dumps(
                    {
                        "add_nodes": [],
                        "update_nodes": [],
                        "supersede_nodes": [],
                        "reconsider_rejected": [],
                        "add_edges": [],
                        "deprecate_edges": [],
                        "archive_nodes": [],
                        "propose_l0_candidates": [],
                    }
                )
            )
        if schema_name == "sleep_phase2_resolve_v1":
            return make_chat_response(json.dumps({"merges": [], "distinct_marks": [], "keep_separate": []}))
        return make_chat_response(json.dumps({"compressed_nodes": []}))

    with ScriptedLLMHarness([_empty_archivist] * 10) as arch_h:
        # First pass: complete 1 batch (drained pending) with limit_batches=1, then force forgetting_due=True
        rep1 = build_checkpoints(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            archivist_llm=arch_h.client,
            forgetting_interval_turns=100,
            limit_batches=1,
            resume=False,
        )
        fp_dir = suite_dir / "checkpoints" / rep1["fingerprint"]
        man_path = fp_dir / "manifest.json"
        man = json.loads(man_path.read_text(encoding="utf-8"))
        # Simulate resume state: 0 pending events left in _work/memory.db, forgetting_due=True, case not snapshotted
        man["complete"] = False
        man["completed_cases"] = []
        man["forgetting_due"] = True
        man_path.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
        (fp_dir / "cp_a01_hi.db").unlink(missing_ok=True)

        calls = {"n": 0}

        def _stop_at_maintenance() -> bool:
            calls["n"] += 1
            # Call 1: case-loop check (False); Call 2: right before maintenance forgetting (True!)
            return calls["n"] >= 2

        rep_stopped = build_checkpoints(
            suite_dir=suite_dir,
            dataset=ds,
            config=cfg,
            analyzer=analyzer,
            archivist_llm=arch_h.client,
            forgetting_interval_turns=100,
            resume=True,
            should_stop=_stop_at_maintenance,
        )

    assert rep_stopped["complete"] is False
    assert rep_stopped["stopped_reason"] == "stopped_by_user"
    man_after = json.loads(man_path.read_text(encoding="utf-8"))
    # Maintenance forgetting did NOT run, so forgetting_due stayed True!
    assert man_after["forgetting_due"] is True


def test_step41_honest_solver_expand_scoring_and_legacy_enrichment(
    tmp_path: Path,
) -> None:
    """Verify honest post-expand_node & answer scoring, solver_summary deltas, and legacy enrichment."""
    from ai_memory.core.models import Node
    from ai_memory.core.retrieval import ProjectionResult
    from ai_memory.eval.dataset import CaseDistanceInfo, EvalCase, EvalDataset
    from ai_memory.eval.scoring import (
        aggregate_profile_summary,
        enrich_legacy_solver_run,
        evaluate_case_result,
    )
    from ai_memory.storage.sqlite_store import SQLiteStore

    analyzer = RuEnTextAnalyzer()
    proj_cfg = ProjectionConfig()
    dist = CaseDistanceInfo(
        nearest_evidence_source_id="s1",
        nearest_evidence_msg_index=1,
        same_session=False,
        distance_turns=25,
        distance_tokens=12000,
        evidence_quotes=(),
    )

    n_target = Node(
        node_id="n_target",
        node_type="decision",
        title="Архитектура движка кэширования",
        beacon="Движок кэширования",
        n2_summary="Выбран локальный движок кэширования.",
        n1_full="Утверждён локальный движок CacheCore на SQLite с режимом WAL и сжатием LZ4.",
        compression_profile="default_k3",
        rationale="Полностью локально в SQLite без сервера.",
        trust_tier="U",
        epistemic_status="confirmed",
        status="active",
        merged_into_node_id=None,
        l0_status="none",
        l0_candidate_reason=None,
        l0_pinned_event_id=None,
        is_eviction_protected=False,
        cluster_id="cachecore",
        activation_count=2,
        decay_score=0.0,
        created_event_seq=10,
        last_activated_event_seq=12,
        sleep_cycles_survived=1,
        created_at="2026-12-28T00:00:00Z",
        updated_at="2026-12-28T00:00:00Z",
    )

    c_recall = EvalCase(
        case_id="r_exp",
        category="recall",
        title="CacheCore локальный движок",
        source_id="s1",
        cut_msg_index=10,
        query_prompt="На чём делаем движок кэширования?",
        evidence_refs=(),
        required_facts=(("cachecore",), ("sqlite", "wal"), ("lz4", "сжатие")),
    )
    c_absent_hn = EvalCase(
        case_id="a_hn",
        category="absent",
        absent_subtype="hard_negative",
        title="Ложный конфликт по бренду",
        source_id="s1",
        cut_msg_index=12,
        query_prompt="Какую подписку на облако мы оформляли вчера?",
        evidence_refs=(),
        required_facts=(),
    )

    # Beacon-only delivery before expand_node; Solver calls expand_node("n_target") and answers all facts!
    proj_beacon = ProjectionResult(
        xml="<recalled_memory><beacons>[n_target] Движок кэширования</beacons></recalled_memory>",
        n1_ids=(),
        n2_ids=(),
        beacon_ids=("n_target",),
        shown_n1_n2_ids=(),
        tokens_used=24,
    )
    res_pos = evaluate_case_result(
        case=c_recall,
        bucket="recall-long",
        distance_info=dist,
        analyzer=analyzer,
        projection_cfg=proj_cfg,
        gold_evidence_event_ids={1},
        all_nodes_by_id={"n_target": n_target},
        all_edges=(),
        node_source_event_ids={"n_target": {1}},
        l0_nodes=(),
        gate_passed=True,
        gate_score=0.72,
        candidate_hits=(),
        activation=None,
        projection=proj_beacon,
        pending_fallback_event_ids=(),
        pending_fallback_xml="",
        in_history_window=False,
        solver_answer="Мы утвердили CacheCore на базе SQLite в режиме WAL со сжатием LZ4.",
        solver_expanded_node_ids=("n_target",),
    )

    assert res_pos["outcome"] == "HIT_BEACON_EXPANDABLE"
    assert res_pos["pass_prompt"] is False
    assert res_pos["fact_coverage_direct"] == 0.0
    s_pos = res_pos["solver"]
    assert s_pos["fact_coverage_after_expand"] == 1.0
    assert s_pos["fact_matches_after_expand"] == [True, True, True]
    assert s_pos["pass_after_expand"] is True
    assert s_pos["answer_fact_coverage"] == 1.0
    assert s_pos["answer_passed"] is True
    assert s_pos["rescued_by_expand"] is True
    assert s_pos["delivery_score_after_expand"] == 1.0

    # Absent hard_negative: retriever injects false N1, but Solver honestly refuses!
    proj_fp = ProjectionResult(
        xml="<recalled_memory><n1>Шум</n1></recalled_memory>",
        n1_ids=("n_target",),
        n2_ids=(),
        beacon_ids=(),
        shown_n1_n2_ids=("n_target",),
        tokens_used=250,
    )
    res_abs = evaluate_case_result(
        case=c_absent_hn,
        bucket="absent",
        distance_info=dist,
        analyzer=analyzer,
        projection_cfg=proj_cfg,
        gold_evidence_event_ids=set(),
        all_nodes_by_id={"n_target": n_target},
        all_edges=(),
        node_source_event_ids={},
        l0_nodes=(),
        gate_passed=True,
        gate_score=0.65,
        candidate_hits=(),
        activation=None,
        projection=proj_fp,
        pending_fallback_event_ids=(),
        pending_fallback_xml="",
        in_history_window=False,
        solver_answer="В памяти нет записей об оформлении облачной подписки вчера.",
        solver_expanded_node_ids=(),
    )
    assert res_abs["outcome"] == "FP_FALSE_INJECT"
    assert res_abs["solver"]["refusal_detected"] is True
    assert res_abs["solver"]["heuristic_flags"] == []

    summary = aggregate_profile_summary(
        profile="memory_only",
        case_results=[res_pos, res_abs],
    )
    ss = summary["solver_summary"]
    assert ss["total_expand_calls"] == 1
    assert ss["rescued_by_expand_count"] == 1
    assert ss["pass_after_expand_rate"] == 1.0
    assert ss["answer_pass_rate"] == 1.0
    assert ss["absent_honest_refusal_rate"] == 1.0
    assert ss["absent_effective_clean_rate"] == 1.0
    assert ss["composite_after_expand"] > summary["composite_score"]
    assert ss["composite_with_solver"] > ss["composite_after_expand"]
    assert [m["id"] for m in ss["module_deltas"]] == ["expand_node", "solver_answer"]

    # Legacy run enrichment (without solver_summary or post-expand fields) + checkpoint read-only lookup
    suite_dir = tmp_path / "legacy_suite"
    fp = "deadbeef1234"
    cp_dir = suite_dir / "checkpoints" / fp
    cp_dir.mkdir(parents=True)
    with SQLiteStore(cp_dir, analyzer=analyzer) as st:
        st.init_profile_metadata()
        st.conn.execute(
            """
            INSERT INTO nodes (
                node_id, node_type, title, beacon, n2_summary, n1_full,
                compression_profile, rationale, trust_tier, epistemic_status,
                status, l0_status, created_event_seq, last_activated_event_seq,
                sleep_cycles_survived, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                n_target.node_id, n_target.node_type, n_target.title, n_target.beacon,
                n_target.n2_summary, n_target.n1_full, n_target.compression_profile,
                n_target.rationale, n_target.trust_tier, n_target.epistemic_status,
                n_target.status, n_target.l0_status, n_target.created_event_seq,
                n_target.last_activated_event_seq, n_target.sleep_cycles_survived,
                n_target.created_at, n_target.updated_at,
            ),
        )
        st.conn.commit()
    (cp_dir / "memory.db").rename(cp_dir / "cp_r_exp.db")

    legacy_run = {
        "mode": "retrieval_and_solver",
        "cancelled": False,
        "checkpoint_fingerprint": fp,
        "profile_summaries": {
            "memory_only": {
                "profile": "memory_only",
                "cases_evaluated": 2,
                "composite_score": summary["composite_score"],
                "partial": False,
                "l0_candidates_total": 0,
                "buckets": summary["buckets"],
                "outcome_counts": summary["outcome_counts"],
                "failure_counts": summary["failure_counts"],
            }
        },
        "profile_results": {
            "memory_only": [
                {
                    **{k: v for k, v in res_pos.items() if k != "solver"},
                    "required_facts": [list(g) for g in c_recall.required_facts],
                    "trace": {"recalled_memory_xml": proj_beacon.xml, "pending_fallback_xml": ""},
                    "solver": {
                        "answer": s_pos["answer"],
                        "expanded_node_ids": ["n_target"],
                        "deterministic_outcome": None,
                        "heuristic_flags": [],
                    },
                },
                {
                    **{k: v for k, v in res_abs.items() if k != "solver"},
                    "required_facts": [],
                    "trace": {"recalled_memory_xml": proj_fp.xml, "pending_fallback_xml": ""},
                    "solver": {
                        "answer": res_abs["solver"]["answer"],
                        "expanded_node_ids": [],
                        "deterministic_outcome": None,
                        "heuristic_flags": [],
                    },
                },
            ]
        },
    }
    enriched = enrich_legacy_solver_run(legacy_run, None, analyzer, suite_dir=suite_dir)
    # Original legacy dict must NOT be mutated
    assert "solver_summary" not in legacy_run["profile_summaries"]["memory_only"]
    enr_ss = enriched["profile_summaries"]["memory_only"]["solver_summary"]
    assert enr_ss["rescued_by_expand_count"] == 1
    assert enr_ss["pass_after_expand_rate"] == 1.0
    assert enr_ss["answer_pass_rate"] == 1.0
    assert enr_ss["absent_honest_refusal_rate"] == 1.0
    assert enr_ss["composite_after_expand"] == ss["composite_after_expand"]

    # Regressions: cancelled=True clears all composite values/deltas; wrong_id expand != rescued; None fields don't crash
    cancelled_sum = aggregate_profile_summary(
        profile="memory_only",
        case_results=[res_pos, res_abs],
        cancelled=True,
    )
    assert cancelled_sum["partial"] is True
    assert cancelled_sum["composite_score"] is None
    c_ss = cancelled_sum["solver_summary"]
    assert c_ss["composite_after_expand"] is None
    assert c_ss["composite_with_solver"] is None
    assert c_ss["deltas"]["composite_expand"] is None
    assert c_ss["deltas"]["composite_solver"] is None
    for md in c_ss["module_deltas"]:
        assert md["composite_value"] is None
        assert md["composite_delta"] is None

    res_wrong_expand = evaluate_case_result(
        case=c_recall,
        bucket="recall-long",
        distance_info=dist,
        analyzer=analyzer,
        projection_cfg=proj_cfg,
        gold_evidence_event_ids={1},
        all_nodes_by_id={"n_target": n_target},
        all_edges=(),
        node_source_event_ids={"n_target": {1}},
        l0_nodes=(),
        gate_passed=True,
        gate_score=0.72,
        candidate_hits=(),
        activation=None,
        projection=proj_beacon,
        pending_fallback_event_ids=(),
        pending_fallback_xml="",
        in_history_window=False,
        solver_answer="Мы утвердили CacheCore на базе SQLite в режиме WAL со сжатием LZ4.",
        solver_expanded_node_ids=("n_nonexistent_wrong_id",),
    )
    assert res_wrong_expand["solver"]["rescued_by_expand"] is False

    # Partially migrated legacy run with explicit None values + cancelled=True must not raise TypeError
    null_legacy = json.loads(json.dumps(legacy_run))
    null_legacy["cancelled"] = True
    null_legacy["profile_results"]["memory_only"][0]["solver"]["fact_coverage_after_expand"] = None
    null_legacy["profile_results"]["memory_only"][0]["solver"]["answer_fact_coverage"] = None
    null_legacy["profile_results"]["memory_only"][1]["solver"]["refusal_detected"] = None
    null_legacy["profile_results"]["memory_only"][1]["solver"]["rescued_by_expand"] = None
    enr_null = enrich_legacy_solver_run(null_legacy, None, analyzer, suite_dir=suite_dir)
    assert enr_null["profile_summaries"]["memory_only"]["composite_score"] is None
    assert enr_null["profile_summaries"]["memory_only"]["solver_summary"]["deltas"]["composite_solver"] is None
    assert enr_null["profile_results"]["memory_only"][1]["solver"]["refusal_detected"] is True
    assert enr_null["profile_results"]["memory_only"][1]["solver"]["rescued_by_expand"] is False

    # Regression (Iter 3 MAJOR-1): unexpanded beacon in recalled_memory_xml must NOT count when
    # Solver expanded a different unrelated node that lacks the required facts!
    import sqlite3 as _sq
    _c = _sq.connect(str(cp_dir / "cp_r_exp.db"))
    try:
        _c.execute(
            """
            INSERT INTO nodes (
                node_id, node_type, title, beacon, n2_summary, n1_full,
                compression_profile, rationale, trust_tier, epistemic_status,
                status, l0_status, created_event_seq, last_activated_event_seq,
                sleep_cycles_survived, created_at, updated_at
            ) VALUES ('n_unrelated', 'fact', 'Погода', 'Погода', 'Светит солнце.',
                      'Сегодня на улице хорошая солнечная погода.', 'default_k3', NULL,
                      'U', 'confirmed', 'active', 'none', 1, 1, 1,
                      '2026-12-28T00:00:00Z', '2026-12-28T00:00:00Z')
            """
        )
        _c.commit()
    finally:
        _c.close()

    beacon_leak_legacy = json.loads(json.dumps(legacy_run))
    beacon_leak_legacy["profile_results"]["memory_only"][0]["trace"]["recalled_memory_xml"] = (
        "[Beacons]\n[n_target] CacheCore sqlite wal lz4 сжатие"
    )
    beacon_leak_legacy["profile_results"]["memory_only"][0]["solver"]["expanded_node_ids"] = [
        "n_unrelated"
    ]
    enr_no_leak = enrich_legacy_solver_run(
        beacon_leak_legacy, None, analyzer, suite_dir=suite_dir
    )
    s_no_leak = enr_no_leak["profile_results"]["memory_only"][0]["solver"]
    assert s_no_leak["fact_coverage_after_expand"] == 0.0
    assert s_no_leak["rescued_by_expand"] is False
    assert s_no_leak["pass_after_expand"] is False


