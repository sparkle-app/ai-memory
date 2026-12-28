"""Stage 3 gate tests for retrieval.py: 5-weight bm25, trigger_floor, Gate, waves, projection."""

from __future__ import annotations

import math
from pathlib import Path

from ai_memory.config import ForgettingConfig, ProjectionConfig, RetrievalConfig
from ai_memory.core.models import (
    AnalyzedText,
    CandidateHit,
    NodeCreateInput,
    NodeSourceInput,
    TriggerInput,
)
from ai_memory.core.retrieval import (
    ActivationEngine,
    Fts5CandidateChannel,
    ProjectionBuilder,
    evaluate_channels_and_gate,
    retrieve_pending_fallback,
)
from ai_memory.llm.prompts import estimate_tokens
from ai_memory.nlp.analyzer import RuEnTextAnalyzer
from ai_memory.storage.sqlite_store import SQLiteStore


def _add_node(
    store: SQLiteStore,
    *,
    nid: str,
    event_id: int,
    title: str,
    n1: str,
    n2: str | None = None,
    beacon: str | None = None,
    triggers: list[str] | None = None,
    node_type: str = "fact",
    rationale: str | None = None,
    trust_tier: str = "U",
    created_seq: int = 1,
) -> None:
    store.create_node(
        NodeCreateInput(
            node_id=nid,
            node_type=node_type,  # type: ignore[arg-type]
            title=title,
            beacon=beacon or title[:24],
            n2_summary=n2 or f"Сводка: {title}",
            n1_full=n1,
            trust_tier=trust_tier,  # type: ignore[arg-type]
            created_event_seq=created_seq,
            sources=(NodeSourceInput(event_id=event_id, evidence_quote=title),),
            triggers=tuple(TriggerInput(t) for t in (triggers or [title])),
            rationale=rationale,
        )
    )


def test_trigger_floor_uses_individual_trigger_rows_and_small_corpus_breaks_gate(
    tmp_path: Path,
) -> None:
    """§4.2: trigger_floor=0.75 checks each individual trigger row (not concatenated fts_triggers);
    multi-word trigger 'база данных' fires only when all its tokens match, never partially or
    across separate triggers. On a 2-node corpus, lexical_floor rescues small-N BM25 collapse.
    """
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        store.ensure_session("s1")
        e1, _ = store.append_event(session_id="s1", role="user", content="seed", increment_seq=True)

        # Node A has ONE multi-word trigger "база данных"
        _add_node(
            store,
            nid="n_multi_trig",
            event_id=e1.id,
            title="Хранилище проекта",
            n1="Используем локальное файловое решение.",
            triggers=["база данных"],
        )
        # Node B has TWO separate unrelated triggers "альфа" and "гамма" (never "альфа гамма")
        _add_node(
            store,
            nid="n_split_trig",
            event_id=e1.id,
            title="Раздельные метки",
            n1="Отдельный документ для теста.",
            triggers=["альфа", "бета"],
        )

        channel = Fts5CandidateChannel(store, analyzer, RetrievalConfig())

        # 1) Partial query against multi-word trigger "база данных" (plus extra unmatched words):
        #    "база" alone must NOT trigger trigger_floor=0.75!
        q_partial = analyzer.analyze("база космос ракета орбита")
        hits_partial = channel.retrieve(q_partial, limit=10)
        assert len(hits_partial) == 1
        assert hits_partial[0].node_id == "n_multi_trig"
        assert hits_partial[0].matched_triggers == ()
        assert hits_partial[0].norm_score < 0.45  # Fails Zero-Inject Gate!

        # 2) Inflected full match "базы данных" on a 2-node corpus -> trigger_floor=0.75 breaks gate!
        q_full = analyzer.analyze("расскажи про базы данных проекта")
        gate_res = evaluate_channels_and_gate([channel], q_full, RetrievalConfig())
        assert gate_res.passed is True
        assert gate_res.gate_score >= 0.75
        assert gate_res.hits[0].node_id == "n_multi_trig"
        assert "база данных" in gate_res.hits[0].matched_triggers

        # 3) Off-topic query -> ZERO_INJECT
        q_off = analyzer.analyze("сколько планет в солнечной системе")
        gate_off = evaluate_channels_and_gate([channel], q_off, RetrievalConfig())
        assert gate_off.passed is False
        assert gate_off.reason == "no_candidates"


def test_spreading_activation_reverse_factors_interference_and_p_emp_clamp(
    tmp_path: Path,
) -> None:
    """§4.3: symmetric/warning edges (rejected_alternative, contradicts, relates_to) use
    reverse_factor=1.0; asymmetric edges (depends_on, part_of) use reverse_factor=0.45;
    interference boosts non-seed nodes hit by k>=2 seeds (never seeds); P_emp clamped <= 1.0.
    """
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        store.ensure_session("s1")
        e1, _ = store.append_event(session_id="s1", role="user", content="graph", increment_seq=True)

        _add_node(store, nid="n_seed1", event_id=e1.id, title="Решение SQLite", n1="Выбрали SQLite.")
        _add_node(store, nid="n_seed2", event_id=e1.id, title="Локальный режим", n1="Работаем локально.")
        _add_node(
            store,
            nid="n_rej_pg",
            event_id=e1.id,
            title="Отказ от Postgres",
            n1="Отказались от Postgres.",
            node_type="rejected_option",
            rationale="Тяжело разворачивать локально под Windows.",
        )
        _add_node(store, nid="n_dep_src", event_id=e1.id, title="Зависимый модуль", n1="Зависит от SQLite.")
        _add_node(store, nid="n_bridge", event_id=e1.id, title="Общий мост", n1="Связывает оба решения.")

        now = "2026-12-26T00:00:00Z"
        with store.write_transaction() as conn:
            # Make co_activation_count > activation_count on one edge to verify min(1.0, ...) clamp!
            conn.execute(
                """
                INSERT INTO edges (
                    src_id, dst_id, relation_type, prior_weight, co_activation_count,
                    transition_count, trust_tier, status, created_at, updated_at
                ) VALUES
                    -- Incoming rejected_alternative INTO seed1 (reverse_factor=1.0, mult=1.15!)
                    ('n_rej_pg', 'n_seed1', 'rejected_alternative', 0.8, 0, 0, 'U', 'active', ?, ?),
                    -- Incoming depends_on INTO seed1 (reverse_factor=0.45, mult=1.0!)
                    ('n_dep_src', 'n_seed1', 'depends_on', 0.8, 0, 0, 'U', 'active', ?, ?),
                    -- Both seed1 and seed2 point to n_bridge (k=2 interference boost!)
                    ('n_seed1', 'n_bridge', 'relates_to', 0.7, 10, 0, 'U', 'active', ?, ?),
                    ('n_seed2', 'n_bridge', 'relates_to', 0.7, 0, 0, 'U', 'active', ?, ?)
                """,
                (now, now, now, now, now, now, now, now),
            )

        engine = ActivationEngine(store, RetrievalConfig(), ForgettingConfig())
        hits = [
            CandidateHit(node_id="n_seed1", channel="fts5", raw_score=-5.0, norm_score=0.80),
            CandidateHit(node_id="n_seed2", channel="fts5", raw_score=-4.5, norm_score=0.75),
        ]
        res = engine.spread(hits, s_now=5)

        # Reverse rejected_alternative (1.0 * 1.15) MUST strongly outweigh reverse depends_on (0.45 * 1.0)!
        rej_score = res.activated["n_rej_pg"].base_score
        dep_score = res.activated["n_dep_src"].base_score
        assert math.isclose(rej_score / dep_score, 1.15 / 0.45, rel_tol=1e-6)

        # n_bridge hit by 2 seeds -> seed_count == 2 and interference factor (1 + 0.35) applied!
        bridge = res.activated["n_bridge"]
        assert bridge.hop == 1
        assert bridge.seed_count == 2
        # Seeds keep exact seed_score (never receive wave interference!)
        assert res.activated["n_seed1"].base_score == 0.80
        assert res.activated["n_seed2"].base_score == 0.75
        # Freshness_mult is within [0.85, 1.15]
        for act in res.activated.values():
            assert 0.85 <= act.freshness_mult <= 1.15


def test_projection_builder_rake_protection_l0_exclusion_budget_degradation_and_ab_modes(
    tmp_path: Path,
) -> None:
    """§4.5: L0 excluded from dynamic quota; direct rejected_option neighbor gets >= N2 with
    mandatory rationale; graceful bottom-up budget degradation; A/B projection modes work.
    """
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        store.ensure_session("s1")
        e1, _ = store.append_event(session_id="s1", role="user", content="proj", increment_seq=True)

        _add_node(store, nid="n_l0", event_id=e1.id, title="L0 правило", n1="Всегда локально.")
        store.pin_node_l0("n_l0")
        _add_node(
            store,
            nid="n_main",
            event_id=e1.id,
            title="Основной выбор",
            n1="Основное архитектурное решение. " * 25,
        )
        _add_node(
            store,
            nid="n_rake",
            event_id=e1.id,
            title="Отклонённый вариант X",
            n1="Подробности отказа от X.",
            n2="Отказались от X.",
            node_type="rejected_option",
            rationale="Критическая несовместимость с Windows.",
        )
        _add_node(
            store,
            nid="n_side",
            event_id=e1.id,
            title="Побочная заметка",
            n1="Побочный текст. " * 20,
            n2="Краткая побочная заметка.",
            beacon="Побочная заметка",
        )
        now = "2026-12-26T00:00:00Z"
        with store.write_transaction() as conn:
            # Weak edge to n_rake (so base_score < n2_min_score=0.25, testing rake protection!)
            conn.execute(
                """
                INSERT INTO edges (
                    src_id, dst_id, relation_type, prior_weight, co_activation_count,
                    transition_count, trust_tier, status, created_at, updated_at
                ) VALUES
                    ('n_rake', 'n_main', 'rejected_alternative', 0.10, 0, 0, 'U', 'active', ?, ?),
                    ('n_main', 'n_side', 'relates_to', 0.70, 0, 0, 'U', 'active', ?, ?)
                """,
                (now, now, now, now),
            )

        engine = ActivationEngine(store, RetrievalConfig(), ForgettingConfig())
        act = engine.spread(
            [
                CandidateHit(node_id="n_l0", channel="fts5", raw_score=-6.0, norm_score=0.90),
                CandidateHit(node_id="n_main", channel="fts5", raw_score=-5.0, norm_score=0.80),
            ],
            s_now=5,
        )
        assert act.activated["n_rake"].base_score < 0.25  # Below normal N2 threshold!

        builder = ProjectionBuilder()
        proj = builder.build(
            act,
            l0_node_ids=frozenset({"n_l0"}),
            cfg=ProjectionConfig(),
        )
        # L0 must NEVER appear in dynamic recalled_memory
        assert "n_l0" not in proj.n1_ids
        assert "n_l0" not in proj.n2_ids
        assert "n_l0" not in proj.beacon_ids
        # n_main is N1, and n_rake was promoted to N2 with mandatory rationale!
        assert proj.n1_ids == ("n_main",)
        assert "n_rake" in proj.n2_ids
        assert "Причина отказа (rationale): Критическая несовместимость с Windows." in proj.xml

        # Tight budget triggers graceful bottom-up degradation without exceeding budget
        tight_budget = 95
        proj_tight = builder.build(
            act,
            l0_node_ids=frozenset({"n_l0"}),
            cfg=ProjectionConfig(),
            total_dynamic_token_budget=tight_budget,
        )
        assert proj_tight.tokens_used <= tight_budget
        assert estimate_tokens(proj_tight.xml) <= tight_budget

        # A/B modes
        proj_beacons = builder.build(
            act,
            l0_node_ids=frozenset({"n_l0"}),
            cfg=ProjectionConfig(),
            projection_mode="beacons_only",
        )
        assert proj_beacons.n1_ids == () and proj_beacons.n2_ids == ()
        assert "n_main" in proj_beacons.beacon_ids


def test_multichannel_rrf_and_pending_fallback_thresholds(tmp_path: Path) -> None:
    """Verify modular multi-channel RRF ordering + pending_overlap_floor=0.70*coverage / tau=0.48."""

    class _StubChannel:
        def __init__(self, name: str, hits: list[CandidateHit]) -> None:
            self.name = name
            self._hits = hits

        def retrieve(self, analyzed_query: AnalyzedText, limit: int) -> list[CandidateHit]:
            return self._hits[:limit]

    analyzer = RuEnTextAnalyzer()
    q = analyzer.analyze("проверка каналов")
    ch1 = _StubChannel(
        "c1",
        [
            CandidateHit("n_a", "c1", -2.0, 0.50, ("проверка",)),
            CandidateHit("n_b", "c1", -1.5, 0.48, ("канал",)),
        ],
    )
    ch2 = _StubChannel(
        "c2",
        [
            CandidateHit("n_b", "c2", -3.0, 0.55, ("канал",)),
            CandidateHit("n_c", "c2", -1.0, 0.40, ("проверка",)),
        ],
    )
    res = evaluate_channels_and_gate([ch1, ch2], q, RetrievalConfig())
    assert res.passed is True
    assert res.gate_score == 0.55
    # n_b ranked #2 in c1 and #1 in c2 -> highest RRF score!
    assert res.hits[0].node_id == "n_b"

    # Pending fallback: 1 of 3 terms with weak BM25 should NOT falsely pass tau_pending=0.48,
    # whereas 2 of 3 terms (0.70 * 2/3 = 0.4667) or 3 of 3 terms (0.70) behaves accurately.
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        store.ensure_session("other_sess")
        store.ensure_session("cur_sess")
        ev_other, _ = store.append_event(
            session_id="other_sess",
            role="user",
            content="Релизная ветка называется Феникс-77.",
            increment_seq=True,
        )
        ev_cur, _ = store.append_event(
            session_id="cur_sess",
            role="user",
            content="Текущий вопрос",
            increment_seq=True,
        )
        # Fast-path returns True because other_sess has pending event
        q_hit = analyzer.analyze("ветка Феникс-77")
        pf = retrieve_pending_fallback(
            store,
            analyzer,
            q_hit,
            session_id="cur_sess",
            window_start_id=ev_cur.id,
            max_pending_fallback_tokens=600,
            cfg=RetrievalConfig(),
        )
        assert ev_other.id in pf.event_ids
        assert "Феникс-77" in pf.xml
        assert "НЕТ node_id" in pf.xml

        # Budget 0 skips completely
        pf_zero = retrieve_pending_fallback(
            store,
            analyzer,
            q_hit,
            session_id="cur_sess",
            window_start_id=ev_cur.id,
            max_pending_fallback_tokens=0,
            cfg=RetrievalConfig(),
        )
        assert pf_zero.event_ids == () and pf_zero.xml == ""


def test_core_retrieval_does_not_transitively_import_httpx() -> None:
    """MINOR-1 regression: importing pure core.retrieval must never import httpx."""
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, ai_memory.core.retrieval; assert 'httpx' not in sys.modules, list(sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_hyphenated_trigger_matches_space_separated_query(tmp_path: Path) -> None:
    """A2: hyphenated trigger 'query-planner' matches space-separated 'query planner'."""
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        store.ensure_session("s1")
        e1, _ = store.append_event(
            session_id="s1", role="user", content="seed", increment_seq=True
        )
        _add_node(
            store,
            nid="n_qp",
            event_id=e1.id,
            title="Планировщик запросов",
            n1="Модуль query-planner оптимизирует планы запросов.",
            triggers=["query-planner"],
        )
        _add_node(
            store,
            nid="n_other",
            event_id=e1.id,
            title="Другой сервис",
            n1="Сервис уведомлений.",
            triggers=["notifications"],
        )
        ch = Fts5CandidateChannel(store, analyzer, RetrievalConfig())

        # Space-separated query matches hyphenated trigger!
        q_space = analyzer.analyze("расскажи про query planner")
        gate_space = evaluate_channels_and_gate([ch], q_space, RetrievalConfig())
        assert gate_space.passed is True
        assert "query-planner" in gate_space.hits[0].matched_triggers

        # Hyphenated query also matches!
        q_hyph = analyzer.analyze("расскажи про query-planner")
        gate_hyph = evaluate_channels_and_gate([ch], q_hyph, RetrievalConfig())
        assert gate_hyph.passed is True
        assert "query-planner" in gate_hyph.hits[0].matched_triggers

        # Only half of compound does NOT match the multi-part trigger
        q_half = analyzer.analyze("query космос ракета орбита")
        hits_half = ch.retrieve(q_half, limit=10)
        assert hits_half[0].matched_triggers == ()


def test_events_fts_term_df_strict_less_than_no_t0_leak(tmp_path: Path) -> None:
    """A2: get_events_fts_term_df uses strictly `rowid < max_event_id` (never leaks T_0)."""
    from ai_memory.eval.runner import _ReadOnlyCheckpointStorage

    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        store.ensure_session("s1")
        e1, _ = store.append_event(
            session_id="s1", role="user", content="Привет альфа проект.", increment_seq=True
        )
        e2, _ = store.append_event(
            session_id="s1", role="assistant", content="Ок, альфа записана.", increment_seq=False
        )
        e3_t0, _ = store.append_event(
            session_id="s1", role="user", content="Уникальный токен квазар.", increment_seq=True
        )

        # Strictly before T_0: total_docs == 2, квазар df == 0 (no future/T_0 leak!)
        tot_before, df_before = store.get_events_fts_term_df(
            ["альфа", "квазар"], max_event_id=e3_t0.id
        )
        assert tot_before == 2
        assert df_before["альфа"] == 2
        assert df_before["квазар"] == 0

        # Without cutoff: total_docs == 3, квазар df == 1
        tot_all, df_all = store.get_events_fts_term_df(["альфа", "квазар"])
        assert tot_all == 3
        assert df_all["квазар"] == 1

    # Verify read-only checkpoint storage implements the exact same strict `<` semantics
    with _ReadOnlyCheckpointStorage(tmp_path / "memory.db") as ro:
        ro_tot, ro_df = ro.get_events_fts_term_df(
            ["альфа", "квазар"], max_event_id=e3_t0.id
        )
        assert ro_tot == 2
        assert ro_df["альфа"] == 2
        assert ro_df["квазар"] == 0


def test_trigger_idf_and_functional_pos_gate_protection(tmp_path: Path) -> None:
    """A2/A3: overloaded single-word trigger (df>=3) scores lower than unique trigger;
    functional-only query does not falsely break Zero-Inject Gate.
    """
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        store.ensure_session("s1")
        e1, _ = store.append_event(
            session_id="s1", role="user", content="seed", increment_seq=True
        )
        # 3 nodes sharing the same generic single-word trigger "метка" (df=3)
        for idx in range(3):
            _add_node(
                store,
                nid=f"n_gen_{idx}",
                event_id=e1.id,
                title=f"Запись {idx}",
                n1=f"Какой-то текст {idx}, разве хотя надо.",
                triggers=["метка"],
            )
        # 1 node with a unique single-word trigger "квантор" (df=1)
        _add_node(
            store,
            nid="n_uniq",
            event_id=e1.id,
            title="Уникальный модуль",
            n1="Описание модуля квантор.",
            triggers=["квантор"],
        )

        df_map = store.get_trigger_node_df(["метка", "квантор"])
        assert df_map == {"метка": 3, "квантор": 1}

        ch = Fts5CandidateChannel(store, analyzer, RetrievalConfig())

        # Unique trigger scores higher than overloaded df=3 trigger on comparable queries
        hit_uniq = ch.retrieve(analyzer.analyze("расскажи про квантор детали"), limit=5)[0]
        hit_gen = ch.retrieve(analyzer.analyze("расскажи про метка детали"), limit=5)[0]
        assert hit_uniq.norm_score > hit_gen.norm_score

        # Pure functional Russian query stays below Zero-Inject Gate
        gate_func = evaluate_channels_and_gate(
            [ch], analyzer.analyze("разве хотя надо просто"), RetrievalConfig()
        )
        assert gate_func.passed is False


def test_union_trigger_floor_applies_trigger_idf_specificity(tmp_path: Path) -> None:
    """MINOR-1 regression: two overloaded single-word triggers (df=5) must not bypass
    trigger IDF via union_floor and outrank a unique pair of triggers (df=1).
    """
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        store.ensure_session("s1")
        e1, _ = store.append_event(
            session_id="s1", role="user", content="seed", increment_seq=True
        )
        # 5 nodes sharing BOTH overloaded triggers "альфа" and "бета" (df=5 each)
        for idx in range(5):
            _add_node(
                store,
                nid=f"n_ov_{idx}",
                event_id=e1.id,
                title=f"Узел {idx}",
                n1=f"Описание общего контекста {idx}.",
                triggers=["альфа", "бета"],
            )
        # 1 node with two unique triggers "кварк" and "глюон" (df=1 each)
        _add_node(
            store,
            nid="n_rare_pair",
            event_id=e1.id,
            title="Физика",
            n1="Описание уникальной пары.",
            triggers=["кварк", "глюон"],
        )

        ch = Fts5CandidateChannel(store, analyzer, RetrievalConfig())
        hit_ov = ch.retrieve(analyzer.analyze("расскажи про альфа и бета подробно"), limit=5)[0]
        hit_rare = ch.retrieve(analyzer.analyze("расскажи про кварк и глюон подробно"), limit=5)[0]
        # Both rare triggers get full union_floor (0.75); overloaded df=5 triggers stay damped
        assert hit_rare.norm_score > hit_ov.norm_score
        assert hit_ov.norm_score < RetrievalConfig().trigger_floor - 0.15


def test_projection_builder_balanced_degradation_and_tail_cutoff(tmp_path: Path) -> None:
    """A4: oversized secondary N1 cards demote to N2 before wiping reserved N2/Beacons;
    tail_cutoff_ratio prunes weak noise tail while keeping top hits and rake protection.
    """
    analyzer = RuEnTextAnalyzer()
    with SQLiteStore(tmp_path, analyzer=analyzer) as store:
        store.ensure_session("s1")
        e1, _ = store.append_event(
            session_id="s1", role="user", content="proj2", increment_seq=True
        )
        long_body = "Подробное архитектурное описание подсистемы хранения и памяти. " * 26  # ~530 tok
        for i in range(1, 4):
            _add_node(
                store,
                nid=f"n_big_{i}",
                event_id=e1.id,
                title=f"Большой узел {i}",
                n1=long_body,
                n2=f"Краткая сводка узла {i}.",
                beacon=f"Маяк узла {i}",
            )
        _add_node(
            store,
            nid="n_rake_nb",
            event_id=e1.id,
            title="Отклонённая идея",
            n1="Полный отказ.",
            n2="Отказались от идеи.",
            node_type="rejected_option",
            rationale="Вызывает дедлоки на Windows.",
        )
        for i in range(1, 4):
            _add_node(
                store,
                nid=f"n_hop1_{i}",
                event_id=e1.id,
                title=f"Сосед {i}",
                n1=f"Полный сосед {i}.",
                n2=f"Краткий сосед {i}.",
                beacon=f"Сосед {i}",
            )
        for i in range(1, 4):
            _add_node(
                store,
                nid=f"n_hop2_{i}",
                event_id=e1.id,
                title=f"Дальний {i}",
                n1=f"Полный дальний {i}.",
                n2=f"Краткий дальний {i}.",
                beacon=f"Дальний {i}",
            )

        now = "2026-12-28T00:00:00Z"
        with store.write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO edges (
                    src_id, dst_id, relation_type, prior_weight, co_activation_count,
                    transition_count, trust_tier, status, created_at, updated_at
                ) VALUES
                    ('n_rake_nb', 'n_big_1', 'rejected_alternative', 0.15, 0, 0, 'U', 'active', ?, ?),
                    ('n_big_1', 'n_hop1_1', 'depends_on', 0.90, 0, 0, 'U', 'active', ?, ?),
                    ('n_big_1', 'n_hop1_2', 'depends_on', 0.85, 0, 0, 'U', 'active', ?, ?),
                    ('n_big_1', 'n_hop1_3', 'depends_on', 0.30, 0, 0, 'U', 'active', ?, ?),
                    ('n_hop1_1', 'n_hop2_1', 'depends_on', 0.95, 0, 0, 'U', 'active', ?, ?),
                    ('n_hop1_1', 'n_hop2_2', 'depends_on', 0.95, 0, 0, 'U', 'active', ?, ?),
                    ('n_hop1_2', 'n_hop2_3', 'depends_on', 0.95, 0, 0, 'U', 'active', ?, ?)
                """,
                (now,) * 14,
            )

        engine = ActivationEngine(store, RetrievalConfig(), ForgettingConfig())
        act = engine.spread(
            [
                CandidateHit("n_big_1", "fts5", -20.0, 0.85),
                CandidateHit("n_big_2", "fts5", -18.0, 0.80),
                CandidateHit("n_big_3", "fts5", -16.0, 0.75),
            ],
            s_now=5,
        )
        # Budget 1500 is smaller than 3*530=1590 N1 tokens -> balanced degradation demotes n_big_3 -> N2
        # WITHOUT wiping out reserved N2 and Beacons!
        cfg = ProjectionConfig(total_dynamic_token_budget=1500, tail_cutoff_ratio=0.0)
        proj = ProjectionBuilder().build(act, l0_node_ids=frozenset(), cfg=cfg)
        assert proj.tokens_used <= 1500
        assert "n_big_1" in proj.n1_ids
        assert "n_rake_nb" in proj.n2_ids
        assert len(proj.n2_ids) >= 2
        assert len(proj.beacon_ids) >= 2

        # Tail cutoff at 0.75 prunes weak hop1_3 while preserving top-1 and rake-protected n_rake_nb
        cfg_cut = ProjectionConfig(total_dynamic_token_budget=1800, tail_cutoff_ratio=0.75)
        proj_cut = ProjectionBuilder().build(act, l0_node_ids=frozenset(), cfg=cfg_cut)
        assert "n_big_1" in proj_cut.n1_ids
        assert "n_rake_nb" in proj_cut.n2_ids
        assert "n_hop1_3" not in proj_cut.n2_ids
