"""Replay evaluation runner (`retrieval_only` and `retrieval_and_solver`) across all 3 profiles."""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ai_memory.config import MemoryConfig
from ai_memory.core.models import (
    Edge,
    Event,
    FtsNodeRow,
    Node,
    NodeActivation,
    PendingEventHit,
    estimate_tokens,
)
from ai_memory.core.ports import LLMClient, TextAnalyzer
from ai_memory.core.retrieval import (
    ActivationEngine,
    ActivationResult,
    Fts5CandidateChannel,
    ProjectionBuilder,
    ProjectionResult,
    evaluate_channels_and_gate,
    retrieve_pending_fallback,
)
from ai_memory.errors import (
    EntityNotFoundError,
    StorageError,
    UnsupportedSchemaVersionError,
    ValidationError,
)
from ai_memory.eval.checkpoints import (
    DEFAULT_FORGETTING_INTERVAL_TURNS,
    _build_global_stream,
    _group_records_into_turns,
    compute_archivist_fingerprint,
    ensure_pending_cache,
)
from ai_memory.eval.dataset import (
    CaseDistanceInfo,
    EvalCase,
    EvalDataset,
    ParsedCorpus,
    validate_dataset_and_parse,
)
from ai_memory.eval.paths import (
    atomic_write_json,
    collect_release_metadata,
    resolve_within,
    sanitize_config_snapshot,
    sanitize_error_message,
    validate_eval_id,
)
from ai_memory.eval.scoring import (
    aggregate_profile_summary,
    evaluate_case_result,
)
from ai_memory.pipelines.turn import TurnPipeline, _pack_history_events
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.migrations import CURRENT_SCHEMA_VERSION, get_schema_version
from ai_memory.storage.sqlite_store import (
    SQLiteStore,
    _row_to_edge,
    _row_to_event,
    _row_to_node,
    _row_to_node_activation,
    open_readonly_connection,
    read_ui_node_detail_readonly,
)

EvalProfile = Literal[
    "realistic_post_sleep",
    "memory_only",
    "blind_spot_pending",
    "all",
]
EvalMode = Literal["retrieval_only", "retrieval_and_solver"]

ALLOWED_EVAL_PROFILES: frozenset[str] = frozenset(
    {"realistic_post_sleep", "memory_only", "blind_spot_pending", "all"}
)
ALLOWED_EVAL_MODES: frozenset[str] = frozenset(
    {"retrieval_only", "retrieval_and_solver"}
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _slugify(text: str) -> str:
    cleaned = "".join(
        c if ((c.isascii() and c.isalnum()) or c in "-_") else "-"
        for c in text.strip().lower()
    )
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-_")[:32]


class _ReadOnlyCheckpointStorage:
    """Strictly read-only SQLite adapter (`PRAGMA query_only = ON`) for eval checkpoints.

    Never opens `cp_<case>.db` or `pending_cache/memory.db` for writing and never creates
    `-wal`/`-shm` sidecars inside benchmark directories.
    """

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn = open_readonly_connection(db_path)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> _ReadOnlyCheckpointStorage:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def get_event_seq(self) -> int:
        row = self._conn.execute(
            "SELECT value FROM kv_state WHERE key = 'event_seq'"
        ).fetchone()
        return int(row["value"]) if row is not None else 0

    def get_l0_nodes(self) -> list[Node]:
        rows = self._conn.execute(
            """
            SELECT * FROM nodes
            WHERE status = 'active' AND l0_status = 'pinned'
            ORDER BY node_id ASC
            """
        ).fetchall()
        return [_row_to_node(r) for r in rows]

    def count_l0_candidates(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM nodes WHERE status = 'active' AND l0_status = 'candidate'"
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def get_nodes_by_ids(self, node_ids: Sequence[str]) -> dict[str, Node]:
        unique = list(dict.fromkeys(node_ids))
        if not unique:
            return {}
        out: dict[str, Node] = {}
        for i in range(0, len(unique), 400):
            chunk = unique[i : i + 400]
            ph = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT * FROM nodes WHERE node_id IN ({ph})", chunk
            ).fetchall()
            for r in rows:
                n = _row_to_node(r)
                out[n.node_id] = n
        return out

    def get_active_edges_for_nodes(self, node_ids: Sequence[str]) -> list[Edge]:
        unique = list(dict.fromkeys(node_ids))
        if not unique:
            return []
        seen: dict[tuple[str, str, str], Edge] = {}
        for i in range(0, len(unique), 400):
            chunk = unique[i : i + 400]
            ph = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"""
                SELECT e.*
                FROM edges e
                JOIN nodes ns ON ns.node_id = e.src_id AND ns.status = 'active'
                JOIN nodes nd ON nd.node_id = e.dst_id AND nd.status = 'active'
                WHERE e.status = 'active'
                  AND (e.src_id IN ({ph}) OR e.dst_id IN ({ph}))
                ORDER BY e.src_id ASC, e.dst_id ASC, e.relation_type ASC
                """,
                [*chunk, *chunk],
            ).fetchall()
            for r in rows:
                edge = _row_to_edge(r)
                seen[(edge.src_id, edge.dst_id, edge.relation_type)] = edge
        return [seen[k] for k in sorted(seen.keys())]

    def get_node_activations_for_nodes(
        self, node_ids: Sequence[str]
    ) -> dict[str, list[NodeActivation]]:
        unique = list(dict.fromkeys(node_ids))
        out: dict[str, list[NodeActivation]] = {nid: [] for nid in unique}
        if not unique:
            return out
        for i in range(0, len(unique), 400):
            chunk = unique[i : i + 400]
            ph = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"""
                SELECT * FROM node_activations
                WHERE node_id IN ({ph})
                ORDER BY node_id ASC, event_seq DESC, activation_id DESC
                """,
                chunk,
            ).fetchall()
            for r in rows:
                act = _row_to_node_activation(r)
                out[act.node_id].append(act)
        return out

    def search_nodes_fts(
        self,
        fts_query: str,
        *,
        w_title: float = 3.0,
        w_triggers: float = 4.0,
        w_summary: float = 1.5,
        w_body: float = 1.0,
        limit: int = 30,
    ) -> list[FtsNodeRow]:
        if not fts_query or not fts_query.strip():
            return []
        try:
            rows = self._conn.execute(
                """
                SELECT
                    n.node_id,
                    n.title,
                    nodes_fts.fts_title,
                    nodes_fts.fts_triggers,
                    nodes_fts.fts_summary,
                    nodes_fts.fts_body,
                    bm25(nodes_fts, 0.0, ?, ?, ?, ?) AS raw_bm25
                FROM nodes_fts
                JOIN nodes n ON n.id = nodes_fts.rowid
                WHERE nodes_fts MATCH ?
                  AND n.status = 'active'
                ORDER BY raw_bm25 ASC
                LIMIT ?
                """,
                (w_title, w_triggers, w_summary, w_body, fts_query, limit),
            ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"Read-only nodes_fts query failed: {exc}") from exc

        if not rows:
            return []

        hit_nids = [str(r["node_id"]) for r in rows]
        ph = ",".join("?" for _ in hit_nids)
        trig_rows = self._conn.execute(
            f"""
            SELECT node_id, normalized_phrase, lemmatized_phrase
            FROM triggers
            WHERE node_id IN ({ph})
            ORDER BY node_id ASC, normalized_phrase ASC
            """,
            hit_nids,
        ).fetchall()
        trigs_by_node: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for tr in trig_rows:
            trigs_by_node[str(tr["node_id"])].append(
                (str(tr["normalized_phrase"]), str(tr["lemmatized_phrase"]))
            )

        return [
            FtsNodeRow(
                node_id=str(r["node_id"]),
                title=str(r["title"]),
                fts_title=str(r["fts_title"] or ""),
                fts_triggers=str(r["fts_triggers"] or ""),
                fts_summary=str(r["fts_summary"] or ""),
                fts_body=str(r["fts_body"] or ""),
                raw_bm25=float(r["raw_bm25"]),
                triggers=tuple(trigs_by_node.get(str(r["node_id"]), ())),
            )
            for r in rows
        ]

    def get_session_dialogue_events(
        self, session_id: str, *, before_event_id: int | None = None
    ) -> list[Event]:
        if before_event_id is not None:
            rows = self._conn.execute(
                """
                SELECT * FROM events
                WHERE session_id = ?
                  AND id < ?
                  AND role IN ('user', 'assistant')
                  AND sleep_status != 'skipped'
                ORDER BY id ASC
                """,
                (session_id, before_event_id),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM events
                WHERE session_id = ?
                  AND role IN ('user', 'assistant')
                  AND sleep_status != 'skipped'
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        return [_row_to_event(r) for r in rows]

    def has_pending_outside_window(
        self,
        session_id: str,
        window_start_id: int,
        *,
        max_event_id: int | None = None,
    ) -> bool:
        if max_event_id is not None:
            row = self._conn.execute(
                """
                SELECT 1 FROM events
                WHERE sleep_status = 'pending'
                  AND (session_id != ? OR id < ?)
                  AND id < ?
                LIMIT 1
                """,
                (session_id, window_start_id, max_event_id),
            ).fetchone()
        else:
            row = self._conn.execute(
                """
                SELECT 1 FROM events
                WHERE sleep_status = 'pending'
                  AND (session_id != ? OR id < ?)
                LIMIT 1
                """,
                (session_id, window_start_id),
            ).fetchone()
        return row is not None

    def search_events_fts(
        self,
        fts_query: str,
        *,
        pending_only: bool = False,
        exclude_session_id: str | None = None,
        before_event_id: int | None = None,
        max_event_id: int | None = None,
        limit: int = 10,
    ) -> list[PendingEventHit]:
        if not fts_query or not fts_query.strip():
            return []
        clauses = ["events_fts MATCH ?"]
        params: list[Any] = [fts_query]
        if pending_only:
            clauses.append("e.sleep_status = 'pending'")
        if exclude_session_id is not None and before_event_id is not None:
            clauses.append("(e.session_id != ? OR e.id < ?)")
            params.extend([exclude_session_id, before_event_id])
        elif exclude_session_id is not None:
            clauses.append("e.session_id != ?")
            params.append(exclude_session_id)
        elif before_event_id is not None:
            clauses.append("e.id < ?")
            params.append(before_event_id)
        if max_event_id is not None:
            clauses.append("e.id < ?")
            params.append(max_event_id)

        where_sql = " AND ".join(clauses)
        params.append(limit)
        try:
            rows = self._conn.execute(
                f"""
                SELECT e.*, bm25(events_fts) AS raw_bm25
                FROM events_fts
                JOIN events e ON e.id = events_fts.rowid
                WHERE {where_sql}
                ORDER BY raw_bm25 ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"Read-only events_fts query failed: {exc}") from exc

        hits: list[PendingEventHit] = []
        for r in rows:
            raw_bm25 = float(r["raw_bm25"])
            raw_pos = max(0.0, -raw_bm25)
            norm = raw_pos / (raw_pos + 2.5)
            hits.append(
                PendingEventHit(
                    event=_row_to_event(r),
                    raw_bm25=raw_bm25,
                    norm_score=norm,
                )
            )
        return hits

    def get_events_fts_term_df(
        self,
        terms: Sequence[str],
        *,
        max_event_id: int | None = None,
    ) -> tuple[int, dict[str, int]]:
        """Read-only L2 background document frequency via native FTS5 index (strictly rowid < max_event_id)."""
        try:
            if max_event_id is not None:
                tot_row = self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM events_fts WHERE rowid < ?",
                    (max_event_id,),
                ).fetchone()
            else:
                tot_row = self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM events_fts"
                ).fetchone()
            total_docs = int(tot_row["cnt"]) if tot_row is not None else 0
            if total_docs <= 0:
                return 0, {}

            df_map: dict[str, int] = {}
            seen: set[str] = set()
            for raw_term in terms:
                clean = str(raw_term).replace('"', "").strip()
                if not clean or clean in seen:
                    continue
                seen.add(clean)
                quoted = f'"{clean}"'
                if max_event_id is not None:
                    row = self._conn.execute(
                        "SELECT COUNT(*) AS cnt FROM events_fts WHERE events_fts MATCH ? AND rowid < ?",
                        (quoted, max_event_id),
                    ).fetchone()
                else:
                    row = self._conn.execute(
                        "SELECT COUNT(*) AS cnt FROM events_fts WHERE events_fts MATCH ?",
                        (quoted,),
                    ).fetchone()
                df_map[clean] = int(row["cnt"]) if row is not None else 0
            return total_docs, df_map
        except sqlite3.Error as exc:
            raise StorageError(f"Read-only events_fts term DF lookup failed: {exc}") from exc

    def get_trigger_node_df(
        self,
        normalized_phrases: Sequence[str],
    ) -> dict[str, int]:
        """Count distinct active L1 nodes carrying each normalized trigger phrase."""
        unique = [p for p in dict.fromkeys(normalized_phrases) if p]
        if not unique:
            return {}
        out: dict[str, int] = {}
        try:
            for i in range(0, len(unique), 400):
                chunk = unique[i : i + 400]
                ph = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"""
                    SELECT t.normalized_phrase, COUNT(DISTINCT t.node_id) AS cnt
                    FROM triggers t
                    JOIN nodes n ON n.node_id = t.node_id AND n.status = 'active'
                    WHERE t.normalized_phrase IN ({ph})
                    GROUP BY t.normalized_phrase
                    """,
                    chunk,
                ).fetchall()
                for row in rows:
                    out[str(row["normalized_phrase"])] = int(row["cnt"])
            return out
        except sqlite3.Error as exc:
            raise StorageError(f"Read-only trigger node DF lookup failed: {exc}") from exc

    def load_all_nodes_edges_sources(
        self,
    ) -> tuple[dict[str, Node], list[Edge], dict[str, set[int]]]:
        node_rows = self._conn.execute("SELECT * FROM nodes").fetchall()
        nodes_by_id = {str(r["node_id"]): _row_to_node(r) for r in node_rows}

        edge_rows = self._conn.execute("SELECT * FROM edges").fetchall()
        edges = [_row_to_edge(r) for r in edge_rows]

        src_rows = self._conn.execute(
            "SELECT node_id, event_id FROM node_sources"
        ).fetchall()
        sources_by_node: dict[str, set[int]] = defaultdict(set)
        for r in src_rows:
            sources_by_node[str(r["node_id"])].add(int(r["event_id"]))
        return nodes_by_id, edges, sources_by_node


def _resolve_checkpoint_dir(
    suite_dir: Path,
    *,
    expected_fp: str,
    requested_fp: str | None,
) -> tuple[str, Path, dict[str, int]]:
    """Locate a completed checkpoint directory (exact match or explicit --checkpoint-fp)."""
    fp = validate_eval_id(requested_fp, field_name="checkpoint_fp") if requested_fp else expected_fp
    fp_dir = resolve_within(suite_dir, Path("checkpoints") / fp, field_name="checkpoint_dir")
    man_path = fp_dir / "manifest.json"
    map_path = fp_dir / "msg_event_map.json"
    if not man_path.is_file() or not map_path.is_file():
        raise ValidationError(
            f"Checkpoints not found for fingerprint {fp!r} in {suite_dir / 'checkpoints'}. "
            "Run `ai-memory eval build-checkpoints --suite <id>` first."
        )
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if not isinstance(man, dict) or not man.get("complete"):
        done = len(man.get("completed_cases", [])) if isinstance(man, dict) else 0
        tot = int(man.get("cases_total", 0)) if isinstance(man, dict) else 0
        raise ValidationError(
            f"Checkpoints for fingerprint {fp!r} are incomplete ({done}/{tot} cases). "
            "Resume with `ai-memory eval build-checkpoints --suite <id> --resume`."
        )
    raw_map = json.loads(map_path.read_text(encoding="utf-8"))
    msg_map = {str(k): int(v) for k, v in raw_map.items()}
    return fp, fp_dir, msg_map


def _evaluate_one_case_readonly(
    *,
    case: EvalCase,
    dataset: EvalDataset,
    corpus: ParsedCorpus,
    profile: str,
    bucket: str,
    dist: CaseDistanceInfo,
    db_path: Path,
    msg_event_map: dict[str, int],
    config: MemoryConfig,
    analyzer: TextAnalyzer,
    mode: EvalMode,
    solver_llm: LLMClient | None,
) -> tuple[dict[str, Any], int]:
    """Evaluate a single case strictly read-only on `db_path` (+ optional isolated Solver copy)."""
    t0 = time.perf_counter()
    gold_ev_ids: set[int] = set()
    for ev in case.evidence_refs:
        ev_id = msg_event_map.get(f"{ev.source_id}:{ev.msg_index}")
        if ev_id is not None:
            gold_ev_ids.add(ev_id)

    cut_event_id: int | None = None
    if profile == "blind_spot_pending":
        cut_event_id = msg_event_map.get(f"{case.source_id}:{case.cut_msg_index}")
        if cut_event_id is None:
            raise StorageError(
                f"Cut event {case.source_id}:{case.cut_msg_index} missing from pending_cache map"
            )

    if profile == "memory_only":
        eval_session_id = f"eval_memory_only_{case.case_id}"
    else:
        eval_session_id = f"eval_src:{case.source_id}"

    max_hist = config.projection.max_history_tokens

    with _ReadOnlyCheckpointStorage(db_path) as ro_store:
        l0_nodes = ro_store.get_l0_nodes()
        l0_node_ids = frozenset(n.node_id for n in l0_nodes)
        l0_candidates_cnt = ro_store.count_l0_candidates()
        all_nodes_by_id, all_edges, node_sources_map = ro_store.load_all_nodes_edges_sources()

        # Pack history window identically to TurnPipeline
        prior_events = ro_store.get_session_dialogue_events(
            eval_session_id,
            before_event_id=cut_event_id,
        )
        history_events, history_tokens_used = _pack_history_events(
            prior_events,
            max_history_tokens=max_hist,
            max_history_turns=config.projection.max_history_turns,
        )
        if history_events:
            window_start_id = history_events[0].id
        elif cut_event_id is not None:
            window_start_id = cut_event_id
        else:
            window_start_id = (prior_events[-1].id + 1) if prior_events else 0

        history_event_ids = {ev.id for ev in history_events}
        in_history_window = (
            profile != "memory_only"
            and bool(gold_ev_ids & history_event_ids)
        )

        # Analyze query & run strictly read-only L1 retrieval (skipped in blind_spot_pending)
        analyzed = analyzer.analyze(
            case.query_prompt, max_terms=config.retrieval.max_query_terms
        )
        s_now = ro_store.get_event_seq() + 1

        activation: ActivationResult | None = None
        if profile == "blind_spot_pending" or config.projection.total_dynamic_token_budget == 0:
            gate_passed = False
            gate_score = 0.0
            gate_reason = "pending_only_profile" if profile == "blind_spot_pending" else "dynamic_budget_zero"
            candidate_hits = ()
            projection = ProjectionResult(
                xml="",
                n1_ids=(),
                n2_ids=(),
                beacon_ids=(),
                shown_n1_n2_ids=(),
                tokens_used=0,
            )
        else:
            channel = Fts5CandidateChannel(ro_store, analyzer, config.retrieval)  # type: ignore[arg-type]
            gate_res = evaluate_channels_and_gate(
                (channel,), analyzed, config.retrieval
            )
            gate_passed = gate_res.passed
            gate_score = gate_res.gate_score
            gate_reason = gate_res.reason
            candidate_hits = gate_res.hits
            if gate_passed:
                act_engine = ActivationEngine(
                    ro_store, config.retrieval, config.forgetting  # type: ignore[arg-type]
                )
                activation = act_engine.spread(candidate_hits, s_now=s_now)
                projection = ProjectionBuilder().build(
                    activation,
                    l0_node_ids=l0_node_ids,
                    cfg=config.projection,
                    projection_mode=config.projection.projection_mode,
                    total_dynamic_token_budget=config.projection.total_dynamic_token_budget,
                )
            else:
                projection = ProjectionResult(
                    xml="",
                    n1_ids=(),
                    n2_ids=(),
                    beacon_ids=(),
                    shown_n1_n2_ids=(),
                    tokens_used=0,
                )

        # Read-only events_fts pending fallback with strict SQL `max_event_id = cut_event_id`
        if config.projection.max_pending_fallback_tokens > 0:
            pf_res = retrieve_pending_fallback(
                ro_store,  # type: ignore[arg-type]
                analyzer,
                analyzed,
                session_id=eval_session_id,
                window_start_id=window_start_id,
                max_pending_fallback_tokens=config.projection.max_pending_fallback_tokens,
                cfg=config.retrieval,
                max_event_id=cut_event_id,
            )
        else:
            pf_res = None

        pf_xml = pf_res.xml if pf_res is not None else ""
        pf_ids = pf_res.event_ids if pf_res is not None else ()

    # Optional live Solver execution on an isolated temporary copy (NEVER mutates `db_path`!)
    solver_answer: str | None = None
    solver_expanded_ids: tuple[str, ...] = ()
    solver_latency_ms: float | None = None
    if mode == "retrieval_and_solver":
        if solver_llm is None:
            raise ValidationError("solver_llm is required for mode='retrieval_and_solver'")
        t_s0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="ai_memory_eval_solver_") as tmp_dir_str:
            tmp_data = Path(tmp_dir_str)
            tmp_db = tmp_data / "memory.db"
            tmp_cfg = MemoryConfig(
                data_dir=tmp_data,
                solver_llm=config.solver_llm,
                archivist_llm=config.archivist_llm,
                sleep=config.sleep,
                compression=config.compression,
                projection=config.projection,
                retrieval=config.retrieval,
                forgetting=config.forgetting,
            )

            if cut_event_id is not None:
                # For blind_spot_pending, build a clean prefix DB strictly before T_0
                # (respects L2 append-only DELETE trigger and eliminates any future rows).
                stream, pos_map = _build_global_stream(dataset, corpus)
                cut_pos = pos_map[(case.source_id, case.cut_msg_index)]
                prefix_items = stream[:cut_pos]
                with SQLiteStore(tmp_data, analyzer=analyzer) as prep_store:
                    for src in dataset.sources_ordered:
                        src_items = [it for it in prefix_items if it[0] == src.id]
                        if not src_items:
                            continue
                        sessions, turns = _group_records_into_turns(src_items)
                        prep_store.import_events_batch_atomic(
                            sessions=sessions,
                            turns_with_events=turns,
                            seq_mode="turns",
                        )
            else:
                shutil.copy2(db_path, tmp_db)

            with SQLiteStore(tmp_data, analyzer=analyzer) as tmp_store:
                # Mirror effective config.projection into the isolated temp copy so
                # TurnPipeline matches the read-only pass (ignoring any stale kv_state in cp_*.db).
                tmp_store.set_runtime_setting(
                    "max_history_tokens", tmp_cfg.projection.max_history_tokens
                )
                tmp_store.set_runtime_setting(
                    "max_l0_tokens", tmp_cfg.projection.max_l0_tokens
                )
                tmp_store.set_runtime_setting(
                    "total_dynamic_token_budget",
                    tmp_cfg.projection.total_dynamic_token_budget,
                )
                tmp_store.set_runtime_setting(
                    "max_pending_fallback_tokens",
                    tmp_cfg.projection.max_pending_fallback_tokens,
                )
                tmp_store.set_runtime_setting(
                    "projection_mode", tmp_cfg.projection.projection_mode
                )
                tmp_snaps = GitSnapshotStore(tmp_cfg.snapshots_dir)
                tmp_snaps.ensure_initialized(initial_state=tmp_store.export_l1_snapshot())
                tp = TurnPipeline(
                    config=tmp_cfg,
                    storage=tmp_store,
                    analyzer=analyzer,
                    llm_client=solver_llm,
                    snapshots=tmp_snaps,
                )
                turn_res = tp.run_turn(
                    session_id=eval_session_id,
                    user_text=case.query_prompt,
                    no_memory=False,
                )
                solver_answer = turn_res.answer
                solver_expanded_ids = turn_res.trace.expanded_node_ids
        solver_latency_ms = round((time.perf_counter() - t_s0) * 1000.0, 2)

    scored = evaluate_case_result(
        case=case,
        bucket=bucket,
        distance_info=dist,
        analyzer=analyzer,
        projection_cfg=config.projection,
        gold_evidence_event_ids=gold_ev_ids,
        all_nodes_by_id=all_nodes_by_id,
        all_edges=all_edges,
        node_source_event_ids=node_sources_map,
        l0_nodes=l0_nodes,
        gate_passed=gate_passed,
        gate_score=gate_score,
        candidate_hits=candidate_hits,
        activation=activation,
        projection=projection,
        pending_fallback_event_ids=pf_ids,
        pending_fallback_xml=pf_xml,
        in_history_window=in_history_window,
        solver_answer=solver_answer,
        solver_expanded_node_ids=solver_expanded_ids,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    scored["retrieval_ms"] = elapsed_ms if solver_latency_ms is None else round(max(0.0, elapsed_ms - solver_latency_ms), 2)
    scored["solver_ms"] = solver_latency_ms
    scored["query_prompt"] = case.query_prompt
    scored["history_tokens_used"] = history_tokens_used
    scored["trace"] = {
        "fts_query": analyzed.fts_query,
        "gate_reason": gate_reason,
        "gate_score": round(gate_score, 4),
        "gate_passed": gate_passed,
        "l0_ids": [n.node_id for n in l0_nodes],
        "n1_ids": list(projection.n1_ids),
        "n2_ids": list(projection.n2_ids),
        "beacon_ids": list(projection.beacon_ids),
        "pending_fallback_event_ids": list(pf_ids),
        "recalled_memory_xml": projection.xml,
        "pending_fallback_xml": pf_xml,
        "top_candidates": [
            {
                "node_id": h.node_id,
                "score": round(h.norm_score, 4),
                "matched_terms": list(h.matched_terms),
                "matched_triggers": list(h.matched_triggers),
            }
            for h in candidate_hits[:10]
        ],
    }
    scored["required_facts"] = [list(g) for g in case.required_facts]
    scored["reference_aftermath"] = (
        {
            "original_miss": case.reference_aftermath.original_miss,
            "user_followup": case.reference_aftermath.user_followup,
            "recovered_answer": case.reference_aftermath.recovered_answer,
        }
        if case.reference_aftermath is not None
        else None
    )

    return scored, l0_candidates_cnt


def run_eval(
    *,
    suite_dir: Path,
    dataset: EvalDataset,
    config: MemoryConfig,
    analyzer: TextAnalyzer,
    profile: EvalProfile = "realistic_post_sleep",
    mode: EvalMode = "retrieval_only",
    solver_llm: LLMClient | None = None,
    cases_filter: Sequence[str] | None = None,
    include_external: bool = False,
    checkpoint_fp: str | None = None,
    seq_mode: str = "turns",
    forgetting_interval_turns: int = DEFAULT_FORGETTING_INTERVAL_TURNS,
    label: str = "",
    note: str = "",
    save_to_runs: bool = True,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run replay evaluation across selected profile(s) and save immutable versioned run report."""
    if profile not in ALLOWED_EVAL_PROFILES:
        raise ValidationError(
            f"Unsupported profile {profile!r}; allowed: {sorted(ALLOWED_EVAL_PROFILES)}"
        )
    if mode not in ALLOWED_EVAL_MODES:
        raise ValidationError(
            f"Unsupported mode {mode!r}; allowed: {sorted(ALLOWED_EVAL_MODES)}"
        )
    if seq_mode not in ("turns", "session"):
        raise ValidationError(f"Unsupported seq_mode: {seq_mode!r}")
    if (
        isinstance(forgetting_interval_turns, bool)
        or not isinstance(forgetting_interval_turns, int)
        or forgetting_interval_turns < 1
    ):
        raise ValidationError("forgetting_interval_turns must be an int >= 1")
    if mode == "retrieval_and_solver" and solver_llm is None:
        raise ValidationError("mode='retrieval_and_solver' requires solver_llm")

    corpus, distances = validate_dataset_and_parse(suite_dir, dataset)

    profiles_to_run: tuple[str, ...] = (
        ("realistic_post_sleep", "memory_only", "blind_spot_pending")
        if profile == "all"
        else (profile,)
    )

    selected_cases = [
        c
        for c in dataset.cases
        if c.category != "external" or include_external
    ]
    if cases_filter is not None:
        cleaned_filter = [str(c).strip() for c in cases_filter if str(c).strip()]
        if not cleaned_filter:
            raise ValidationError("--cases must contain at least one case_id")
        wanted = set(cleaned_filter)
        known = {c.case_id for c in dataset.cases}
        unknown = sorted(wanted - known)
        if unknown:
            raise ValidationError(f"Unknown case_id(s) in --cases: {unknown}")
        selected_cases = [c for c in dataset.cases if c.case_id in wanted]
    if not selected_cases:
        raise ValidationError("No cases matched selection")

    need_post_sleep = any(p in ("realistic_post_sleep", "memory_only") for p in profiles_to_run)
    need_pending = "blind_spot_pending" in profiles_to_run

    used_fp: str | None = None
    fp_dir: Path | None = None
    cp_msg_map: dict[str, int] = {}
    if need_post_sleep:
        expected_fp = compute_archivist_fingerprint(
            dataset=dataset,
            corpus=corpus,
            config=config,
            seq_mode=seq_mode,
            forgetting_interval_turns=forgetting_interval_turns,
            include_external=include_external or any(c.category == "external" for c in selected_cases),
        )
        used_fp, fp_dir, cp_msg_map = _resolve_checkpoint_dir(
            suite_dir, expected_fp=expected_fp, requested_fp=checkpoint_fp
        )

    pending_db_path: Path | None = None
    pending_msg_map: dict[str, int] = {}
    if need_pending:
        pending_db_path, pending_msg_map = ensure_pending_cache(
            suite_dir,
            dataset,
            corpus,
            analyzer=analyzer,
            lock_timeout_sec=config.sleep.lock_timeout_sec,
        )

    # Pre-plan case list per profile to report accurate % and ETA
    max_hist = config.projection.max_history_tokens
    max_turns = config.projection.max_history_turns
    plan_items: list[tuple[str, EvalCase, str]] = []
    for prof in profiles_to_run:
        for case in selected_cases:
            dist = distances[case.case_id]
            if case.category == "absent":
                plan_items.append((prof, case, "absent"))
            elif case.category == "external":
                plan_items.append((prof, case, "external"))
            else:
                is_long = (
                    (not dist.same_session)
                    or (dist.distance_tokens is not None and dist.distance_tokens > max_hist)
                    or (
                        max_turns is not None
                        and dist.distance_turns is not None
                        and dist.distance_turns > max_turns
                    )
                )
                if prof == "blind_spot_pending":
                    if is_long:
                        plan_items.append((prof, case, "recall-bs"))
                elif prof == "memory_only":
                    plan_items.append((prof, case, "recall-long"))
                else:  # realistic_post_sleep
                    bucket = "recall-long" if is_long else "recall-short"
                    plan_items.append((prof, case, bucket))

    # Pre-flight fail-fast check: verify every required cp_<case_id>.db exists
    # BEFORE running case #1 (never waste minutes of LLM calls only to fail at the end).
    if need_post_sleep:
        assert fp_dir is not None
        missing_cases: list[EvalCase] = []
        checked_ids: set[str] = set()
        for prof, case, _bucket in plan_items:
            if prof == "blind_spot_pending" or case.case_id in checked_ids:
                continue
            checked_ids.add(case.case_id)
            cp_path = resolve_within(
                fp_dir, f"cp_{case.case_id}.db", field_name="checkpoint_file"
            )
            if not cp_path.is_file():
                missing_cases.append(case)
        if missing_cases:
            sample = ", ".join(c.case_id for c in missing_cases[:5])
            extra = (
                f" (+{len(missing_cases) - 5} more)"
                if len(missing_cases) > 5
                else ""
            )
            has_missing_ext = any(c.category == "external" for c in missing_cases)
            hint = (
                "Rebuild checkpoints (pass --include-external if evaluating external cases)."
                if has_missing_ext
                else "Rebuild checkpoints for this fingerprint."
            )
            raise ValidationError(
                f"Checkpoint missing in {fp_dir.name} for case(s): {sample}{extra}. {hint}"
            )

    t_start = time.perf_counter()
    total_items = len(plan_items)
    profile_results: dict[str, list[dict[str, Any]]] = {p: [] for p in profiles_to_run}
    l0_cand_max: dict[str, int] = {p: 0 for p in profiles_to_run}
    cancelled = False
    case_durations: list[float] = []
    secrets_to_redact = [config.solver_llm.api_key, config.archivist_llm.api_key]

    def _emit(payload: dict[str, Any]) -> None:
        if progress_callback is None:
            return
        try:
            progress_callback(payload)
        except Exception:
            pass

    for idx, (prof, case, bucket) in enumerate(plan_items):
        if should_stop is not None and should_stop():
            cancelled = True
            break

        t_c0 = time.perf_counter()
        if prof == "blind_spot_pending":
            assert pending_db_path is not None
            db_path = pending_db_path
            msg_map = pending_msg_map
        else:
            assert fp_dir is not None
            db_path = resolve_within(fp_dir, f"cp_{case.case_id}.db", field_name="checkpoint_file")
            if not db_path.is_file():
                raise ValidationError(
                    f"Checkpoint missing for case {case.case_id!r}: {db_path}. "
                    "Rebuild checkpoints (pass --include-external if evaluating external cases)."
                )
            msg_map = cp_msg_map

        try:
            res, l0_cands = _evaluate_one_case_readonly(
                case=case,
                dataset=dataset,
                corpus=corpus,
                profile=prof,
                bucket=bucket,
                dist=distances[case.case_id],
                db_path=db_path,
                msg_event_map=msg_map,
                config=config,
                analyzer=analyzer,
                mode=mode,
                solver_llm=solver_llm,
            )
        except Exception as exc:
            raise StorageError(
                sanitize_error_message(
                    f"Eval failed on {prof}/{case.case_id}: {type(exc).__name__}: {exc}",
                    secrets_to_redact,
                )
            ) from exc

        profile_results[prof].append(res)
        l0_cand_max[prof] = max(l0_cand_max[prof], l0_cands)

        dur = time.perf_counter() - t_c0
        case_durations.append(dur)
        done = idx + 1
        rem = total_items - done
        eta = round((sum(case_durations[-10:]) / len(case_durations[-10:])) * rem, 1) if rem else 0.0
        _emit(
            {
                "stage": "evaluating",
                "profile": prof,
                "case_id": case.case_id,
                "cases_done": done,
                "cases_total": total_items,
                "percent": min(100, round(100.0 * done / max(1, total_items))),
                "elapsed_sec": round(time.perf_counter() - t_start, 1),
                "eta_sec": eta,
            }
        )

    profile_summaries: dict[str, Any] = {}
    for prof in profiles_to_run:
        psum = aggregate_profile_summary(
            profile=prof,
            case_results=profile_results[prof],
            l0_candidates_total=l0_cand_max[prof],
            cancelled=cancelled,
        )
        profile_summaries[prof] = psum

    release = collect_release_metadata()
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    raw_slug = _slugify(label) if label else ""
    slug = raw_slug or _slugify(str(release.get("release_key") or "run"))
    run_id = f"{stamp}_{slug}" if slug else stamp
    validate_eval_id(run_id, field_name="run_id")

    report: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "created_at": _utc_now_iso(),
        "suite_id": dataset.suite_id,
        "dataset_version": dataset.dataset_version,
        "dataset_sha256": dataset.dataset_sha256,
        "sources_sha256": corpus.sources_sha256,
        "parsed_messages_sha256": corpus.parsed_messages_sha256,
        "label": label.strip(),
        "note": note.strip(),
        "mode": mode,
        "profiles": list(profiles_to_run),
        "cancelled": cancelled,
        "duration_sec": round(time.perf_counter() - t_start, 2),
        "release": release,
        "checkpoint_fingerprint": used_fp,
        "config_snapshot": sanitize_config_snapshot(config),
        "approximations": {
            "realistic_post_sleep": (
                "Чекпоинт усыплён до T_0 - 1 (включая начало текущей сессии); "
                "recall-short вынесен в отдельную корзину, чтобы не завышать recall-long."
            ),
            "blind_spot_pending": (
                "Единая pending_cache/memory.db с жёстким SQL-фильтром e.id < cut_event_id до LIMIT; "
                "статистика IDF в events_fts считается по всему файлу."
            ),
        },
        "profile_summaries": profile_summaries,
        "profile_results": profile_results,
    }

    if save_to_runs and not cancelled:
        runs_dir = suite_dir / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        run_path = resolve_within(runs_dir, f"{run_id}.json", field_name="run_file")
        # Guard against same-second collision (never overwrite an existing immutable run file)
        if run_path.exists():
            resolved_unique = False
            for suffix in range(1, 100):
                cand_id = f"{run_id}_{suffix}"
                cand_path = resolve_within(runs_dir, f"{cand_id}.json", field_name="run_file")
                if not cand_path.exists():
                    run_id = cand_id
                    report["run_id"] = run_id
                    run_path = cand_path
                    resolved_unique = True
                    break
            if not resolved_unique:
                cand_id = f"{run_id}_{uuid.uuid4().hex[:6]}"
                run_id = validate_eval_id(cand_id, field_name="run_id")
                report["run_id"] = run_id
                run_path = resolve_within(runs_dir, f"{run_id}.json", field_name="run_file")
        atomic_write_json(run_path, report)
        report["report_path"] = str(run_path)
    else:
        report["report_path"] = None
    return report


def read_checkpoint_node_detail(
    suite_dir: Path,
    *,
    fingerprint: str,
    case_id: str,
    node_id: str,
) -> dict[str, Any]:
    """Strictly read-only node card from `cp_<case_id>.db` for UI `NodeDrawer(readOnly=true)`."""
    safe_fp = validate_eval_id(fingerprint, field_name="fingerprint")
    safe_case = validate_eval_id(case_id, field_name="case_id")
    cp_path = resolve_within(
        suite_dir,
        Path("checkpoints") / safe_fp / f"cp_{safe_case}.db",
        field_name="checkpoint_file",
    )
    if not cp_path.is_file():
        raise EntityNotFoundError(
            f"Checkpoint DB not found for {safe_fp}/{safe_case}: {cp_path.name}"
        )
    detail = read_ui_node_detail_readonly(cp_path, node_id)
    if detail is None:
        raise EntityNotFoundError(
            f"Node {node_id!r} not found in checkpoint {safe_fp}/{safe_case}"
        )
    return detail


def read_checkpoint_node_previews(
    suite_dir: Path,
    *,
    fingerprint: str,
    case_id: str,
    node_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Strictly read-only batch preview of node titles/summaries from `cp_<case_id>.db`."""
    safe_fp = validate_eval_id(fingerprint, field_name="fingerprint")
    safe_case = validate_eval_id(case_id, field_name="case_id")
    cp_path = resolve_within(
        suite_dir,
        Path("checkpoints") / safe_fp / f"cp_{safe_case}.db",
        field_name="checkpoint_file",
    )
    if not cp_path.is_file():
        raise EntityNotFoundError(
            f"Checkpoint DB not found for {safe_fp}/{safe_case}: {cp_path.name}"
        )

    cleaned_ids: list[str] = []
    seen: set[str] = set()
    for raw_id in node_ids:
        nid = validate_eval_id(str(raw_id), field_name="node_id")
        if nid not in seen:
            seen.add(nid)
            cleaned_ids.append(nid)
    if not cleaned_ids:
        return {}
    if len(cleaned_ids) > 100:
        raise ValidationError("At most 100 node_ids may be requested per preview call")

    conn = open_readonly_connection(cp_path)
    try:
        ver = get_schema_version(conn)
        if ver > CURRENT_SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(ver, CURRENT_SCHEMA_VERSION)
        ph = ",".join("?" for _ in cleaned_ids)
        rows = conn.execute(
            f"""
            SELECT node_id, title, node_type, trust_tier, status, l0_status,
                   n2_summary, n1_full, beacon
            FROM nodes
            WHERE node_id IN ({ph})
            """,
            cleaned_ids,
        ).fetchall()
        previews: dict[str, dict[str, Any]] = {}
        for r in rows:
            n1_full = str(r["n1_full"] or "")
            previews[str(r["node_id"])] = {
                "node_id": str(r["node_id"]),
                "title": str(r["title"] or ""),
                "node_type": str(r["node_type"] or ""),
                "trust_tier": str(r["trust_tier"] or ""),
                "status": str(r["status"] or ""),
                "l0_status": str(r["l0_status"] or ""),
                "beacon": str(r["beacon"] or ""),
                "n2_summary": str(r["n2_summary"] or ""),
                "n1_preview": (
                    n1_full[:280] + ("…" if len(n1_full) > 280 else "")
                ),
            }
        return previews
    except (StorageError, ValidationError, UnsupportedSchemaVersionError):
        raise
    except sqlite3.Error as exc:
        raise StorageError(
            f"Failed reading node previews from {cp_path.name}: {exc}"
        ) from exc
    finally:
        conn.close()
