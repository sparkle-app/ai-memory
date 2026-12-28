"""U4 API handlers: L0 review, nodes registry/detail/actions, conflicts, history, diff & 2-step rollback."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from ai_memory.config import CompressionConfig, ForgettingConfig, RetrievalConfig
from ai_memory.core.locks import DataDirLock
from ai_memory.core.models import Conflict, Edge, Node, NodeActivation, RollbackPlan, SleepRun, Trigger
from ai_memory.core.retrieval import _edge_effective_weight, _reverse_dir_factor
from ai_memory.errors import (
    EntityNotFoundError,
    InvalidSnapshotRefError,
    StorageError,
    ValidationError,
)
from ai_memory.llm.prompts import build_solver_system_prompt
from ai_memory.pipelines.recovery import (
    execute_rollback,
    plan_rollback,
    recover_interrupted_sleep_runs,
)
from ai_memory.storage.git_snapshots import GitSnapshotStore, validate_git_ref
from ai_memory.storage.sqlite_store import (
    ReadOnlyRollbackPlanAdapter,
    SQLiteStore,
    export_l1_snapshot_readonly,
    read_ui_conflicts_readonly,
    read_ui_history_readonly,
    read_ui_l0_readonly,
    read_ui_node_detail_readonly,
    read_ui_node_summaries_readonly,
    read_ui_nodes_list_readonly,
)
from ai_memory.ui.handlers.system import (
    _compute_has_uncommitted_diff_cached,
    _is_initialized_profile,
)
from ai_memory.ui.state import UIContext

_FULL_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_ALLOWED_NODE_STATUSES = frozenset({"active", "archived", "merged", "reconsidered", "all"})
_ALLOWED_NODE_TIERS = frozenset({"U", "T", "A"})
_ALLOWED_L0_STATUSES = frozenset({"none", "candidate", "pinned", "dismissed", "non_l0"})
_ALLOWED_CONFLICT_STATUSES = frozenset({"open", "resolved", "dismissed", "all"})


def _node_to_dict(n: Node) -> dict[str, Any]:
    return {
        "node_id": n.node_id,
        "node_type": n.node_type,
        "title": n.title,
        "beacon": n.beacon,
        "n2_summary": n.n2_summary,
        "n1_full": n.n1_full,
        "compression_profile": n.compression_profile,
        "rationale": n.rationale,
        "trust_tier": n.trust_tier,
        "epistemic_status": n.epistemic_status,
        "status": n.status,
        "merged_into_node_id": n.merged_into_node_id,
        "l0_status": n.l0_status,
        "l0_candidate_reason": n.l0_candidate_reason,
        "l0_pinned_event_id": n.l0_pinned_event_id,
        "is_eviction_protected": n.is_eviction_protected,
        "cluster_id": n.cluster_id,
        "activation_count": n.activation_count,
        "decay_score": round(float(n.decay_score), 4),
        "created_event_seq": n.created_event_seq,
        "last_activated_event_seq": n.last_activated_event_seq,
        "sleep_cycles_survived": n.sleep_cycles_survived,
        "created_at": n.created_at,
        "updated_at": n.updated_at,
    }


def _trigger_to_dict(t: Trigger) -> dict[str, Any]:
    return {
        "raw_phrase": t.raw_phrase,
        "normalized_phrase": t.normalized_phrase,
        "lemmatized_phrase": t.lemmatized_phrase,
        "trigger_kind": t.trigger_kind,
        "weight": t.weight,
        "created_at": t.created_at,
    }


def _edge_to_dict(
    e: Edge,
    *,
    effective_weight: float | None = None,
    is_cross_cluster: bool = False,
) -> dict[str, Any]:
    out = {
        "src_id": e.src_id,
        "dst_id": e.dst_id,
        "relation_type": e.relation_type,
        "trust_tier": e.trust_tier,
        "prior_weight": e.prior_weight,
        "co_activation_count": e.co_activation_count,
        "transition_count": e.transition_count,
        "source_event_id": e.source_event_id,
        "evidence_quote": e.evidence_quote,
        "status": e.status,
        "last_co_activated_seq": e.last_co_activated_seq,
        "created_at": e.created_at,
        "updated_at": e.updated_at,
        "is_cross_cluster": is_cross_cluster,
    }
    if effective_weight is not None:
        out["effective_weight"] = round(float(effective_weight), 4)
    return out


def _activation_to_dict(a: NodeActivation) -> dict[str, Any]:
    return {
        "event_seq": a.event_seq,
        "event_id": a.event_id,
        "activation_kind": a.activation_kind,
        "created_at": a.created_at,
    }


def _conflict_to_dict(
    c: Conflict,
    *,
    node_a: dict[str, Any] | None = None,
    node_b: dict[str, Any] | None = None,
    proposed_payload: Any = None,
) -> dict[str, Any]:
    return {
        "conflict_id": c.conflict_id,
        "node_a_id": c.node_a_id,
        "node_b_id": c.node_b_id,
        "node_a": node_a,
        "node_b": node_b,
        "source_event_id": c.source_event_id,
        "conflict_type": c.conflict_type,
        "fingerprint": c.fingerprint,
        "status": c.status,
        "description": c.description,
        "proposed_payload_json": c.proposed_payload_json,
        "proposed_payload": proposed_payload,
        "resolution_note": c.resolution_note,
        "created_at": c.created_at,
        "updated_at": c.updated_at,
    }


def _rollback_plan_to_dict(
    plan: RollbackPlan,
    *,
    requeue_events: bool,
    running_sleep_runs: int = 0,
) -> dict[str, Any]:
    warnings = list(plan.warnings)
    if running_sleep_runs > 0:
        warnings.append(
            f"Found {running_sleep_runs} interrupted sleep_run(s) in status='running'; "
            "crash recovery will run automatically before rollback."
        )
    return {
        "target_ref": plan.target_ref,
        "target_sha": plan.target_sha,
        "matched_rule": plan.matched_rule,
        "sleep_run_ids_to_rollback": list(plan.sleep_run_ids_to_rollback),
        "events_to_requeue_count": plan.events_to_requeue_count,
        "requeue_events": requeue_events,
        "has_manual_changes": plan.has_manual_changes,
        "warnings": warnings,
        "requires_confirmation": plan.requires_confirmation or running_sleep_runs > 0,
        "running_sleep_runs": running_sleep_runs,
    }


def _single_query(query: Mapping[str, list[str]], key: str) -> str | None:
    vals = query.get(key)
    if not vals:
        return None
    if len(vals) > 1:
        raise ValidationError(f"Duplicate query parameter: {key!r}")
    return vals[0]


def _parse_int_query(
    query: Mapping[str, list[str]],
    key: str,
    *,
    default: int,
    min_val: int,
    max_val: int,
) -> int:
    raw = _single_query(query, key)
    if raw is None or raw == "":
        return default
    if not raw.isascii() or not raw.isdigit():
        raise ValidationError(f"{key} must be an integer between {min_val} and {max_val}")
    val = int(raw, 10)
    if val < min_val or val > max_val:
        raise ValidationError(f"{key} must be between {min_val} and {max_val}")
    return val


def _require_clean_id(raw_id: str, label: str) -> str:
    cleaned = raw_id.strip()
    if not cleaned or len(cleaned) > 128 or "/" in cleaned or "\\" in cleaned or "\x00" in cleaned:
        raise ValidationError(f"Invalid {label}")
    return cleaned


def _validate_optional_str(
    body: Mapping[str, Any], key: str, *, max_len: int = 1000
) -> str | None:
    val = body.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValidationError(f"{key} must be a string or null")
    cleaned = val.strip()
    if len(cleaned) > max_len:
        raise ValidationError(f"{key} exceeds maximum length ({max_len})")
    return cleaned or None


def _validate_optional_bool(
    body: Mapping[str, Any], key: str, *, default: bool
) -> bool:
    if key not in body or body[key] is None:
        return default
    val = body[key]
    if not isinstance(val, bool):
        raise ValidationError(f"{key} must be a boolean")
    return val


def _require_initialized_cfg(ctx: UIContext):
    cfg = ctx.get_config()
    if not _is_initialized_profile(cfg):
        raise StorageError(
            "Profile is not initialized yet; initialize the profile first"
        )
    return cfg


# ---------------------------------------------------------------------------
# L0 review endpoints
# ---------------------------------------------------------------------------


def handle_l0_get(ctx: UIContext) -> dict[str, Any]:
    """GET /api/v1/l0 — read-only L0 pinned, candidates, and soft token budget."""
    cfg = ctx.get_config()
    if not _is_initialized_profile(cfg):
        return {
            "ok": True,
            "initialized": False,
            "pinned": [],
            "candidates": [],
            "l0_tokens_used": 0,
            "max_l0_tokens": cfg.projection.max_l0_tokens,
            "l0_budget_exceeded": False,
        }
    data = read_ui_l0_readonly(cfg.db_path, cfg)
    return {
        "ok": True,
        "initialized": True,
        "pinned": [_node_to_dict(n) for n in data["pinned"]],
        "candidates": [_node_to_dict(n) for n in data["candidates"]],
        "l0_tokens_used": data["l0_tokens_used"],
        "max_l0_tokens": data["max_l0_tokens"],
        "l0_budget_exceeded": data["l0_budget_exceeded"],
    }


def handle_l0_pin(ctx: UIContext, node_id: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """POST /api/v1/l0/{node_id}/pin — manually pin an active node into L0."""
    nid = _require_clean_id(node_id, "node_id")
    unknown = sorted(set(body) - {"reason"})
    if unknown:
        raise ValidationError(f"Unknown field(s): {unknown}")
    reason = _validate_optional_str(body, "reason", max_len=500)

    cfg = _require_initialized_cfg(ctx)
    with ctx.jobs.acquire_sync("l0_pin"):
        with DataDirLock(
            cfg.data_dir, op_name="ui_l0_pin", timeout_sec=cfg.sleep.lock_timeout_sec
        ):
            with SQLiteStore(cfg.data_dir) as store:
                snaps = GitSnapshotStore(cfg.snapshots_dir)
                snaps.ensure_initialized()
                recover_interrupted_sleep_runs(
                    store, snaps, forgetting_cfg=cfg.forgetting
                )
                settings = store.get_runtime_settings(cfg)
                node = store.pin_node_l0(nid, reason=reason)
                l0_nodes = store.get_l0_nodes()
                _, l0_tokens = build_solver_system_prompt(l0_nodes)
        ctx.clear_diff_cache()

    exceeded = l0_tokens > settings.max_l0_tokens
    warnings: list[str] = []
    if exceeded:
        warnings.append(
            f"Мягкий порог L0 превышен ({l0_tokens} > {settings.max_l0_tokens} токенов): "
            "все закреплённые узлы L0 продолжают передаваться полностью на уровне N1."
        )
    return {
        "ok": True,
        "node": _node_to_dict(node),
        "l0_tokens_used": l0_tokens,
        "max_l0_tokens": settings.max_l0_tokens,
        "l0_budget_exceeded": exceeded,
        "warnings": warnings,
    }


def handle_l0_unpin(ctx: UIContext, node_id: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """POST /api/v1/l0/{node_id}/unpin — unpin node from L0."""
    nid = _require_clean_id(node_id, "node_id")
    unknown = sorted(set(body) - {"dismiss"})
    if unknown:
        raise ValidationError(f"Unknown field(s): {unknown}")
    dismiss = _validate_optional_bool(body, "dismiss", default=False)

    cfg = _require_initialized_cfg(ctx)
    with ctx.jobs.acquire_sync("l0_unpin"):
        with DataDirLock(
            cfg.data_dir, op_name="ui_l0_unpin", timeout_sec=cfg.sleep.lock_timeout_sec
        ):
            with SQLiteStore(cfg.data_dir) as store:
                snaps = GitSnapshotStore(cfg.snapshots_dir)
                snaps.ensure_initialized()
                recover_interrupted_sleep_runs(
                    store, snaps, forgetting_cfg=cfg.forgetting
                )
                settings = store.get_runtime_settings(cfg)
                node = store.unpin_node_l0(nid, dismiss=dismiss)
                l0_nodes = store.get_l0_nodes()
                _, l0_tokens = build_solver_system_prompt(l0_nodes)
        ctx.clear_diff_cache()

    return {
        "ok": True,
        "node": _node_to_dict(node),
        "l0_tokens_used": l0_tokens,
        "max_l0_tokens": settings.max_l0_tokens,
        "l0_budget_exceeded": l0_tokens > settings.max_l0_tokens,
    }


def handle_l0_dismiss(ctx: UIContext, node_id: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """POST /api/v1/l0/{node_id}/dismiss — dismiss an L0 candidate."""
    nid = _require_clean_id(node_id, "node_id")
    if body:
        raise ValidationError(f"Unknown field(s): {sorted(body)}")

    cfg = _require_initialized_cfg(ctx)
    with ctx.jobs.acquire_sync("l0_dismiss"):
        with DataDirLock(
            cfg.data_dir, op_name="ui_l0_dismiss", timeout_sec=cfg.sleep.lock_timeout_sec
        ):
            with SQLiteStore(cfg.data_dir) as store:
                snaps = GitSnapshotStore(cfg.snapshots_dir)
                snaps.ensure_initialized()
                recover_interrupted_sleep_runs(
                    store, snaps, forgetting_cfg=cfg.forgetting
                )
                node = store.dismiss_l0_candidate(nid)
        ctx.clear_diff_cache()

    return {"ok": True, "node": _node_to_dict(node)}


# ---------------------------------------------------------------------------
# Nodes registry, detail card & mutations
# ---------------------------------------------------------------------------


def handle_nodes_list(
    ctx: UIContext, query: Mapping[str, list[str]]
) -> dict[str, Any]:
    """GET /api/v1/nodes?status=&tier=&l0_status=&q=&limit=50&offset=0."""
    unknown = sorted(set(query) - {"status", "tier", "l0_status", "q", "limit", "offset"})
    if unknown:
        raise ValidationError(f"Unknown query parameter(s): {unknown}")

    status = (_single_query(query, "status") or "active").strip()
    if status not in _ALLOWED_NODE_STATUSES:
        raise ValidationError(f"Invalid status: {status!r}")

    raw_tier = (_single_query(query, "tier") or "").strip()
    trust_tier: str | None = raw_tier or None
    if trust_tier is not None and trust_tier not in _ALLOWED_NODE_TIERS:
        raise ValidationError(f"Invalid tier: {trust_tier!r}")

    raw_l0 = (_single_query(query, "l0_status") or "").strip()
    l0_status: str | None = raw_l0 or None
    if l0_status is not None and l0_status not in _ALLOWED_L0_STATUSES:
        raise ValidationError(f"Invalid l0_status: {l0_status!r}")

    search_q = (_single_query(query, "q") or "").strip()
    if len(search_q) > 200:
        raise ValidationError("Query parameter 'q' exceeds 200 characters")

    limit = _parse_int_query(query, "limit", default=50, min_val=1, max_val=200)
    offset = _parse_int_query(query, "offset", default=0, min_val=0, max_val=100_000)

    cfg = ctx.get_config()
    if not _is_initialized_profile(cfg):
        return {
            "ok": True,
            "initialized": False,
            "total": 0,
            "limit": limit,
            "offset": offset,
            "nodes": [],
        }

    total, nodes = read_ui_nodes_list_readonly(
        cfg.db_path,
        status=status,
        trust_tier=trust_tier,
        l0_status=l0_status,
        query=search_q or None,
        limit=limit,
        offset=offset,
    )
    return {
        "ok": True,
        "initialized": True,
        "total": total,
        "limit": limit,
        "offset": offset,
        "nodes": [_node_to_dict(n) for n in nodes],
    }


def serialize_ui_node_detail(
    detail: Mapping[str, Any],
    *,
    read_only: bool = False,
    retrieval_cfg: RetrievalConfig | None = None,
    forgetting_cfg: ForgettingConfig | None = None,
) -> dict[str, Any]:
    """Serialize read_ui_node_detail_readonly output for NodeDrawer (live or checkpoint)."""
    rcfg = retrieval_cfg or RetrievalConfig()
    fcfg = forgetting_cfg or ForgettingConfig()
    node: Node = detail["node"]
    outgoing: list[Edge] = list(detail["outgoing_edges"])
    incoming: list[Edge] = list(detail["incoming_edges"])
    neighbor_nodes: Mapping[str, Mapping[str, Any]] = detail["neighbor_nodes"]

    def _clean_cluster(val: Any) -> str | None:
        if isinstance(val, str):
            s = val.strip()
            return s or None
        return None

    node_cluster = _clean_cluster(node.cluster_id)

    # Mirror compute_bridge_node_ids (§5.1, §5.3): active node with active edges
    # to active neighbors in >= 2 distinct non-empty clusters.
    neighbor_clusters: set[str] = set()
    deg_traversable = 0
    if node.status == "active":
        for e in outgoing:
            if e.status != "active":
                continue
            nb = neighbor_nodes.get(e.dst_id)
            if nb and nb.get("status") == "active":
                deg_traversable += 1
                nc = _clean_cluster(nb.get("cluster_id"))
                if nc is not None:
                    neighbor_clusters.add(nc)
        for e in incoming:
            if e.status != "active":
                continue
            nb = neighbor_nodes.get(e.src_id)
            if nb and nb.get("status") == "active":
                if _reverse_dir_factor(e.relation_type, rcfg) > 0.0:
                    deg_traversable += 1
                nc = _clean_cluster(nb.get("cluster_id"))
                if nc is not None:
                    neighbor_clusters.add(nc)
    is_bridge = node.status == "active" and len(neighbor_clusters) >= 2

    def _serialize_edge_with_weight(e: Edge, *, is_reverse: bool) -> dict[str, Any]:
        other_id = e.src_id if is_reverse else e.dst_id
        other_nb = neighbor_nodes.get(other_id)
        other_cluster = _clean_cluster(other_nb.get("cluster_id")) if other_nb else None
        is_cross = bool(
            node_cluster is not None
            and other_cluster is not None
            and node_cluster != other_cluster
        )
        eff_w = _edge_effective_weight(
            e,
            cur_activation_count=node.activation_count,
            deg_traversable=max(1, deg_traversable),
            is_reverse=is_reverse,
            cfg=rcfg,
        )
        return _edge_to_dict(
            e,
            effective_weight=eff_w,
            is_cross_cluster=is_cross,
        )

    node_dict = _node_to_dict(node)
    node_dict["is_bridge"] = is_bridge

    payload: dict[str, Any] = {
        "ok": True,
        "node": node_dict,
        "graph_meta": {
            "is_bridge": is_bridge,
            "b_evict": fcfg.b_evict,
            "d_a_bridge_bonus": fcfg.d_a_bridge_bonus,
            "deg_traversable": deg_traversable,
        },
        "triggers": [_trigger_to_dict(t) for t in detail["triggers"]],
        "sources": detail["sources"],
        "outgoing_edges": [_serialize_edge_with_weight(e, is_reverse=False) for e in outgoing],
        "incoming_edges": [_serialize_edge_with_weight(e, is_reverse=True) for e in incoming],
        "neighbor_nodes": detail["neighbor_nodes"],
        "activations": [_activation_to_dict(a) for a in detail["activations"]],
    }
    if read_only:
        payload["read_only"] = True
    return payload


def handle_node_get(ctx: UIContext, node_id: str) -> dict[str, Any]:
    """GET /api/v1/nodes/{node_id} — read-only full node card for NodeDrawer."""
    nid = _require_clean_id(node_id, "node_id")
    cfg = _require_initialized_cfg(ctx)
    detail = read_ui_node_detail_readonly(cfg.db_path, nid)
    if detail is None:
        raise EntityNotFoundError(f"Node not found: {nid!r}")

    return serialize_ui_node_detail(
        detail,
        retrieval_cfg=cfg.retrieval,
        forgetting_cfg=cfg.forgetting,
    )


def handle_node_restore(
    ctx: UIContext, node_id: str, body: Mapping[str, Any]
) -> dict[str, Any]:
    """POST /api/v1/nodes/{node_id}/restore — restore an archived node (manual_restore)."""
    nid = _require_clean_id(node_id, "node_id")
    if body:
        raise ValidationError(f"Unknown field(s): {sorted(body)}")

    cfg = _require_initialized_cfg(ctx)
    with ctx.jobs.acquire_sync("node_restore"):
        with DataDirLock(
            cfg.data_dir,
            op_name="ui_node_restore",
            timeout_sec=cfg.sleep.lock_timeout_sec,
        ):
            with SQLiteStore(cfg.data_dir, analyzer=ctx.analyzer) as store:
                snaps = GitSnapshotStore(cfg.snapshots_dir)
                snaps.ensure_initialized()
                recover_interrupted_sleep_runs(
                    store, snaps, forgetting_cfg=cfg.forgetting
                )
                node = store.restore_archived_node(
                    nid, forgetting_cfg=cfg.forgetting
                )
        ctx.clear_diff_cache()

    return {"ok": True, "node": _node_to_dict(node)}


def handle_node_protect(
    ctx: UIContext, node_id: str, body: Mapping[str, Any]
) -> dict[str, Any]:
    """POST /api/v1/nodes/{node_id}/protect — toggle is_eviction_protected."""
    nid = _require_clean_id(node_id, "node_id")
    unknown = sorted(set(body) - {"protected"})
    if unknown:
        raise ValidationError(f"Unknown field(s): {unknown}")
    if "protected" not in body or not isinstance(body["protected"], bool):
        raise ValidationError("'protected' must be a boolean")
    protected = bool(body["protected"])

    cfg = _require_initialized_cfg(ctx)
    with ctx.jobs.acquire_sync("node_protect"):
        with DataDirLock(
            cfg.data_dir,
            op_name="ui_node_protect",
            timeout_sec=cfg.sleep.lock_timeout_sec,
        ):
            with SQLiteStore(cfg.data_dir) as store:
                snaps = GitSnapshotStore(cfg.snapshots_dir)
                snaps.ensure_initialized()
                recover_interrupted_sleep_runs(
                    store, snaps, forgetting_cfg=cfg.forgetting
                )
                node = store.set_node_eviction_protected(nid, protected)
        ctx.clear_diff_cache()

    return {"ok": True, "node": _node_to_dict(node)}


# ---------------------------------------------------------------------------
# Conflicts endpoints
# ---------------------------------------------------------------------------


def handle_conflicts_list(
    ctx: UIContext, query: Mapping[str, list[str]]
) -> dict[str, Any]:
    """GET /api/v1/conflicts?status=open|resolved|dismissed|all."""
    unknown = sorted(set(query) - {"status"})
    if unknown:
        raise ValidationError(f"Unknown query parameter(s): {unknown}")
    status = (_single_query(query, "status") or "open").strip()
    if status not in _ALLOWED_CONFLICT_STATUSES:
        raise ValidationError(f"Invalid conflict status: {status!r}")

    cfg = ctx.get_config()
    if not _is_initialized_profile(cfg):
        return {
            "ok": True,
            "initialized": False,
            "status_filter": status,
            "count": 0,
            "conflicts": [],
        }

    items = read_ui_conflicts_readonly(cfg.db_path, status=status)
    return {
        "ok": True,
        "initialized": True,
        "status_filter": status,
        "count": len(items),
        "conflicts": [
            _conflict_to_dict(
                it["conflict"],
                node_a=it["node_a"],
                node_b=it["node_b"],
                proposed_payload=it["proposed_payload"],
            )
            for it in items
        ],
    }


def handle_conflict_resolve(
    ctx: UIContext, conflict_id: str, body: Mapping[str, Any]
) -> dict[str, Any]:
    """POST /api/v1/conflicts/{id}/resolve — approve deferred conflict operation."""
    cid = _require_clean_id(conflict_id, "conflict_id")
    unknown = sorted(set(body) - {"note"})
    if unknown:
        raise ValidationError(f"Unknown field(s): {unknown}")
    note = _validate_optional_str(body, "note", max_len=1000)

    cfg = _require_initialized_cfg(ctx)
    with ctx.jobs.acquire_sync("conflict_resolve"):
        with DataDirLock(
            cfg.data_dir,
            op_name="ui_conflict_resolve",
            timeout_sec=cfg.sleep.lock_timeout_sec,
        ):
            with SQLiteStore(cfg.data_dir, analyzer=ctx.analyzer) as store:
                snaps = GitSnapshotStore(cfg.snapshots_dir)
                snaps.ensure_initialized()
                recover_interrupted_sleep_runs(
                    store, snaps, forgetting_cfg=cfg.forgetting
                )
                settings = store.get_runtime_settings(cfg)
                comp_cfg = (
                    cfg.compression
                    if settings.compression_profile == cfg.compression.preset
                    else CompressionConfig.from_preset(settings.compression_profile)
                )
                conf = store.resolve_conflict(
                    cid,
                    note=note,
                    compression_cfg=comp_cfg,
                    forgetting_cfg=cfg.forgetting,
                )
        ctx.clear_diff_cache()

    return {"ok": True, "conflict": _conflict_to_dict(conf)}


def handle_conflict_dismiss(
    ctx: UIContext, conflict_id: str, body: Mapping[str, Any]
) -> dict[str, Any]:
    """POST /api/v1/conflicts/{id}/dismiss — reject conflict (records distinct_pairs for merges)."""
    cid = _require_clean_id(conflict_id, "conflict_id")
    unknown = sorted(set(body) - {"note"})
    if unknown:
        raise ValidationError(f"Unknown field(s): {unknown}")
    note = _validate_optional_str(body, "note", max_len=1000)

    cfg = _require_initialized_cfg(ctx)
    with ctx.jobs.acquire_sync("conflict_dismiss"):
        with DataDirLock(
            cfg.data_dir,
            op_name="ui_conflict_dismiss",
            timeout_sec=cfg.sleep.lock_timeout_sec,
        ):
            with SQLiteStore(cfg.data_dir) as store:
                snaps = GitSnapshotStore(cfg.snapshots_dir)
                snaps.ensure_initialized()
                recover_interrupted_sleep_runs(
                    store, snaps, forgetting_cfg=cfg.forgetting
                )
                conf = store.dismiss_conflict(cid, note=note)
        ctx.clear_diff_cache()

    return {"ok": True, "conflict": _conflict_to_dict(conf)}


# ---------------------------------------------------------------------------
# History, Diff & 2-step Rollback endpoints
# ---------------------------------------------------------------------------


def handle_history_get(
    ctx: UIContext, query: Mapping[str, list[str]]
) -> dict[str, Any]:
    """GET /api/v1/history?limit=30 — read-only sleep_runs + git snapshot availability."""
    unknown = sorted(set(query) - {"limit"})
    if unknown:
        raise ValidationError(f"Unknown query parameter(s): {unknown}")
    limit = _parse_int_query(query, "limit", default=30, min_val=1, max_val=200)

    cfg = ctx.get_config()
    if not _is_initialized_profile(cfg):
        return {
            "ok": True,
            "initialized": False,
            "head_ref": None,
            "root_ref": None,
            "snapshot_base_sleep_run_id": 0,
            "running_sleep_runs": 0,
            "has_uncommitted_diff": False,
            "runs": [],
            "snapshots": [],
        }

    hist_data = read_ui_history_readonly(cfg.db_path, limit=limit)
    base_run_id: int = hist_data["snapshot_base_sleep_run_id"]
    runs: list[SleepRun] = hist_data["runs"]

    snaps = GitSnapshotStore(cfg.snapshots_dir)
    snaps_initialized = (cfg.snapshots_dir / ".git").is_dir()
    head_ref: str | None = None
    root_ref: str | None = None
    snapshots_list: list[dict[str, Any]] = []
    has_uncommitted = False

    if snaps_initialized:
        head_ref = snaps.get_head_ref()
        root_ref = snaps.get_root_ref()
        for info in snaps.history(limit=limit):
            snapshots_list.append(
                {
                    "ref": info.ref,
                    "label": info.label,
                    "timestamp": info.timestamp,
                    "is_head": info.ref == head_ref,
                    "is_root": info.ref == root_ref,
                }
            )
        has_uncommitted = _compute_has_uncommitted_diff_cached(ctx, cfg)

    run_entries: list[dict[str, Any]] = []
    for r in runs:
        pre_ok = bool(
            snaps_initialized
            and r.pre_snapshot_ref
            and snaps.ref_exists(r.pre_snapshot_ref)
        )
        post_ok = bool(
            snaps_initialized
            and r.post_snapshot_ref
            and snaps.ref_exists(r.post_snapshot_ref)
        )
        is_pre_attach = r.sleep_run_id <= base_run_id
        rollback_available = (not is_pre_attach) and (post_ok or pre_ok)
        run_entries.append(
            {
                "sleep_run_id": r.sleep_run_id,
                "started_at": r.started_at,
                "finished_at": r.finished_at,
                "status": r.status,
                "events_processed_count": r.events_processed_count,
                "ops_applied_count": r.ops_applied_count,
                "ops_rejected_count": r.ops_rejected_count,
                "pre_snapshot_ref": r.pre_snapshot_ref,
                "post_snapshot_ref": r.post_snapshot_ref,
                "pre_ref_in_git": pre_ok,
                "post_ref_in_git": post_ok,
                "is_pre_attach": is_pre_attach,
                "rollback_available": rollback_available,
                "error_message": r.error_message,
            }
        )

    return {
        "ok": True,
        "initialized": True,
        "head_ref": head_ref,
        "root_ref": root_ref,
        "snapshot_base_sleep_run_id": base_run_id,
        "running_sleep_runs": hist_data["running_sleep_runs"],
        "has_uncommitted_diff": has_uncommitted,
        "runs": run_entries,
        "snapshots": snapshots_list,
    }


def handle_diff_get(
    ctx: UIContext, query: Mapping[str, list[str]]
) -> dict[str, Any]:
    """GET /api/v1/diff?from=...&to=...&raw=0|1 — read-only structured + optional raw L1 diff."""
    unknown = sorted(set(query) - {"from", "to", "raw"})
    if unknown:
        raise ValidationError(f"Unknown query parameter(s): {unknown}")

    raw_flag = (_single_query(query, "raw") or "0").strip()
    if raw_flag not in ("0", "1"):
        raise ValidationError("Query parameter 'raw' must be '0' or '1'")
    include_raw = raw_flag == "1"

    from_ref = (_single_query(query, "from") or "").strip() or None
    to_ref = (_single_query(query, "to") or "").strip() or None
    if from_ref is not None:
        validate_git_ref(from_ref)
    if to_ref is not None and to_ref != "WORKING":
        validate_git_ref(to_ref)

    cfg = _require_initialized_cfg(ctx)
    snaps = GitSnapshotStore(cfg.snapshots_dir)
    if not (cfg.snapshots_dir / ".git").is_dir():
        raise StorageError("Git snapshots repository is not initialized yet")

    live_l1 = export_l1_snapshot_readonly(cfg.db_path)

    if from_ref is None and to_ref is None:
        if snaps.has_uncommitted_diff(live_l1):
            from_ref, to_ref = "HEAD", "WORKING"
        elif snaps.ref_exists("HEAD~1"):
            from_ref, to_ref = "HEAD~1", "HEAD"
        else:
            from_ref, to_ref = "HEAD", "WORKING"
    elif from_ref is not None and to_ref is None:
        to_ref = "WORKING" if from_ref == "HEAD" else "HEAD"
    elif from_ref is None and to_ref is not None:
        from_ref = "HEAD"

    assert from_ref is not None and to_ref is not None
    diff_res = snaps.diff(
        from_ref,
        to_ref,
        working_state=live_l1 if to_ref == "WORKING" else None,
    )

    affected_ids = list(
        dict.fromkeys(
            [
                *diff_res.nodes_added,
                *(nid for nid, _ in diff_res.nodes_updated),
                *diff_res.nodes_archived,
                *diff_res.nodes_merged,
                *(s for s, _, _ in diff_res.edges_changed),
                *(d for _, d, _ in diff_res.edges_changed),
                *(nid for nid, _ in diff_res.triggers_added),
            ]
        )
    )
    node_summaries = read_ui_node_summaries_readonly(cfg.db_path, affected_ids)

    # Read snapshot states once when needed for missing node titles or human-readable field changes
    before_nodes_map: dict[str, Node] = {}
    after_nodes_map: dict[str, Node] = {}
    missing_ids = [nid for nid in affected_ids if nid not in node_summaries]
    if missing_ids or diff_res.nodes_updated:
        before_state = snaps.read_snapshot(diff_res.from_ref)
        after_state = (
            live_l1
            if diff_res.to_ref == "WORKING"
            else snaps.read_snapshot(diff_res.to_ref)
        )
        before_nodes_map = {n.node_id: n for n in before_state.nodes}
        after_nodes_map = {n.node_id: n for n in after_state.nodes}
        for nid in missing_ids:
            sn = after_nodes_map.get(nid) or before_nodes_map.get(nid)
            if sn is not None:
                node_summaries[nid] = {
                    "node_id": sn.node_id,
                    "title": sn.title,
                    "trust_tier": sn.trust_tier,
                    "node_type": sn.node_type,
                    "status": sn.status,
                    "l0_status": sn.l0_status,
                }

    nodes_updated_entries: list[dict[str, Any]] = []
    for nid, fields in diff_res.nodes_updated:
        bn = before_nodes_map.get(nid)
        an = after_nodes_map.get(nid)
        changes: list[dict[str, Any]] = []
        if bn is not None and an is not None:
            for fname in fields:
                changes.append(
                    {
                        "field": fname,
                        "before": getattr(bn, fname, None),
                        "after": getattr(an, fname, None),
                    }
                )
        nodes_updated_entries.append(
            {"node_id": nid, "fields": list(fields), "changes": changes}
        )

    return {
        "ok": True,
        "from_ref": diff_res.from_ref,
        "to_ref": diff_res.to_ref,
        "is_empty": diff_res.is_empty,
        "changed_files": list(diff_res.changed_files),
        "nodes_added": list(diff_res.nodes_added),
        "nodes_updated": nodes_updated_entries,
        "nodes_archived": list(diff_res.nodes_archived),
        "nodes_merged": list(diff_res.nodes_merged),
        "edges_changed": [
            {"src_id": s, "dst_id": d, "relation_type": r}
            for s, d, r in diff_res.edges_changed
        ],
        "triggers_added": [
            {"node_id": nid, "normalized_phrase": phrase}
            for nid, phrase in diff_res.triggers_added
        ],
        "conflicts_added": list(diff_res.conflicts_added),
        "distinct_pairs_added": [list(pair) for pair in diff_res.distinct_pairs_added],
        "node_summaries": node_summaries,
        "raw_diff": diff_res.raw_diff if include_raw else None,
    }


def handle_rollback_plan(
    ctx: UIContext, body: Mapping[str, Any]
) -> dict[str, Any]:
    """POST /api/v1/rollback/plan — strictly read-only 4-rule rollback preview."""
    unknown = sorted(set(body) - {"ref", "requeue_events"})
    if unknown:
        raise ValidationError(f"Unknown field(s): {unknown}")
    raw_ref = body.get("ref")
    if not isinstance(raw_ref, str) or not raw_ref.strip():
        raise ValidationError("'ref' must be a non-empty git snapshot ref")
    ref = raw_ref.strip()
    validate_git_ref(ref)
    requeue_events = _validate_optional_bool(body, "requeue_events", default=True)

    cfg = _require_initialized_cfg(ctx)
    snaps = GitSnapshotStore(cfg.snapshots_dir)
    if not (cfg.snapshots_dir / ".git").is_dir():
        raise StorageError("Git snapshots repository is not initialized yet")

    with ReadOnlyRollbackPlanAdapter(cfg.db_path) as ro_store:
        running_count = ro_store.count_running_sleep_runs()
        try:
            plan = plan_rollback(
                ro_store,  # type: ignore[arg-type]
                snaps,
                ref,
                requeue_events=requeue_events,
            )
        except InvalidSnapshotRefError as exc:
            base_id = ro_store.get_snapshot_base_sleep_run_id()
            hint = (
                f" (snapshot_base_sleep_run_id={base_id}: pre-attach refs "
                "from single-.db attach are not available for rollback)"
                if base_id > 0
                else ""
            )
            raise InvalidSnapshotRefError(f"{exc}{hint}") from exc

    return {
        "ok": True,
        "plan": _rollback_plan_to_dict(
            plan,
            requeue_events=requeue_events,
            running_sleep_runs=running_count,
        ),
    }


def handle_rollback_execute(
    ctx: UIContext, body: Mapping[str, Any]
) -> dict[str, Any]:
    """POST /api/v1/rollback/execute — non-destructive L1 rollback strictly by canonical 40-hex target_sha."""
    unknown = sorted(set(body) - {"target_sha", "requeue_events"})
    if unknown:
        raise ValidationError(f"Unknown field(s): {unknown}")
    raw_sha = body.get("target_sha")
    if not isinstance(raw_sha, str) or not _FULL_SHA40_RE.match(raw_sha.strip()):
        raise ValidationError(
            "'target_sha' must be a canonical 40-character hex commit SHA from /api/v1/rollback/plan"
        )
    target_sha = raw_sha.strip().lower()
    requeue_events = _validate_optional_bool(body, "requeue_events", default=True)

    cfg = _require_initialized_cfg(ctx)

    with ctx.jobs.acquire_sync("rollback_execute"):
        with SQLiteStore(cfg.data_dir, analyzer=ctx.analyzer) as store:
            snaps = GitSnapshotStore(cfg.snapshots_dir)
            if not (cfg.snapshots_dir / ".git").is_dir():
                raise StorageError("Git snapshots repository is not initialized yet")
            result = execute_rollback(
                cfg.data_dir,
                store,
                snaps,
                target_sha,
                requeue_events=requeue_events,
                lock_timeout_sec=cfg.sleep.lock_timeout_sec,
                forgetting_cfg=cfg.forgetting,
            )
        ctx.clear_diff_cache()

    return {
        "ok": True,
        "plan": _rollback_plan_to_dict(
            result.plan,
            requeue_events=requeue_events,
        ),
        "checkpoint_ref": result.checkpoint_ref,
        "rollback_commit_ref": result.rollback_commit_ref,
        "rolled_back_run_ids": list(result.rolled_back_run_ids),
        "requeued_events_count": result.requeued_events_count,
        "rebuilt_fts_count": result.rebuilt_fts_count,
    }
