"""Integration tests for Stage U4 Web UI API (L0, nodes, conflicts, history, diff, 2-step rollback)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx

from ai_memory.config import MemoryConfig
from ai_memory.core.models import (
    ConflictCandidate,
    NodeCreateInput,
    NodeSourceInput,
    TriggerInput,
)
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.migrations import CURRENT_SCHEMA_VERSION
from ai_memory.storage.sqlite_store import SQLiteStore
from ai_memory.ui.server import AIMemoryUIServer


def _headers(srv: AIMemoryUIServer) -> dict[str, str]:
    return {
        "Origin": srv.url.rstrip("/"),
        "X-AI-Memory-Token": srv.csrf_token,
        "Content-Type": "application/json",
    }


def _seed_u4_profile(data_dir: Path) -> dict[str, Any]:
    """Seed a rich L1/L2 profile with L0 pinned/candidate, archived node, edges, conflicts & sleep runs."""
    data_dir.mkdir(parents=True, exist_ok=True)
    with SQLiteStore(data_dir) as store:
        store.init_profile_metadata()
        store.ensure_session("s_u4", title="Архитектура U4", source="cli_chat")
        ev1, _ = store.append_event(
            session_id="s_u4",
            role="user",
            content="Ёлка и порт LM Studio всегда 1235, модель Qwen4 35B.",
            source="cli_chat",
            increment_seq=True,
            sleep_status="processed",
        )
        ev2, _ = store.append_event(
            session_id="s_u4",
            role="user",
            content="Память храним локально в SQLite WAL без облачных БД.",
            source="cli_chat",
            increment_seq=True,
            sleep_status="pending",
        )
        ev3, _ = store.append_event(
            session_id="s_u4",
            role="user",
            content="Старый эксперимент с Redis отклонён в пользу SQLite.",
            source="cli_chat",
            increment_seq=True,
            sleep_status="pending",
        )

        # Active U node (L0 pinned)
        store.create_node(
            NodeCreateInput(
                node_id="n_u4_pinned",
                node_type="decision",
                title="Локальное хранение SQLite WAL",
                beacon="SQLite WAL локально",
                n2_summary="Все данные памяти хранятся локально в SQLite WAL.",
                n1_full="Память храним локально в SQLite WAL без облачных БД.",
                trust_tier="U",
                epistemic_status="confirmed",
                l0_status="pinned",
                l0_pinned_event_id=ev2.id,
                created_event_seq=ev2.event_seq,
                sources=(
                    NodeSourceInput(
                        event_id=ev2.id,
                        evidence_quote="Память храним локально в SQLite WAL",
                    ),
                ),
                triggers=(TriggerInput(raw_phrase="SQLite WAL"),),
            )
        )

        # Active U node (L0 candidate — longer n1_full so pinning exceeds 100-token soft threshold in test)
        store.create_node(
            NodeCreateInput(
                node_id="n_u4_cand",
                node_type="fact",
                title="Ёлка и порт LM Studio",
                beacon="Порт LM Studio 1235",
                n2_summary="LM Studio работает локально на порту 1235.",
                n1_full=(
                    "Ёлка и порт LM Studio всегда 1235, модель Qwen4 35B A3B с включённым Flash Attention, "
                    "квантизацией V-кэша Q8_0, таймаутом чтения 360 секунд и строгим режимом JSON Schema "
                    "без отправки персональных данных и истории переписки на внешние облачные серверы."
                ),
                trust_tier="U",
                epistemic_status="confirmed",
                created_event_seq=ev1.event_seq,
                sources=(
                    NodeSourceInput(
                        event_id=ev1.id,
                        evidence_quote="порт LM Studio всегда 1235",
                    ),
                ),
                triggers=(
                    TriggerInput(raw_phrase="LM Studio"),
                    TriggerInput(raw_phrase="ёлка"),
                ),
            )
        )
        store.set_l0_candidate("n_u4_cand", reason="Критичный локальный порт для каждого запуска")

        # Active T node (for ambiguous_merge dismiss + distinct_pairs test)
        store.create_node(
            NodeCreateInput(
                node_id="n_u4_alt",
                node_type="fact",
                title="Локальный сервер инференса",
                beacon="Сервер инференса",
                n2_summary="Локальный сервер инференса для моделей Qwen.",
                n1_full="Локальный сервер инференса работает на порту 1235.",
                trust_tier="T",
                epistemic_status="confirmed",
                created_event_seq=ev1.event_seq,
                sources=(NodeSourceInput(event_id=ev1.id, evidence_quote="модель Qwen4 35B"),),
                triggers=(TriggerInput(raw_phrase="инференс"),),
            )
        )

        # Archived A node (for restore test)
        store.create_node(
            NodeCreateInput(
                node_id="n_u4_arch",
                node_type="rejected_option",
                title="Кэш в Redis",
                beacon="Отказ от Redis",
                n2_summary="Отказались от Redis в пользу встроенного SQLite.",
                n1_full="Старый эксперимент с Redis отклонён в пользу SQLite.",
                rationale="Лишняя внешняя зависимость и процесс.",
                trust_tier="A",
                epistemic_status="confirmed",
                created_event_seq=ev3.event_seq,
                sources=(NodeSourceInput(event_id=ev3.id, evidence_quote="Redis отклонён"),),
                triggers=(TriggerInput(raw_phrase="Redis"),),
            )
        )

        # Base snapshot before sleep_run #1
        snaps = GitSnapshotStore(data_dir / "snapshots")
        init_info = snaps.ensure_initialized(initial_state=store.export_l1_snapshot())

        # Create sleep_run #1 committing edge + archive of n_u4_arch + 3 conflicts
        run1 = store.create_sleep_run(pre_snapshot_ref=init_info.ref)
        store.apply_l1_mutations_atomic(
            sleep_run_id=run1.sleep_run_id,
            batch_event_ids=[ev2.id, ev3.id],
            add_edges=[
                {
                    "src_id": "n_u4_cand",
                    "dst_id": "n_u4_pinned",
                    "relation_type": "depends_on",
                    "trust_tier": "U",
                    "source_event_id": ev1.id,
                    "evidence_quote": "LM Studio и SQLite",
                    "prior_weight": 0.45,
                }
            ],
            archive_nodes=[{"node_id": "n_u4_arch"}],
            conflicts=[
                # 1. Valid active update conflict (for resolve)
                ConflictCandidate(
                    conflict_type="blocked_by_trust",
                    node_a_id="n_u4_cand",
                    node_b_id=None,
                    source_event_id=ev2.id,
                    fingerprint="fp_u4_resolve_ok",
                    description="Предложено уточнить заголовок U-узла из T-источника.",
                    proposed_payload={
                        "op_type": "update_node",
                        "op": {
                            "node_id": "n_u4_cand",
                            "title": "Порт локального LM Studio (1235)",
                            "n1_full": "Ёлка и порт LM Studio всегда 1235, модель Qwen4 35B.",
                        },
                    },
                ),
                # 2. Ambiguous merge conflict (for dismiss -> distinct_pairs)
                ConflictCandidate(
                    conflict_type="ambiguous_merge",
                    node_a_id="n_u4_cand",
                    node_b_id="n_u4_alt",
                    source_event_id=ev2.id,
                    fingerprint="fp_u4_dismiss_merge",
                    description="Похожие узлы про LM Studio и сервер инференса.",
                    proposed_payload={
                        "op_type": "merge_nodes",
                        "op": {
                            "keep_id": "n_u4_cand",
                            "drop_id": "n_u4_alt",
                        },
                    },
                ),
                # 3. Conflict targeting archived node (resolve must return 409)
                ConflictCandidate(
                    conflict_type="blocked_by_trust",
                    node_a_id="n_u4_arch",
                    node_b_id=None,
                    source_event_id=ev3.id,
                    fingerprint="fp_u4_resolve_archived",
                    description="Правка уже архивированного узла.",
                    proposed_payload={
                        "op_type": "update_node",
                        "op": {
                            "node_id": "n_u4_arch",
                            "title": "Не должно примениться",
                        },
                    },
                ),
            ],
        )
        post1 = snaps.save(
            f"sleep_run #{run1.sleep_run_id}",
            {"snapshot_kind": "sleep", "sleep_run_id": run1.sleep_run_id},
            store.export_l1_snapshot(),
        )
        store.finalize_sleep_run(
            run1.sleep_run_id, status="committed", post_snapshot_ref=post1.ref
        )

        confs = store.list_conflicts(status="open")
        by_fp = {c.fingerprint: c.conflict_id for c in confs}

    return {
        "init_sha": init_info.ref,
        "post1_sha": post1.ref,
        "run1_id": run1.sleep_run_id,
        "conf_resolve_ok": by_fp["fp_u4_resolve_ok"],
        "conf_dismiss_merge": by_fp["fp_u4_dismiss_merge"],
        "conf_resolve_archived": by_fp["fp_u4_resolve_archived"],
    }


def test_u4_l0_and_nodes_review_lifecycle(tmp_path: Path) -> None:
    data_dir = tmp_path / "prof_u4_l0_nodes"
    _seed_u4_profile(data_dir)
    cfg = MemoryConfig(data_dir=data_dir)

    with AIMemoryUIServer(cfg, config_path=data_dir / "ai-memory.toml", host="127.0.0.1", port=0) as srv:
        with httpx.Client(base_url=srv.url, timeout=15.0) as client:
            # 1. GET /l0 + HEAD /l0
            assert client.head("/api/v1/l0").status_code == 200
            r_l0 = client.get("/api/v1/l0")
            assert r_l0.status_code == 200
            d_l0 = r_l0.json()
            assert d_l0["initialized"] is True
            assert [n["node_id"] for n in d_l0["pinned"]] == ["n_u4_pinned"]
            assert [n["node_id"] for n in d_l0["candidates"]] == ["n_u4_cand"]
            assert d_l0["l0_budget_exceeded"] is False

            # Lower max_l0_tokens to 100 so pinning n_u4_cand triggers soft budget warning (no auto-compression!)
            assert (
                client.patch(
                    "/api/v1/config/runtime",
                    json={"updates": {"max_l0_tokens": 100}},
                    headers=_headers(srv),
                ).status_code
                == 200
            )
            r_pin = client.post(
                "/api/v1/l0/n_u4_cand/pin",
                json={"reason": "Важный локальный порт"},
                headers=_headers(srv),
            )
            assert r_pin.status_code == 200
            d_pin = r_pin.json()
            assert d_pin["node"]["l0_status"] == "pinned"
            assert d_pin["l0_budget_exceeded"] is True
            assert len(d_pin["warnings"]) == 1

            # Unpin with dismiss=False
            r_unpin = client.post(
                "/api/v1/l0/n_u4_cand/unpin",
                json={"dismiss": False},
                headers=_headers(srv),
            )
            assert r_unpin.status_code == 200
            assert r_unpin.json()["node"]["l0_status"] == "none"

            # Set candidate again and dismiss via /l0/{id}/dismiss
            with SQLiteStore(data_dir) as store:
                store.set_l0_candidate("n_u4_alt", reason="Тест отклонения")
            r_dis = client.post(
                "/api/v1/l0/n_u4_alt/dismiss",
                json={},
                headers=_headers(srv),
            )
            assert r_dis.status_code == 200
            assert r_dis.json()["node"]["l0_status"] == "dismissed"

            # 2. Nodes search: Cyrillic case-insensitive + yo->ye + status/tier filters
            assert client.head("/api/v1/nodes").status_code == 200
            r_q = client.get("/api/v1/nodes", params={"status": "active", "q": "елка"})
            assert r_q.status_code == 200
            assert [n["node_id"] for n in r_q.json()["nodes"]] == ["n_u4_cand"]

            r_arch = client.get("/api/v1/nodes", params={"status": "archived", "tier": "A"})
            assert r_arch.status_code == 200
            assert r_arch.json()["total"] == 1
            assert r_arch.json()["nodes"][0]["node_id"] == "n_u4_arch"

            # 'reconsidered' is a valid NodeStatus filter (returns 200, not 400)
            r_rec = client.get("/api/v1/nodes", params={"status": "reconsidered"})
            assert r_rec.status_code == 200
            assert r_rec.json()["total"] == 0

            # l0_status=non_l0 excludes pinned and candidate nodes cleanly
            r_non_l0 = client.get(
                "/api/v1/nodes", params={"status": "active", "l0_status": "non_l0"}
            )
            assert r_non_l0.status_code == 200
            non_l0_ids = {n["node_id"] for n in r_non_l0.json()["nodes"]}
            assert "n_u4_pinned" not in non_l0_ids
            assert "n_u4_alt" in non_l0_ids

            # 3. Full node detail card with neighbor_nodes, triggers, sources, edges
            r_card = client.get("/api/v1/nodes/n_u4_cand")
            assert r_card.status_code == 200
            card = r_card.json()
            assert card["node"]["node_id"] == "n_u4_cand"
            assert len(card["triggers"]) == 2
            assert len(card["sources"]) == 1
            assert card["sources"][0]["event_role"] == "user"
            assert len(card["outgoing_edges"]) == 1
            assert "n_u4_pinned" in card["neighbor_nodes"]
            assert card["neighbor_nodes"]["n_u4_pinned"]["title"] == "Локальное хранение SQLite WAL"

            # 404 on unknown node
            assert client.get("/api/v1/nodes/n_does_not_exist").status_code == 404

            # 4. Protect toggle (strict bool validation)
            assert (
                client.post(
                    "/api/v1/nodes/n_u4_alt/protect",
                    json={"protected": "yes"},
                    headers=_headers(srv),
                ).status_code
                == 400
            )
            r_prot = client.post(
                "/api/v1/nodes/n_u4_alt/protect",
                json={"protected": True},
                headers=_headers(srv),
            )
            assert r_prot.status_code == 200
            assert r_prot.json()["node"]["is_eviction_protected"] is True

            # 5. Restore archived node (409 on active node, 200 on archived)
            assert (
                client.post(
                    "/api/v1/nodes/n_u4_alt/restore",
                    json={},
                    headers=_headers(srv),
                ).status_code
                == 409
            )
            r_rest = client.post(
                "/api/v1/nodes/n_u4_arch/restore",
                json={},
                headers=_headers(srv),
            )
            assert r_rest.status_code == 200
            assert r_rest.json()["node"]["status"] == "active"


def test_u4_conflicts_resolve_dismiss_and_inactive_409(tmp_path: Path) -> None:
    data_dir = tmp_path / "prof_u4_confs"
    seed = _seed_u4_profile(data_dir)
    cfg = MemoryConfig(data_dir=data_dir)

    with AIMemoryUIServer(cfg, config_path=data_dir / "ai-memory.toml", host="127.0.0.1", port=0) as srv:
        with httpx.Client(base_url=srv.url, timeout=15.0) as client:
            assert client.head("/api/v1/conflicts").status_code == 200
            r_list = client.get("/api/v1/conflicts", params={"status": "open"})
            assert r_list.status_code == 200
            d_list = r_list.json()
            assert d_list["count"] == 3
            by_id = {c["conflict_id"]: c for c in d_list["conflicts"]}
            assert by_id[seed["conf_dismiss_merge"]]["node_a"]["title"] == "Ёлка и порт LM Studio"
            assert by_id[seed["conf_dismiss_merge"]]["node_b"]["title"] == "Локальный сервер инференса"

            # 1. Resolve conflict on active node succeeds
            r_res = client.post(
                f"/api/v1/conflicts/{seed['conf_resolve_ok']}/resolve",
                json={"note": "Подтвердил уточнённый заголовок"},
                headers=_headers(srv),
            )
            assert r_res.status_code == 200
            assert r_res.json()["conflict"]["status"] == "resolved"
            assert (
                client.get("/api/v1/nodes/n_u4_cand").json()["node"]["title"]
                == "Порт локального LM Studio (1235)"
            )

            # 2. Resolve conflict targeting archived node returns 409 ConflictStateError
            r_res_409 = client.post(
                f"/api/v1/conflicts/{seed['conf_resolve_archived']}/resolve",
                json={},
                headers=_headers(srv),
            )
            assert r_res_409.status_code == 409

            # 3. Dismiss ambiguous_merge writes canonical distinct_pairs
            r_dis = client.post(
                f"/api/v1/conflicts/{seed['conf_dismiss_merge']}/dismiss",
                json={"note": "Это разные сущности"},
                headers=_headers(srv),
            )
            assert r_dis.status_code == 200
            assert r_dis.json()["conflict"]["status"] == "dismissed"

            with SQLiteStore(data_dir) as store:
                l1 = store.export_l1_snapshot()
                dp_pairs = {(d.node_a, d.node_b) for d in l1.distinct_pairs}
                assert ("n_u4_alt", "n_u4_cand") in dp_pairs


def test_u4_history_diff_and_two_step_rollback(tmp_path: Path) -> None:
    data_dir = tmp_path / "prof_u4_rb"
    seed = _seed_u4_profile(data_dir)
    cfg = MemoryConfig(data_dir=data_dir)

    with AIMemoryUIServer(cfg, config_path=data_dir / "ai-memory.toml", host="127.0.0.1", port=0) as srv:
        with httpx.Client(base_url=srv.url, timeout=15.0) as client:
            # 1. History & Diff between HEAD~1..HEAD
            assert client.head("/api/v1/history").status_code == 200
            assert client.head("/api/v1/diff").status_code == 200
            r_hist = client.get("/api/v1/history", params={"limit": 10})
            assert r_hist.status_code == 200
            d_hist = r_hist.json()
            assert d_hist["head_ref"] == seed["post1_sha"]
            assert d_hist["root_ref"] == seed["init_sha"]
            assert len(d_hist["runs"]) == 1
            assert d_hist["runs"][0]["rollback_available"] is True
            assert d_hist["runs"][0]["is_pre_attach"] is False
            assert len(d_hist["snapshots"]) >= 2

            r_diff_commits = client.get(
                "/api/v1/diff",
                params={"from": seed["init_sha"], "to": seed["post1_sha"], "raw": "1"},
            )
            assert r_diff_commits.status_code == 200
            d_dc = r_diff_commits.json()
            assert d_dc["is_empty"] is False
            assert "n_u4_arch" in d_dc["nodes_archived"]
            assert "n_u4_arch" in d_dc["node_summaries"]
            assert d_dc["raw_diff"] and "nodes.jsonl" in d_dc["raw_diff"]

            # Invalid git ref -> 404
            assert (
                client.get("/api/v1/diff", params={"from": "../etc", "to": "HEAD"}).status_code
                == 404
            )

            # 2. Manual edit creates uncommitted HEAD..WORKING diff
            assert (
                client.post(
                    "/api/v1/nodes/n_u4_alt/protect",
                    json={"protected": True},
                    headers=_headers(srv),
                ).status_code
                == 200
            )
            r_diff_work = client.get("/api/v1/diff")
            assert r_diff_work.status_code == 200
            d_dw = r_diff_work.json()
            assert d_dw["to_ref"] == "WORKING"
            alt_upd = next(u for u in d_dw["nodes_updated"] if u["node_id"] == "n_u4_alt")
            assert any(
                c["field"] == "is_eviction_protected" and c["before"] is False and c["after"] is True
                for c in alt_upd["changes"]
            )

            # 3. 2-step Rollback: plan (read-only) -> execute (strict 40-char SHA only)
            r_plan = client.post(
                "/api/v1/rollback/plan",
                json={"ref": seed["init_sha"], "requeue_events": True},
                headers=_headers(srv),
            )
            assert r_plan.status_code == 200
            plan = r_plan.json()["plan"]
            assert plan["target_sha"] == seed["init_sha"]
            assert plan["has_manual_changes"] is True
            assert plan["sleep_run_ids_to_rollback"] == [seed["run1_id"]]
            assert plan["events_to_requeue_count"] == 2

            # Execute MUST reject mutable ref like HEAD~1
            r_bad_exec = client.post(
                "/api/v1/rollback/execute",
                json={"target_sha": "HEAD~1", "requeue_events": True},
                headers=_headers(srv),
            )
            assert r_bad_exec.status_code == 400

            # Execute with canonical 40-char target_sha succeeds non-destructively
            r_exec = client.post(
                "/api/v1/rollback/execute",
                json={"target_sha": plan["target_sha"], "requeue_events": True},
                headers=_headers(srv),
            )
            assert r_exec.status_code == 200
            res = r_exec.json()
            assert res["checkpoint_ref"] is not None  # manual-checkpoint-before-rollback saved!
            assert res["rollback_commit_ref"] is not None
            assert res["rolled_back_run_ids"] == [seed["run1_id"]]
            assert res["requeued_events_count"] == 2

            # n_u4_arch is active again and events are back in pending!
            assert client.get("/api/v1/nodes/n_u4_arch").json()["node"]["status"] == "active"
            assert client.get("/api/v1/status").json()["counts"]["pending_events"] == 2

            # 4. Planning rollback to rolled-back run1 post_sha warns about rolled_back ancestor
            r_plan_warn = client.post(
                "/api/v1/rollback/plan",
                json={"ref": seed["post1_sha"], "requeue_events": True},
                headers=_headers(srv),
            )
            assert r_plan_warn.status_code == 200
            assert r_plan_warn.json()["plan"]["requires_confirmation"] is True
            assert len(r_plan_warn.json()["plan"]["warnings"]) >= 1

            # 5. Pre-attach flag in history when snapshot_base_sleep_run_id >= run1_id
            conn = sqlite3.connect(str(data_dir / "memory.db"))
            try:
                conn.execute(
                    "UPDATE kv_state SET value = ? WHERE key = 'snapshot_base_sleep_run_id'",
                    (str(seed["run1_id"]),),
                )
                conn.commit()
            finally:
                conn.close()

            r_hist_pre = client.get("/api/v1/history").json()
            assert r_hist_pre["runs"][0]["is_pre_attach"] is True
            assert r_hist_pre["runs"][0]["rollback_available"] is False


def test_u4_uninitialized_readonly_csrf_and_schema_version_guard(tmp_path: Path) -> None:
    data_dir = tmp_path / "prof_u4_uninit"
    cfg = MemoryConfig(data_dir=data_dir)

    with AIMemoryUIServer(cfg, config_path=data_dir / "ai-memory.toml", host="127.0.0.1", port=0) as srv:
        with httpx.Client(base_url=srv.url, timeout=15.0) as client:
            # Read-only U4 endpoints return clean empty state without creating memory.db
            assert client.get("/api/v1/l0").json()["initialized"] is False
            assert client.get("/api/v1/nodes").json()["initialized"] is False
            assert client.get("/api/v1/conflicts").json()["initialized"] is False
            assert client.get("/api/v1/history").json()["initialized"] is False
            assert not (data_dir / "memory.db").exists()

            # CSRF required on all U4 mutating routes
            for path in (
                "/api/v1/l0/n_1/pin",
                "/api/v1/l0/n_1/unpin",
                "/api/v1/l0/n_1/dismiss",
                "/api/v1/nodes/n_1/restore",
                "/api/v1/nodes/n_1/protect",
                "/api/v1/conflicts/c_1/resolve",
                "/api/v1/conflicts/c_1/dismiss",
                "/api/v1/rollback/plan",
                "/api/v1/rollback/execute",
            ):
                assert client.post(path, json={}).status_code == 403

            # Initialize, then simulate future schema_version -> 409 on read-only U4 endpoints
            assert client.post("/api/v1/profile/init", json={}, headers=_headers(srv)).status_code == 200
            conn = sqlite3.connect(str(data_dir / "memory.db"))
            try:
                conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION + 1}")
                conn.commit()
            finally:
                conn.close()

            for path in ("/api/v1/l0", "/api/v1/nodes", "/api/v1/conflicts", "/api/v1/history"):
                r = client.get(path)
                assert r.status_code == 409
                assert r.json()["code"] == "unsupported_schema_version"


def test_step41_node_detail_edge_effective_weights_and_bridge_meta(
    tmp_path: Path,
) -> None:
    """GET /api/v1/nodes/{id} exposes Bayesian effective_weight, is_cross_cluster, is_bridge, and b_evict."""
    from ai_memory.storage.sqlite_store import SQLiteStore

    data_dir = tmp_path / "prof_bridge"
    cfg = MemoryConfig(data_dir=data_dir)
    with SQLiteStore(data_dir) as st:
        st.init_profile_metadata()
        now = "2026-12-28T00:00:00Z"
        for nid, title, cid in (
            ("n_hub", "Узел-мостик", "cluster_a"),
            ("n_a", "Сосед A", "cluster_a"),
            ("n_b", "Сосед B", "cluster_b"),
        ):
            st.conn.execute(
                """
                INSERT INTO nodes (
                    node_id, node_type, title, beacon, n2_summary, n1_full,
                    compression_profile, trust_tier, epistemic_status, status,
                    l0_status, cluster_id, activation_count, decay_score,
                    created_event_seq, last_activated_event_seq, sleep_cycles_survived,
                    created_at, updated_at
                ) VALUES (?, 'fact', ?, 'маяк', 'резюме', 'полный текст',
                          'default_k3', 'U', 'confirmed', 'active',
                          'none', ?, 5, -0.4, 1, 5, 1, ?, ?)
                """,
                (nid, title, cid, now, now),
            )
        st.conn.execute(
            """
            INSERT INTO edges (
                src_id, dst_id, relation_type, trust_tier, prior_weight,
                co_activation_count, transition_count, evidence_quote, status,
                created_at, updated_at
            ) VALUES
                ('n_hub', 'n_a', 'relates_to', 'U', 0.7, 3, 1, 'связь внутри A', 'active', ?, ?),
                ('n_hub', 'n_b', 'depends_on', 'U', 0.85, 0, 2, 'связь в кластер B', 'active', ?, ?)
            """,
            (now, now, now, now),
        )
        st.conn.commit()

    with AIMemoryUIServer(
        cfg, config_path=data_dir / "ai-memory.toml", host="127.0.0.1", port=0
    ) as srv:
        with httpx.Client(base_url=srv.url, timeout=10.0) as client:
            r = client.get("/api/v1/nodes/n_hub")
            assert r.status_code == 200
            d = r.json()
            assert d["node"]["is_bridge"] is True
            assert d["graph_meta"]["is_bridge"] is True
            assert d["graph_meta"]["b_evict"] == cfg.forgetting.b_evict
            assert d["graph_meta"]["deg_traversable"] == 2
            edges = {e["dst_id"]: e for e in d["outgoing_edges"]}
            assert edges["n_a"]["is_cross_cluster"] is False
            assert edges["n_b"]["is_cross_cluster"] is True
            assert 0.0 < edges["n_a"]["effective_weight"] <= 1.0
            assert 0.0 < edges["n_b"]["effective_weight"] <= 1.0
            assert edges["n_b"]["transition_count"] == 2
            assert edges["n_b"]["evidence_quote"] == "связь в кластер B"

    # Regression (MINOR-3): reverse_asymmetric_factor=0.0 excludes asymmetric incoming edges from deg_traversable
    from ai_memory.config import RetrievalConfig
    from ai_memory.storage.sqlite_store import read_ui_node_detail_readonly
    from ai_memory.ui.handlers.review import serialize_ui_node_detail

    nb_detail = read_ui_node_detail_readonly(data_dir / "memory.db", "n_b")
    assert nb_detail is not None
    ser_zero = serialize_ui_node_detail(
        nb_detail, retrieval_cfg=RetrievalConfig(reverse_asymmetric_factor=0.0)
    )
    assert ser_zero["graph_meta"]["deg_traversable"] == 0
    ser_pos = serialize_ui_node_detail(
        nb_detail, retrieval_cfg=RetrievalConfig(reverse_asymmetric_factor=0.45)
    )
    assert ser_pos["graph_meta"]["deg_traversable"] == 1


