"""Stage U3 integration & API tests: chat turns, expand_node, TurnTrace, background sleep & polling."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from ai_memory.config import LLMProfileConfig, MemoryConfig, SleepConfig
from ai_memory.core.models import (
    ChatTurnResponse,
    NodeCreateInput,
    NodeSourceInput,
    StructuredResponse,
    ToolCall,
    TriggerInput,
)
from ai_memory.errors import LLMTransportError
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.sqlite_store import SQLiteStore
from ai_memory.ui.server import AIMemoryUIServer


def _headers(
    server: AIMemoryUIServer,
    *,
    content_type: str | None = None,
) -> dict[str, str]:
    base = server.url.rstrip("/")
    hdrs = {
        "X-AI-Memory-Token": server.csrf_token,
        "Origin": base,
        "Sec-Fetch-Site": "same-origin",
    }
    if content_type is not None:
        hdrs["Content-Type"] = content_type
    return hdrs


def _poll_job_until_done(
    client: httpx.Client, job_id: str, *, timeout_sec: float = 15.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_job: dict[str, Any] = {}
    while time.monotonic() < deadline:
        r = client.get(f"/api/v1/jobs/{job_id}")
        assert r.status_code == 200
        last_job = r.json()["job"]
        if last_job["status"] != "running":
            return last_job
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_sec}s: {last_job}")


class _MockU3LLMClient:
    """Deterministic LLM stub supporting Solver tool loop + Archivist Phase 0-3 + blocking gates."""

    def __init__(
        self,
        profile: LLMProfileConfig,
        *,
        on_chat: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], ChatTurnResponse]
        | None = None,
        on_structured: Callable[[str, list[dict[str, Any]]], dict[str, Any]] | None = None,
    ) -> None:
        self.profile = profile
        self._on_chat = on_chat
        self._on_structured = on_structured
        self.closed = False

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ChatTurnResponse:
        if self._on_chat is not None:
            return self._on_chat(messages, tools)
        return ChatTurnResponse(content="Обычный ответ ассистента.")

    def chat_structured(
        self,
        messages: list[dict[str, Any]],
        schema_name: str,
        json_schema: dict[str, Any],
    ) -> StructuredResponse:
        if self._on_structured is not None:
            data = self._on_structured(schema_name, messages)
        else:
            data = _empty_phase_payload(schema_name)
        return StructuredResponse(data=data, raw_text=json.dumps(data, ensure_ascii=False))

    def close(self) -> None:
        self.closed = True


def _empty_phase_payload(schema_name: str) -> dict[str, Any]:
    if "phase0" in schema_name:
        return {"used_nodes": []}
    if "phase1" in schema_name:
        return {
            "add_nodes": [],
            "update_nodes": [],
            "supersede_nodes": [],
            "reconsider_rejected": [],
            "add_edges": [],
            "deprecate_edges": [],
            "archive_nodes": [],
            "propose_l0_candidates": [],
        }
    if "phase2" in schema_name:
        return {"merge_nodes": [], "distinct_marks": []}
    if "phase3" in schema_name:
        return {"compressed_nodes": []}
    return {}


def _seed_profile_with_node(data_dir: Path) -> str:
    data_dir.mkdir(parents=True, exist_ok=True)
    with SQLiteStore(data_dir) as store:
        store.init_profile_metadata()
        store.ensure_session("sess_seed", title="Настройка среды", source="cli_chat")
        ev, _ = store.append_event(
            session_id="sess_seed",
            role="user",
            content="Наш локальный LM Studio всегда работает на порту 1235.",
            source="cli_chat",
            increment_seq=True,
            sleep_status="processed",
        )
        node_id = "n_lmstudio_port"
        store.create_node(
            NodeCreateInput(
                node_id=node_id,
                node_type="fact",
                title="Порт локального LM Studio",
                beacon="Порт LM Studio 1235",
                n2_summary="Локальный сервер LM Studio настроен на порт 1235.",
                n1_full="Наш локальный LM Studio всегда работает на порту 1235.",
                trust_tier="U",
                epistemic_status="confirmed",
                created_event_seq=ev.event_seq,
                sources=(
                    NodeSourceInput(
                        event_id=ev.id,
                        evidence_quote="локальный LM Studio всегда работает на порту 1235",
                    ),
                ),
                triggers=(
                    TriggerInput(raw_phrase="LM Studio"),
                    TriggerInput(raw_phrase="порт"),
                ),
            )
        )
        l1 = store.export_l1_snapshot()
    GitSnapshotStore(data_dir / "snapshots").ensure_initialized(initial_state=l1)
    return node_id


def test_u3_chat_turn_expand_node_trace_ram_and_l2_fallback(tmp_path: Path) -> None:
    data_dir = tmp_path / "prof_chat"
    node_id = _seed_profile_with_node(data_dir)
    cfg = MemoryConfig(data_dir=data_dir)

    tool_calls_made = 0

    def _on_chat(
        messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> ChatTurnResponse:
        nonlocal tool_calls_made
        has_tool_result = any(m.get("role") == "tool" for m in messages)
        if not has_tool_result and tools:
            tool_calls_made += 1
            return ChatTurnResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        call_id="tc_expand_1",
                        name="expand_node",
                        arguments_json=json.dumps({"node_id": node_id}),
                    ),
                ),
            )
        return ChatTurnResponse(
            content="Локальный LM Studio работает на порту 1235."
        )

    with AIMemoryUIServer(
        cfg,
        config_path=data_dir / "ai-memory.toml",
        host="127.0.0.1",
        port=0,
        llm_client_factory=lambda prof: _MockU3LLMClient(prof, on_chat=_on_chat),
    ) as srv:
        with httpx.Client(base_url=srv.url, timeout=15.0) as client:
            # 1. Start online chat turn -> 202 Accepted
            r_start = client.post(
                "/api/v1/chat/turns",
                json={
                    "session_id": "ui_chat_demo",
                    "message": "Какой порт у нашего локального LM Studio?",
                    "no_memory": False,
                    "projection_mode": "gradient",
                },
                headers=_headers(srv),
            )
            assert r_start.status_code == 202
            job_id = r_start.json()["job_id"]

            job = _poll_job_until_done(client, job_id)
            assert job["status"] == "completed"
            assert tool_calls_made == 1
            res = job["result"]
            assert res["answer"] == "Локальный LM Studio работает на порту 1235."
            assert res["session_id"] == "ui_chat_demo"
            asst_id = res["assistant_event_id"]
            assert isinstance(asst_id, int) and asst_id > 0

            tr = res["trace"]
            assert tr["gate_passed"] is True
            assert node_id in tr["expanded_node_ids"]
            assert any(h["node_id"] == node_id for h in tr["candidate_hits"])
            assert tr["node_summaries"][node_id]["title"] == "Порт локального LM Studio"
            assert "total" in tr["timings_ms"]

            # 2. Sessions list includes new session with turn_count=1
            r_sess = client.get("/api/v1/sessions?limit=50")
            assert r_sess.status_code == 200
            sessions = r_sess.json()["sessions"]
            ui_sess = next(s for s in sessions if s["session_id"] == "ui_chat_demo")
            assert ui_sess["turn_count"] == 1
            assert ui_sess["message_count"] == 2

            # 3. Session messages exclude internal tool rows & include has_full_trace=True + context_status
            r_msgs = client.get("/api/v1/sessions/ui_chat_demo/messages")
            assert r_msgs.status_code == 200
            msgs_payload = r_msgs.json()
            assert len(msgs_payload["messages"]) == 2
            assert [m["role"] for m in msgs_payload["messages"]] == ["user", "assistant"]
            assert msgs_payload["messages"][1]["has_full_trace"] is True
            assert msgs_payload["context_status"]["history_token_budget"] > 0

            # 4. Full TurnTrace from RAM buffer
            r_tr1 = client.get(f"/api/v1/traces/{asst_id}")
            assert r_tr1.status_code == 200
            assert r_tr1.json()["full_trace_available"] is True
            assert node_id in r_tr1.json()["trace"]["expanded_node_ids"]

            # 5. Simulate server restart (clear RAM buffer) -> L2 read-only fallback still works!
            srv.ctx.clear_profile_caches()
            r_tr2 = client.get(f"/api/v1/traces/{asst_id}")
            assert r_tr2.status_code == 200
            d_fb = r_tr2.json()
            assert d_fb["full_trace_available"] is False
            assert node_id in d_fb["trace"]["expanded_node_ids"]
            assert d_fb["trace"]["node_summaries"][node_id]["trust_tier"] == "U"

            # 6. Error handling: 404 on unknown session/trace/job, 400 on bad trace ID
            assert client.get("/api/v1/sessions/no_such_sess/messages").status_code == 404
            assert client.get("/api/v1/traces/999999").status_code == 404
            assert client.get("/api/v1/traces/abc").status_code == 400
            assert client.get("/api/v1/jobs/job_unknown").status_code == 404


def test_u3_background_sleep_progress_cancel_and_409_mutual_exclusion(tmp_path: Path) -> None:
    data_dir = tmp_path / "prof_sleep"
    data_dir.mkdir()
    # Configure small batches (2 events = 1 turn per batch) so 2 turns -> 2 batches
    cfg = MemoryConfig(
        data_dir=data_dir,
        sleep=SleepConfig(batch_max_events=2, batch_max_tokens=4000),
    )

    with SQLiteStore(data_dir) as store:
        store.init_profile_metadata()
        store.ensure_session("sess_multi", title="Multi batch", source="cli_chat")
        for i in (1, 2):
            ev_u, _ = store.append_event(
                session_id="sess_multi",
                role="user",
                content=f"Ход пользователя #{i}: обсуждаем локальную базу памяти.",
                source="cli_chat",
                increment_seq=True,
                sleep_status="pending",
            )
            store.append_event(
                session_id="sess_multi",
                role="assistant",
                content=f"Ответ ассистента #{i}: фиксируем детали.",
                source="cli_chat",
                event_seq=ev_u.event_seq,
                increment_seq=False,
                sleep_status="pending",
            )
    GitSnapshotStore(data_dir / "snapshots").ensure_initialized()

    batch1_entered = threading.Event()
    release_batch1 = threading.Event()
    phase1_calls = 0

    def _on_structured(schema_name: str, _messages: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal phase1_calls
        if "phase1" in schema_name:
            phase1_calls += 1
            if phase1_calls == 1:
                batch1_entered.set()
                release_batch1.wait(timeout=10.0)
        return _empty_phase_payload(schema_name)

    with AIMemoryUIServer(
        cfg,
        config_path=data_dir / "ai-memory.toml",
        host="127.0.0.1",
        port=0,
        llm_client_factory=lambda prof: _MockU3LLMClient(
            prof, on_structured=_on_structured
        ),
    ) as srv:
        with httpx.Client(base_url=srv.url, timeout=15.0) as client:
            # 1. Read-only sleep plan shows 4 pending events -> 2 planned batches
            r_plan = client.get("/api/v1/sleep/plan")
            assert r_plan.status_code == 200
            plan = r_plan.json()
            assert plan["pending_events"] == 4
            assert plan["total_batches"] == 2
            assert plan["planned_batches"] == 2
            assert plan["estimated_sleep_minutes"] > 0

            # 2. Start background sleep -> 202 Accepted
            r_start = client.post(
                "/api/v1/sleep/start",
                json={"max_batches": 5, "force_forgetting": False},
                headers=_headers(srv),
            )
            assert r_start.status_code == 202
            sleep_job_id = r_start.json()["job_id"]

            assert batch1_entered.wait(timeout=5.0), "Sleep batch 1 did not enter Phase 1"

            # 3. Active jobs endpoint reflects live progress (batch 1/2, phase P1)
            r_active = client.get("/api/v1/jobs/active")
            assert r_active.status_code == 200
            act = r_active.json()["active_job"]
            assert act is not None
            assert act["job_id"] == sleep_job_id
            assert act["kind"] == "sleep"
            assert act["status"] == "running"
            assert act["progress"]["batch_index"] == 1
            assert act["progress"]["batches_total"] == 2
            assert act["progress"]["phase"] == "P1"

            # 4. Mutual exclusion: chat turn AND second sleep start BOTH get 409 Conflict!
            r_chat_409 = client.post(
                "/api/v1/chat/turns",
                json={"session_id": "sess_multi", "message": "Конкурентный ход"},
                headers=_headers(srv),
            )
            assert r_chat_409.status_code == 409
            assert r_chat_409.json()["code"] == "active_job_running"

            r_sleep_409 = client.post(
                "/api/v1/sleep/start",
                json={},
                headers=_headers(srv),
            )
            assert r_sleep_409.status_code == 409
            assert r_sleep_409.json()["code"] == "active_job_running"

            # 5. Request cooperative cancel between batches
            r_cancel = client.post(
                f"/api/v1/jobs/{sleep_job_id}/cancel",
                json={},
                headers=_headers(srv),
            )
            assert r_cancel.status_code == 200
            assert r_cancel.json()["cancel_requested"] is True

            # Release batch 1 -> batch 1 commits cleanly, batch 2 is skipped!
            release_batch1.set()
            final_job = _poll_job_until_done(client, sleep_job_id)
            assert final_job["status"] == "cancelled"
            assert phase1_calls == 1
            rep = final_job["result"]
            assert rep["stopped_early"] is True
            assert rep["batches_executed"] == 1
            assert rep["total_events_processed"] == 2
            assert rep["pending_remaining"] == 2

            # Cancelling already finished job returns 400
            r_cancel_again = client.post(
                f"/api/v1/jobs/{sleep_job_id}/cancel",
                json={},
                headers=_headers(srv),
            )
            assert r_cancel_again.status_code == 400

            # Jobs active now shows None active and sleep job in recent_jobs
            r_act_after = client.get("/api/v1/jobs/active").json()
            assert r_act_after["active_job"] is None
            assert r_act_after["recent_jobs"][0]["job_id"] == sleep_job_id


def test_u3_chat_blocks_sleep_non_cancellable_and_secret_redaction(tmp_path: Path) -> None:
    data_dir = tmp_path / "prof_excl"
    _seed_profile_with_node(data_dir)
    secret_key = "sk-super-secret-u3-token"
    cfg = MemoryConfig(
        data_dir=data_dir,
        solver_llm=LLMProfileConfig(
            base_url="http://127.0.0.1:1235/v1",
            model="test-model",
            api_key=secret_key,
        ),
    )

    chat_entered = threading.Event()
    release_chat = threading.Event()
    fail_mode = {"fail": False}

    def _on_chat(
        _messages: list[dict[str, Any]], _tools: list[dict[str, Any]] | None
    ) -> ChatTurnResponse:
        if fail_mode["fail"]:
            raise LLMTransportError(f"Upstream rejected bearer {secret_key}")
        chat_entered.set()
        release_chat.wait(timeout=10.0)
        return ChatTurnResponse(content="Готово.")

    with AIMemoryUIServer(
        cfg,
        config_path=data_dir / "ai-memory.toml",
        host="127.0.0.1",
        port=0,
        llm_client_factory=lambda prof: _MockU3LLMClient(prof, on_chat=_on_chat),
    ) as srv:
        with httpx.Client(base_url=srv.url, timeout=15.0) as client:
            r_turn = client.post(
                "/api/v1/chat/turns",
                json={"session_id": "s1", "message": "Привет"},
                headers=_headers(srv),
            )
            assert r_turn.status_code == 202
            chat_job_id = r_turn.json()["job_id"]
            assert chat_entered.wait(timeout=5.0)

            # Sleep start blocked with 409 while chat_turn is running
            r_sl = client.post("/api/v1/sleep/start", json={}, headers=_headers(srv))
            assert r_sl.status_code == 409
            assert r_sl.json()["code"] == "active_job_running"

            # chat_turn is NOT cancellable -> 400
            r_can = client.post(
                f"/api/v1/jobs/{chat_job_id}/cancel", json={}, headers=_headers(srv)
            )
            assert r_can.status_code == 400

            release_chat.set()
            done = _poll_job_until_done(client, chat_job_id)
            assert done["status"] == "completed"

            # Verify secret redaction when background job fails
            fail_mode["fail"] = True
            r_fail = client.post(
                "/api/v1/chat/turns",
                json={"session_id": "s1", "message": "Триггер ошибки"},
                headers=_headers(srv),
            )
            assert r_fail.status_code == 202
            failed_job = _poll_job_until_done(client, r_fail.json()["job_id"])
            assert failed_job["status"] == "failed"
            assert failed_job["error"]["code"] == "llm_transport_error"
            assert secret_key not in failed_job["error"]["message"]
            assert "[REDACTED]" in failed_job["error"]["message"]


def test_u3_import_apply_start_sleep_and_security_head_routes(tmp_path: Path) -> None:
    data_dir = tmp_path / "prof_imp_sleep"
    cfg = MemoryConfig(data_dir=data_dir)

    with AIMemoryUIServer(
        cfg,
        config_path=data_dir / "ai-memory.toml",
        host="127.0.0.1",
        port=0,
        llm_client_factory=lambda prof: _MockU3LLMClient(prof),
    ) as srv:
        with httpx.Client(base_url=srv.url, timeout=15.0) as client:
            # Uninitialized read-only routes do NOT create memory.db
            assert client.get("/api/v1/sessions").json()["sessions"] == []
            assert client.get("/api/v1/sleep/plan").json()["initialized"] is False
            assert not (data_dir / "memory.db").exists()

            # HEAD checks
            assert client.head("/api/v1/jobs/active").status_code == 200
            assert client.head("/api/v1/sessions").status_code == 200
            assert client.head("/api/v1/sleep/plan").status_code == 200

            # CSRF required on U3 mutations
            assert client.post("/api/v1/chat/turns", json={"session_id": "s", "message": "x"}).status_code == 403
            assert client.post("/api/v1/sleep/start", json={}).status_code == 403
            assert client.post("/api/v1/jobs/job_123/cancel", json={}).status_code == 403

            # Initialize & import with start_sleep=1
            assert client.post("/api/v1/profile/init", json={}, headers=_headers(srv)).status_code == 200

            md_bytes = (
                "**User:** Сохраняем настройку кеширования префикса.\n\n"
                "**Assistant:** Принято, держим стабильный системный префикс.\n"
            ).encode("utf-8")

            # start_sleep=1 is NOT allowed on import/preview
            r_bad_pre = client.post(
                "/api/v1/import/preview?filename=chat.md&start_sleep=1",
                content=md_bytes,
                headers=_headers(srv, content_type="application/octet-stream"),
            )
            assert r_bad_pre.status_code == 400

            r_app = client.post(
                "/api/v1/import/apply?filename=chat.md&start_sleep=1",
                content=md_bytes,
                headers=_headers(srv, content_type="application/octet-stream"),
            )
            assert r_app.status_code == 200
            d_app = r_app.json()
            assert d_app["inserted_count"] == 2
            assert d_app["sleep_job_id"] is not None

            sleep_done = _poll_job_until_done(client, d_app["sleep_job_id"])
            assert sleep_done["status"] == "completed"
            assert sleep_done["result"]["pending_remaining"] == 0
            assert client.get("/api/v1/status").json()["counts"]["pending_events"] == 0


def test_u3_regressions_encoded_session_id_schema_guard_and_live_context_refresh(
    tmp_path: Path,
) -> None:
    """Regressions for U3 Code Critic Iter 3: %2F/%5C session_id, trace schema_version 409,
    runtime limits recalculating ContextStatus, and import appending into an active session."""
    import sqlite3
    from urllib.parse import quote

    from ai_memory.storage.migrations import CURRENT_SCHEMA_VERSION

    data_dir = tmp_path / "prof_u3_reg"
    _seed_profile_with_node(data_dir)
    cfg = MemoryConfig(data_dir=data_dir)

    with AIMemoryUIServer(
        cfg,
        config_path=data_dir / "ai-memory.toml",
        host="127.0.0.1",
        port=0,
        llm_client_factory=lambda prof: _MockU3LLMClient(prof),
    ) as srv:
        with httpx.Client(base_url=srv.url, timeout=15.0) as client:
            # 1. Import simple_json session whose conversation_id contains '/' and '\\'
            slash_sid = "team/backend\\sprint-42"
            payload_v1 = {
                "conversation_id": slash_sid,
                "title": "Спринт 42",
                "messages": [
                    {"role": "user", "content": "Первая реплика импорта."},
                    {"role": "assistant", "content": "Ответ на первую реплику."},
                ],
            }
            r_imp1 = client.post(
                "/api/v1/import/apply?filename=sprint42.json&format=simple_json",
                content=json.dumps(payload_v1, ensure_ascii=False).encode("utf-8"),
                headers=_headers(srv, content_type="application/octet-stream"),
            )
            assert r_imp1.status_code == 200
            assert r_imp1.json()["inserted_count"] == 2

            # Verify session appears in /sessions with '/' and '\' preserved
            expected_sid = f"import_json:{slash_sid}"
            sess_list = client.get("/api/v1/sessions").json()["sessions"]
            assert any(s["session_id"] == expected_sid for s in sess_list)

            # Encoded %2F and %5C must work strictly for session_id path segment
            enc_sid = quote(expected_sid, safe="")
            r_msgs1 = client.get(f"/api/v1/sessions/{enc_sid}/messages")
            assert r_msgs1.status_code == 200
            d_msgs1 = r_msgs1.json()
            assert d_msgs1["session_id"] == expected_sid
            assert len(d_msgs1["messages"]) == 2
            assistant_eid = d_msgs1["messages"][1]["event_id"]

            # Static path traversal must remain strictly blocked
            r_trav = client.get("/static/..%2Fserver.py")
            assert r_trav.status_code in (400, 403, 404)

            # 2. Appending new turns into the same open session via import/apply
            payload_v2 = {
                "conversation_id": slash_sid,
                "title": "Спринт 42",
                "messages": [
                    *payload_v1["messages"],
                    {"role": "user", "content": "Вторая дозагруженная реплика."},
                    {"role": "assistant", "content": "Ответ на вторую реплику."},
                ],
            }
            r_imp2 = client.post(
                "/api/v1/import/apply?filename=sprint42.json&format=simple_json",
                content=json.dumps(payload_v2, ensure_ascii=False).encode("utf-8"),
                headers=_headers(srv, content_type="application/octet-stream"),
            )
            assert r_imp2.status_code == 200
            assert r_imp2.json()["inserted_count"] == 2
            r_msgs2 = client.get(f"/api/v1/sessions/{enc_sid}/messages")
            assert r_msgs2.status_code == 200
            assert len(r_msgs2.json()["messages"]) == 4

            # 3. Runtime limits update immediately reflected in ContextStatus
            r_patch = client.patch(
                "/api/v1/config/runtime",
                json={"updates": {"max_history_tokens": 2048, "max_l0_tokens": 120}},
                headers=_headers(srv),
            )
            assert r_patch.status_code == 200
            r_msgs3 = client.get(f"/api/v1/sessions/{enc_sid}/messages")
            assert r_msgs3.status_code == 200
            cs = r_msgs3.json()["context_status"]
            assert cs["history_token_budget"] == 2048
            assert cs["max_l0_tokens"] == 120

            # 4. read_ui_trace_fallback_readonly rejects unsupported schema_version with 409
            conn = sqlite3.connect(str(data_dir / "memory.db"))
            try:
                conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION + 1}")
                conn.commit()
            finally:
                conn.close()

            r_trace_409 = client.get(f"/api/v1/traces/{assistant_eid}")
            assert r_trace_409.status_code == 409
            assert r_trace_409.json()["code"] == "unsupported_schema_version"
