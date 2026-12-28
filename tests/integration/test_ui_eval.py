"""Step 3 integration & API tests for the Benchmark tab (`/api/v1/eval/...`).

Verifies:
- Strict isolation from `my_profile` (works when `my_profile` is uninitialized, never mutates it).
- All 9 GET/HEAD/POST routes, strict ID/path/query/body validation, CSRF protection, secret hygiene.
- Historical `runs/`, `sweeps/`, and old `checkpoint_fp != expected_archivist_fingerprint` support.
- Read-only checkpoint NodeDrawer endpoint (no DB sidecars or mutation).
- Background cancellable `eval_run` and `eval_build_checkpoints` jobs + 409 single-writer conflicts.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from ai_memory.cli.main import build_parser
from ai_memory.config import LLMProfileConfig, MemoryConfig, SleepConfig
from ai_memory.core.models import (
    NodeCreateInput,
    NodeSourceInput,
    StructuredResponse,
    TriggerInput,
)
from ai_memory.errors import LLMTransportError
from ai_memory.eval.checkpoints import build_checkpoints
from ai_memory.eval.dataset import load_dataset
from ai_memory.eval.runner import run_eval
from ai_memory.eval.sweep import run_1d_sweep
from ai_memory.nlp.analyzer import RuEnTextAnalyzer
from ai_memory.storage.sqlite_store import SQLiteStore
from ai_memory.ui.server import AIMemoryUIServer


def _headers(server: AIMemoryUIServer) -> dict[str, str]:
    base = server.url.rstrip("/")
    return {
        "X-AI-Memory-Token": server.csrf_token,
        "Origin": base,
        "Sec-Fetch-Site": "same-origin",
        "Content-Type": "application/json",
    }


def _poll_job(
    client: httpx.Client, job_id: str, *, timeout_sec: float = 20.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        r = client.get(f"/api/v1/jobs/{job_id}")
        assert r.status_code == 200
        last = r.json()["job"]
        if last["status"] != "running":
            return last
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out: {last}")


def _make_archivist_stub(
    *,
    block_event: threading.Event | None = None,
    entered_event: threading.Event | None = None,
    fail_with_secret: str | None = None,
):
    class _StubArchivist:
        def __init__(self, profile: LLMProfileConfig) -> None:
            self.profile = profile
            self.closed = False

        def chat_structured(
            self,
            messages: list[dict[str, Any]],
            schema_name: str,
            json_schema: dict[str, Any],
            temperature: float | None = None,
        ) -> StructuredResponse:
            if entered_event is not None:
                entered_event.set()
            if block_event is not None:
                block_event.wait(timeout=10.0)
            if fail_with_secret is not None:
                raise LLMTransportError(
                    f"Upstream connection failed using token {fail_with_secret}"
                )
            if "phase0" in schema_name:
                data: dict[str, Any] = {"turns": []}
            elif "phase1" in schema_name:
                data = {
                    "add_nodes": [],
                    "update_nodes": [],
                    "supersede_nodes": [],
                    "reconsider_rejected": [],
                    "add_edges": [],
                    "deprecate_edges": [],
                    "archive_nodes": [],
                    "propose_l0_candidates": [],
                }
            elif "phase2" in schema_name:
                data = {"merges": [], "distinct_marks": [], "keep_separate": []}
            elif "phase3" in schema_name:
                data = {"compressed_nodes": []}
            else:
                data = {}
            return StructuredResponse(
                data=data,
                raw_text=json.dumps(data, ensure_ascii=False),
                finish_reason="stop",
            )

        def close(self) -> None:
            self.closed = True

    return _StubArchivist


def _seed_synthetic_suite(
    bench_root: Path,
    *,
    suite_id: str = "demo_suite",
    old_fp: str = "aaaa1111bbbb2222cccc3333",
) -> dict[str, Any]:
    """Create a synthetic benchmark suite with 1 recall + 1 absent, an old checkpoint, 2 runs & 1 sweep."""
    suite_dir = bench_root / suite_id
    (suite_dir / "sources").mkdir(parents=True, exist_ok=True)
    src_path = suite_dir / "sources" / "01.md"
    src_path.write_text(
        "*User prompt: Зафиксируй решение: храним данные в SQLite WAL режиме.*\n\n"
        "Response: Зафиксировал, SQLite WAL.\n\n"
        "---\n\n"
        "*User prompt: Напомни, какой режим SQLite мы выбрали?*\n\n"
        "Response: Не помню.\n\n"
        "---\n\n"
        "*User prompt: Как дела сегодня?*\n\n"
        "Response: Всё хорошо.\n",
        encoding="utf-8",
    )
    sha1 = hashlib.sha256(src_path.read_bytes()).hexdigest()

    ds_payload = {
        "schema_version": 1,
        "suite_id": suite_id,
        "dataset_version": "v1",
        "sources": [{"id": "s1", "path": "sources/01.md", "sha256": sha1, "order": 1}],
        "cases": [
            {
                "case_id": "r01_sqlite_wal",
                "category": "recall",
                "title": "Выбор режима SQLite WAL",
                "source_id": "s1",
                "cut_msg_index": 2,
                "query_prompt": "Напомни, какой режим SQLite мы выбрали?",
                "evidence_refs": [
                    {
                        "source_id": "s1",
                        "msg_index": 0,
                        "role": "user",
                        "quote": "SQLite WAL режиме",
                    }
                ],
                "required_facts": [["sqlite"], ["wal"]],
            },
            {
                "case_id": "a01_small_talk",
                "category": "absent",
                "absent_subtype": "small_talk",
                "title": "Короткое приветствие",
                "source_id": "s1",
                "cut_msg_index": 4,
                "query_prompt": "Как дела сегодня?",
            },
        ],
    }
    (suite_dir / "dataset.json").write_text(
        json.dumps(ds_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Seed an "old" complete checkpoint under `old_fp` containing a real SQLite node
    analyzer = RuEnTextAnalyzer()
    cp_dir = suite_dir / "checkpoints" / old_fp
    cp_dir.mkdir(parents=True, exist_ok=True)

    node_id = "n_aabbccddeeff"
    for case_id in ("r01_sqlite_wal", "a01_small_talk"):
        tmp_work = cp_dir / f"_tmp_{case_id}"
        tmp_work.mkdir(parents=True, exist_ok=True)
        with SQLiteStore(tmp_work, analyzer=analyzer) as store:
            store.ensure_session("eval_src:s1", title="s1", source="eval_replay")
            ev0, _ = store.append_event(
                session_id="eval_src:s1",
                role="user",
                content="Зафиксируй решение: храним данные в SQLite WAL режиме.",
                source="eval_replay",
                external_id="eval:s1:0",
                sleep_status="processed",
            )
            store.append_event(
                session_id="eval_src:s1",
                role="assistant",
                content="Зафиксировал, SQLite WAL.",
                source="eval_replay",
                external_id="eval:s1:1",
                sleep_status="processed",
            )
            store.create_node(
                NodeCreateInput(
                    node_id=node_id,
                    node_type="decision",
                    title="Режим SQLite WAL",
                    beacon="SQLite WAL режим хранения",
                    n2_summary="Выбрано хранение данных в SQLite WAL режиме.",
                    n1_full="Утверждено решение: храним данные в SQLite WAL режиме.",
                    trust_tier="U",
                    created_event_seq=1,
                    sources=(NodeSourceInput(ev0.id, "SQLite WAL режиме"),),
                    triggers=(TriggerInput("SQLite WAL"), TriggerInput("режим SQLite")),
                )
            )
            dest_cp = cp_dir / f"cp_{case_id}.db"
            store.conn.execute("VACUUM INTO ?", (str(dest_cp),))

    # Map message keys to event_ids matching the seeded DB
    (cp_dir / "msg_event_map.json").write_text(
        json.dumps({"s1:0": 1, "s1:1": 2}, indent=2),
        encoding="utf-8",
    )
    (cp_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "suite_id": suite_id,
                "dataset_version": "v1",
                "fingerprint": old_fp,
                "archivist_model": "old-model-v0",
                "release": {"release_key": "v0.1.0-old"},
                "seq_mode": "turns",
                "forgetting_interval_turns": 50,
                "include_external": False,
                "created_at": "2026-12-27T10:00:00Z",
                "updated_at": "2026-12-27T10:05:00Z",
                "complete": True,
                "stopped_reason": None,
                "batches_done": 1,
                "batches_total": 1,
                "cases_total": 2,
                "completed_cases": ["r01_sqlite_wal", "a01_small_talk"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Produce 2 historical runs & 1 saved 1D sweep against `old_fp`
    ds = load_dataset(suite_dir)
    base_cfg = MemoryConfig(data_dir=bench_root / "_unused_cfg_dir")
    run_base = run_eval(
        suite_dir=suite_dir,
        dataset=ds,
        config=base_cfg,
        analyzer=analyzer,
        profile="all",
        mode="retrieval_only",
        checkpoint_fp=old_fp,
        label="hist-base",
        note="Old baseline run",
    )
    run_cand = run_eval(
        suite_dir=suite_dir,
        dataset=ds,
        config=base_cfg,
        analyzer=analyzer,
        profile="all",
        mode="retrieval_only",
        checkpoint_fp=old_fp,
        label="hist-cand",
        note="Candidate run",
    )
    sweep_rep = run_1d_sweep(
        suite_dir=suite_dir,
        dataset=ds,
        config=base_cfg,
        analyzer=analyzer,
        param_name="tau_gate",
        values=[0.35, 0.50],
        profile="memory_only",
        checkpoint_fp=old_fp,
        label="tau-sweep",
    )
    return {
        "suite_id": suite_id,
        "suite_dir": suite_dir,
        "old_fp": old_fp,
        "node_id": node_id,
        "run_base_id": run_base["run_id"],
        "run_cand_id": run_cand["run_id"],
        "sweep_id": sweep_rep["sweep_id"],
    }


def test_eval_ui_read_endpoints_uninitialized_profile_and_old_fp(tmp_path: Path) -> None:
    """All GET/HEAD eval endpoints work when my_profile is NOT initialized and show old fp runs/sweeps."""
    profile_dir = tmp_path / "uninit_profile"
    profile_dir.mkdir()
    bench_root = tmp_path / "benchmarks"
    seeded = _seed_synthetic_suite(bench_root)

    secret_key = "sk-super-secret-eval-key-999"
    cfg = MemoryConfig(
        data_dir=profile_dir,
        solver_llm=LLMProfileConfig(
            base_url="http://127.0.0.1:1235/v1",
            model="local-solver",
            api_key=secret_key,
        ),
        archivist_llm=LLMProfileConfig(
            base_url="http://127.0.0.1:1235/v1",
            model="local-archivist",
            api_key=secret_key,
        ),
    )

    with AIMemoryUIServer(
        cfg,
        config_path=profile_dir / "ai-memory.toml",
        benchmarks_dir=bench_root,
        port=0,
    ) as server:
        with httpx.Client(base_url=server.url, timeout=10.0) as client:
            # 1. GET & HEAD /api/v1/eval/suites
            r_suites = client.get("/api/v1/eval/suites")
            assert r_suites.status_code == 200
            assert r_suites.headers.get("cache-control") == "no-store"
            body = r_suites.json()
            assert body["ok"] is True
            assert body["profile_initialized"] is False
            assert secret_key not in r_suites.text
            assert body["llm_status"]["solver"]["model"] == "local-solver"
            assert body["llm_status"]["archivist"]["base_url"] == "http://127.0.0.1:1235/v1"
            assert len(body["suites"]) == 1
            s = body["suites"][0]
            assert s["suite_id"] == seeded["suite_id"]
            assert s["runs_count"] == 2
            assert s["sweeps_count"] == 1
            assert s["expected_archivist_fingerprint"] != seeded["old_fp"]
            assert len(s["checkpoints"]) == 1
            cp = s["checkpoints"][0]
            assert cp["fingerprint"] == seeded["old_fp"]
            assert cp["complete"] is True
            assert cp["matches_current_config"] is False
            assert cp["seq_mode"] == "turns"
            assert cp["release_key"] == "v0.1.0-old"

            r_head_suites = client.head("/api/v1/eval/suites")
            assert r_head_suites.status_code == 200
            assert r_head_suites.content == b""

            # 2. GET /runs & /runs/{run_id} (includes evidence_refs_by_case)
            r_runs = client.get(f"/api/v1/eval/suites/{seeded['suite_id']}/runs")
            assert r_runs.status_code == 200
            runs = r_runs.json()["runs"]
            assert len(runs) == 2

            r_run_detail = client.get(
                f"/api/v1/eval/suites/{seeded['suite_id']}/runs/{seeded['run_cand_id']}"
            )
            assert r_run_detail.status_code == 200
            rd = r_run_detail.json()
            assert rd["run"]["run_id"] == seeded["run_cand_id"]
            assert rd["run"]["checkpoint_fingerprint"] == seeded["old_fp"]
            assert "r01_sqlite_wal" in rd["evidence_refs_by_case"]
            assert rd["evidence_refs_by_case"]["r01_sqlite_wal"][0]["quote"] == "SQLite WAL режиме"

            # 3. GET /compare
            r_cmp = client.get(
                f"/api/v1/eval/suites/{seeded['suite_id']}/compare",
                params={"base": seeded["run_base_id"], "target": seeded["run_cand_id"]},
            )
            assert r_cmp.status_code == 200
            cmp_data = r_cmp.json()["compare"]
            assert cmp_data["base_run_id"] == seeded["run_base_id"]
            assert cmp_data["target_run_id"] == seeded["run_cand_id"]
            assert "memory_only" in cmp_data["profiles"]

            # 4. GET /sweeps & /sweeps/{sweep_id}
            r_sweeps = client.get(f"/api/v1/eval/suites/{seeded['suite_id']}/sweeps")
            assert r_sweeps.status_code == 200
            assert len(r_sweeps.json()["sweeps"]) == 1

            r_sw = client.get(
                f"/api/v1/eval/suites/{seeded['suite_id']}/sweeps/{seeded['sweep_id']}"
            )
            assert r_sw.status_code == 200
            sw_body = r_sw.json()["sweep"]
            assert sw_body["param_name"] == "tau_gate"
            assert len(sw_body["points"]) == 2

            # 5. Read-only checkpoint node detail (NEVER modifies cp_*.db or creates WAL sidecars)
            cp_db_path = (
                seeded["suite_dir"]
                / "checkpoints"
                / seeded["old_fp"]
                / "cp_r01_sqlite_wal.db"
            )
            mtime_before = cp_db_path.stat().st_mtime_ns
            size_before = cp_db_path.stat().st_size

            r_node = client.get(
                f"/api/v1/eval/suites/{seeded['suite_id']}/checkpoints/"
                f"{seeded['old_fp']}/r01_sqlite_wal/nodes/{seeded['node_id']}"
            )
            assert r_node.status_code == 200
            nd = r_node.json()
            assert nd["ok"] is True
            assert nd["read_only"] is True
            assert nd["node"]["node_id"] == seeded["node_id"]
            assert nd["node"]["title"] == "Режим SQLite WAL"
            assert len(nd["triggers"]) == 2
            assert len(nd["sources"]) == 1

            assert cp_db_path.stat().st_mtime_ns == mtime_before
            assert cp_db_path.stat().st_size == size_before
            assert not Path(f"{cp_db_path}-wal").exists()
            assert not Path(f"{cp_db_path}-shm").exists()

            # 6. my_profile was NEVER touched or created
            assert not (profile_dir / "memory.db").exists()


def test_eval_ui_security_validation_and_error_codes(tmp_path: Path) -> None:
    """Enforce CSRF, path traversal rejection, unknown keys, bool-as-int rejection, and 404s."""
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    bench_root = tmp_path / "benchmarks"
    seeded = _seed_synthetic_suite(bench_root)
    cfg = MemoryConfig(data_dir=profile_dir)

    with AIMemoryUIServer(
        cfg,
        config_path=profile_dir / "ai-memory.toml",
        benchmarks_dir=bench_root,
        port=0,
    ) as server:
        with httpx.Client(base_url=server.url, timeout=10.0) as client:
            hdrs = _headers(server)

            # Missing CSRF on POST -> 403
            r_nocsrf = client.post(
                f"/api/v1/eval/suites/{seeded['suite_id']}/run",
                json={"profile": "blind_spot_pending"},
            )
            assert r_nocsrf.status_code == 403
            assert r_nocsrf.json()["code"] == "invalid_csrf_token"

            # Path traversal via percent-encoded `..` -> 400
            r_trav = client.get("/api/v1/eval/suites/..%2Fetc/runs")
            assert r_trav.status_code == 400

            r_trav_run = client.get(
                f"/api/v1/eval/suites/{seeded['suite_id']}/runs/..%5Csecret"
            )
            assert r_trav_run.status_code == 400

            # Missing suite / run / sweep / node -> 404
            assert client.get("/api/v1/eval/suites/no_such_suite/runs").status_code == 404
            assert (
                client.get(
                    f"/api/v1/eval/suites/{seeded['suite_id']}/runs/missing_run_1"
                ).status_code
                == 404
            )
            assert (
                client.get(
                    f"/api/v1/eval/suites/{seeded['suite_id']}/sweeps/missing_sweep_1"
                ).status_code
                == 404
            )
            assert (
                client.get(
                    f"/api/v1/eval/suites/{seeded['suite_id']}/checkpoints/"
                    f"{seeded['old_fp']}/r01_sqlite_wal/nodes/n_000000000000"
                ).status_code
                == 404
            )

            # Duplicate query params on /compare -> 400
            r_dup = client.get(
                f"/api/v1/eval/suites/{seeded['suite_id']}/compare"
                f"?base={seeded['run_base_id']}&base={seeded['run_cand_id']}&target={seeded['run_cand_id']}"
            )
            assert r_dup.status_code == 400

            # Unknown keys & bool-as-int on POST /run -> 400
            r_unk = client.post(
                f"/api/v1/eval/suites/{seeded['suite_id']}/run",
                headers=hdrs,
                json={"profile": "blind_spot_pending", "evil": 1},
            )
            assert r_unk.status_code == 400

            r_bool = client.post(
                f"/api/v1/eval/suites/{seeded['suite_id']}/run",
                headers=hdrs,
                json={"profile": "blind_spot_pending", "forgetting_interval_turns": True},
            )
            assert r_bool.status_code == 400

            # bool-as-int on POST /checkpoints/build -> 400
            r_cp_bool = client.post(
                f"/api/v1/eval/suites/{seeded['suite_id']}/checkpoints/build",
                headers=hdrs,
                json={"limit_batches": True},
            )
            assert r_cp_bool.status_code == 400

            # Malformed sweep JSON -> 400 ValidationError (not 500), while /sweeps skips it cleanly
            broken_sweep = (
                bench_root / seeded["suite_id"] / "sweeps" / "broken_sweep.json"
            )
            broken_sweep.write_text("{not-valid-json", encoding="utf-8")
            r_bad_sw = client.get(
                f"/api/v1/eval/suites/{seeded['suite_id']}/sweeps/broken_sweep"
            )
            assert r_bad_sw.status_code == 400
            assert r_bad_sw.json()["code"] == "bad_request"
            r_list_sw = client.get(
                f"/api/v1/eval/suites/{seeded['suite_id']}/sweeps"
            )
            assert r_list_sw.status_code == 200
            assert all(
                s["sweep_id"] != "broken_sweep" for s in r_list_sw.json()["sweeps"]
            )


def test_eval_ui_background_run_with_old_checkpoint_fp_and_build_cancel_conflict(
    tmp_path: Path,
) -> None:
    """Test 202 eval_run on old checkpoint_fp, 409 single-writer conflict, cooperative cancel, and secret redaction."""
    profile_dir = tmp_path / "profile_uninit"
    profile_dir.mkdir()
    bench_root = tmp_path / "benchmarks"
    seeded = _seed_synthetic_suite(bench_root)

    secret_token = "sk-secret-archivist-xyz789"
    cfg = MemoryConfig(
        data_dir=profile_dir,
        archivist_llm=LLMProfileConfig(
            base_url="http://127.0.0.1:1235/v1",
            model="stub-archivist",
            api_key=secret_token,
        ),
        sleep=SleepConfig(max_phase_retries=1),
    )

    entered = threading.Event()
    release = threading.Event()
    mode_state = {"behavior": "block_then_ok"}

    def _factory(profile: LLMProfileConfig) -> Any:
        if mode_state["behavior"] == "block_then_ok":
            return _make_archivist_stub(
                block_event=release, entered_event=entered
            )(profile)
        return _make_archivist_stub(fail_with_secret=secret_token)(profile)

    with AIMemoryUIServer(
        cfg,
        config_path=profile_dir / "ai-memory.toml",
        benchmarks_dir=bench_root,
        port=0,
        llm_client_factory=_factory,
    ) as server:
        with httpx.Client(base_url=server.url, timeout=15.0) as client:
            hdrs = _headers(server)

            # 1. Start 0-LLM eval_run explicitly using the old checkpoint_fp while my_profile is uninitialized
            r_start = client.post(
                f"/api/v1/eval/suites/{seeded['suite_id']}/run",
                headers=hdrs,
                json={
                    "profile": "memory_only",
                    "mode": "retrieval_only",
                    "checkpoint_fp": seeded["old_fp"],
                    "label": "ui-old-fp",
                    "note": "Runs cleanly on old fp",
                },
            )
            assert r_start.status_code == 202
            job_id = r_start.json()["job_id"]
            done_job = _poll_job(client, job_id)
            assert done_job["status"] == "completed"
            assert done_job["kind"] == "eval_run"
            new_run_id = done_job["result"]["run_id"]
            assert new_run_id
            assert done_job["result"]["checkpoint_fingerprint"] == seeded["old_fp"]

            # Verify new run appears in GET /runs
            runs_after = client.get(
                f"/api/v1/eval/suites/{seeded['suite_id']}/runs"
            ).json()["runs"]
            assert any(r["run_id"] == new_run_id for r in runs_after)

            # 2. Start blocking eval_build_checkpoints -> verify 409 conflict & cooperative cancel!
            r_cp = client.post(
                f"/api/v1/eval/suites/{seeded['suite_id']}/checkpoints/build",
                headers=hdrs,
                json={"resume": False, "seq_mode": "turns", "forgetting_interval_turns": 50},
            )
            assert r_cp.status_code == 202
            cp_job_id = r_cp.json()["job_id"]
            assert entered.wait(timeout=5.0)

            # Concurrent eval_run while build_checkpoints is active -> 409 active_job_running
            r_conflict = client.post(
                f"/api/v1/eval/suites/{seeded['suite_id']}/run",
                headers=hdrs,
                json={"profile": "blind_spot_pending"},
            )
            assert r_conflict.status_code == 409
            assert r_conflict.json()["code"] == "active_job_running"

            # Request cooperative cancel & unblock worker
            r_cancel = client.post(f"/api/v1/jobs/{cp_job_id}/cancel", headers=hdrs, json={})
            assert r_cancel.status_code == 200
            release.set()

            cp_done = _poll_job(client, cp_job_id)
            assert cp_done["status"] in ("cancelled", "completed")
            if cp_done["status"] == "cancelled":
                assert cp_done["result"]["stopped_early"] is True

            # 3. Failing LLM error must redact api_key from job error payload!
            mode_state["behavior"] = "fail_secret"
            r_fail = client.post(
                f"/api/v1/eval/suites/{seeded['suite_id']}/checkpoints/build",
                headers=hdrs,
                json={"resume": False},
            )
            assert r_fail.status_code == 202
            failed_job = _poll_job(client, r_fail.json()["job_id"])
            assert failed_job["status"] == "failed"
            assert failed_job["error"] is not None
            assert secret_token not in json.dumps(failed_job["error"])

            # Still zero touch on my_profile
            assert not (profile_dir / "memory.db").exists()


def test_cli_ui_parser_accepts_benchmarks_dir(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "ui",
            "--data-dir",
            str(tmp_path / "prof"),
            "--benchmarks-dir",
            str(tmp_path / "benches"),
            "--no-browser",
        ]
    )
    assert args.command == "ui"
    assert args.benchmarks_dir == str(tmp_path / "benches")


def test_list_suites_skips_malformed_checkpoint_manifest_and_invalid_fp_dir(
    tmp_path: Path,
) -> None:
    """Malformed manifest JSON types or invalid checkpoint folder names must not break /suites."""
    profile_dir = tmp_path / "prof_malformed"
    profile_dir.mkdir()
    bench_root = tmp_path / "benchmarks"
    seeded = _seed_synthetic_suite(bench_root)

    # 1) Non-dict manifest JSON (list)
    bad_list_dir = seeded["suite_dir"] / "checkpoints" / "bad_list_fp"
    bad_list_dir.mkdir(parents=True, exist_ok=True)
    (bad_list_dir / "manifest.json").write_text("[1, 2, 3]", encoding="utf-8")

    # 2) Invalid checkpoint directory name (contains spaces)
    bad_name_dir = seeded["suite_dir"] / "checkpoints" / "bad fp name"
    bad_name_dir.mkdir(parents=True, exist_ok=True)
    (bad_name_dir / "manifest.json").write_text(
        json.dumps({"complete": True, "cases_total": 1}), encoding="utf-8"
    )

    # 3) Non-numeric cases_total string
    bad_type_dir = seeded["suite_dir"] / "checkpoints" / "bad_type_fp"
    bad_type_dir.mkdir(parents=True, exist_ok=True)
    (bad_type_dir / "manifest.json").write_text(
        json.dumps({"complete": True, "cases_total": "not_an_int", "completed_cases": None}),
        encoding="utf-8",
    )

    cfg = MemoryConfig(data_dir=profile_dir)
    with AIMemoryUIServer(
        cfg,
        config_path=profile_dir / "ai-memory.toml",
        benchmarks_dir=bench_root,
        port=0,
    ) as server:
        with httpx.Client(base_url=server.url, timeout=10.0) as client:
            res = client.get("/api/v1/eval/suites")
            assert res.status_code == 200
            suites = res.json()["suites"]
            assert len(suites) == 1
            fps = [c["fingerprint"] for c in suites[0]["checkpoints"]]
            assert fps == [seeded["old_fp"]]


def test_eval_fail_fast_missing_external_checkpoint_and_runtime_settings_propagation(
    tmp_path: Path,
) -> None:
    """Verify: (1) missing external cp_*.db fails fast BEFORE any LLM call; (2) kv_state max_history_tokens propagates to eval_run."""
    from ai_memory.eval.dataset import load_dataset
    from ai_memory.eval.runner import run_eval
    from ai_memory.errors import ValidationError
    from ai_memory.nlp.analyzer import RuEnTextAnalyzer

    profile_dir = tmp_path / "profile_init"
    profile_dir.mkdir()
    bench_root = tmp_path / "benchmarks"
    seeded = _seed_synthetic_suite(bench_root)

    # Add an `external` case to dataset.json WITHOUT creating cp_e01_ext.db in old_fp
    ds_path = seeded["suite_dir"] / "dataset.json"
    ds_obj = json.loads(ds_path.read_text(encoding="utf-8"))
    ds_obj["cases"].append(
        {
            "case_id": "e01_ext",
            "category": "external",
            "title": "Внешний кейс без чекпоинта",
            "source_id": "s1",
            "cut_msg_index": 4,
            "query_prompt": "Как дела сегодня?",
            "evidence_refs": [],
            "required_facts": [],
        }
    )
    ds_path.write_text(json.dumps(ds_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    # 1a. Direct run_eval(..., mode='retrieval_and_solver', include_external=True) must fail fast with 0 LLM calls
    solver_calls = {"count": 0}

    class _CountingSolver:
        def chat_with_tools(self, messages, tools=None):
            solver_calls["count"] += 1
            raise AssertionError("Solver must NOT be called when a checkpoint file is missing")

        def close(self) -> None:
            pass

    cfg = MemoryConfig(
        data_dir=profile_dir,
        solver_llm=LLMProfileConfig(
            base_url="http://127.0.0.1:1235/v1",
            model="stub-solver",
            api_key="",
        ),
    )
    ds_loaded = load_dataset(seeded["suite_dir"])
    try:
        run_eval(
            suite_dir=seeded["suite_dir"],
            dataset=ds_loaded,
            config=cfg,
            analyzer=RuEnTextAnalyzer(),
            profile="memory_only",
            mode="retrieval_and_solver",
            solver_llm=_CountingSolver(),  # type: ignore[arg-type]
            include_external=True,
            checkpoint_fp=seeded["old_fp"],
            save_to_runs=False,
        )
        raise AssertionError("Expected ValidationError for missing cp_e01_ext.db")
    except ValidationError as exc:
        assert "e01_ext" in str(exc)
    assert solver_calls["count"] == 0

    with AIMemoryUIServer(
        cfg,
        config_path=profile_dir / "ai-memory.toml",
        benchmarks_dir=bench_root,
        port=0,
    ) as server:
        with httpx.Client(base_url=server.url, timeout=15.0) as client:
            hdrs = _headers(server)

            # 1b. HTTP POST /run with include_external=True on old_fp must fail synchronously with 400 (no 202 job)
            r_miss = client.post(
                f"/api/v1/eval/suites/{seeded['suite_id']}/run",
                headers=hdrs,
                json={
                    "profile": "memory_only",
                    "mode": "retrieval_only",
                    "checkpoint_fp": seeded["old_fp"],
                    "include_external": True,
                },
            )
            assert r_miss.status_code == 400
            assert "e01_ext" in r_miss.json()["message"]

            # 2. Initialize profile, update runtime max_history_tokens in kv_state (NOT ai-memory.toml),
            #    and verify eval_run uses the updated max_history_tokens=2048.
            r_init = client.post("/api/v1/profile/init", headers=hdrs, json={})
            assert r_init.status_code == 200
            r_rt = client.patch(
                "/api/v1/config/runtime",
                headers=hdrs,
                json={"updates": {"max_history_tokens": 2048}},
            )
            assert r_rt.status_code == 200

            r_run = client.post(
                f"/api/v1/eval/suites/{seeded['suite_id']}/run",
                headers=hdrs,
                json={
                    "profile": "realistic_post_sleep",
                    "mode": "retrieval_only",
                    "checkpoint_fp": seeded["old_fp"],
                    "include_external": False,
                    "label": "rt-hist-2048",
                },
            )
            assert r_run.status_code == 202
            job = _poll_job(client, r_run.json()["job_id"])
            assert job["status"] == "completed", job
            new_run_id = job["result"]["run_id"]
            run_doc = client.get(
                f"/api/v1/eval/suites/{seeded['suite_id']}/runs/{new_run_id}"
            ).json()["run"]
            assert run_doc["config_snapshot"]["projection"]["max_history_tokens"] == 2048


def test_step41_eval_previews_thresholds_and_legacy_solver_enrichment(
    tmp_path: Path,
) -> None:
    """Verify lazy checkpoint /previews endpoint, retrieval_thresholds, and legacy +Solver enrichment via HTTP."""
    profile_dir = tmp_path / "prof_s41"
    profile_dir.mkdir()
    bench_root = tmp_path / "benchmarks"
    seeded = _seed_synthetic_suite(bench_root)

    # Seed a legacy +Solver run without solver_summary in runs/
    legacy_run_id = "20261228-120000_legacy-solver"
    legacy_doc = {
        "schema_version": 1,
        "run_id": legacy_run_id,
        "created_at": "2026-12-28T12:00:00Z",
        "suite_id": seeded["suite_id"],
        "dataset_version": "v1",
        "label": "legacy-solver",
        "note": "",
        "mode": "retrieval_and_solver",
        "profiles": ["memory_only"],
        "cancelled": False,
        "duration_sec": 12.5,
        "release": {"release_key": "v0.1.0-dev", "git_dirty": False},
        "checkpoint_fingerprint": seeded["old_fp"],
        "config_snapshot": {
            "retrieval": {
                "tau_gate": 0.42,
                "seed_min_score": 0.33,
                "tau_pending": 0.51,
            }
        },
        "profile_summaries": {
            "memory_only": {
                "profile": "memory_only",
                "cases_evaluated": 2,
                "composite_score": 50.0,
                "partial": False,
                "l0_candidates_total": 0,
                "buckets": {
                    "recall-long": {
                        "count": 1,
                        "pass_prompt_rate": 0.0,
                        "pass_expandable_rate": 1.0,
                        "l1_recalled_rate": 1.0,
                        "mean_delivery_score": 0.6,
                        "mean_fact_coverage_direct": 0.0,
                        "mean_fact_coverage_expandable": 1.0,
                        "mean_snr": 0.5,
                        "mean_injected_tokens": 100.0,
                    },
                    "absent": {
                        "count": 1,
                        "zero_inject_rate": 1.0,
                        "soft_noise_count": 0,
                        "false_inject_count": 0,
                        "mean_noise_tokens": 0.0,
                    },
                },
                "outcome_counts": {"HIT_BEACON_EXPANDABLE": 1, "TN_CLEAN_ZERO_INJECT": 1},
                "failure_counts": {},
            }
        },
        "profile_results": {
            "memory_only": [
                {
                    "case_id": "r01_sqlite_wal",
                    "title": "Выбор режима SQLite WAL",
                    "category": "recall",
                    "absent_subtype": None,
                    "bucket": "recall-long",
                    "outcome": "HIT_BEACON_EXPANDABLE",
                    "l1_failure_reason": None,
                    "pass_prompt": False,
                    "pass_expandable": True,
                    "clean_tn": None,
                    "delivery_score": 0.6,
                    "fact_coverage_direct": 0.0,
                    "fact_coverage_expandable": 1.0,
                    "fact_matches_direct": [False, False],
                    "fact_matches_expandable": [True, True],
                    "provenance_matched": True,
                    "beacon_has_cue": True,
                    "n2_detail_truncated": False,
                    "l1_also_recalled": True,
                    "in_history_window": False,
                    "snr": 0.5,
                    "injected_tokens": 100,
                    "gate_passed": True,
                    "gate_score": 0.71,
                    "matched_target_node_ids": [seeded["node_id"]],
                    "required_facts": [["sqlite"], ["wal"]],
                    "trace": {"recalled_memory_xml": "", "pending_fallback_xml": ""},
                    "solver": {
                        "answer": "Мы выбрали хранение данных в SQLite WAL режиме.",
                        "expanded_node_ids": [seeded["node_id"]],
                        "deterministic_outcome": None,
                        "heuristic_flags": [],
                    },
                },
                {
                    "case_id": "a01_mars",
                    "title": "Марс",
                    "category": "absent",
                    "absent_subtype": "natural_absent",
                    "bucket": "absent",
                    "outcome": "TN_CLEAN_ZERO_INJECT",
                    "l1_failure_reason": None,
                    "pass_prompt": True,
                    "pass_expandable": True,
                    "clean_tn": True,
                    "delivery_score": 1.0,
                    "fact_coverage_direct": None,
                    "fact_coverage_expandable": None,
                    "fact_matches_direct": [],
                    "fact_matches_expandable": [],
                    "provenance_matched": False,
                    "snr": 1.0,
                    "injected_tokens": 0,
                    "gate_passed": False,
                    "gate_score": 0.12,
                    "matched_target_node_ids": [],
                    "required_facts": [],
                    "trace": {"recalled_memory_xml": "", "pending_fallback_xml": ""},
                    "solver": {
                        "answer": "В памяти нет упоминаний про Марс.",
                        "expanded_node_ids": [],
                        "deterministic_outcome": None,
                        "heuristic_flags": [],
                    },
                },
            ]
        },
    }
    (seeded["suite_dir"] / "runs" / f"{legacy_run_id}.json").write_text(
        json.dumps(legacy_doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    cfg = MemoryConfig(data_dir=profile_dir)
    with AIMemoryUIServer(
        cfg,
        config_path=profile_dir / "ai-memory.toml",
        benchmarks_dir=bench_root,
        port=0,
    ) as server:
        with httpx.Client(base_url=server.url, timeout=10.0) as client:
            # 1. GET /runs enriches legacy +Solver run summary on the fly
            runs = client.get(f"/api/v1/eval/suites/{seeded['suite_id']}/runs").json()["runs"]
            leg_item = next(r for r in runs if r["run_id"] == legacy_run_id)
            assert "solver_summary" in leg_item["profile_summaries"]["memory_only"]
            assert leg_item["profile_summaries"]["memory_only"]["solver_summary"]["answer_pass_rate"] == 1.0

            # 2. GET /runs/{id} returns retrieval_thresholds and enriched solver_summary
            r_get = client.get(
                f"/api/v1/eval/suites/{seeded['suite_id']}/runs/{legacy_run_id}"
            )
            assert r_get.status_code == 200
            d_get = r_get.json()
            assert d_get["retrieval_thresholds"] == {
                "tau_gate": 0.42,
                "seed_min_score": 0.33,
                "tau_pending": 0.51,
            }
            assert d_get["run"]["profile_summaries"]["memory_only"]["solver_summary"]["rescued_by_expand_count"] == 1

            # 3. Lazy /previews endpoint (GET + HEAD + validation)
            prev_url = (
                f"/api/v1/eval/suites/{seeded['suite_id']}/checkpoints/"
                f"{seeded['old_fp']}/r01_sqlite_wal/previews"
            )
            r_prev = client.get(prev_url, params={"ids": seeded["node_id"]})
            assert r_prev.status_code == 200
            previews = r_prev.json()["previews"]
            assert seeded["node_id"] in previews
            assert previews[seeded["node_id"]]["title"]
            assert "n1_preview" in previews[seeded["node_id"]]

            r_head = client.head(prev_url, params={"ids": seeded["node_id"]})
            assert r_head.status_code == 200
            assert r_head.content == b""

            # Missing/empty ids -> 400; >100 ids -> 400; missing checkpoint -> 404
            assert client.get(prev_url).status_code == 400
            assert client.get(prev_url, params={"ids": ""}).status_code == 400
            many_ids = ",".join(f"n_{i}" for i in range(105))
            assert client.get(prev_url, params={"ids": many_ids}).status_code == 400
            assert (
                client.get(
                    f"/api/v1/eval/suites/{seeded['suite_id']}/checkpoints/{seeded['old_fp']}/missing_case/previews",
                    params={"ids": seeded["node_id"]},
                ).status_code
                == 404
            )



