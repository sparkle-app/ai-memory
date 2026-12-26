"""End-to-end tests for all 13 CLI commands in ai_memory.cli.main (§7.3)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from ai_memory.bench.runner import ScriptedLLMHarness, make_chat_response
from ai_memory.cli.main import run_cli
from ai_memory.config import LLMProfileConfig
from ai_memory.core.models import (
    ConflictCandidate,
    NodeCreateInput,
    NodeSourceInput,
    TriggerInput,
)
from ai_memory.core.ports import LLMClient
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.sqlite_store import SQLiteStore


def _invoke(
    argv: list[str],
    *,
    llm_responses: list[dict[str, Any]] | None = None,
    stdin_text: str = "",
) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    inp = io.StringIO(stdin_text)
    harnesses: list[ScriptedLLMHarness] = []

    def _factory(profile: LLMProfileConfig) -> LLMClient:
        h = ScriptedLLMHarness(list(llm_responses or []), profile=profile)
        harnesses.append(h)
        return h.client

    try:
        rc = run_cli(
            argv,
            llm_factory=_factory if llm_responses is not None else None,
            stdin=inp,
            stdout=out,
            stderr=err,
        )
    finally:
        for h in harnesses:
            h.close()
    return rc, out.getvalue(), err.getvalue()


def _empty_p1(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "add_nodes": [],
        "update_nodes": [],
        "supersede_nodes": [],
        "reconsider_rejected": [],
        "add_edges": [],
        "deprecate_edges": [],
        "archive_nodes": [],
        "propose_l0_candidates": [],
    }
    base.update(overrides)
    return base


def test_cli_init_config_chat_sleep_diff_history_rollback_and_repl(
    tmp_path: Path,
) -> None:
    """Exercises commands: init, config, chat (--message + REPL), sleep, diff, history, rollback."""
    data_dir = tmp_path / "prof"

    # 1. init --json
    rc, out, err = _invoke(["init", "--data-dir", str(data_dir), "--json"])
    assert rc == 0, err
    init_data = json.loads(out)
    assert init_data["schema_version"] == 1
    assert len(init_data["head_ref"]) == 40

    # 2. config show & config set (valid + invalid bool/range/unknown)
    rc, out, err = _invoke(["config", "show", "--data-dir", str(data_dir), "--json"])
    assert rc == 0, err
    cfg_data = json.loads(out)
    assert cfg_data["runtime_settings"]["max_history_tokens"] == 64000
    assert "api_key" not in out

    rc, out, err = _invoke(
        ["config", "set", "max_l0_tokens", "200", "--data-dir", str(data_dir), "--json"]
    )
    assert rc == 0, err
    assert json.loads(out) == {"key": "max_l0_tokens", "value": 200}

    # Invalid runtime settings rejected cleanly
    for bad_args in (
        ["config", "set", "max_l0_tokens", "true"],
        ["config", "set", "max_history_tokens", "100"],
        ["config", "set", "unknown_key", "42"],
        ["config", "set", "projection_mode", "invalid_mode"],
    ):
        rc_b, _, err_b = _invoke([*bad_args, "--data-dir", str(data_dir), "--json"])
        assert rc_b == 1
        assert json.loads(err_b)["ok"] is False

    # 3. chat --message --trace --json
    rc, out, err = _invoke(
        [
            "chat",
            "--data-dir",
            str(data_dir),
            "--session",
            "cli_s1",
            "--message",
            "Запомни: используем PostgreSQL 16.",
            "--trace",
            "--json",
        ],
        llm_responses=[make_chat_response("Запомнил про PostgreSQL 16.")],
    )
    assert rc == 0, err
    chat_data = json.loads(out)
    assert chat_data["answer"] == "Запомнил про PostgreSQL 16."
    assert chat_data["trace"]["gate_passed"] is False
    user_ev_id = chat_data["trace"]["user_event_id"]

    # 4. sleep --dry-run + live sleep
    rc, out, err = _invoke(
        ["sleep", "--data-dir", str(data_dir), "--dry-run", "--json"],
        llm_responses=[],
    )
    assert rc == 0, err
    assert json.loads(out)["dry_run"] is True
    assert json.loads(out)["pending_remaining"] == 2

    p1 = _empty_p1(
        add_nodes=[
            {
                "draft_id": "d_pg",
                "node_type": "decision",
                "title": "PostgreSQL 16",
                "n1_full": "Для продакшена используем PostgreSQL 16.",
                "rationale": None,
                "epistemic_status": "confirmed",
                "cluster_id": "db",
                "triggers": ["PostgreSQL 16"],
                "sources": [{"event_id": user_ev_id, "quote": "используем PostgreSQL 16"}],
                "propose_l0_reason": "Ключевая СУБД",
            }
        ]
    )
    p3 = {
        "compressed_nodes": [
            {
                "node_id": "d_pg",
                "n2_summary": "СУБД проекта — PostgreSQL 16.",
                "beacon": "PostgreSQL 16",
                "extra_levels": [],
            }
        ]
    }
    rc, out, err = _invoke(
        ["sleep", "--data-dir", str(data_dir), "--json"],
        llm_responses=[
            make_chat_response(json.dumps(p1, ensure_ascii=False)),
            make_chat_response(json.dumps(p3, ensure_ascii=False)),
        ],
    )
    assert rc == 0, err
    sleep_data = json.loads(out)
    assert sleep_data["runs"][0]["status"] == "committed"
    sleep1_pre = sleep_data["runs"][0]["pre_snapshot_ref"]

    # 5. diff (HEAD~1..HEAD + --raw)
    rc, out, err = _invoke(["diff", "--data-dir", str(data_dir), "--raw", "--json"])
    assert rc == 0, err
    diff_data = json.loads(out)
    assert diff_data["is_empty"] is False
    assert len(diff_data["nodes_added"]) == 1
    assert "raw_diff" in diff_data and "PostgreSQL 16" in diff_data["raw_diff"]
    pg_node_id = diff_data["nodes_added"][0]

    # 6. history --json
    rc, out, err = _invoke(["history", "--data-dir", str(data_dir), "--limit", "5", "--json"])
    assert rc == 0, err
    hist_data = json.loads(out)
    assert len(hist_data["runs"]) == 1
    assert hist_data["runs"][0]["rollback_available"] is True
    assert hist_data["runs"][0]["is_pre_attach"] is False

    # 7. Interactive REPL (/status, /trace, regular turn, /sleep, /exit)
    repl_in = "/status\n/trace on\nПривет!\n/sleep\n/exit\n"
    rc, out, err = _invoke(
        ["chat", "--data-dir", str(data_dir), "--session", "repl_s1", "--json"],
        llm_responses=[
            make_chat_response("Привет из REPL!"),
            make_chat_response(json.dumps(_empty_p1())),
        ],
        stdin_text=repl_in,
    )
    assert rc == 0, err
    repl_data = json.loads(out)
    assert repl_data["events"][0]["command"] == "/status"
    assert repl_data["events"][1]["command"] == "/trace"
    assert repl_data["events"][2]["answer"] == "Привет из REPL!"
    assert "trace" in repl_data["events"][2]
    assert repl_data["events"][3]["command"] == "/sleep"
    assert repl_data["events"][3]["sleep"]["runs"][0]["status"] == "no_op"

    # 8. rollback interactive cancel ('n') leaves node intact; '--yes' rolls back cleanly!
    rc_cancel, out_cancel, _ = _invoke(
        ["rollback", sleep1_pre, "--data-dir", str(data_dir), "--json"],
        stdin_text="n\n",
    )
    assert rc_cancel == 1
    assert json.loads(out_cancel)["executed"] is False
    with SQLiteStore(data_dir) as st:
        assert st.get_node(pg_node_id) is not None

    rc_rb, out_rb, err_rb = _invoke(
        ["rollback", sleep1_pre, "--data-dir", str(data_dir), "--yes", "--json"]
    )
    assert rc_rb == 0, err_rb
    rb_data = json.loads(out_rb)
    assert rb_data["executed"] is True
    assert 1 in rb_data["rolled_back_run_ids"]
    with SQLiteStore(data_dir) as st:
        assert st.get_node(pg_node_id) is None


def test_cli_l0_conflicts_node_import_and_profile_commands(tmp_path: Path) -> None:
    """Exercises commands: l0, conflicts, node, import, profile (verify/export/attach)."""
    data_dir = tmp_path / "prof2"
    rc, _, err = _invoke(["init", "--data-dir", str(data_dir)])
    assert rc == 0, err

    # Seed two U-nodes (one candidate, one archived) + 1 ambiguous_merge conflict
    with SQLiteStore(data_dir) as st:
        st.ensure_session("s_cli")
        ev, _ = st.append_event(
            session_id="s_cli", role="user", content="Узлы для теста CLI.", sleep_status="processed"
        )
        st.create_node(
            NodeCreateInput(
                node_id="n_one",
                node_type="fact",
                title="Узел Один",
                beacon="Узел Один",
                n2_summary="Узел Один.",
                n1_full="Длинный текст узла Один " * 25,
                trust_tier="U",
                l0_status="candidate",
                l0_candidate_reason="Очень важный узел",
                created_event_seq=1,
                sources=(NodeSourceInput(ev.id, "Узлы для теста CLI"),),
                triggers=(TriggerInput("узел один"),),
            )
        )
        st.create_node(
            NodeCreateInput(
                node_id="n_two",
                node_type="fact",
                title="Узел Два",
                beacon="Узел Два",
                n2_summary="Узел Два.",
                n1_full="Текст узла Два.",
                trust_tier="U",
                status="archived",
                created_event_seq=1,
                sources=(NodeSourceInput(ev.id, "Узлы для теста CLI"),),
                triggers=(TriggerInput("узел два"),),
            )
        )
        # Add open ambiguous_merge conflict between n_one and n_two
        run = st.create_sleep_run(pre_snapshot_ref=GitSnapshotStore(data_dir / "snapshots").get_head_ref())
        st.apply_l1_mutations_atomic(
            sleep_run_id=run.sleep_run_id,
            batch_event_ids=[],
            conflicts=[
                ConflictCandidate(
                    node_a_id="n_one",
                    node_b_id="n_two",
                    source_event_id=ev.id,
                    conflict_type="ambiguous_merge",
                    fingerprint="fp_cli_amb_merge",
                    description="Check U+U merge",
                    proposed_payload={"op_type": "merge_nodes", "keep_id": "n_one", "drop_id": "n_two"},
                )
            ],
        )
        st.finalize_sleep_run(run.sleep_run_id, status="committed", post_snapshot_ref="0" * 40)

    # Set low max_l0_tokens=100 so pinning n_one triggers soft budget warning!
    rc, _, err = _invoke(["config", "set", "max_l0_tokens", "100", "--data-dir", str(data_dir)])
    assert rc == 0, err

    # 8. l0 candidates -> pin (with warning!) -> list -> unpin --dismiss
    rc, out, _ = _invoke(["l0", "candidates", "--data-dir", str(data_dir), "--json"])
    assert rc == 0 and json.loads(out)["count"] == 1

    rc, out, err = _invoke(["l0", "pin", "n_one", "--data-dir", str(data_dir), "--json"])
    assert rc == 0, err
    pin_data = json.loads(out)
    assert pin_data["node"]["l0_status"] == "pinned"
    assert pin_data["l0_budget_exceeded"] is True
    assert len(pin_data["warnings"]) == 1

    rc, out, _ = _invoke(["l0", "list", "--data-dir", str(data_dir), "--json"])
    assert rc == 0 and json.loads(out)["count"] == 1

    rc, out, _ = _invoke(["l0", "unpin", "n_one", "--dismiss", "--data-dir", str(data_dir), "--json"])
    assert rc == 0 and json.loads(out)["node"]["l0_status"] == "dismissed"

    # 9. conflicts list -> show -> resolve fails because n_two is archived -> dismiss records distinct_pairs!
    rc, out, _ = _invoke(["conflicts", "list", "--data-dir", str(data_dir), "--json"])
    assert rc == 0
    confs = json.loads(out)["conflicts"]
    assert len(confs) == 1
    cid = confs[0]["conflict_id"]

    rc, out, _ = _invoke(["conflicts", "show", cid, "--data-dir", str(data_dir), "--json"])
    assert rc == 0 and json.loads(out)["conflict_id"] == cid

    rc_fail, _, err_fail = _invoke(["conflicts", "resolve", cid, "--data-dir", str(data_dir), "--json"])
    assert rc_fail == 1
    assert "dismiss" in json.loads(err_fail)["message"].lower()

    rc, out, err = _invoke(
        ["conflicts", "dismiss", cid, "--note", "Разные понятия", "--data-dir", str(data_dir), "--json"]
    )
    assert rc == 0, err
    assert json.loads(out)["conflict"]["status"] == "dismissed"

    # 10. node show -> restore -> protect --on -> protect --off
    rc, out, err = _invoke(["node", "show", "n_two", "--data-dir", str(data_dir), "--json"])
    assert rc == 0, err
    assert json.loads(out)["node"]["status"] == "archived"

    rc, out, err = _invoke(["node", "restore", "n_two", "--data-dir", str(data_dir), "--json"])
    assert rc == 0, err
    assert json.loads(out)["node"]["status"] == "active"

    rc, out, err = _invoke(["node", "protect", "n_two", "--on", "--data-dir", str(data_dir), "--json"])
    assert rc == 0, err
    assert json.loads(out)["node"]["is_eviction_protected"] is True

    rc, out, err = _invoke(["node", "protect", "n_two", "--off", "--data-dir", str(data_dir), "--json"])
    assert rc == 0, err
    assert json.loads(out)["node"]["is_eviction_protected"] is False

    # 11. import (--dry-run + live --no-sleep --seq-mode session + custom --speaker-map)
    md_file = tmp_path / "chat.md"
    md_file.write_text(
        "**Алексей:** Привет, тестируем импорт CLI.\n\n**Агент:** Всё работает!\n",
        encoding="utf-8",
    )
    rc, out, err = _invoke(
        [
            "import",
            str(md_file),
            "--data-dir",
            str(data_dir),
            "--speaker-map",
            "Алексей=user",
            "--speaker-map",
            "Агент=assistant",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0, err
    assert json.loads(out)["dry_run"] is True
    assert json.loads(out)["inserted_count"] == 2

    rc, out, err = _invoke(
        [
            "import",
            str(md_file),
            "--data-dir",
            str(data_dir),
            "--speaker-map",
            "Алексей=user",
            "--speaker-map",
            "Агент=assistant",
            "--no-sleep",
            "--seq-mode",
            "session",
            "--json",
        ]
    )
    assert rc == 0, err
    imp_data = json.loads(out)
    assert imp_data["inserted_count"] == 2
    assert imp_data["event_seq_ticks_added"] == 1

    # 12. profile verify -> export -> attach into new dir -> history shows pre-attach unavailable!
    rc, out, err = _invoke(["profile", "verify", "--data-dir", str(data_dir), "--json"])
    assert rc == 0, err
    assert json.loads(out)["ok"] is True

    exp_db = tmp_path / "exported_cli.db"
    rc, out, err = _invoke(
        ["profile", "export", str(exp_db), "--data-dir", str(data_dir), "--json"]
    )
    assert rc == 0, err
    assert json.loads(out)["integrity_ok"] is True

    att_dir = tmp_path / "attached_cli"
    rc, out, err = _invoke(
        ["profile", "attach", str(exp_db), "--data-dir", str(att_dir), "--json"]
    )
    assert rc == 0, err
    assert json.loads(out)["snapshot_base_sleep_run_id"] >= 1

    rc, out, err = _invoke(["history", "--data-dir", str(att_dir), "--json"])
    assert rc == 0, err
    att_hist = json.loads(out)
    assert all(r["is_pre_attach"] is True and r["rollback_available"] is False for r in att_hist["runs"])


def test_cli_bench_command_and_real_console_script(tmp_path: Path) -> None:
    """13. `ai-memory bench` runs S01-S15 directly from package and writes JSON report."""
    report_file = tmp_path / "bench_report.json"
    rc, out, err = _invoke(
        [
            "bench",
            "--mode",
            "deterministic",
            "--scenario",
            "S03,S15",
            "--report",
            str(report_file),
            "--json",
        ]
    )
    assert rc == 0, err
    parsed = json.loads(out)
    assert parsed["all_passed"] is True
    assert parsed["passed_count"] == 2
    assert [r["scenario_id"] for r in parsed["results"]] == ["S03", "S15"]
    assert report_file.is_file()
    assert json.loads(report_file.read_text(encoding="utf-8"))["passed_count"] == 2

    # Real installed console script entry point smoke test (`python -m ai_memory.cli.main --help`)
    proc = subprocess.run(
        [sys.executable, "-m", "ai_memory.cli.main", "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        shell=False,
        timeout=15,
    )
    assert proc.returncode == 0
    for cmd_name in (
        "init",
        "chat",
        "sleep",
        "diff",
        "history",
        "rollback",
        "import",
        "l0",
        "conflicts",
        "node",
        "config",
        "profile",
        "bench",
    ):
        assert cmd_name in proc.stdout


def test_major3_import_invalid_max_batches_writes_zero_l2_events(tmp_path: Path) -> None:
    """MAJOR-3 regression: `ai-memory import --max-batches 0` rejects BEFORE writing L2 events."""
    data_dir = tmp_path / "prof_mb"
    rc, _, err = _invoke(["init", "--data-dir", str(data_dir)])
    assert rc == 0, err

    md_file = tmp_path / "sample.md"
    md_file.write_text("**Пользователь:** Тест max-batches.\n\n**Ассистент:** Ок.\n", encoding="utf-8")

    rc_bad, _, err_bad = _invoke(
        ["import", str(md_file), "--data-dir", str(data_dir), "--max-batches", "0", "--json"],
        llm_responses=[],
    )
    assert rc_bad == 1
    assert json.loads(err_bad)["error"] == "ValidationError"

    # Zero events were persisted to L2!
    with SQLiteStore(data_dir) as st:
        assert st.get_unprocessed_events() == []


def test_major2_chat_sleep_rollback_never_init_snapshots_before_lock(tmp_path: Path) -> None:
    """MAJOR-2 regression: when <data_dir>/.lock is held and snapshots/ is absent,
    chat/sleep/rollback must fail on LockAcquisitionError WITHOUT creating snapshots/.git.
    """
    from ai_memory.core.locks import DataDirLock

    data_dir = tmp_path / "prof_lock"
    with SQLiteStore(data_dir) as st:
        st.init_profile_metadata()
    # Explicitly ensure snapshots/ does NOT exist yet
    snaps_dir = data_dir / "snapshots"
    assert not snaps_dir.exists()

    cfg_file = tmp_path / "fast_lock.toml"
    cfg_file.write_text("[sleep]\nlock_timeout_sec = 0.05\n", encoding="utf-8")

    with DataDirLock(data_dir, op_name="holder", timeout_sec=1.0):
        for argv in (
            ["chat", "--message", "hi", "--data-dir", str(data_dir), "--config", str(cfg_file), "--json"],
            ["sleep", "--data-dir", str(data_dir), "--config", str(cfg_file), "--json"],
            ["rollback", "HEAD", "--yes", "--data-dir", str(data_dir), "--config", str(cfg_file), "--json"],
        ):
            rc, _, err = _invoke(argv, llm_responses=[make_chat_response("never")])
            assert rc == 1
            assert json.loads(err)["error"] == "LockAcquisitionError"
            assert not snaps_dir.exists()


def test_iter2_minor2_bench_report_rejects_dir_and_cleans_tmp_on_replace_error(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Iter-2 MINOR-2 regression: `--report <existing_dir>` rejects before creating temp files,
    and an os.replace failure cleans up its `.tmp.*` file without leaving orphans.
    """
    import os as _os

    # Subcase A: report path is an existing directory -> ValidationError, 0 temp files created
    dir_target = tmp_path / "existing_dir"
    dir_target.mkdir()
    rc, _, err = _invoke(
        ["bench", "--mode", "deterministic", "--scenario", "S03", "--report", str(dir_target), "--json"]
    )
    assert rc == 1
    assert json.loads(err)["error"] == "ValidationError"
    assert not any(".tmp." in p.name for p in tmp_path.iterdir())

    # Subcase B: os.replace fails on report target -> clean CLI error and temp file deleted!
    file_target = tmp_path / "report_fail.json"
    real_replace = _os.replace

    def _boom(src: Any, dst: Any) -> None:
        if Path(dst) == file_target:
            raise PermissionError("simulated replace error")
        return real_replace(src, dst)

    monkeypatch.setattr(_os, "replace", _boom)
    rc2, _, err2 = _invoke(
        ["bench", "--mode", "deterministic", "--scenario", "S03", "--report", str(file_target), "--json"]
    )
    assert rc2 == 1
    assert json.loads(err2)["error"] == "PermissionError"
    assert not file_target.exists()
    assert not any(".tmp." in p.name for p in tmp_path.iterdir())


def test_stage6_bench_live_config_and_metrics_recorder(tmp_path: Path) -> None:
    """Stage 6 unit coverage: _build_live_bench_config overrides & MetricsRecordingLLMClient."""
    from ai_memory.bench.runner import (
        LiveBenchConfig,
        MetricsRecordingLLMClient,
        _aggregate_live_summary,
        ScenarioResult,
    )
    from ai_memory.cli.main import _build_live_bench_config, build_parser

    parser = build_parser()
    args = parser.parse_args(
        [
            "bench",
            "--mode",
            "live",
            "--base-url",
            "http://127.0.0.1:1235/v1",
            "--model",
            "qwen/qwen4-35b-a3b",
            "--read-timeout",
            "360",
            "--structured-mode",
            "json_object_fallback",
            "--max-tokens",
            "6144",
        ]
    )
    live_cfg = _build_live_bench_config(args)
    assert live_cfg.solver_llm.base_url == "http://127.0.0.1:1235/v1"
    assert live_cfg.archivist_llm.model == "qwen/qwen4-35b-a3b"
    assert live_cfg.archivist_llm.read_timeout_sec == 360.0
    assert live_cfg.archivist_llm.structured_mode == "json_object_fallback"
    assert live_cfg.archivist_llm.max_tokens == 6144

    # MetricsRecordingLLMClient over MockTransport
    h = ScriptedLLMHarness(
        [
            make_chat_response("hello"),
            make_chat_response('{"turns": []}'),
        ]
    )
    try:
        rec = MetricsRecordingLLMClient(h.client)
        rec.chat_with_tools([{"role": "user", "content": "hi"}])
        rec.chat_structured([{"role": "user", "content": "go"}], "sleep_phase0_used_in_answer_v1", {})
        snap = rec.snapshot_metrics()
        assert snap["llm_calls"] == 2
        assert snap["chat_calls"] == 1
        assert snap["structured_calls"] == 1
        assert snap["schema_counts"] == {"sleep_phase0_used_in_answer_v1": 1}
        assert snap["total_tokens"] == 140
    finally:
        h.close()

    summary = _aggregate_live_summary(
        [
            ScenarioResult(
                scenario_id="S01",
                name="test",
                mode="live",
                passed=True,
                duration_ms=100.0,
                metrics={
                    "llm": snap,
                    "phase_retries": {"phase1": 1},
                    "tier2_errors": [{"error_code": "X"}],
                },
            )
        ],
        live_config=LiveBenchConfig.from_endpoint(
            base_url="http://127.0.0.1:1235/v1", model="qwen/qwen4-35b-a3b"
        ),
        available_models=["qwen/qwen4-35b-a3b"],
    )
    assert summary["total_llm_calls"] == 2
    assert summary["phase_retries_total"] == {"phase1": 1}
    assert summary["tier2_errors_count"] == 1




