"""Stage U1 integration & API tests: loopback server, security, TOML writer, config/probe."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from ai_memory.cli.main import _resolve_ui_config_and_path, build_parser, run_cli
from ai_memory.config import (
    LLMProfileConfig,
    MemoryConfig,
    dump_config_toml,
    load_config,
    save_config_toml,
)
from ai_memory.errors import ConfigError, LLMTransportError
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.profile_io import attach_profile, export_profile
from ai_memory.storage.sqlite_store import SQLiteStore
from ai_memory.ui.server import AIMemoryUIServer, validate_ui_host


class _ProbeRecorderLLM:
    """Fake LLMClient capturing profile args passed to list_models()."""

    def __init__(
        self,
        profile: LLMProfileConfig,
        *,
        recorded: list[LLMProfileConfig],
        models: list[str] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.profile = profile
        self._recorded = recorded
        self._models = list(models) if models is not None else ["qwen/qwen4-35b-a3b"]
        self._error = error
        self.closed = False

    def list_models(self) -> list[str]:
        self._recorded.append(self.profile)
        if self._error is not None:
            raise self._error
        return list(self._models)

    def close(self) -> None:
        self.closed = True


def _headers(server: AIMemoryUIServer, *, origin: str | None = None) -> dict[str, str]:
    base = server.url.rstrip("/")
    return {
        "X-AI-Memory-Token": server.csrf_token,
        "Origin": origin if origin is not None else base,
        "Sec-Fetch-Site": "same-origin",
    }


def test_toml_roundtrip_backup_and_bundle_attach_invariants(tmp_path: Path) -> None:
    """Verify stdlib TOML writer round-trip, one-time .bak, and export/attach invariants."""
    data_dir = tmp_path / "profile #1"
    data_dir.mkdir()
    toml_path = data_dir / "ai-memory.toml"
    original_commented = (
        "# User comment that should survive in .bak\n"
        'data_dir = "."\n\n'
        "[solver_llm]\n"
        'base_url = "http://127.0.0.1:1235/v1"\n'
        'model = "qwen/qwen4-35b-a3b"\n'
    )
    toml_path.write_text(original_commented, encoding="utf-8")

    cfg = MemoryConfig(
        data_dir=data_dir,
        solver_llm=LLMProfileConfig(
            base_url="http://127.0.0.1:1235/v1",
            model="qwen/qwen4-35b-a3b",
            api_key="sk-secret-key-9876",
            temperature=0.35,
            max_tokens=4096,
            read_timeout_sec=360.0,
            structured_mode="json_object_fallback",
            reasoning_effort="medium",
        ),
        archivist_llm=LLMProfileConfig(
            base_url="http://127.0.0.1:1235/v1",
            model="qwen/qwen4-35b-a3b",
            api_key="lm-studio",
            temperature=0.0,
            max_tokens=None,
            read_timeout_sec=360.0,
            structured_mode="json_schema",
            reasoning_effort=None,
        ),
    )

    bak1 = save_config_toml(toml_path, cfg, create_backup=True)
    assert bak1 == data_dir / "ai-memory.toml.bak"
    assert bak1.read_text(encoding="utf-8") == original_commented

    reloaded = load_config(toml_path)
    assert reloaded.data_dir.resolve() == data_dir.resolve()
    assert reloaded.solver_llm == cfg.solver_llm
    assert reloaded.archivist_llm == cfg.archivist_llm
    assert reloaded.sleep == cfg.sleep
    assert reloaded.compression == cfg.compression

    # Second save must NOT overwrite existing .bak
    cfg2 = MemoryConfig(
        data_dir=data_dir,
        solver_llm=LLMProfileConfig(
            base_url="http://127.0.0.1:1235/v1",
            model="other-model",
            temperature=0.1,
        ),
    )
    bak2 = save_config_toml(toml_path, cfg2, create_backup=True)
    assert bak2 is None
    assert bak1.read_text(encoding="utf-8") == original_commented

    # Initialize profile inside data_dir and check export --bundle & attach --force invariants!
    with SQLiteStore(data_dir) as store:
        store.init_profile_metadata()
    GitSnapshotStore(data_dir / "snapshots").ensure_initialized()

    bundle_zip = tmp_path / "backup.zip"
    export_profile(data_dir, bundle_zip, bundle=True)
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        names = set(zf.namelist())
    assert "ai-memory.toml" not in names
    assert "ai-memory.toml.bak" not in names
    assert not any("ai-memory.toml" in n for n in names)

    # attach --force into data_dir must preserve ai-memory.toml and ai-memory.toml.bak
    saved_toml_before = toml_path.read_text(encoding="utf-8")
    attach_profile(bundle_zip, data_dir, force=True)
    assert toml_path.is_file()
    assert toml_path.read_text(encoding="utf-8") == saved_toml_before
    assert bak1.is_file()
    assert bak1.read_text(encoding="utf-8") == original_commented


def test_ui_host_validation_rejects_non_loopback() -> None:
    assert validate_ui_host("127.0.0.1") == "127.0.0.1"
    assert validate_ui_host("localhost") == "localhost"
    assert validate_ui_host("::1") == "::1"
    for bad in ("0.0.0.0", "192.168.1.5", "example.com", ""):
        with pytest.raises(ConfigError):
            validate_ui_host(bad)


def test_u1_security_headers_static_csrf_host_and_origin(tmp_path: Path) -> None:
    data_dir = tmp_path / "prof"
    cfg = MemoryConfig(data_dir=data_dir)
    toml_path = data_dir / "ai-memory.toml"

    with AIMemoryUIServer(cfg, config_path=toml_path, host="127.0.0.1", port=0) as srv:
        with httpx.Client(base_url=srv.url, timeout=5.0) as client:
            # 1. Index HTML injects CSRF token and sets strict security headers (no CORS)
            r_idx = client.get("/")
            assert r_idx.status_code == 200
            assert srv.csrf_token in r_idx.text
            assert "default-src 'self'" in r_idx.headers["content-security-policy"]
            assert "'unsafe-inline'" not in r_idx.headers["content-security-policy"]
            assert r_idx.headers["x-content-type-options"] == "nosniff"
            assert r_idx.headers["x-frame-options"] == "DENY"
            assert r_idx.headers["referrer-policy"] == "no-referrer"
            assert "access-control-allow-origin" not in r_idx.headers
            assert r_idx.headers["cache-control"] == "no-store"

            # 2. Static JS served with explicit JS MIME (safe under nosniff on Windows)
            r_js = client.get("/static/js/app.js")
            assert r_js.status_code == 200
            assert "javascript" in r_js.headers["content-type"]
            r_css = client.get("/static/styles.css")
            assert r_css.status_code == 200
            assert "text/css" in r_css.headers["content-type"]
            r_fav = client.get("/favicon.svg")
            assert r_fav.status_code == 200
            assert "image/svg+xml" in r_fav.headers["content-type"]

            # 3. Path traversal blocked
            assert client.get("/static/../server.py").status_code == 404

            # 4. DNS rebinding Host rejected with 403
            r_bad_host = client.get(
                "/api/v1/status", headers={"Host": f"evil.example:{srv.port}"}
            )
            assert r_bad_host.status_code == 403
            assert r_bad_host.json()["code"] == "invalid_host"

            # 5. Missing/invalid CSRF token rejected with 403
            r_no_csrf = client.post("/api/v1/profile/init", json={})
            assert r_no_csrf.status_code == 403
            assert r_no_csrf.json()["code"] == "invalid_csrf_token"

            r_bad_csrf = client.post(
                "/api/v1/profile/init",
                json={},
                headers={"X-AI-Memory-Token": "wrong-token"},
            )
            assert r_bad_csrf.status_code == 403

            # 6. Foreign Origin & cross-site Sec-Fetch-Site rejected even with valid token
            r_bad_origin = client.post(
                "/api/v1/profile/init",
                json={},
                headers=_headers(srv, origin="https://evil.example"),
            )
            assert r_bad_origin.status_code == 403
            assert r_bad_origin.json()["code"] == "invalid_origin"

            r_cross_site = client.post(
                "/api/v1/profile/init",
                json={},
                headers={
                    "X-AI-Memory-Token": srv.csrf_token,
                    "Sec-Fetch-Site": "cross-site",
                },
            )
            assert r_cross_site.status_code == 403
            assert r_cross_site.json()["code"] == "invalid_fetch_site"


def test_u1_uninitialized_init_config_and_runtime_flow(tmp_path: Path) -> None:
    data_dir = tmp_path / "my_profile"
    cfg = MemoryConfig(
        data_dir=data_dir,
        solver_llm=LLMProfileConfig(
            base_url="http://127.0.0.1:1235/v1",
            model="qwen/qwen4-35b-a3b",
            api_key="sk-top-secret-1234",
            temperature=0.2,
            read_timeout_sec=360.0,
        ),
    )
    toml_path = data_dir / "ai-memory.toml"

    with AIMemoryUIServer(cfg, config_path=toml_path, host="127.0.0.1", port=0) as srv:
        with httpx.Client(base_url=srv.url, timeout=5.0) as client:
            # 1. Uninitialized GET /status and GET /config do NOT create memory.db
            r_st0 = client.get("/api/v1/status")
            assert r_st0.status_code == 200
            st0 = r_st0.json()
            assert st0["ok"] is True
            assert st0["initialized"] is False
            assert st0["counts"] is None
            assert not (data_dir / "memory.db").exists()

            r_cfg0 = client.get("/api/v1/config")
            assert r_cfg0.status_code == 200
            cfg0 = r_cfg0.json()
            assert cfg0["initialized"] is False
            assert cfg0["runtime_settings"] is None
            assert cfg0["config_writable"] is True
            assert cfg0["file_config"]["solver_llm"]["api_key_set"] is True
            assert cfg0["file_config"]["solver_llm"]["api_key_masked"] == "••••1234"
            assert "sk-top-secret-1234" not in r_cfg0.text
            assert not (data_dir / "memory.db").exists()

            # 2. PATCH /config/runtime before init fails cleanly with 400
            r_rt_fail = client.patch(
                "/api/v1/config/runtime",
                json={"updates": {"max_history_tokens": 32000}},
                headers=_headers(srv),
            )
            assert r_rt_fail.status_code == 400
            assert r_rt_fail.json()["code"] == "storage_error"

            # 3. PUT /config/file rejects changing data_dir (read-only!)
            r_dd_fail = client.put(
                "/api/v1/config/file",
                json={"data_dir": str(tmp_path / "other_dir")},
                headers=_headers(srv),
            )
            assert r_dd_fail.status_code == 400
            assert "read-only" in r_dd_fail.json()["message"]

            # 4. PUT /config/file updates TOML, keeps existing api_key when omitted/empty
            r_put = client.put(
                "/api/v1/config/file",
                json={
                    "data_dir": str(data_dir),
                    "solver_llm": {
                        "base_url": "http://127.0.0.1:1235/v1",
                        "model": "qwen/qwen4-35b-a3b",
                        "api_key": "",
                        "temperature": 0.4,
                        "max_tokens": 6144,
                        "read_timeout_sec": 240.0,
                        "structured_mode": "json_object_fallback",
                    },
                    "sleep": {
                        "batch_max_events": 30,
                        "strict_batch_atomicity": True,
                    },
                },
                headers=_headers(srv),
            )
            assert r_put.status_code == 200
            put_data = r_put.json()
            assert put_data["file_config"]["solver_llm"]["temperature"] == 0.4
            assert put_data["file_config"]["solver_llm"]["max_tokens"] == 6144
            assert put_data["file_config"]["solver_llm"]["read_timeout_sec"] == 240.0
            assert (
                put_data["file_config"]["solver_llm"]["structured_mode"]
                == "json_object_fallback"
            )
            assert "sk-top-secret-1234" not in r_put.text
            assert srv.ctx.get_config().solver_llm.api_key == "sk-top-secret-1234"
            assert toml_path.is_file()
            assert load_config(toml_path).solver_llm.max_tokens == 6144

            # 5. External https:// triggers explicit warning; non-loopback http:// rejected.
            # Also verifies CODE MAJOR-1: changing base_url origin with non-default stored key
            # requires explicit clear_api_key=true or a new api_key!
            r_http_bad = client.put(
                "/api/v1/config/file",
                json={"solver_llm": {"base_url": "http://api.example.com/v1"}},
                headers=_headers(srv),
            )
            assert r_http_bad.status_code == 400

            r_origin_leak_blocked = client.put(
                "/api/v1/config/file",
                json={"solver_llm": {"base_url": "https://api.example.com/v1"}},
                headers=_headers(srv),
            )
            assert r_origin_leak_blocked.status_code == 400
            assert "clear_api_key" in r_origin_leak_blocked.json()["message"]

            r_https_ok = client.put(
                "/api/v1/config/file",
                json={
                    "solver_llm": {
                        "base_url": "https://api.example.com/v1",
                        "clear_api_key": True,
                    }
                },
                headers=_headers(srv),
            )
            assert r_https_ok.status_code == 200
            assert srv.ctx.get_config().solver_llm.api_key == ""
            assert any("non-local HTTPS" in w for w in r_https_ok.json()["warnings"])

            # 6. POST /profile/init initializes DB + Git snapshots idempotently
            r_init = client.post("/api/v1/profile/init", json={}, headers=_headers(srv))
            assert r_init.status_code == 200
            init_data = r_init.json()
            assert init_data["profile_id"]
            assert init_data["schema_version"] == 1
            assert init_data["head_ref"]

            r_st1 = client.get("/api/v1/status")
            assert r_st1.status_code == 200
            st1 = r_st1.json()
            assert st1["initialized"] is True
            assert st1["counts"]["nodes_active"] == 0
            assert st1["counts"]["pending_events"] == 0

            # 7. PATCH /config/runtime validates atomically and updates kv_state
            r_rt_bad = client.patch(
                "/api/v1/config/runtime",
                json={
                    "updates": {
                        "max_history_tokens": 32000,
                        "max_l0_tokens": True,  # bool must fail!
                    }
                },
                headers=_headers(srv),
            )
            assert r_rt_bad.status_code == 400
            # Verify max_history_tokens was NOT partially written
            assert client.get("/api/v1/config").json()["runtime_settings"]["overridden_keys"] == []

            r_rt_ok = client.patch(
                "/api/v1/config/runtime",
                json={
                    "updates": {
                        "max_history_tokens": 32768,
                        "projection_mode": "n2_only",
                    }
                },
                headers=_headers(srv),
            )
            assert r_rt_ok.status_code == 200
            rt = r_rt_ok.json()["runtime_settings"]
            assert rt["values"]["max_history_tokens"] == 32768
            assert rt["values"]["projection_mode"] == "n2_only"
            assert sorted(rt["overridden_keys"]) == [
                "max_history_tokens",
                "projection_mode",
            ]


def test_u1_llm_probe_never_leaks_stored_api_key_to_new_base_url(tmp_path: Path) -> None:
    recorded: list[LLMProfileConfig] = []
    should_fail = {"flag": False}

    def factory(profile: LLMProfileConfig) -> _ProbeRecorderLLM:
        err = (
            LLMTransportError(f"Failed calling endpoint with secret {profile.api_key}")
            if should_fail["flag"]
            else None
        )
        return _ProbeRecorderLLM(
            profile,
            recorded=recorded,
            models=["qwen/qwen4-35b-a3b", "llama-3.1-8b"],
            error=err,
        )

    data_dir = tmp_path / "probe_prof"
    cfg = MemoryConfig(
        data_dir=data_dir,
        solver_llm=LLMProfileConfig(
            base_url="http://127.0.0.1:1235/v1",
            model="qwen/qwen4-35b-a3b",
            api_key="sk-private-stored-key",
        ),
    )

    with AIMemoryUIServer(
        cfg,
        config_path=data_dir / "ai-memory.toml",
        host="127.0.0.1",
        port=0,
        llm_client_factory=factory,
    ) as srv:
        with httpx.Client(base_url=srv.url, timeout=5.0) as client:
            # 1. Same base_url (even with trailing slash) reuses stored api_key
            r_same = client.post(
                "/api/v1/llm/probe",
                json={"target": "solver", "base_url": "http://127.0.0.1:1235/v1/"},
                headers=_headers(srv),
            )
            assert r_same.status_code == 200
            d_same = r_same.json()
            assert d_same["reachable"] is True
            assert d_same["configured_model_present"] is True
            assert d_same["used_stored_api_key"] is True
            assert recorded[-1].api_key == "sk-private-stored-key"

            # 2. DIFFERENT base_url without explicit api_key MUST send empty api_key!
            r_diff = client.post(
                "/api/v1/llm/probe",
                json={"target": "solver", "base_url": "https://other.example.com/v1"},
                headers=_headers(srv),
            )
            assert r_diff.status_code == 200
            d_diff = r_diff.json()
            assert d_diff["reachable"] is True
            assert d_diff["is_external_https"] is True
            assert d_diff["used_stored_api_key"] is False
            assert recorded[-1].api_key == ""

            # 3. DIFFERENT base_url WITH explicit api_key uses the new key only
            r_new_key = client.post(
                "/api/v1/llm/probe",
                json={
                    "target": "solver",
                    "base_url": "https://other.example.com/v1",
                    "api_key": "sk-new-explicit",
                },
                headers=_headers(srv),
            )
            assert r_new_key.status_code == 200
            assert recorded[-1].api_key == "sk-new-explicit"

            # 4. Disallowed schemes / embedded creds / non-loopback http rejected with 400
            for bad_url in (
                "ftp://127.0.0.1/v1",
                "file:///etc/passwd",
                "http://user:pass@127.0.0.1:1235/v1",
                "http://evil.example.com/v1",
            ):
                r_bad = client.post(
                    "/api/v1/llm/probe",
                    json={"target": "solver", "base_url": bad_url},
                    headers=_headers(srv),
                )
                assert r_bad.status_code == 400

            # 5. Transport failure returns reachable=false and redacts api_key from error text
            should_fail["flag"] = True
            r_err = client.post(
                "/api/v1/llm/probe",
                json={"target": "solver"},
                headers=_headers(srv),
            )
            assert r_err.status_code == 200
            d_err = r_err.json()
            assert d_err["reachable"] is False
            assert "sk-private-stored-key" not in (d_err["error"] or "")
            assert "[REDACTED]" in (d_err["error"] or "")


def test_u1_active_job_returns_409_and_json_config_readonly(tmp_path: Path) -> None:
    data_dir = tmp_path / "busy_prof"
    json_cfg_path = tmp_path / "cfg.json"
    json_cfg_path.write_text('{"data_dir": "./busy_prof"}\n', encoding="utf-8")
    cfg = load_config(json_cfg_path)

    with AIMemoryUIServer(cfg, config_path=json_cfg_path, host="127.0.0.1", port=0) as srv:
        with httpx.Client(base_url=srv.url, timeout=5.0) as client:
            # Non-TOML config is reported read-only and rejects PUT /config/file
            assert client.get("/api/v1/config").json()["config_writable"] is False
            r_ro = client.put(
                "/api/v1/config/file",
                json={"solver_llm": {"temperature": 0.5}},
                headers=_headers(srv),
            )
            assert r_ro.status_code == 400

            # Active job blocks mutations with 409 while GET /status still succeeds
            with srv.ctx.jobs.acquire_sync("simulated_sleep"):
                r_st = client.get("/api/v1/status")
                assert r_st.status_code == 200
                assert r_st.json()["active_job"]["kind"] == "simulated_sleep"

                r_409 = client.post(
                    "/api/v1/profile/init", json={}, headers=_headers(srv)
                )
                assert r_409.status_code == 409
                assert r_409.json()["code"] == "active_job_running"


def test_cli_ui_resolves_default_data_dir_toml_and_rejects_public_host(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "cli_prof"
    data_dir.mkdir()
    default_toml = data_dir / "ai-memory.toml"
    cfg_orig = MemoryConfig(
        data_dir=data_dir,
        solver_llm=LLMProfileConfig(
            base_url="http://127.0.0.1:1235/v1",
            model="qwen/qwen4-35b-a3b",
            read_timeout_sec=360.0,
        ),
    )
    default_toml.write_text(
        dump_config_toml(cfg_orig, relative_to=data_dir), encoding="utf-8"
    )

    parser = build_parser()
    args = parser.parse_args(["ui", "--data-dir", str(data_dir), "--no-browser"])
    resolved_cfg, resolved_path = _resolve_ui_config_and_path(args)
    assert resolved_path == default_toml.resolve()
    assert resolved_cfg.solver_llm.base_url == "http://127.0.0.1:1235/v1"
    assert resolved_cfg.solver_llm.read_timeout_sec == 360.0

    err_buf = io.StringIO()
    out_buf = io.StringIO()
    rc = run_cli(
        ["ui", "--data-dir", str(data_dir), "--host", "0.0.0.0", "--no-browser"],
        stdout=out_buf,
        stderr=err_buf,
    )
    assert rc == 1
    assert "non-loopback" in err_buf.getvalue()


def test_u1_critic_regressions_ports_query_readonly_chunked_and_bounded_jobs(
    tmp_path: Path,
) -> None:
    """Regression tests for Code Critic MAJOR-2, MAJOR-3, MINOR-2, MINOR-3, MINOR-4."""
    import socket
    import sqlite3

    # 1. Bounded JobManager._by_id (MINOR-2)
    from ai_memory.ui.state import JobManager

    jm = JobManager(max_recent=3)
    ids: list[str] = []
    for i in range(10):
        with jm.acquire_sync(f"op_{i}") as rec:
            ids.append(rec.job_id)
    assert len(jm._by_id) <= 3
    assert jm.get_job(ids[0]) is None
    assert jm.get_job(ids[-1]) is not None

    # 2. Invalid port, query/fragment, bad connect_timeout_sec -> 400 (never 500) (MAJOR-2)
    data_dir = tmp_path / "reg_prof"
    cfg = MemoryConfig(
        data_dir=data_dir,
        solver_llm=LLMProfileConfig(
            base_url="http://127.0.0.1:1235/v1",
            model="qwen/qwen4-35b-a3b",
            api_key="sk-keep-safe",
        ),
    )
    with AIMemoryUIServer(
        cfg, config_path=data_dir / "ai-memory.toml", host="127.0.0.1", port=0
    ) as srv:
        with httpx.Client(base_url=srv.url, timeout=5.0) as client:
            for bad_url in (
                "http://127.0.0.1:99999/v1",
                "http://127.0.0.1:notaport/v1",
                "https://api.example.com/v1?x=1",
                "https://api.example.com/v1#frag",
            ):
                r_probe = client.post(
                    "/api/v1/llm/probe",
                    json={"target": "solver", "base_url": bad_url},
                    headers=_headers(srv),
                )
                assert r_probe.status_code == 400

                r_put = client.put(
                    "/api/v1/config/file",
                    json={"solver_llm": {"base_url": bad_url, "clear_api_key": True}},
                    headers=_headers(srv),
                )
                assert r_put.status_code == 400

            for bad_timeout in ("abc", [], {}, True, 0, -5):
                r_to = client.post(
                    "/api/v1/llm/probe",
                    json={"target": "solver", "connect_timeout_sec": bad_timeout},
                    headers=_headers(srv),
                )
                assert r_to.status_code == 400

            # 3. Corrupted non-SQLite memory.db returns 400 storage_error (never 500) (MAJOR-3)
            data_dir.mkdir(parents=True, exist_ok=True)
            (data_dir / "memory.db").write_bytes(b"not a valid sqlite database file!")
            r_corrupt = client.get("/api/v1/status")
            assert r_corrupt.status_code == 400
            assert r_corrupt.json()["code"] == "storage_error"

            # Replace with real initialized profile & verify RO GET works during open write txn!
            (data_dir / "memory.db").unlink()
            assert (
                client.post("/api/v1/profile/init", json={}, headers=_headers(srv)).status_code
                == 200
            )
            writer = sqlite3.connect(str(data_dir / "memory.db"), isolation_level=None)
            try:
                writer.execute("BEGIN IMMEDIATE")
                writer.execute(
                    "UPDATE kv_state SET value = value WHERE key = 'event_seq'"
                )
                # Read-only status & config must succeed immediately under WAL without RW lock!
                assert client.get("/api/v1/status").status_code == 200
                assert client.get("/api/v1/config").status_code == 200
                # Second status call exercises diff cache (MINOR-3)
                assert client.get("/api/v1/status").status_code == 200
            finally:
                writer.execute("ROLLBACK")
                writer.close()

            # 4. Transfer-Encoding: chunked without Content-Length returns 411 (MINOR-4)
            raw_req = (
                f"POST /api/v1/profile/init HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{srv.port}\r\n"
                f"Origin: http://127.0.0.1:{srv.port}\r\n"
                f"Sec-Fetch-Site: same-origin\r\n"
                f"X-AI-Memory-Token: {srv.csrf_token}\r\n"
                f"Content-Type: application/json\r\n"
                f"Transfer-Encoding: chunked\r\n"
                f"\r\n"
                f"2\r\n{{}}\r\n0\r\n\r\n"
            ).encode("ascii")
            with socket.create_connection(("127.0.0.1", srv.port), timeout=5.0) as sock:
                sock.sendall(raw_req)
                resp_head = sock.recv(4096).decode("utf-8", errors="replace")
            assert "411" in resp_head.splitlines()[0]

            # 5. HEAD on missing & read-only API routes returns empty body with headers
            r_head_404 = client.head("/api/v1/does-not-exist")
            assert r_head_404.status_code == 404
            assert r_head_404.content == b""

            r_head_status = client.head("/api/v1/status")
            assert r_head_status.status_code == 200
            assert r_head_status.content == b""
            assert int(r_head_status.headers["content-length"]) > 0
            assert r_head_status.headers["x-content-type-options"] == "nosniff"
            assert r_head_status.headers["cache-control"] == "no-store"

            r_head_config = client.head("/api/v1/config")
            assert r_head_config.status_code == 200
            assert r_head_config.content == b""
            assert int(r_head_config.headers["content-length"]) > 0


def test_u1_iter2_external_config_with_relative_data_dir_and_del_char(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test for Iter 2 MAJOR-1 (external config + relative data_dir) & MINOR-3 (DEL)."""
    work_dir = tmp_path / "work"
    cfg_dir = tmp_path / "configs"
    work_dir.mkdir()
    cfg_dir.mkdir()
    monkeypatch.chdir(work_dir)

    ext_toml = cfg_dir / "ai-memory.toml"
    # Relative data_dir outside cfg_dir + DEL control char (\x7f) in model/string
    cfg = MemoryConfig(
        data_dir=Path("my_prof"),
        solver_llm=LLMProfileConfig(
            base_url="http://127.0.0.1:1235/v1",
            model="model\x7fname",
            temperature=0.2,
        ),
    )
    save_config_toml(ext_toml, cfg, create_backup=False)
    reloaded = load_config(ext_toml)
    assert reloaded.data_dir.resolve() == (work_dir / "my_prof").resolve()
    assert reloaded.solver_llm.model == "model\x7fname"


def test_step41_unified_config_save_sync_runtime_and_step12_params(
    tmp_path: Path,
) -> None:
    """PUT /api/v1/config/file with sync_runtime=True atomically saves Step 1-2 TOML + kv_state."""
    data_dir = tmp_path / "sync_prof"
    toml_path = data_dir / "ai-memory.toml"
    cfg = MemoryConfig(data_dir=data_dir)

    with AIMemoryUIServer(
        cfg, config_path=toml_path, host="127.0.0.1", port=0
    ) as srv:
        with httpx.Client(base_url=srv.url, timeout=10.0) as client:
            hdrs = _headers(srv)

            # 1. Before init: sync_runtime=True saves TOML (including Step 1 & Step 2 params) and returns runtime_settings=None
            r_pre = client.put(
                "/api/v1/config/file",
                headers=hdrs,
                json={
                    "sync_runtime": True,
                    "retrieval": {
                        "tau_gate": 0.42,
                        "k_sat": 5.5,
                        "fts_filler_zipf_threshold": 5.75,
                    },
                    "projection": {
                        "max_history_tokens": 32000,
                        "tail_cutoff_ratio": 0.35,
                        "projection_mode": "n2_only",
                    },
                    "sleep": {
                        "pre_retrieval_max_tokens": 2600,
                        "pre_retrieval_n1_limit": 5,
                        "max_retry_context_tokens": 11000,
                        "escalation_retries": 2,
                    },
                    "compression": {"preset": "detailed_k3"},
                },
            )
            assert r_pre.status_code == 200, r_pre.text
            d_pre = r_pre.json()
            assert d_pre["runtime_settings"] is None
            assert d_pre["file_config"]["retrieval"]["tau_gate"] == 0.42
            assert d_pre["file_config"]["sleep"]["escalation_retries"] == 2
            assert d_pre["file_config"]["compression"]["preset"] == "detailed_k3"

            # 2. Initialize profile, then update via unified sync_runtime=True -> kv_state updates immediately!
            assert (
                client.post("/api/v1/profile/init", headers=hdrs, json={}).status_code
                == 200
            )
            r_post = client.put(
                "/api/v1/config/file",
                headers=hdrs,
                json={
                    "sync_runtime": True,
                    "projection": {
                        "max_history_tokens": 16000,
                        "max_l0_tokens": 600,
                        "total_dynamic_token_budget": 2400,
                        "max_pending_fallback_tokens": 500,
                        "projection_mode": "gradient",
                    },
                    "compression": {"preset": "compact_k3"},
                },
            )
            assert r_post.status_code == 200, r_post.text
            d_post = r_post.json()
            rt = d_post["runtime_settings"]["values"]
            assert rt["max_history_tokens"] == 16000
            assert rt["max_l0_tokens"] == 600
            assert rt["total_dynamic_token_budget"] == 2400
            assert rt["max_pending_fallback_tokens"] == 500
            assert rt["projection_mode"] == "gradient"
            assert rt["compression_profile"] == "compact_k3"

            # Non-bool sync_runtime -> 400
            r_bad = client.put(
                "/api/v1/config/file",
                headers=hdrs,
                json={"sync_runtime": "yes"},
            )
            assert r_bad.status_code == 400

            # Corrupted kv_state value must NOT break sync_runtime=False TOML save or leave ctx stale!
            import sqlite3

            conn = sqlite3.connect(str(data_dir / "memory.db"))
            try:
                conn.execute(
                    "UPDATE kv_state SET value = 'not_an_int' WHERE key = 'setting.max_history_tokens'"
                )
                conn.commit()
            finally:
                conn.close()

            r_resilient = client.put(
                "/api/v1/config/file",
                headers=hdrs,
                json={"retrieval": {"tau_gate": 0.44}},
            )
            assert r_resilient.status_code == 200
            assert r_resilient.json()["file_config"]["retrieval"]["tau_gate"] == 0.44
            assert r_resilient.json()["runtime_settings"] is None
            assert srv.ctx.get_config().retrieval.tau_gate == 0.44


