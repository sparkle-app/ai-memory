"""Stage U2 integration & API tests: verify, export .db/.zip, attach, import preview/apply."""

from __future__ import annotations

import http.client
import io
import json
import sqlite3
import zipfile
from pathlib import Path

import httpx
import pytest

from ai_memory.config import MemoryConfig, save_config_toml
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.profile_io import validate_sqlite_db_readonly
from ai_memory.storage.sqlite_store import SQLiteStore
from ai_memory.ui.handlers import profile_import as u2_handlers
from ai_memory.ui.server import AIMemoryUIServer


def _headers(
    server: AIMemoryUIServer,
    *,
    content_type: str | None = None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    base = server.url.rstrip("/")
    hdrs = {
        "X-AI-Memory-Token": server.csrf_token,
        "Origin": base,
        "Sec-Fetch-Site": "same-origin",
    }
    if content_type is not None:
        hdrs["Content-Type"] = content_type
    if extra:
        hdrs.update(extra)
    return hdrs


def _ascii_json_header(obj: dict[str, str]) -> str:
    return json.dumps(obj, ensure_ascii=True)


def _init_profile_with_data(data_dir: Path, *, message_text: str = "Initial fact") -> str:
    data_dir.mkdir(parents=True, exist_ok=True)
    with SQLiteStore(data_dir) as store:
        meta = store.init_profile_metadata()
        store.ensure_session("sess_seed", title="Seed", source="chat")
        store.append_event(
            session_id="sess_seed",
            event_seq=1,
            role="user",
            content=message_text,
            source="chat",
        )
        store.set_kv("event_seq", "1")
    GitSnapshotStore(data_dir / "snapshots").ensure_initialized()
    return str(meta["profile_id"])


def test_u2_verify_uninitialized_initialized_head_and_corrupt(tmp_path: Path) -> None:
    data_dir = tmp_path / "prof_verify"
    cfg = MemoryConfig(data_dir=data_dir)
    toml_path = data_dir / "ai-memory.toml"

    with AIMemoryUIServer(cfg, config_path=toml_path, host="127.0.0.1", port=0) as srv:
        with httpx.Client(base_url=srv.url, timeout=10.0) as client:
            # 1. Uninitialized verify is strictly read-only and does not create memory.db
            r0 = client.get("/api/v1/profile/verify")
            assert r0.status_code == 200
            d0 = r0.json()
            assert d0["ok"] is True
            assert d0["initialized"] is False
            assert d0["healthy"] is False
            assert d0["verify"]["ok"] is False
            assert not (data_dir / "memory.db").exists()

            # HEAD /api/v1/profile/verify returns 200 with empty body
            r_head = client.head("/api/v1/profile/verify")
            assert r_head.status_code == 200
            assert r_head.content == b""

            # 2. Initialize profile -> verify reports healthy=True
            r_init = client.post("/api/v1/profile/init", json={}, headers=_headers(srv))
            assert r_init.status_code == 200

            r1 = client.get("/api/v1/profile/verify")
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["ok"] is True
            assert d1["initialized"] is True
            assert d1["healthy"] is True
            assert d1["verify"]["ok"] is True
            assert d1["verify"]["db_integrity_ok"] is True
            assert d1["verify"]["snapshots_ok"] is True
            assert d1["verify"]["profile_json_matches"] is True
            assert len(d1["verify"]["head_ref"]) == 40

    # 3. Corrupted DB returns 200 structured unhealthy report instead of 500
    bad_dir = tmp_path / "prof_corrupt"
    bad_dir.mkdir()
    (bad_dir / "memory.db").write_bytes(b"not a real sqlite file at all")
    with AIMemoryUIServer(
        MemoryConfig(data_dir=bad_dir),
        config_path=bad_dir / "ai-memory.toml",
        host="127.0.0.1",
        port=0,
    ) as srv_bad:
        with httpx.Client(base_url=srv_bad.url, timeout=10.0) as client:
            r_corrupt = client.get("/api/v1/profile/verify")
            assert r_corrupt.status_code == 200
            dc = r_corrupt.json()
            assert dc["ok"] is True
            assert dc["healthy"] is False
            assert dc["verify"]["db_integrity_ok"] is False
            assert len(dc["verify"]["errors"]) >= 1


def test_u2_export_db_and_bundle_zip_and_running_sleep_conflict(tmp_path: Path) -> None:
    data_dir = tmp_path / "prof_export"
    profile_id = _init_profile_with_data(data_dir, message_text="Export test content")
    cfg = MemoryConfig(data_dir=data_dir)
    toml_path = data_dir / "ai-memory.toml"
    save_config_toml(toml_path, cfg, create_backup=False)
    (data_dir / "ai-memory.toml.bak").write_text("# secret bak\n", encoding="utf-8")

    with AIMemoryUIServer(cfg, config_path=toml_path, host="127.0.0.1", port=0) as srv:
        with httpx.Client(base_url=srv.url, timeout=15.0) as client:
            # 1. Export standalone .db (bundle=0)
            r_db = client.get("/api/v1/profile/export?bundle=0")
            assert r_db.status_code == 200
            assert r_db.headers["content-type"] == "application/octet-stream"
            assert 'attachment; filename="ai-memory-' in r_db.headers["content-disposition"]
            assert r_db.headers["content-disposition"].endswith('.db"')
            assert r_db.headers["cache-control"] == "no-store"
            assert r_db.headers["x-content-type-options"] == "nosniff"

            exported_db = tmp_path / "downloaded.db"
            exported_db.write_bytes(r_db.content)
            info = validate_sqlite_db_readonly(exported_db)
            assert info["profile_id"] == profile_id
            assert info["integrity_ok"] is True

            # 2. Export full --bundle .zip (bundle=1) — MUST NEVER contain ai-memory.toml/.bak
            r_zip = client.get("/api/v1/profile/export?bundle=1")
            assert r_zip.status_code == 200
            assert r_zip.headers["content-type"] == "application/zip"
            assert r_zip.headers["content-disposition"].endswith('.zip"')

            with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
                names = set(zf.namelist())
            assert "memory.db" in names
            assert "profile.json" in names
            assert "snapshots/.git/HEAD" in names
            assert "ai-memory.toml" not in names
            assert "ai-memory.toml.bak" not in names
            assert not any("ai-memory.toml" in n for n in names)

            # 3. Invalid query params rejected with 400
            assert client.get("/api/v1/profile/export?bundle=maybe").status_code == 400
            assert client.get("/api/v1/profile/export?unknown=1").status_code == 400

            # 4. Active job returns 409 Conflict
            with srv.ctx.jobs.acquire_sync("dummy_sleep"):
                r_busy = client.get("/api/v1/profile/export?bundle=0")
                assert r_busy.status_code == 409
                assert r_busy.json()["code"] == "active_job_running"

            # 5. Interrupted sleep_run in status='running' returns 409 Conflict for BOTH .db and .zip
            with SQLiteStore(data_dir) as store:
                store.create_sleep_run(
                    pre_snapshot_ref="0" * 40,
                    report_payload={"batch_event_ids": [1]},
                )

            r_run_db = client.get("/api/v1/profile/export?bundle=0")
            assert r_run_db.status_code == 409
            assert r_run_db.json()["code"] == "running_sleep_runs"

            r_run_zip = client.get("/api/v1/profile/export?bundle=1")
            assert r_run_zip.status_code == 409
            assert r_run_zip.json()["code"] == "running_sleep_runs"


def test_u2_attach_empty_occupied_force_and_toml_preservation(tmp_path: Path) -> None:
    # Build two distinct source profiles: A (.db) and B (.zip bundle)
    src_a_dir = tmp_path / "src_a"
    pid_a = _init_profile_with_data(src_a_dir, message_text="Profile A data")
    src_b_dir = tmp_path / "src_b"
    pid_b = _init_profile_with_data(src_b_dir, message_text="Profile B bundle data")

    with AIMemoryUIServer(
        MemoryConfig(data_dir=src_a_dir),
        config_path=src_a_dir / "ai-memory.toml",
        host="127.0.0.1",
        port=0,
    ) as srv_a:
        with httpx.Client(base_url=srv_a.url, timeout=15.0) as c_a:
            db_a_bytes = c_a.get("/api/v1/profile/export?bundle=0").content

    with AIMemoryUIServer(
        MemoryConfig(data_dir=src_b_dir),
        config_path=src_b_dir / "ai-memory.toml",
        host="127.0.0.1",
        port=0,
    ) as srv_b:
        with httpx.Client(base_url=srv_b.url, timeout=15.0) as c_b:
            zip_b_bytes = c_b.get("/api/v1/profile/export?bundle=1").content

    # Target server starts with EMPTY data_dir containing only ai-memory.toml + .bak
    target_dir = tmp_path / "target_profile"
    target_dir.mkdir()
    target_cfg = MemoryConfig(data_dir=target_dir)
    toml_path = target_dir / "ai-memory.toml"
    save_config_toml(toml_path, target_cfg, create_backup=False)
    bak_path = target_dir / "ai-memory.toml.bak"
    bak_path.write_text("# preserve me across attach --force\n", encoding="utf-8")
    toml_before = toml_path.read_text(encoding="utf-8")

    with AIMemoryUIServer(
        target_cfg, config_path=toml_path, host="127.0.0.1", port=0
    ) as srv:
        with httpx.Client(base_url=srv.url, timeout=15.0) as client:
            # 1. Missing CSRF rejected with 403
            r_no_csrf = client.post(
                "/api/v1/profile/attach?filename=backup_a.db&force=0",
                content=db_a_bytes,
                headers={"Content-Type": "application/octet-stream"},
            )
            assert r_no_csrf.status_code == 403

            # 2. Attach .db into empty target_dir with force=0 succeeds
            r1 = client.post(
                "/api/v1/profile/attach?filename=backup_a.db&force=0",
                content=db_a_bytes,
                headers=_headers(srv, content_type="application/octet-stream"),
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["ok"] is True
            assert d1["bundle"] is False
            assert d1["profile_id"] == pid_a
            assert d1["filename"] == "backup_a.db"
            # Must not leak temporary filesystem path
            assert d1["source_path"] == "backup_a.db"

            st1 = client.get("/api/v1/status").json()
            assert st1["initialized"] is True
            assert st1["profile_id"] == pid_a

            # 3. Attach into OCCUPIED target_dir without force=1 returns 409 Conflict
            r_conflict = client.post(
                "/api/v1/profile/attach?filename=backup_b.zip&force=0",
                content=zip_b_bytes,
                headers=_headers(srv, content_type="application/octet-stream"),
            )
            assert r_conflict.status_code == 409
            dc = r_conflict.json()
            assert dc["code"] == "profile_already_exists"
            assert dc["details"]["requires_force"] is True
            # Existing profile A must remain untouched
            assert client.get("/api/v1/status").json()["profile_id"] == pid_a

            # 4. Attach .zip bundle with force=1 replaces profile AND preserves ai-memory.toml/.bak!
            r2 = client.post(
                "/api/v1/profile/attach?filename=backup_b.zip&force=1",
                content=zip_b_bytes,
                headers=_headers(srv, content_type="application/octet-stream"),
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["ok"] is True
            assert d2["bundle"] is True
            assert d2["profile_id"] == pid_b

            st2 = client.get("/api/v1/status").json()
            assert st2["profile_id"] == pid_b
            assert toml_path.read_text(encoding="utf-8") == toml_before
            assert bak_path.read_text(encoding="utf-8") == "# preserve me across attach --force\n"

            # 5. Verify attached profile is 100% healthy
            v2 = client.get("/api/v1/profile/verify").json()
            assert v2["healthy"] is True

            # 6. Security rejections: traversal filename, unsupported ext, bad zip, empty body
            r_trav = client.post(
                "/api/v1/profile/attach?filename=../evil.db&force=1",
                content=db_a_bytes,
                headers=_headers(srv, content_type="application/octet-stream"),
            )
            assert r_trav.status_code == 400

            r_ext = client.post(
                "/api/v1/profile/attach?filename=payload.exe&force=1",
                content=b"MZ123",
                headers=_headers(srv, content_type="application/octet-stream"),
            )
            assert r_ext.status_code == 400

            r_empty = client.post(
                "/api/v1/profile/attach?filename=empty.db&force=1",
                content=b"",
                headers=_headers(srv, content_type="application/octet-stream"),
            )
            assert r_empty.status_code == 400

            # Zip-slip archive rejected with 400 without damaging current profile B
            bad_zip_buf = io.BytesIO()
            with zipfile.ZipFile(bad_zip_buf, "w") as zf:
                zf.writestr("../escape.txt", "pwned")
            r_zipslip = client.post(
                "/api/v1/profile/attach?filename=bad.zip&force=1",
                content=bad_zip_buf.getvalue(),
                headers=_headers(srv, content_type="application/octet-stream"),
            )
            assert r_zipslip.status_code == 400
            assert client.get("/api/v1/status").json()["profile_id"] == pid_b

            # 7. Attaching a DB that has an interrupted running sleep_run returns 409
            running_db = tmp_path / "with_running_sleep.db"
            running_db.write_bytes(db_a_bytes)
            with sqlite3.connect(str(running_db)) as rconn:
                rconn.execute(
                    """
                    INSERT INTO sleep_runs (
                        started_at, status, events_processed_count, ops_applied_count,
                        ops_rejected_count, pre_snapshot_ref, report_json
                    ) VALUES ('2026-01-01T00:00:00Z', 'running', 0, 0, 0, ?, '{}')
                    """,
                    ("0" * 40,),
                )
            r_run_att = client.post(
                "/api/v1/profile/attach?filename=running.db&force=1",
                content=running_db.read_bytes(),
                headers=_headers(srv, content_type="application/octet-stream"),
            )
            assert r_run_att.status_code == 409
            assert r_run_att.json()["code"] == "running_sleep_runs"
            assert client.get("/api/v1/status").json()["profile_id"] == pid_b


def test_u2_import_preview_readonly_and_idempotent_apply_v1_v2(tmp_path: Path) -> None:
    data_dir = tmp_path / "prof_import"
    cfg = MemoryConfig(data_dir=data_dir)
    toml_path = data_dir / "ai-memory.toml"

    md_v1 = (
        "**Алексей:** Привет! Решаем архитектуру локальной памяти.\n\n"
        "**Бот:** Отлично, фиксируем SQLite WAL и Git-снимки.\n\n"
        "**Алексей:** Добавим также экспорт в zip.\n\n"
        "**Бот:** Принято, упакуем memory.db и snapshots.\n"
    ).encode("utf-8")

    md_v2 = (
        md_v1.decode("utf-8")
        + "\n**Алексей:** А теперь проверим инкрементальный импорт v2.\n\n"
        + "**Бот:** Старые реплики должны стать дубликатами, новые добавиться.\n"
    ).encode("utf-8")

    speaker_hdr = _ascii_json_header({"Алексей": "user", "Бот": "assistant"})

    with AIMemoryUIServer(cfg, config_path=toml_path, host="127.0.0.1", port=0) as srv:
        with httpx.Client(base_url=srv.url, timeout=15.0) as client:
            # 1. Preview on UNINITIALIZED profile is strictly read-only (does not create memory.db)
            r_pre0 = client.post(
                "/api/v1/import/preview?filename=chat_v1.md&format=auto&seq_mode=turns",
                content=md_v1,
                headers=_headers(
                    srv,
                    content_type="application/octet-stream",
                    extra={"X-Speaker-Map": speaker_hdr},
                ),
            )
            assert r_pre0.status_code == 200
            p0 = r_pre0.json()
            assert p0["ok"] is True
            assert p0["dry_run"] is True
            assert p0["detected_format"] == "md"
            assert p0["inserted_count"] == 4
            assert p0["duplicate_count"] == 0
            assert p0["logical_turns_parsed"] == 2
            assert p0["roles_breakdown"] == {"user": 2, "assistant": 2}
            assert any("не инициализирован" in w for w in p0["warnings"])
            assert not (data_dir / "memory.db").exists()

            # Apply on uninitialized profile rejected with 400
            r_app0 = client.post(
                "/api/v1/import/apply?filename=chat_v1.md&format=auto&seq_mode=turns",
                content=md_v1,
                headers=_headers(
                    srv,
                    content_type="application/octet-stream",
                    extra={"X-Speaker-Map": speaker_hdr},
                ),
            )
            assert r_app0.status_code == 400
            assert not (data_dir / "memory.db").exists()

            # 2. Initialize profile
            assert (
                client.post("/api/v1/profile/init", json={}, headers=_headers(srv)).status_code
                == 200
            )

            # 3. Preview works strictly read-only even while another SQLite writer holds IMMEDIATE txn!
            writer_conn = sqlite3.connect(str(data_dir / "memory.db"), isolation_level=None)
            try:
                writer_conn.execute("BEGIN IMMEDIATE")
                r_pre_ro = client.post(
                    "/api/v1/import/preview?filename=chat_v1.md&format=md&seq_mode=turns",
                    content=md_v1,
                    headers=_headers(
                        srv,
                        content_type="application/octet-stream",
                        extra={"X-Speaker-Map": speaker_hdr},
                    ),
                )
                assert r_pre_ro.status_code == 200
                assert r_pre_ro.json()["inserted_count"] == 4
                assert r_pre_ro.json()["duplicate_count"] == 0
            finally:
                writer_conn.execute("ROLLBACK")
                writer_conn.close()

            # Confirm dry-run did not insert any rows
            st_before = client.get("/api/v1/status").json()
            assert st_before["counts"]["pending_events"] == 0
            assert st_before["counts"]["event_seq"] == 0

            # 4. Apply v1 (seq_mode=turns) -> inserts 4 events, +2 event_seq ticks
            r_app1 = client.post(
                "/api/v1/import/apply?filename=chat_v1.md&format=md&seq_mode=turns",
                content=md_v1,
                headers=_headers(
                    srv,
                    content_type="application/octet-stream",
                    extra={"X-Speaker-Map": speaker_hdr},
                ),
            )
            assert r_app1.status_code == 200
            a1 = r_app1.json()
            assert a1["ok"] is True
            assert a1["dry_run"] is False
            assert a1["inserted_count"] == 4
            assert a1["duplicate_count"] == 0
            assert a1["event_seq_ticks_added"] == 2
            assert a1["sleep_report"] is None

            st_after1 = client.get("/api/v1/status").json()
            assert st_after1["counts"]["pending_events"] == 4
            assert st_after1["counts"]["event_seq"] == 2

            # 5. Idempotent re-apply of v1 -> 0 inserted, 4 duplicates, 0 event_seq ticks!
            r_app1_dup = client.post(
                "/api/v1/import/apply?filename=chat_v1_renamed.md&format=md&seq_mode=turns",
                content=md_v1,
                headers=_headers(
                    srv,
                    content_type="application/octet-stream",
                    extra={"X-Speaker-Map": speaker_hdr},
                ),
            )
            assert r_app1_dup.status_code == 200
            a1_dup = r_app1_dup.json()
            assert a1_dup["inserted_count"] == 0
            assert a1_dup["duplicate_count"] == 4
            assert a1_dup["event_seq_ticks_added"] == 0
            assert client.get("/api/v1/status").json()["counts"]["event_seq"] == 2

            # 6. Preview & Apply incremental v2 with seq_mode=session -> 2 new, 4 dup, +1 tick!
            r_pre2 = client.post(
                "/api/v1/import/preview?filename=chat_v2.md&format=auto&seq_mode=session",
                content=md_v2,
                headers=_headers(
                    srv,
                    content_type="application/octet-stream",
                    extra={"X-Speaker-Map": speaker_hdr},
                ),
            )
            assert r_pre2.status_code == 200
            p2 = r_pre2.json()
            assert p2["inserted_count"] == 2
            assert p2["duplicate_count"] == 4

            r_app2 = client.post(
                "/api/v1/import/apply?filename=chat_v2.md&format=auto&seq_mode=session",
                content=md_v2,
                headers=_headers(
                    srv,
                    content_type="application/octet-stream",
                    extra={"X-Speaker-Map": speaker_hdr},
                ),
            )
            assert r_app2.status_code == 200
            a2 = r_app2.json()
            assert a2["inserted_count"] == 2
            assert a2["duplicate_count"] == 4
            assert a2["event_seq_ticks_added"] == 1
            st_after2 = client.get("/api/v1/status").json()
            assert st_after2["counts"]["pending_events"] == 6
            assert st_after2["counts"]["event_seq"] == 3

            # 7. Auto-detect simple_json import works cleanly (including benign '..' in filename)
            simple_json_bytes = json.dumps(
                {
                    "conversation_id": "conv_demo_1",
                    "title": "Demo JSON",
                    "messages": [
                        {"id": "m1", "role": "user", "content": "Hello JSON"},
                        {"id": "m2", "role": "assistant", "content": "Hi from JSON"},
                    ],
                }
            ).encode("utf-8")
            r_json_pre = client.post(
                "/api/v1/import/preview?filename=export..v2.json&format=auto",
                content=simple_json_bytes,
                headers=_headers(srv, content_type="application/octet-stream"),
            )
            assert r_json_pre.status_code == 200
            assert r_json_pre.json()["filename"] == "export..v2.json"
            assert r_json_pre.json()["detected_format"] == "simple_json"
            assert r_json_pre.json()["inserted_count"] == 2


def test_u2_upload_limits_413_411_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "prof_limits"
    _init_profile_with_data(data_dir)
    cfg = MemoryConfig(data_dir=data_dir)

    with AIMemoryUIServer(
        cfg, config_path=data_dir / "ai-memory.toml", host="127.0.0.1", port=0
    ) as srv:
        # 1. Oversize Content-Length (> 16 MiB) rejected with 413 BEFORE reading body
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        try:
            conn.putrequest("POST", "/api/v1/import/preview?filename=huge.md")
            conn.putheader("Host", f"127.0.0.1:{srv.port}")
            conn.putheader("X-AI-Memory-Token", srv.csrf_token)
            conn.putheader("Origin", srv.url.rstrip("/"))
            conn.putheader("Sec-Fetch-Site", "same-origin")
            conn.putheader("Content-Type", "application/octet-stream")
            conn.putheader("Content-Length", str(u2_handlers.MAX_IMPORT_UPLOAD_BYTES + 1))
            conn.endheaders()
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 413
            assert body["code"] == "payload_too_large"
        finally:
            conn.close()

        # 2. Oversize attach Content-Length (> 512 MiB) rejected with 413
        conn2 = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        try:
            conn2.putrequest("POST", "/api/v1/profile/attach?filename=huge.zip&force=1")
            conn2.putheader("Host", f"127.0.0.1:{srv.port}")
            conn2.putheader("X-AI-Memory-Token", srv.csrf_token)
            conn2.putheader("Origin", srv.url.rstrip("/"))
            conn2.putheader("Sec-Fetch-Site", "same-origin")
            conn2.putheader("Content-Type", "application/octet-stream")
            conn2.putheader("Content-Length", str(u2_handlers.MAX_ATTACH_UPLOAD_BYTES + 1))
            conn2.endheaders()
            resp2 = conn2.getresponse()
            body2 = json.loads(resp2.read().decode("utf-8"))
            assert resp2.status == 413
            assert body2["code"] == "payload_too_large"
        finally:
            conn2.close()

        # 3. Transfer-Encoding: chunked rejected with 411 Length Required
        conn3 = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        try:
            conn3.putrequest("POST", "/api/v1/import/preview?filename=chunked.md")
            conn3.putheader("Host", f"127.0.0.1:{srv.port}")
            conn3.putheader("X-AI-Memory-Token", srv.csrf_token)
            conn3.putheader("Origin", srv.url.rstrip("/"))
            conn3.putheader("Sec-Fetch-Site", "same-origin")
            conn3.putheader("Content-Type", "application/octet-stream")
            conn3.putheader("Transfer-Encoding", "chunked")
            conn3.endheaders()
            conn3.send(b"4\r\ntest\r\n0\r\n\r\n")
            resp3 = conn3.getresponse()
            body3 = json.loads(resp3.read().decode("utf-8"))
            assert resp3.status == 411
            assert body3["code"] == "length_required"
        finally:
            conn3.close()

        # 4. Invalid X-Speaker-Map / Content-Type / active job 409 on import/apply
        with httpx.Client(base_url=srv.url, timeout=5.0) as client:
            r_bad_map = client.post(
                "/api/v1/import/preview?filename=chat.md",
                content=b"**User:** hi",
                headers=_headers(
                    srv,
                    content_type="application/octet-stream",
                    extra={"X-Speaker-Map": '{"Alice": "superuser"}'},
                ),
            )
            assert r_bad_map.status_code == 400

            r_bad_ct = client.post(
                "/api/v1/import/preview?filename=chat.md",
                content=b"**User:** hi",
                headers=_headers(srv, content_type="multipart/form-data"),
            )
            assert r_bad_ct.status_code == 400

            with srv.ctx.jobs.acquire_sync("busy_job"):
                r_busy_app = client.post(
                    "/api/v1/import/apply?filename=chat.md",
                    content=b"**User:** hi",
                    headers=_headers(srv, content_type="application/octet-stream"),
                )
                assert r_busy_app.status_code == 409
                assert r_busy_app.json()["code"] == "active_job_running"

                r_busy_att = client.post(
                    "/api/v1/profile/attach?filename=ok.db&force=1",
                    content=b"dummy",
                    headers=_headers(srv, content_type="application/octet-stream"),
                )
                assert r_busy_att.status_code == 409
                assert r_busy_att.json()["code"] == "active_job_running"
