"""Local loopback HTTP server (ThreadingHTTPServer) with Host/Origin/CSRF/CSP protection."""

from __future__ import annotations

import hmac
import html
import importlib.resources
import json
import select
import socket
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from ai_memory.config import LOOPBACK_HOSTS, MemoryConfig
from ai_memory.errors import (
    AIMemoryError,
    ConfigError,
    ConflictStateError,
    EntityNotFoundError,
    ImportFormatError,
    InvalidSnapshotRefError,
    LLMTimeoutError,
    LLMTransportError,
    LockAcquisitionError,
    StorageError,
    UnsupportedSchemaVersionError,
    ValidationError,
)
from ai_memory.ui.handlers.chat_sleep import (
    handle_chat_turn_start,
    handle_job_cancel,
    handle_job_get,
    handle_jobs_active,
    handle_session_messages,
    handle_sessions_list,
    handle_sleep_plan,
    handle_sleep_start,
    handle_trace_get,
)
from ai_memory.ui.handlers.eval import (
    handle_eval_checkpoint_node_get,
    handle_eval_checkpoint_previews_get,
    handle_eval_checkpoints_build_start,
    handle_eval_compare,
    handle_eval_run_get,
    handle_eval_run_start,
    handle_eval_runs_list,
    handle_eval_suites_list,
    handle_eval_sweep_get,
    handle_eval_sweeps_list,
)
from ai_memory.ui.handlers.profile_import import (
    MAX_ATTACH_UPLOAD_BYTES,
    MAX_IMPORT_UPLOAD_BYTES,
    handle_import_apply,
    handle_import_preview,
    handle_profile_attach,
    handle_profile_verify,
    parse_attach_params,
    parse_export_params,
    parse_import_params,
    precheck_import_apply,
    precheck_profile_attach,
    prepare_profile_export,
)
from ai_memory.ui.handlers.review import (
    handle_conflict_dismiss,
    handle_conflict_resolve,
    handle_conflicts_list,
    handle_diff_get,
    handle_history_get,
    handle_l0_dismiss,
    handle_l0_get,
    handle_l0_pin,
    handle_l0_unpin,
    handle_node_get,
    handle_node_protect,
    handle_node_restore,
    handle_nodes_list,
    handle_rollback_execute,
    handle_rollback_plan,
)
from ai_memory.ui.handlers.system import (
    handle_get_config,
    handle_llm_probe,
    handle_patch_config_runtime,
    handle_profile_init,
    handle_put_config_file,
    handle_status,
)
from ai_memory.ui.state import ActiveJobConflictError, UIContext, UILlmFactory

_MAX_JSON_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB
_STREAM_CHUNK_BYTES = 64 * 1024  # 64 KiB
_ERROR_DRAIN_MAX_BYTES = 1024 * 1024  # 1 MiB bounded drain for RFC 9112 §9.6 close
_ERROR_DRAIN_MAX_SEC = 0.25
_CSRF_HEADER = "X-AI-Memory-Token"
_CSRF_PLACEHOLDER = "__AI_MEMORY_CSRF_TOKEN__"

# Explicit MIME map prevents broken Windows registry MIME types (e.g. text/plain for .js)
# from failing ES module loading under `X-Content-Type-Options: nosniff`.
_STATIC_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".ico": "image/x-icon",
}

_SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    (
        "Content-Security-Policy",
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
        "base-uri 'none'; frame-ancestors 'none'",
    ),
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"),
)


def validate_ui_host(host: str) -> str:
    """Allow binding strictly to local loopback addresses only."""
    if not isinstance(host, str) or not host.strip():
        raise ConfigError("UI server host must be a non-empty loopback address")
    cleaned = host.strip()
    normalized = cleaned.lower()
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1]
    if normalized not in LOOPBACK_HOSTS:
        raise ConfigError(
            f"Refusing to bind ai-memory UI to non-loopback host {host!r}; "
            "allowed hosts: 127.0.0.1, localhost, ::1"
        )
    return normalized


def validate_ui_port(port: Any) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or port < 0 or port > 65535:
        raise ConfigError(f"UI server port must be an integer in 0..65535, got {port!r}")
    return port


def _allowed_hosts_for_port(port: int) -> frozenset[str]:
    hosts = {
        f"127.0.0.1:{port}",
        f"localhost:{port}",
        f"[::1]:{port}",
    }
    if port == 80:
        hosts.update({"127.0.0.1", "localhost", "[::1]"})
    return frozenset(hosts)


def _allowed_origins_for_port(port: int) -> frozenset[str]:
    origins = {
        f"http://127.0.0.1:{port}",
        f"http://localhost:{port}",
        f"http://[::1]:{port}",
    }
    if port == 80:
        origins.update({"http://127.0.0.1", "http://localhost", "http://[::1]"})
    return frozenset(origins)


def _map_exception_to_http(exc: BaseException) -> tuple[int, str, dict[str, Any]]:
    if isinstance(exc, ActiveJobConflictError):
        return 409, "active_job_running", {"active_job": exc.active_job}
    if isinstance(exc, LockAcquisitionError):
        return (
            409,
            "lock_busy",
            {
                "owner_pid": exc.owner_pid,
                "owner_op": exc.owner_op,
                "started_at": exc.started_at,
            },
        )
    if isinstance(exc, ConflictStateError):
        return (
            409,
            str(getattr(exc, "ui_code", "conflict_state_error")),
            dict(getattr(exc, "ui_details", {})),
        )
    if isinstance(exc, (EntityNotFoundError, InvalidSnapshotRefError)):
        return 404, "not_found", {}
    if isinstance(exc, (ValidationError, ConfigError, ImportFormatError)):
        return 400, "bad_request", {}
    if isinstance(exc, UnsupportedSchemaVersionError):
        return (
            409,
            "unsupported_schema_version",
            {
                "found_version": exc.found_version,
                "supported_version": exc.supported_version,
            },
        )
    if isinstance(exc, LLMTimeoutError):
        return 504, "llm_timeout", {}
    if isinstance(exc, LLMTransportError):
        return 502, "llm_transport_error", {}
    if isinstance(exc, StorageError):
        return 400, "storage_error", {}
    if isinstance(exc, AIMemoryError):
        return 400, "ai_memory_error", {}
    return 500, "internal_error", {}


class _PayloadTooLargeError(Exception):
    pass


class _LengthRequiredError(Exception):
    pass


class _BadJSONBodyError(Exception):
    pass


class _InternalHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        ctx: UIContext,
        bind_host: str,
    ) -> None:
        if bind_host == "::1":
            self.address_family = socket.AF_INET6
        super().__init__(server_address, handler_cls)
        self.ui_ctx = ctx
        self.bind_host = bind_host
        self.actual_port = int(self.server_address[1])
        self.allowed_hosts = _allowed_hosts_for_port(self.actual_port)
        self.allowed_origins = _allowed_origins_for_port(self.actual_port)


def _read_static_resource(rel_parts: tuple[str, ...]) -> tuple[bytes, str] | None:
    if not rel_parts:
        return None
    for seg in rel_parts:
        if not seg or seg in (".", "..") or "\\" in seg or "/" in seg or "\x00" in seg:
            return None
    root = importlib.resources.files("ai_memory.ui").joinpath("static")
    target = root
    for seg in rel_parts:
        target = target.joinpath(seg)
    if not target.is_file():
        return None
    suffix = Path(rel_parts[-1]).suffix.lower()
    content_type = _STATIC_MIME_TYPES.get(suffix)
    if content_type is None:
        return None
    return target.read_bytes(), content_type


class _UIRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _InternalHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress default stderr spam during normal/test operation.
        return

    def _send_common_headers(
        self,
        *,
        content_type: str,
        content_length: int,
        cache_control: str,
        close_connection: bool = False,
        extra_headers: tuple[tuple[str, str], ...] = (),
    ) -> None:
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(content_length))
        self.send_header("Cache-Control", cache_control)
        if close_connection:
            self.send_header("Connection", "close")
        for name, value in extra_headers:
            self.send_header(name, value)
        for name, value in _SECURITY_HEADERS:
            self.send_header(name, value)
        self.end_headers()

    def _send_file_download(
        self,
        file_path: Path,
        *,
        content_type: str,
        download_filename: str,
    ) -> None:
        size = file_path.stat().st_size
        self.send_response(200)
        self._send_common_headers(
            content_type=content_type,
            content_length=size,
            cache_control="no-store",
            extra_headers=(
                ("Content-Disposition", f'attachment; filename="{download_filename}"'),
            ),
        )
        try:
            with file_path.open("rb") as fh:
                while True:
                    chunk = fh.read(_STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (ConnectionError, OSError):
            self.close_connection = True

    def _graceful_close_after_error(self) -> None:
        """RFC 9112 §9.6 half-close + bounded drain so Windows TCP never sends RST over 4xx JSON."""
        try:
            self.wfile.flush()
        except OSError:
            return
        if self.command not in ("POST", "PUT", "PATCH", "DELETE"):
            return
        raw_len = (self.headers.get("Content-Length") or "").strip()
        has_te = bool(self.headers.get("Transfer-Encoding"))
        if not has_te and (not raw_len or raw_len == "0"):
            return
        try:
            self.connection.shutdown(socket.SHUT_WR)
        except OSError:
            return

        drained = 0
        deadline = time.monotonic() + _ERROR_DRAIN_MAX_SEC
        while drained < _ERROR_DRAIN_MAX_BYTES:
            remaining_sec = deadline - time.monotonic()
            if remaining_sec <= 0:
                break
            try:
                readable, _, _ = select.select(
                    [self.connection], [], [], min(0.05, remaining_sec)
                )
            except (OSError, ValueError):
                break
            if not readable:
                break
            try:
                chunk = self.connection.recv(
                    min(_STREAM_CHUNK_BYTES, _ERROR_DRAIN_MAX_BYTES - drained)
                )
            except OSError:
                break
            if not chunk:
                break
            drained += len(chunk)

    def _send_bytes(
        self,
        status: int,
        payload: bytes,
        *,
        content_type: str,
        cache_control: str = "no-store",
        head_only: bool = False,
        close_connection: bool = False,
    ) -> None:
        if close_connection:
            self.close_connection = True
        self.send_response(status)
        self._send_common_headers(
            content_type=content_type,
            content_length=len(payload),
            cache_control=cache_control,
            close_connection=close_connection,
        )
        if not head_only and payload:
            self.wfile.write(payload)
        if close_connection:
            self._graceful_close_after_error()

    def _send_json(
        self,
        status: int,
        data: dict[str, Any],
        *,
        head_only: bool = False,
        close_connection: bool = False,
    ) -> None:
        raw = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self._send_bytes(
            status,
            raw,
            content_type="application/json; charset=utf-8",
            cache_control="no-store",
            head_only=head_only,
            close_connection=close_connection,
        )

    def _send_error_json(
        self,
        status: int,
        *,
        error: str,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
        head_only: bool = False,
    ) -> None:
        # Always close keep-alive connection on errors so unread request bodies
        # (e.g. rejected 403/413 POST payloads) can never desync the next request.
        self._send_json(
            status,
            {
                "ok": False,
                "error": error,
                "code": code,
                "message": message,
                "details": details or {},
            },
            head_only=head_only,
            close_connection=True,
        )

    def _check_host_header(self, *, head_only: bool = False) -> bool:
        raw_host = (self.headers.get("Host") or "").strip().lower()
        if not raw_host or raw_host not in self.server.allowed_hosts:
            self._send_error_json(
                403,
                error="Forbidden",
                code="invalid_host",
                message="Request Host header is not in the local loopback allowlist",
                head_only=head_only,
            )
            return False
        return True

    def _check_mutation_security(self) -> bool:
        origin = (self.headers.get("Origin") or "").strip().lower()
        if origin and origin not in self.server.allowed_origins:
            self._send_error_json(
                403,
                error="Forbidden",
                code="invalid_origin",
                message="Cross-origin mutating requests are forbidden",
            )
            return False

        sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch_site and sec_fetch_site != "same-origin":
            self._send_error_json(
                403,
                error="Forbidden",
                code="invalid_fetch_site",
                message="Cross-site mutating requests are forbidden",
            )
            return False

        provided_token = (self.headers.get(_CSRF_HEADER) or "").strip()
        expected_token = self.server.ui_ctx.csrf_token
        if not provided_token or not hmac.compare_digest(provided_token, expected_token):
            self._send_error_json(
                403,
                error="Forbidden",
                code="invalid_csrf_token",
                message=f"Missing or invalid {_CSRF_HEADER} header",
            )
            return False
        return True

    def _read_json_body(self) -> Any:
        if self.headers.get("Transfer-Encoding"):
            raise _LengthRequiredError(
                "Chunked Transfer-Encoding is not supported for JSON API requests; "
                "send an explicit Content-Length header"
            )
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return {}
        try:
            length = int(raw_len.strip(), 10)
        except ValueError as exc:
            raise _BadJSONBodyError("Invalid Content-Length header") from exc
        if length < 0:
            raise _BadJSONBodyError("Negative Content-Length header")
        if length > _MAX_JSON_BODY_BYTES:
            raise _PayloadTooLargeError(
                f"JSON request body exceeds maximum size ({_MAX_JSON_BODY_BYTES} bytes)"
            )
        if length == 0:
            return {}

        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype and ctype != "application/json":
            raise _BadJSONBodyError(
                f"Expected Content-Type: application/json, got {ctype!r}"
            )

        raw_bytes = self.rfile.read(length)
        if len(raw_bytes) != length:
            raise _BadJSONBodyError("Unexpected EOF while reading JSON request body")
        try:
            return json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _BadJSONBodyError(f"Malformed JSON request body: {exc}") from exc

    def _stream_raw_body_to_temp_file(
        self,
        *,
        safe_filename: str,
        max_bytes: int,
    ) -> tuple[tempfile.TemporaryDirectory[str], Path]:
        """Stream raw binary upload (`application/octet-stream`) in 64 KiB chunks to disk."""
        if self.headers.get("Transfer-Encoding"):
            raise _LengthRequiredError(
                "Chunked Transfer-Encoding is not supported for binary uploads; "
                "send an explicit Content-Length header"
            )
        raw_len = self.headers.get("Content-Length")
        if raw_len is None or not raw_len.strip():
            raise _LengthRequiredError(
                "Explicit Content-Length header is required for binary uploads"
            )
        try:
            length = int(raw_len.strip(), 10)
        except ValueError as exc:
            raise ValidationError("Invalid Content-Length header") from exc
        if length < 0:
            raise ValidationError("Negative Content-Length header")
        if length == 0:
            raise ValidationError("Uploaded file is empty (0 bytes)")
        if length > max_bytes:
            max_mib = max_bytes // (1024 * 1024)
            raise _PayloadTooLargeError(
                f"Uploaded file exceeds maximum allowed size ({max_mib} MiB)"
            )

        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype and ctype != "application/octet-stream":
            raise ValidationError(
                f"Expected Content-Type: application/octet-stream, got {ctype!r}"
            )

        tmp_dir = tempfile.TemporaryDirectory(prefix="ai_memory_ui_upload_")
        try:
            dest_path = (Path(tmp_dir.name) / safe_filename).resolve()
            if not dest_path.is_relative_to(Path(tmp_dir.name).resolve()):
                raise ValidationError("Invalid upload target filename")

            remaining = length
            with dest_path.open("wb") as out_f:
                while remaining > 0:
                    chunk = self.rfile.read(min(_STREAM_CHUNK_BYTES, remaining))
                    if not chunk:
                        raise ValidationError(
                            "Unexpected EOF while reading binary upload stream"
                        )
                    out_f.write(chunk)
                    remaining -= len(chunk)
            return tmp_dir, dest_path
        except BaseException:
            tmp_dir.cleanup()
            raise

    def _serve_index_html(self, *, head_only: bool = False) -> None:
        res = _read_static_resource(("index.html",))
        if res is None:
            self._send_error_json(
                500,
                error="InternalError",
                code="missing_static_index",
                message="UI index.html asset not found in package",
                head_only=head_only,
            )
            return
        raw_bytes, content_type = res
        rendered = raw_bytes.decode("utf-8").replace(
            _CSRF_PLACEHOLDER,
            html.escape(self.server.ui_ctx.csrf_token, quote=True),
        )
        self._send_bytes(
            200,
            rendered.encode("utf-8"),
            content_type=content_type,
            cache_control="no-store",
            head_only=head_only,
        )

    def _serve_static(self, rel_path: str, *, head_only: bool = False) -> None:
        if "\\" in rel_path or "\x00" in rel_path:
            self._send_error_json(
                404,
                error="NotFound",
                code="static_not_found",
                message="Static resource not found",
                head_only=head_only,
            )
            return
        parts = tuple(seg for seg in rel_path.split("/") if seg)
        res = _read_static_resource(parts)
        if res is None:
            self._send_error_json(
                404,
                error="NotFound",
                code="static_not_found",
                message="Static resource not found",
                head_only=head_only,
            )
            return
        raw_bytes, content_type = res
        self._send_bytes(
            200,
            raw_bytes,
            content_type=content_type,
            cache_control="no-cache",
            head_only=head_only,
        )

    def _dispatch(self, method: str) -> None:
        head_only = method == "HEAD"
        if not self._check_host_header(head_only=head_only):
            return

        parsed = urlsplit(self.path)
        path = parsed.path
        ctx = self.server.ui_ctx

        if method in ("GET", "HEAD"):
            if path in ("/", "/index.html"):
                self._serve_index_html(head_only=head_only)
                return
            if path == "/favicon.svg":
                self._serve_static("favicon.svg", head_only=head_only)
                return
            if path.startswith("/static/"):
                self._serve_static(path[len("/static/") :], head_only=head_only)
                return

        if method in ("POST", "PUT", "PATCH", "DELETE"):
            if not self._check_mutation_security():
                return

        try:
            if method in ("GET", "HEAD") and path == "/api/v1/status":
                self._send_json(200, handle_status(ctx), head_only=head_only)
                return
            if method in ("GET", "HEAD") and path == "/api/v1/config":
                self._send_json(200, handle_get_config(ctx), head_only=head_only)
                return
            if method == "POST" and path == "/api/v1/profile/init":
                _ = self._read_json_body()
                self._send_json(200, handle_profile_init(ctx))
                return
            if method == "PUT" and path == "/api/v1/config/file":
                body = self._read_json_body()
                self._send_json(200, handle_put_config_file(ctx, body))
                return
            if method == "PATCH" and path == "/api/v1/config/runtime":
                body = self._read_json_body()
                self._send_json(200, handle_patch_config_runtime(ctx, body))
                return
            if method == "POST" and path == "/api/v1/llm/probe":
                body = self._read_json_body()
                self._send_json(200, handle_llm_probe(ctx, body))
                return

            # --- Stage U2: Profile verify / export / attach & Dialogue import ---
            if method in ("GET", "HEAD") and path == "/api/v1/profile/verify":
                self._send_json(200, handle_profile_verify(ctx), head_only=head_only)
                return
            if method == "GET" and path == "/api/v1/profile/export":
                query = parse_qs(parsed.query, keep_blank_values=True)
                params = parse_export_params(query)
                tmp_dir, out_path, download_name, content_type = prepare_profile_export(
                    ctx, bundle=params["bundle"]
                )
                try:
                    self._send_file_download(
                        out_path,
                        content_type=content_type,
                        download_filename=download_name,
                    )
                finally:
                    tmp_dir.cleanup()
                return
            if method == "POST" and path == "/api/v1/profile/attach":
                query = parse_qs(parsed.query, keep_blank_values=True)
                params = parse_attach_params(query)
                precheck_profile_attach(ctx, force=params["force"])
                tmp_dir, uploaded_path = self._stream_raw_body_to_temp_file(
                    safe_filename=params["filename"],
                    max_bytes=MAX_ATTACH_UPLOAD_BYTES,
                )
                try:
                    res = handle_profile_attach(
                        ctx,
                        uploaded_path=uploaded_path,
                        safe_filename=params["filename"],
                        force=params["force"],
                    )
                finally:
                    tmp_dir.cleanup()
                self._send_json(200, res)
                return
            if method == "POST" and path == "/api/v1/import/preview":
                query = parse_qs(parsed.query, keep_blank_values=True)
                params = parse_import_params(
                    query,
                    raw_speaker_map_header=self.headers.get("X-Speaker-Map"),
                )
                tmp_dir, uploaded_path = self._stream_raw_body_to_temp_file(
                    safe_filename=params["filename"],
                    max_bytes=MAX_IMPORT_UPLOAD_BYTES,
                )
                try:
                    res = handle_import_preview(
                        ctx,
                        uploaded_path=uploaded_path,
                        safe_filename=params["filename"],
                        fmt=params["format"],
                        seq_mode=params["seq_mode"],
                        session_id=params["session_id"],
                        speaker_map=params["speaker_map"],
                    )
                finally:
                    tmp_dir.cleanup()
                self._send_json(200, res)
                return
            if method == "POST" and path == "/api/v1/import/apply":
                query = parse_qs(parsed.query, keep_blank_values=True)
                params = parse_import_params(
                    query,
                    raw_speaker_map_header=self.headers.get("X-Speaker-Map"),
                    allow_start_sleep=True,
                )
                precheck_import_apply(ctx)
                tmp_dir, uploaded_path = self._stream_raw_body_to_temp_file(
                    safe_filename=params["filename"],
                    max_bytes=MAX_IMPORT_UPLOAD_BYTES,
                )
                try:
                    res = handle_import_apply(
                        ctx,
                        uploaded_path=uploaded_path,
                        safe_filename=params["filename"],
                        fmt=params["format"],
                        seq_mode=params["seq_mode"],
                        session_id=params["session_id"],
                        speaker_map=params["speaker_map"],
                        start_sleep=params["start_sleep"],
                    )
                finally:
                    tmp_dir.cleanup()
                self._send_json(200, res)
                return

            # --- Stage U3: Jobs polling, Sessions, Chat turns, TurnTrace, Background Sleep ---
            if method in ("GET", "HEAD") and path == "/api/v1/jobs/active":
                self._send_json(200, handle_jobs_active(ctx), head_only=head_only)
                return
            if method in ("GET", "HEAD") and path.startswith("/api/v1/jobs/"):
                rest = path[len("/api/v1/jobs/") :]
                if rest and "/" not in rest:
                    job_id = unquote(rest)
                    self._send_json(
                        200, handle_job_get(ctx, job_id), head_only=head_only
                    )
                    return
            if method == "POST" and path.startswith("/api/v1/jobs/") and path.endswith("/cancel"):
                rest = path[len("/api/v1/jobs/") : -len("/cancel")]
                if rest and "/" not in rest and rest != "active":
                    _ = self._read_json_body()
                    job_id = unquote(rest)
                    self._send_json(200, handle_job_cancel(ctx, job_id))
                    return

            if method in ("GET", "HEAD") and path == "/api/v1/sessions":
                query = parse_qs(parsed.query, keep_blank_values=True)
                self._send_json(
                    200, handle_sessions_list(ctx, query), head_only=head_only
                )
                return
            if (
                method in ("GET", "HEAD")
                and path.startswith("/api/v1/sessions/")
                and path.endswith("/messages")
            ):
                raw_seg = path[len("/api/v1/sessions/") : -len("/messages")]
                if raw_seg and "/" not in raw_seg:
                    # Percent-encoded %2F / %5C are valid inside imported session_ids
                    # (bound strictly as SQLite parameters, never used in filesystem paths).
                    session_id = unquote(raw_seg)
                    if "\x00" in session_id:
                        raise ValidationError("Invalid session_id in path")
                    query = parse_qs(parsed.query, keep_blank_values=True)
                    self._send_json(
                        200,
                        handle_session_messages(ctx, session_id, query),
                        head_only=head_only,
                    )
                    return

            if method == "POST" and path == "/api/v1/chat/turns":
                body = self._read_json_body()
                self._send_json(202, handle_chat_turn_start(ctx, body))
                return

            if method in ("GET", "HEAD") and path.startswith("/api/v1/traces/"):
                raw_eid = path[len("/api/v1/traces/") :]
                if raw_eid and "/" not in raw_eid:
                    if not (raw_eid.isascii() and raw_eid.isdigit()):
                        raise ValidationError("assistant_event_id must be a positive integer")
                    self._send_json(
                        200,
                        handle_trace_get(ctx, int(raw_eid, 10)),
                        head_only=head_only,
                    )
                    return

            if method in ("GET", "HEAD") and path == "/api/v1/sleep/plan":
                query = parse_qs(parsed.query, keep_blank_values=True)
                self._send_json(
                    200, handle_sleep_plan(ctx, query), head_only=head_only
                )
                return
            if method == "POST" and path == "/api/v1/sleep/start":
                body = self._read_json_body()
                self._send_json(202, handle_sleep_start(ctx, body))
                return

            # Stage U4: Review (L0, nodes, conflicts, history, diff, 2-step rollback)
            if method in ("GET", "HEAD") and path == "/api/v1/l0":
                self._send_json(200, handle_l0_get(ctx), head_only=head_only)
                return
            if method == "POST" and path.startswith("/api/v1/l0/"):
                rest = path[len("/api/v1/l0/") :]
                for suffix, handler_fn in (
                    ("/pin", handle_l0_pin),
                    ("/unpin", handle_l0_unpin),
                    ("/dismiss", handle_l0_dismiss),
                ):
                    if rest.endswith(suffix):
                        raw_nid = rest[: -len(suffix)]
                        if raw_nid and "/" not in raw_nid:
                            node_id = unquote(raw_nid)
                            body = self._read_json_body()
                            self._send_json(200, handler_fn(ctx, node_id, body))
                            return

            if method in ("GET", "HEAD") and path == "/api/v1/nodes":
                query = parse_qs(parsed.query, keep_blank_values=True)
                self._send_json(
                    200, handle_nodes_list(ctx, query), head_only=head_only
                )
                return
            if method in ("GET", "HEAD") and path.startswith("/api/v1/nodes/"):
                raw_nid = path[len("/api/v1/nodes/") :]
                if raw_nid and "/" not in raw_nid:
                    node_id = unquote(raw_nid)
                    self._send_json(
                        200, handle_node_get(ctx, node_id), head_only=head_only
                    )
                    return
            if method == "POST" and path.startswith("/api/v1/nodes/"):
                rest = path[len("/api/v1/nodes/") :]
                for suffix, handler_fn in (
                    ("/restore", handle_node_restore),
                    ("/protect", handle_node_protect),
                ):
                    if rest.endswith(suffix):
                        raw_nid = rest[: -len(suffix)]
                        if raw_nid and "/" not in raw_nid:
                            node_id = unquote(raw_nid)
                            body = self._read_json_body()
                            self._send_json(200, handler_fn(ctx, node_id, body))
                            return

            if method in ("GET", "HEAD") and path == "/api/v1/conflicts":
                query = parse_qs(parsed.query, keep_blank_values=True)
                self._send_json(
                    200, handle_conflicts_list(ctx, query), head_only=head_only
                )
                return
            if method == "POST" and path.startswith("/api/v1/conflicts/"):
                rest = path[len("/api/v1/conflicts/") :]
                for suffix, handler_fn in (
                    ("/resolve", handle_conflict_resolve),
                    ("/dismiss", handle_conflict_dismiss),
                ):
                    if rest.endswith(suffix):
                        raw_cid = rest[: -len(suffix)]
                        if raw_cid and "/" not in raw_cid:
                            conflict_id = unquote(raw_cid)
                            body = self._read_json_body()
                            self._send_json(200, handler_fn(ctx, conflict_id, body))
                            return

            if method in ("GET", "HEAD") and path == "/api/v1/history":
                query = parse_qs(parsed.query, keep_blank_values=True)
                self._send_json(
                    200, handle_history_get(ctx, query), head_only=head_only
                )
                return
            if method in ("GET", "HEAD") and path == "/api/v1/diff":
                query = parse_qs(parsed.query, keep_blank_values=True)
                self._send_json(
                    200, handle_diff_get(ctx, query), head_only=head_only
                )
                return
            if method == "POST" and path == "/api/v1/rollback/plan":
                body = self._read_json_body()
                self._send_json(200, handle_rollback_plan(ctx, body))
                return
            if method == "POST" and path == "/api/v1/rollback/execute":
                body = self._read_json_body()
                self._send_json(200, handle_rollback_execute(ctx, body))
                return

            # Step 3: Personal Replay Benchmark (/api/v1/eval/...)
            if method in ("GET", "HEAD") and path == "/api/v1/eval/suites":
                self._send_json(
                    200, handle_eval_suites_list(ctx), head_only=head_only
                )
                return
            if path.startswith("/api/v1/eval/suites/"):
                raw_rest = path[len("/api/v1/eval/suites/") :]
                segs = raw_rest.split("/")
                if all(segs):
                    suite_id = unquote(segs[0])
                    if (
                        method in ("GET", "HEAD")
                        and len(segs) == 2
                        and segs[1] == "runs"
                    ):
                        self._send_json(
                            200,
                            handle_eval_runs_list(ctx, suite_id),
                            head_only=head_only,
                        )
                        return
                    if (
                        method in ("GET", "HEAD")
                        and len(segs) == 3
                        and segs[1] == "runs"
                    ):
                        run_id = unquote(segs[2])
                        self._send_json(
                            200,
                            handle_eval_run_get(ctx, suite_id, run_id),
                            head_only=head_only,
                        )
                        return
                    if (
                        method in ("GET", "HEAD")
                        and len(segs) == 2
                        and segs[1] == "compare"
                    ):
                        query = parse_qs(parsed.query, keep_blank_values=True)
                        self._send_json(
                            200,
                            handle_eval_compare(ctx, suite_id, query),
                            head_only=head_only,
                        )
                        return
                    if (
                        method in ("GET", "HEAD")
                        and len(segs) == 2
                        and segs[1] == "sweeps"
                    ):
                        self._send_json(
                            200,
                            handle_eval_sweeps_list(ctx, suite_id),
                            head_only=head_only,
                        )
                        return
                    if (
                        method in ("GET", "HEAD")
                        and len(segs) == 3
                        and segs[1] == "sweeps"
                    ):
                        sweep_id = unquote(segs[2])
                        self._send_json(
                            200,
                            handle_eval_sweep_get(ctx, suite_id, sweep_id),
                            head_only=head_only,
                        )
                        return
                    if (
                        method in ("GET", "HEAD")
                        and len(segs) == 5
                        and segs[1] == "checkpoints"
                        and segs[4] == "previews"
                    ):
                        fp = unquote(segs[2])
                        case_id = unquote(segs[3])
                        query = parse_qs(parsed.query, keep_blank_values=True)
                        self._send_json(
                            200,
                            handle_eval_checkpoint_previews_get(
                                ctx, suite_id, fp, case_id, query
                            ),
                            head_only=head_only,
                        )
                        return
                    if (
                        method in ("GET", "HEAD")
                        and len(segs) == 6
                        and segs[1] == "checkpoints"
                        and segs[4] == "nodes"
                    ):
                        fp = unquote(segs[2])
                        case_id = unquote(segs[3])
                        node_id = unquote(segs[5])
                        self._send_json(
                            200,
                            handle_eval_checkpoint_node_get(
                                ctx, suite_id, fp, case_id, node_id
                            ),
                            head_only=head_only,
                        )
                        return
                    if (
                        method == "POST"
                        and len(segs) == 2
                        and segs[1] == "run"
                    ):
                        body = self._read_json_body()
                        self._send_json(
                            202, handle_eval_run_start(ctx, suite_id, body)
                        )
                        return
                    if (
                        method == "POST"
                        and len(segs) == 3
                        and segs[1] == "checkpoints"
                        and segs[2] == "build"
                    ):
                        body = self._read_json_body()
                        self._send_json(
                            202,
                            handle_eval_checkpoints_build_start(
                                ctx, suite_id, body
                            ),
                        )
                        return

            if path.startswith("/api/"):
                self._send_error_json(
                    404,
                    error="NotFound",
                    code="endpoint_not_found",
                    message=f"Unknown API route: {method} {path}",
                    head_only=head_only,
                )
            else:
                self._send_error_json(
                    404,
                    error="NotFound",
                    code="not_found",
                    message=f"Resource not found: {path}",
                    head_only=head_only,
                )
        except _LengthRequiredError as exc:
            self._send_error_json(
                411,
                error="LengthRequired",
                code="length_required",
                message=str(exc),
                head_only=head_only,
            )
        except _PayloadTooLargeError as exc:
            self._send_error_json(
                413,
                error="PayloadTooLarge",
                code="payload_too_large",
                message=str(exc),
                head_only=head_only,
            )
        except _BadJSONBodyError as exc:
            self._send_error_json(
                400,
                error="BadRequest",
                code="invalid_json_body",
                message=str(exc),
                head_only=head_only,
            )
        except Exception as exc:
            status, code, details = _map_exception_to_http(exc)
            # Never leak raw api_key in any unexpected error message
            cfg = ctx.get_config()
            msg = str(exc)
            for secret in (cfg.solver_llm.api_key, cfg.archivist_llm.api_key):
                if secret and len(secret) >= 3 and secret in msg:
                    msg = msg.replace(secret, "[REDACTED]")
            self._send_error_json(
                status,
                error=type(exc).__name__,
                code=code,
                message=msg if status != 500 else "Internal server error",
                details=details,
                head_only=head_only,
            )

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_HEAD(self) -> None:
        self._dispatch("HEAD")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_PATCH(self) -> None:
        self._dispatch("PATCH")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")


class AIMemoryUIServer:
    """Lifecycle wrapper around the local loopback ThreadingHTTPServer."""

    def __init__(
        self,
        config: MemoryConfig,
        *,
        config_path: Path,
        benchmarks_dir: Path | None = None,
        host: str = "127.0.0.1",
        port: int = 8765,
        csrf_token: str | None = None,
        llm_client_factory: UILlmFactory | None = None,
    ) -> None:
        validated_host = validate_ui_host(host)
        validated_port = validate_ui_port(port)
        self.host = validated_host
        self.ctx = UIContext(
            config,
            config_path=config_path,
            benchmarks_dir=benchmarks_dir,
            csrf_token=csrf_token,
            llm_client_factory=llm_client_factory,
        )
        self._httpd = _InternalHTTPServer(
            (validated_host, validated_port),
            _UIRequestHandler,
            ctx=self.ctx,
            bind_host=validated_host,
        )
        self.port = self._httpd.actual_port
        self._thread: threading.Thread | None = None
        self._serving = False
        self._closed = False

    @property
    def url(self) -> str:
        host_display = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host_display}:{self.port}/"

    @property
    def csrf_token(self) -> str:
        return self.ctx.csrf_token

    def serve_forever(self) -> None:
        self._serving = True
        try:
            self._httpd.serve_forever(poll_interval=0.2)
        finally:
            self._serving = False

    def start_in_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self.serve_forever,
            name=f"ai-memory-ui-{self.port}",
            daemon=True,
        )
        self._thread.start()

    def shutdown(self) -> None:
        if not self._closed:
            if self._serving or (self._thread is not None and self._thread.is_alive()):
                self._httpd.shutdown()
            if self._thread is not None:
                self._thread.join(timeout=5.0)
                self._thread = None

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._httpd.server_close()

    def __enter__(self) -> AIMemoryUIServer:
        self.start_in_thread()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()
        self.close()
