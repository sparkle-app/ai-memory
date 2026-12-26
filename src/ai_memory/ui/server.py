"""Local loopback HTTP server (ThreadingHTTPServer) with Host/Origin/CSRF/CSP protection."""

from __future__ import annotations

import hmac
import html
import importlib.resources
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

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
        return 409, "conflict_state_error", {}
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
    ) -> None:
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(content_length))
        self.send_header("Cache-Control", cache_control)
        if close_connection:
            self.send_header("Connection", "close")
        for name, value in _SECURITY_HEADERS:
            self.send_header(name, value)
        self.end_headers()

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
        try:
            return json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _BadJSONBodyError(f"Malformed JSON request body: {exc}") from exc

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
