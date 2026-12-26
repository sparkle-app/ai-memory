"""Thread-safe server state, in-process JobManager, and TurnTrace ring buffer."""

from __future__ import annotations

import secrets
import threading
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ai_memory.config import LLMProfileConfig, MemoryConfig
from ai_memory.errors import AIMemoryError
from ai_memory.llm.client import OpenAICompatClient
from ai_memory.nlp.analyzer import RuEnTextAnalyzer

JobStatus = Literal["running", "completed", "failed", "cancelled"]
UILlmFactory = Callable[[LLMProfileConfig], Any]


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class ActiveJobConflictError(AIMemoryError):
    """Raised when an exclusive/mutating UI operation collides with an active job."""

    def __init__(self, active_job: dict[str, Any], message: str | None = None) -> None:
        self.active_job = dict(active_job)
        if message is None:
            kind = active_job.get("kind") or "operation"
            job_id = active_job.get("job_id") or ""
            message = f"Another operation is currently running: {kind} ({job_id})"
        super().__init__(message)


@dataclass
class JobRecord:
    """In-memory snapshot of an active or recently finished UI server job."""

    job_id: str
    kind: str
    status: JobStatus = "running"
    started_at: str = field(default_factory=_utc_now_iso)
    finished_at: str | None = None
    progress: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: dict[str, Any] | None = None
    cancel_requested: bool = False
    cancellable: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "progress": dict(self.progress),
            "result": self.result,
            "error": dict(self.error) if self.error is not None else None,
            "cancel_requested": self.cancel_requested,
            "cancellable": self.cancellable,
        }


class JobManager:
    """Single-writer in-process coordinator preventing concurrent mutations (409 fast-fail)."""

    def __init__(self, *, max_recent: int = 20) -> None:
        self._lock = threading.Lock()
        self._max_recent = max(1, max_recent)
        self._active: JobRecord | None = None
        self._recent: deque[dict[str, Any]] = deque(maxlen=self._max_recent)
        self._by_id: OrderedDict[str, JobRecord] = OrderedDict()

    def _evict_finished_overflow(self) -> None:
        active_id = self._active.job_id if self._active is not None else None
        limit = self._max_recent + (1 if active_id is not None else 0)
        while len(self._by_id) > limit:
            evict_key = next(
                (k for k in self._by_id if k != active_id),
                None,
            )
            if evict_key is None:
                break
            self._by_id.pop(evict_key, None)

    def get_active(self) -> dict[str, Any] | None:
        with self._lock:
            return self._active.to_dict() if self._active is not None else None

    def get_recent(self, limit: int = 5) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._recent)
        return items[: max(0, limit)]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._by_id.get(job_id)
            return rec.to_dict() if rec is not None else None

    @contextmanager
    def acquire_sync(self, kind: str) -> Iterator[JobRecord]:
        """Acquire exclusive in-process slot for a short synchronous mutation."""
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        rec = JobRecord(job_id=job_id, kind=kind, status="running", cancellable=False)
        with self._lock:
            if self._active is not None:
                raise ActiveJobConflictError(self._active.to_dict())
            self._active = rec
            self._by_id[job_id] = rec
        try:
            yield rec
        except BaseException as exc:
            with self._lock:
                rec.status = "failed"
                rec.finished_at = _utc_now_iso()
                rec.error = {"error": type(exc).__name__, "message": str(exc)}
                if self._active is rec:
                    self._active = None
                self._recent.appendleft(rec.to_dict())
                self._evict_finished_overflow()
            raise
        else:
            with self._lock:
                rec.status = "completed"
                rec.finished_at = _utc_now_iso()
                if self._active is rec:
                    self._active = None
                self._recent.appendleft(rec.to_dict())
                self._evict_finished_overflow()


def _default_ui_llm_factory(profile: LLMProfileConfig) -> OpenAICompatClient:
    return OpenAICompatClient(profile)


class UIContext:
    """Shared server context holding active config, CSRF token, analyzer, and JobManager."""

    def __init__(
        self,
        config: MemoryConfig,
        *,
        config_path: Path,
        csrf_token: str | None = None,
        llm_client_factory: UILlmFactory | None = None,
        analyzer: RuEnTextAnalyzer | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._config = config
        self.config_path = Path(config_path).resolve()
        self.csrf_token = csrf_token if csrf_token is not None else secrets.token_urlsafe(32)
        self.analyzer = analyzer if analyzer is not None else RuEnTextAnalyzer()
        self.jobs = JobManager()
        self.llm_client_factory: UILlmFactory = (
            llm_client_factory if llm_client_factory is not None else _default_ui_llm_factory
        )
        # RAM ring buffer for TurnTrace (populated in U3, kept bounded here)
        self._trace_order: deque[int] = deque(maxlen=50)
        self._traces: dict[int, dict[str, Any]] = {}
        # Lightweight cache for has_uncommitted_diff keyed by (head_sha, db/wal stat)
        self._diff_cache: tuple[tuple[Any, ...], bool] | None = None

    def get_cached_diff(self, cache_key: tuple[Any, ...]) -> bool | None:
        with self._lock:
            if self._diff_cache is not None and self._diff_cache[0] == cache_key:
                return self._diff_cache[1]
            return None

    def set_cached_diff(self, cache_key: tuple[Any, ...], value: bool) -> None:
        with self._lock:
            self._diff_cache = (cache_key, value)

    def clear_profile_caches(self) -> None:
        """Invalidate per-profile in-memory caches (e.g. after profile attach/init)."""
        with self._lock:
            self._diff_cache = None
            self._trace_order.clear()
            self._traces.clear()

    @property
    def config_writable(self) -> bool:
        return self.config_path.suffix.lower() == ".toml"

    def get_config(self) -> MemoryConfig:
        with self._lock:
            return self._config

    def set_config(self, new_config: MemoryConfig) -> None:
        with self._lock:
            self._config = new_config

    def store_trace(self, assistant_event_id: int, trace_dict: dict[str, Any]) -> None:
        with self._lock:
            if (
                assistant_event_id not in self._traces
                and len(self._trace_order) == self._trace_order.maxlen
            ):
                oldest = self._trace_order.popleft()
                self._traces.pop(oldest, None)
            if assistant_event_id in self._traces:
                try:
                    self._trace_order.remove(assistant_event_id)
                except ValueError:
                    pass
            self._trace_order.append(assistant_event_id)
            self._traces[assistant_event_id] = dict(trace_dict)

    def get_trace(self, assistant_event_id: int) -> dict[str, Any] | None:
        with self._lock:
            item = self._traces.get(assistant_event_id)
            return dict(item) if item is not None else None
