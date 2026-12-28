"""Domain and infrastructure exception hierarchy for ai-memory.

Transport-specific libraries (such as httpx) must never leak their exception
types outside adapter modules; all external errors are translated into the
hierarchy defined here.
"""

from __future__ import annotations


class AIMemoryError(Exception):
    """Base exception for all ai-memory errors."""


class ConfigError(AIMemoryError):
    """Invalid configuration file, unknown keys, or invalid config values."""


class ValidationError(AIMemoryError):
    """Deterministic validation failure (Tier-2, runtime settings, inputs)."""


class UnsupportedSchemaVersionError(AIMemoryError):
    """Database schema user_version is newer than supported by this build."""

    def __init__(self, found_version: int, supported_version: int) -> None:
        self.found_version = found_version
        self.supported_version = supported_version
        super().__init__(
            f"Unsupported SQLite schema version {found_version}; "
            f"maximum supported version is {supported_version}"
        )


class StorageError(AIMemoryError):
    """SQLite storage, migration, integrity, or immutability error."""


class EntityNotFoundError(StorageError):
    """Requested node, event, session, or conflict does not exist."""


class ConflictStateError(StorageError):
    """Deferred conflict cannot be resolved because target state changed."""


class LockAcquisitionError(AIMemoryError):
    """Failed to acquire exclusive <data_dir>/.lock within timeout."""

    def __init__(
        self,
        lock_path: str,
        *,
        owner_pid: int | None = None,
        owner_op: str | None = None,
        started_at: str | None = None,
        message: str | None = None,
    ) -> None:
        self.lock_path = lock_path
        self.owner_pid = owner_pid
        self.owner_op = owner_op
        self.started_at = started_at
        if message is None:
            details: list[str] = []
            if owner_pid is not None:
                details.append(f"pid={owner_pid}")
            if owner_op:
                details.append(f"op={owner_op}")
            if started_at:
                details.append(f"started_at={started_at}")
            owner_str = f" ({', '.join(details)})" if details else ""
            message = f"Could not acquire lock {lock_path}{owner_str}"
        super().__init__(message)


class SnapshotError(AIMemoryError):
    """Git snapshot, ref validation, or rollback error."""


class InvalidSnapshotRefError(SnapshotError):
    """Git ref failed allowlist validation or does not resolve to a commit."""


class LLMError(AIMemoryError):
    """Base exception for LLM adapter failures."""


class LLMTransportError(LLMError):
    """Network, HTTP status, or transport-level error talking to LLM API."""


class LLMTimeoutError(LLMTransportError):
    """Connect or read timeout talking to LLM API."""


class LLMStructuredOutputError(LLMError):
    """LLM response could not be parsed as valid structured JSON."""

    def __init__(
        self,
        message: str,
        *,
        finish_reason: str | None = None,
        is_truncated: bool = False,
        is_empty: bool = False,
        raw_excerpt: str = "",
    ) -> None:
        super().__init__(message)
        self.finish_reason = finish_reason
        self.is_truncated = bool(is_truncated)
        self.is_empty = bool(is_empty)
        self.raw_excerpt = raw_excerpt


class ImportFormatError(AIMemoryError):
    """Invalid import file format, archive security violation, or attach error."""
