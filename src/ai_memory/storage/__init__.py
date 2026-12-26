"""SQLite storage, migrations, snapshots, and profile I/O adapters."""

from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.migrations import (
    CURRENT_SCHEMA_VERSION,
    REQUIRED_TABLES,
    apply_migrations,
    get_schema_version,
)
from ai_memory.storage.profile_io import (
    ProfileAttachResult,
    ProfileExportResult,
    ProfileVerifyResult,
    attach_profile,
    export_profile,
    validate_sqlite_db_readonly,
    verify_profile,
)
from ai_memory.storage.sqlite_store import (
    SQLiteStore,
    build_readonly_sqlite_uri,
    open_readonly_connection,
)

__all__ = [
    "CURRENT_SCHEMA_VERSION",
    "GitSnapshotStore",
    "ProfileAttachResult",
    "ProfileExportResult",
    "ProfileVerifyResult",
    "REQUIRED_TABLES",
    "SQLiteStore",
    "apply_migrations",
    "attach_profile",
    "build_readonly_sqlite_uri",
    "export_profile",
    "get_schema_version",
    "open_readonly_connection",
    "validate_sqlite_db_readonly",
    "verify_profile",
]
