"""Git-backed canonical L1 JSONL SnapshotStore (docs/ARCHITECTURE.md §6.4).

Strictly isolated from SQLiteStore: communicates purely via L1SnapshotState
domain models and local git.exe subprocesses (shell=False, Windows-safe flags).
"""

from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_memory.core.models import (
    Conflict,
    DistinctPair,
    Edge,
    L1SnapshotState,
    Node,
    NodeActivation,
    NodeSource,
    SnapshotDiff,
    SnapshotInfo,
    Trigger,
)
from ai_memory.errors import InvalidSnapshotRefError, SnapshotError

L1_JSONL_FILES: tuple[str, ...] = (
    "nodes.jsonl",
    "node_sources.jsonl",
    "edges.jsonl",
    "triggers.jsonl",
    "distinct_pairs.jsonl",
    "node_activations.jsonl",
    "conflicts.jsonl",
)
META_FILENAME = "meta.json"

_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_HEAD_TILDE_RE = re.compile(r"^HEAD~([1-9][0-9]{0,2})$")
_GIT_BASE_FLAGS: tuple[str, ...] = (
    "-c",
    "core.autocrlf=false",
    "-c",
    "core.quotepath=false",
    "-c",
    "commit.gpgsign=false",
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def validate_git_ref(ref: str) -> str:
    """Validate a git ref strictly against §6.4 п. 3 allowlist."""
    if not isinstance(ref, str):
        raise InvalidSnapshotRefError(f"Git ref must be a string, got {type(ref).__name__}")
    if not ref:
        raise InvalidSnapshotRefError("Git ref must not be empty")
    if any(ch.isspace() or ord(ch) < 32 for ch in ref):
        raise InvalidSnapshotRefError(f"Git ref contains whitespace/control chars: {ref!r}")
    if ref.startswith("-"):
        raise InvalidSnapshotRefError(f"Git ref must not start with '-': {ref!r}")
    if ".." in ref or "@{" in ref or "\\" in ref or "/" in ref:
        raise InvalidSnapshotRefError(f"Git ref contains forbidden sequence: {ref!r}")
    if ref == "HEAD":
        return "HEAD"
    if _HEAD_TILDE_RE.match(ref):
        return ref
    if _SHA_RE.match(ref):
        return ref
    raise InvalidSnapshotRefError(
        f"Git ref {ref!r} rejected; expected 7-40 hex SHA, HEAD, or HEAD~<1..999>"
    )


def _dump_jsonl(records: list[dict[str, Any]]) -> str:
    if not records:
        return ""
    lines = [
        json.dumps(rec, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
        .replace("\x85", "\\u0085")
        for rec in records
    ]
    return "\n".join(lines) + "\n"


def _parse_jsonl(raw: str) -> list[dict[str, Any]]:
    """Parse JSONL strictly on LF (`\\n`), never splitting on Unicode LS/PS/NEL."""
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw.split("\n"), start=1):
        if line.endswith("\r"):
            line = line[:-1]
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SnapshotError(f"Corrupted JSONL at line {line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise SnapshotError(f"Expected JSON object at line {line_no}")
        records.append(obj)
    return records


def serialize_l1_state(state: L1SnapshotState) -> dict[str, str]:
    """Serialize L1SnapshotState into 7 canonical sorted JSONL strings (§1.5, §2.5).

    Excludes surrogate AUTOINCREMENT keys (nodes.id, triggers.trigger_id,
    node_activations.activation_id) and derived cache (nodes.decay_score).
    """
    nodes_sorted = sorted(state.nodes, key=lambda n: n.node_id)
    node_records = [
        {
            "activation_count": n.activation_count,
            "beacon": n.beacon,
            "cluster_id": n.cluster_id,
            "compression_profile": n.compression_profile,
            "created_at": n.created_at,
            "created_event_seq": n.created_event_seq,
            "epistemic_status": n.epistemic_status,
            "extra_levels_json": json.dumps(
                json.loads(n.extra_levels_json),
                ensure_ascii=False,
                sort_keys=True,
            ),
            "is_eviction_protected": 1 if n.is_eviction_protected else 0,
            "l0_candidate_reason": n.l0_candidate_reason,
            "l0_pinned_event_id": n.l0_pinned_event_id,
            "l0_status": n.l0_status,
            "last_activated_event_seq": n.last_activated_event_seq,
            "merged_into_node_id": n.merged_into_node_id,
            "n1_full": n.n1_full,
            "n2_summary": n.n2_summary,
            "node_id": n.node_id,
            "node_type": n.node_type,
            "rationale": n.rationale,
            "sleep_cycles_survived": n.sleep_cycles_survived,
            "status": n.status,
            "title": n.title,
            "trust_tier": n.trust_tier,
            "updated_at": n.updated_at,
        }
        for n in nodes_sorted
    ]

    sources_sorted = sorted(state.node_sources, key=lambda s: (s.node_id, s.event_id))
    source_records = [
        {
            "added_at": s.added_at,
            "event_id": s.event_id,
            "evidence_quote": s.evidence_quote,
            "node_id": s.node_id,
        }
        for s in sources_sorted
    ]

    edges_sorted = sorted(
        state.edges, key=lambda e: (e.src_id, e.dst_id, e.relation_type)
    )
    edge_records = [
        {
            "co_activation_count": e.co_activation_count,
            "created_at": e.created_at,
            "dst_id": e.dst_id,
            "evidence_quote": e.evidence_quote,
            "last_co_activated_seq": e.last_co_activated_seq,
            "prior_weight": e.prior_weight,
            "relation_type": e.relation_type,
            "source_event_id": e.source_event_id,
            "src_id": e.src_id,
            "status": e.status,
            "transition_count": e.transition_count,
            "trust_tier": e.trust_tier,
            "updated_at": e.updated_at,
        }
        for e in edges_sorted
    ]

    triggers_sorted = sorted(
        state.triggers, key=lambda t: (t.node_id, t.normalized_phrase)
    )
    trigger_records = [
        {
            "created_at": t.created_at,
            "lemmatized_phrase": t.lemmatized_phrase,
            "node_id": t.node_id,
            "normalized_phrase": t.normalized_phrase,
            "raw_phrase": t.raw_phrase,
            "trigger_kind": t.trigger_kind,
            "weight": t.weight,
        }
        for t in triggers_sorted
    ]

    dp_sorted = sorted(state.distinct_pairs, key=lambda d: (d.node_a, d.node_b))
    dp_records = [
        {
            "created_at": d.created_at,
            "node_a": d.node_a,
            "node_b": d.node_b,
            "reason": d.reason,
        }
        for d in dp_sorted
    ]

    acts_sorted = sorted(
        state.node_activations,
        key=lambda a: (
            a.node_id,
            a.event_seq,
            a.event_id is not None,
            a.event_id or 0,
            a.activation_kind,
            a.created_at,
        ),
    )
    act_records = [
        {
            "activation_kind": a.activation_kind,
            "created_at": a.created_at,
            "event_id": a.event_id,
            "event_seq": a.event_seq,
            "node_id": a.node_id,
        }
        for a in acts_sorted
    ]

    conflicts_sorted = sorted(state.conflicts, key=lambda c: c.fingerprint)
    conflict_records = [
        {
            "conflict_id": c.conflict_id,
            "conflict_type": c.conflict_type,
            "created_at": c.created_at,
            "description": c.description,
            "fingerprint": c.fingerprint,
            "node_a_id": c.node_a_id,
            "node_b_id": c.node_b_id,
            "proposed_payload_json": c.proposed_payload_json,
            "resolution_note": c.resolution_note,
            "source_event_id": c.source_event_id,
            "status": c.status,
            "updated_at": c.updated_at,
        }
        for c in conflicts_sorted
    ]

    return {
        "nodes.jsonl": _dump_jsonl(node_records),
        "node_sources.jsonl": _dump_jsonl(source_records),
        "edges.jsonl": _dump_jsonl(edge_records),
        "triggers.jsonl": _dump_jsonl(trigger_records),
        "distinct_pairs.jsonl": _dump_jsonl(dp_records),
        "node_activations.jsonl": _dump_jsonl(act_records),
        "conflicts.jsonl": _dump_jsonl(conflict_records),
    }


def deserialize_l1_state(files: dict[str, str]) -> L1SnapshotState:
    """Deserialize 7 canonical JSONL strings back into L1SnapshotState."""
    nodes = tuple(
        Node(
            node_id=str(r["node_id"]),
            node_type=r["node_type"],
            title=str(r["title"]),
            beacon=str(r["beacon"]),
            n2_summary=str(r["n2_summary"]),
            n1_full=str(r["n1_full"]),
            extra_levels_json=str(r.get("extra_levels_json", "{}")),
            compression_profile=str(r.get("compression_profile", "default_k3")),
            rationale=r.get("rationale"),
            trust_tier=r["trust_tier"],
            epistemic_status=r.get("epistemic_status", "confirmed"),
            status=r.get("status", "active"),
            merged_into_node_id=r.get("merged_into_node_id"),
            l0_status=r.get("l0_status", "none"),
            l0_candidate_reason=r.get("l0_candidate_reason"),
            l0_pinned_event_id=(
                int(r["l0_pinned_event_id"])
                if r.get("l0_pinned_event_id") is not None
                else None
            ),
            is_eviction_protected=bool(r.get("is_eviction_protected", 0)),
            cluster_id=r.get("cluster_id"),
            activation_count=int(r.get("activation_count", 0)),
            decay_score=1.0,  # Recomputed deterministically on restore
            created_event_seq=int(r["created_event_seq"]),
            last_activated_event_seq=int(r["last_activated_event_seq"]),
            sleep_cycles_survived=int(r.get("sleep_cycles_survived", 0)),
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )
        for r in _parse_jsonl(files.get("nodes.jsonl", ""))
    )

    node_sources = tuple(
        NodeSource(
            node_id=str(r["node_id"]),
            event_id=int(r["event_id"]),
            evidence_quote=r.get("evidence_quote"),
            added_at=str(r["added_at"]),
        )
        for r in _parse_jsonl(files.get("node_sources.jsonl", ""))
    )

    edges = tuple(
        Edge(
            src_id=str(r["src_id"]),
            dst_id=str(r["dst_id"]),
            relation_type=r["relation_type"],
            prior_weight=float(r.get("prior_weight", 0.35)),
            co_activation_count=int(r.get("co_activation_count", 0)),
            transition_count=int(r.get("transition_count", 0)),
            trust_tier=r["trust_tier"],
            source_event_id=(
                int(r["source_event_id"])
                if r.get("source_event_id") is not None
                else None
            ),
            evidence_quote=r.get("evidence_quote"),
            status=r.get("status", "active"),
            last_co_activated_seq=(
                int(r["last_co_activated_seq"])
                if r.get("last_co_activated_seq") is not None
                else None
            ),
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )
        for r in _parse_jsonl(files.get("edges.jsonl", ""))
    )

    triggers = tuple(
        Trigger(
            node_id=str(r["node_id"]),
            raw_phrase=str(r["raw_phrase"]),
            normalized_phrase=str(r["normalized_phrase"]),
            lemmatized_phrase=str(r["lemmatized_phrase"]),
            trigger_kind=r.get("trigger_kind", "alias"),
            weight=float(r.get("weight", 1.0)),
            created_at=str(r["created_at"]),
        )
        for r in _parse_jsonl(files.get("triggers.jsonl", ""))
    )

    distinct_pairs = tuple(
        DistinctPair(
            node_a=str(r["node_a"]),
            node_b=str(r["node_b"]),
            reason=str(r["reason"]),
            created_at=str(r["created_at"]),
        )
        for r in _parse_jsonl(files.get("distinct_pairs.jsonl", ""))
    )

    node_activations = tuple(
        NodeActivation(
            node_id=str(r["node_id"]),
            event_seq=int(r["event_seq"]),
            event_id=int(r["event_id"]) if r.get("event_id") is not None else None,
            activation_kind=r["activation_kind"],
            created_at=str(r["created_at"]),
        )
        for r in _parse_jsonl(files.get("node_activations.jsonl", ""))
    )

    conflicts = tuple(
        Conflict(
            conflict_id=str(r["conflict_id"]),
            node_a_id=str(r["node_a_id"]),
            node_b_id=r.get("node_b_id"),
            source_event_id=(
                int(r["source_event_id"])
                if r.get("source_event_id") is not None
                else None
            ),
            conflict_type=r["conflict_type"],
            fingerprint=str(r["fingerprint"]),
            status=r.get("status", "open"),
            description=str(r["description"]),
            proposed_payload_json=r.get("proposed_payload_json"),
            resolution_note=r.get("resolution_note"),
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )
        for r in _parse_jsonl(files.get("conflicts.jsonl", ""))
    )

    return L1SnapshotState(
        nodes=nodes,
        node_sources=node_sources,
        triggers=triggers,
        edges=edges,
        distinct_pairs=distinct_pairs,
        node_activations=node_activations,
        conflicts=conflicts,
    )


def compute_structured_diff(
    from_ref: str,
    to_ref: str,
    before: L1SnapshotState,
    after: L1SnapshotState,
) -> SnapshotDiff:
    """Compute structured L1 diff + unified JSONL diff text between two states."""
    before_files = serialize_l1_state(before)
    after_files = serialize_l1_state(after)

    changed_files: list[str] = []
    unified_chunks: list[str] = []
    def _lf_lines(text: str) -> list[str]:
        if not text:
            return []
        parts = text.split("\n")
        if parts and parts[-1] == "":
            parts.pop()
        return [p + "\n" for p in parts]

    for fname in L1_JSONL_FILES:
        if before_files[fname] != after_files[fname]:
            changed_files.append(fname)
            unified_chunks.extend(
                difflib.unified_diff(
                    _lf_lines(before_files[fname]),
                    _lf_lines(after_files[fname]),
                    fromfile=f"{from_ref}/{fname}",
                    tofile=f"{to_ref}/{fname}",
                )
            )

    before_nodes = {n.node_id: n for n in before.nodes}
    after_nodes = {n.node_id: n for n in after.nodes}
    nodes_added = tuple(sorted(set(after_nodes) - set(before_nodes)))
    nodes_archived: list[str] = []
    nodes_merged: list[str] = []
    nodes_updated: list[tuple[str, tuple[str, ...]]] = []

    compare_fields = (
        "node_type",
        "title",
        "beacon",
        "n2_summary",
        "n1_full",
        "extra_levels_json",
        "compression_profile",
        "rationale",
        "trust_tier",
        "epistemic_status",
        "status",
        "merged_into_node_id",
        "l0_status",
        "l0_candidate_reason",
        "l0_pinned_event_id",
        "is_eviction_protected",
        "cluster_id",
        "activation_count",
        "last_activated_event_seq",
        "sleep_cycles_survived",
    )
    for nid in sorted(set(before_nodes) & set(after_nodes)):
        bn, an = before_nodes[nid], after_nodes[nid]
        diff_fields_list: list[str] = []
        for f in compare_fields:
            bv, av = getattr(bn, f), getattr(an, f)
            if f == "extra_levels_json":
                if json.loads(bv) != json.loads(av):
                    diff_fields_list.append(f)
            elif bv != av:
                diff_fields_list.append(f)
        if diff_fields_list:
            nodes_updated.append((nid, tuple(diff_fields_list)))
        if bn.status != "archived" and an.status == "archived":
            nodes_archived.append(nid)
        if bn.status != "merged" and an.status == "merged":
            nodes_merged.append(nid)

    before_edges = {(e.src_id, e.dst_id, e.relation_type): e for e in before.edges}
    after_edges = {(e.src_id, e.dst_id, e.relation_type): e for e in after.edges}
    edges_changed = tuple(
        sorted(
            k
            for k in set(before_edges) | set(after_edges)
            if before_edges.get(k) != after_edges.get(k)
        )
    )

    before_trigs = {(t.node_id, t.normalized_phrase) for t in before.triggers}
    after_trigs = {(t.node_id, t.normalized_phrase) for t in after.triggers}
    triggers_added = tuple(sorted(after_trigs - before_trigs))

    before_conflicts = {c.fingerprint for c in before.conflicts}
    after_conflicts = {c.fingerprint for c in after.conflicts}
    conflicts_added = tuple(sorted(after_conflicts - before_conflicts))

    before_dp = {(d.node_a, d.node_b) for d in before.distinct_pairs}
    after_dp = {(d.node_a, d.node_b) for d in after.distinct_pairs}
    distinct_pairs_added = tuple(sorted(after_dp - before_dp))

    return SnapshotDiff(
        from_ref=from_ref,
        to_ref=to_ref,
        raw_diff="".join(unified_chunks),
        changed_files=tuple(changed_files),
        is_empty=len(changed_files) == 0,
        nodes_added=nodes_added,
        nodes_updated=tuple(nodes_updated),
        nodes_archived=tuple(nodes_archived),
        nodes_merged=tuple(nodes_merged),
        edges_changed=edges_changed,
        triggers_added=triggers_added,
        conflicts_added=conflicts_added,
        distinct_pairs_added=distinct_pairs_added,
    )


def _atomic_write_utf8(path: Path, text: str) -> None:
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp_path, path)


class GitSnapshotStore:
    """Git-backed SnapshotStore for canonical L1 JSONL snapshots (<data_dir>/snapshots)."""

    def __init__(
        self,
        snapshots_dir: Path | str,
        *,
        git_executable: str = "git",
        timeout_sec: float = 30.0,
    ) -> None:
        self.snapshots_dir = Path(snapshots_dir)
        self._git = git_executable
        self._timeout = timeout_sec

    def _run_git(
        self,
        args: list[str],
        *,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        argv = [self._git, *_GIT_BASE_FLAGS, *args]
        try:
            proc = subprocess.run(
                argv,
                cwd=str(self.snapshots_dir),
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SnapshotError(f"git command failed ({args[:2]}): {exc}") from exc
        if check and proc.returncode != 0:
            raise SnapshotError(
                f"git {' '.join(args[:3])} failed (rc={proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        return proc

    def _is_git_repo(self) -> bool:
        return (self.snapshots_dir / ".git").is_dir()

    def _write_l1_files(self, files: dict[str, str]) -> None:
        for fname in L1_JSONL_FILES:
            _atomic_write_utf8(self.snapshots_dir / fname, files[fname])

    def _write_meta(self, meta: dict[str, Any]) -> None:
        payload = json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        _atomic_write_utf8(self.snapshots_dir / META_FILENAME, payload)

    def ensure_initialized(
        self,
        initial_state: L1SnapshotState | None = None,
        meta: dict[str, Any] | None = None,
    ) -> SnapshotInfo:
        """Idempotently initialize <data_dir>/snapshots/ git repo (§6.4 п. 1)."""
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        if self._is_git_repo():
            head = self.get_head_ref()
            return SnapshotInfo(
                ref=head,
                is_empty=True,
                label="already_initialized",
                timestamp=_utc_now_iso(),
                committed=False,
            )

        self._run_git(["init", "-b", "main"])
        local_cfg = (
            ("user.name", "ai-memory"),
            ("user.email", "local@ai-memory.invalid"),
            ("core.autocrlf", "false"),
            ("core.quotepath", "false"),
            ("commit.gpgsign", "false"),
        )
        for key, value in local_cfg:
            self._run_git(["config", "--local", key, value])

        state = initial_state if initial_state is not None else L1SnapshotState()
        files = serialize_l1_state(state)
        self._write_l1_files(files)

        now = _utc_now_iso()
        kind = "attach" if initial_state is not None else "init"
        meta_payload: dict[str, Any] = {
            "schema_version": 1,
            "snapshot_kind": kind,
            "event_seq": 0,
            "sleep_run_id": None,
            "timestamp": now,
        }
        if meta:
            meta_payload.update(meta)
        self._write_meta(meta_payload)

        self._run_git(["add", "--", *L1_JSONL_FILES, META_FILENAME])
        label = (
            "attach initial L1 snapshot"
            if initial_state is not None
            else "init empty L1 snapshot"
        )
        self._run_git(["commit", "-m", label])
        head = self.get_head_ref()
        return SnapshotInfo(
            ref=head,
            is_empty=False,
            label=label,
            timestamp=now,
            committed=True,
        )

    def get_head_ref(self) -> str:
        proc = self._run_git(["rev-parse", "HEAD"])
        return proc.stdout.strip()

    def get_root_ref(self) -> str:
        proc = self._run_git(["rev-list", "--max-parents=0", "HEAD"])
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            raise SnapshotError("No root commit found in snapshots repository")
        return lines[-1]

    def resolve_ref(self, ref: str) -> str:
        validated = validate_git_ref(ref)
        proc = self._run_git(["rev-parse", "--verify", f"{validated}^{{commit}}"], check=False)
        if proc.returncode != 0:
            raise InvalidSnapshotRefError(
                f"Git ref {ref!r} does not resolve to an existing commit"
            )
        return proc.stdout.strip()

    def ref_exists(self, ref: str) -> bool:
        try:
            validated = validate_git_ref(ref)
        except InvalidSnapshotRefError:
            return False
        proc = self._run_git(["cat-file", "-e", f"{validated}^{{commit}}"], check=False)
        return proc.returncode == 0

    def is_strict_ancestor(self, ancestor_sha: str, descendant_sha: str) -> bool:
        """True iff ancestor_sha is a STRICT ancestor of descendant_sha (never equal)."""
        a_sha = self.resolve_ref(ancestor_sha)
        d_sha = self.resolve_ref(descendant_sha)
        if a_sha == d_sha:
            return False
        proc = self._run_git(
            ["merge-base", "--is-ancestor", a_sha, d_sha], check=False
        )
        return proc.returncode == 0

    def is_ancestor_or_equal(self, ancestor_sha: str, descendant_sha: str) -> bool:
        """True iff ancestor_sha == descendant_sha or is an ancestor of descendant_sha."""
        a_sha = self.resolve_ref(ancestor_sha)
        d_sha = self.resolve_ref(descendant_sha)
        if a_sha == d_sha:
            return True
        proc = self._run_git(
            ["merge-base", "--is-ancestor", a_sha, d_sha], check=False
        )
        return proc.returncode == 0

    def read_head_meta(self) -> tuple[str, dict[str, Any]] | None:
        """Read-only HEAD SHA + meta.json via git show (independent of .git/index.lock)."""
        if not self._is_git_repo():
            return None
        head_proc = self._run_git(["rev-parse", "HEAD"], check=False)
        if head_proc.returncode != 0:
            return None
        head_sha = head_proc.stdout.strip()
        meta_proc = self._run_git(["show", f"{head_sha}:{META_FILENAME}"], check=False)
        if meta_proc.returncode != 0:
            return head_sha, {}
        try:
            parsed = json.loads(meta_proc.stdout)
        except json.JSONDecodeError:
            parsed = {}
        return head_sha, parsed if isinstance(parsed, dict) else {}

    def reset_index_best_effort(self) -> bool:
        """Best-effort git reset --mixed HEAD without raising if index is locked."""
        if not self._is_git_repo():
            return False
        try:
            proc = self._run_git(["reset", "--mixed", "HEAD"], check=False)
            return proc.returncode == 0
        except SnapshotError:
            return False

    def read_snapshot(self, ref: str) -> L1SnapshotState:
        """Strictly read-only read of all 7 JSONL files from ref via git show."""
        sha = self.resolve_ref(ref)
        files: dict[str, str] = {}
        for fname in L1_JSONL_FILES:
            proc = self._run_git(["show", f"{sha}:{fname}"])
            files[fname] = proc.stdout
        return deserialize_l1_state(files)

    def has_uncommitted_diff(self, state: L1SnapshotState) -> bool:
        """Read-only check whether state differs from HEAD across the 7 L1 JSONL files."""
        head_files = serialize_l1_state(self.read_snapshot("HEAD"))
        live_files = serialize_l1_state(state)
        return any(head_files[f] != live_files[f] for f in L1_JSONL_FILES)

    def save(
        self,
        label: str,
        meta: dict[str, Any],
        state: L1SnapshotState,
    ) -> SnapshotInfo:
        """Atomically write 7 L1 JSONL files and commit iff they differ from HEAD (§6.4 п. 2)."""
        self._run_git(["reset", "--mixed", "HEAD"])
        head_sha = self.get_head_ref()
        files = serialize_l1_state(state)
        self._write_l1_files(files)

        diff_proc = self._run_git(
            ["diff", "--quiet", "HEAD", "--", *L1_JSONL_FILES], check=False
        )
        now = _utc_now_iso()
        if diff_proc.returncode == 0:
            return SnapshotInfo(
                ref=head_sha,
                is_empty=True,
                label=label,
                timestamp=now,
                committed=False,
            )
        if diff_proc.returncode != 1:
            raise SnapshotError(
                f"git diff --quiet HEAD failed (rc={diff_proc.returncode}): "
                f"{diff_proc.stderr.strip()}"
            )

        meta_payload = dict(meta)
        meta_payload.setdefault("schema_version", 1)
        meta_payload.setdefault("timestamp", now)
        self._write_meta(meta_payload)

        self._run_git(["add", "--", *L1_JSONL_FILES, META_FILENAME])
        self._run_git(["commit", "-m", label])
        new_sha = self.get_head_ref()
        return SnapshotInfo(
            ref=new_sha,
            is_empty=False,
            label=label,
            timestamp=now,
            committed=True,
        )

    def commit_rollback(
        self,
        target_ref: str,
        meta: dict[str, Any],
        state: L1SnapshotState,
    ) -> SnapshotInfo:
        """Create a forward non-destructive rollback commit on top of HEAD (§6.4 п. 4)."""
        target_sha = self.resolve_ref(target_ref)
        self._run_git(["reset", "--mixed", "HEAD"])
        files = serialize_l1_state(state)
        self._write_l1_files(files)

        now = _utc_now_iso()
        meta_payload = dict(meta)
        meta_payload["snapshot_kind"] = "rollback"
        meta_payload["sleep_run_id"] = None
        meta_payload["rollback_target_sha"] = target_sha
        meta_payload.setdefault("schema_version", 1)
        meta_payload.setdefault("timestamp", now)
        self._write_meta(meta_payload)

        self._run_git(["add", "--", *L1_JSONL_FILES, META_FILENAME])
        label = f"rollback to {target_sha[:12]}"
        self._run_git(["commit", "--allow-empty", "-m", label])
        new_sha = self.get_head_ref()
        return SnapshotInfo(
            ref=new_sha,
            is_empty=False,
            label=label,
            timestamp=now,
            committed=True,
        )

    def diff(
        self,
        from_ref: str,
        to_ref: str,
        *,
        working_state: L1SnapshotState | None = None,
    ) -> SnapshotDiff:
        """Compute structured + unified diff between two refs or ref vs WORKING."""
        from_sha = self.resolve_ref(from_ref)
        before_state = self.read_snapshot(from_sha)
        if to_ref == "WORKING":
            if working_state is None:
                raise SnapshotError("working_state must be supplied when to_ref='WORKING'")
            return compute_structured_diff(from_sha, "WORKING", before_state, working_state)
        to_sha = self.resolve_ref(to_ref)
        after_state = self.read_snapshot(to_sha)
        return compute_structured_diff(from_sha, to_sha, before_state, after_state)

    def history(self, limit: int = 20) -> list[SnapshotInfo]:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        proc = self._run_git(
            ["log", "-n", str(limit), "--format=%H%x1f%aI%x1f%s"]
        )
        entries: list[SnapshotInfo] = []
        for line in proc.stdout.splitlines():
            if not line.strip():
                continue
            parts = line.split("\x1f", 2)
            if len(parts) != 3:
                continue
            sha, ts, subject = parts
            entries.append(
                SnapshotInfo(
                    ref=sha.strip(),
                    is_empty=False,
                    label=subject.strip(),
                    timestamp=ts.strip(),
                    committed=True,
                )
            )
        return entries
