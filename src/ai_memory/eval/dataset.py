"""Dataset schema, 4-invariant validation, distance calculation, and autonomous `.md` cut generation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ai_memory.core.models import Role, TrustTier, estimate_tokens
from ai_memory.core.validator import normalize_for_quote
from ai_memory.errors import ValidationError
from ai_memory.eval.paths import atomic_write_text, resolve_within, validate_eval_id
from ai_memory.llm.client import strip_think_blocks
from ai_memory.pipelines.importer import (
    ParsedMessage,
    _detect_format,
    parse_chatgpt_json,
    parse_markdown_dialogue,
    parse_simple_json,
)

EvalCategory = Literal["recall", "external", "absent"]
AbsentSubtype = Literal["natural_absent", "hard_negative", "small_talk"]

ALLOWED_EVAL_CATEGORIES: frozenset[str] = frozenset({"recall", "external", "absent"})
ALLOWED_ABSENT_SUBTYPES: frozenset[str] = frozenset(
    {"natural_absent", "hard_negative", "small_talk"}
)
ALLOWED_ROLES: frozenset[str] = frozenset({"user", "assistant", "tool", "system"})
ALLOWED_TRUST_TIERS: frozenset[str] = frozenset({"U", "T", "A"})
LONG_TURN_WARN_TOKENS = 10_000


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """Single chronological dialogue source file inside `<suite_dir>/sources/`."""

    id: str
    path: str
    sha256: str
    order: int


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    """Exact prior message location & verbatim quote supporting a `recall` case."""

    source_id: str
    msg_index: int
    role: Role
    quote: str


@dataclass(frozen=True, slots=True)
class ReferenceAftermath:
    """Cut-off post-T_0 dialogue kept strictly out of test context for reference."""

    original_miss: str = ""
    user_followup: str = ""
    recovered_answer: str = ""


@dataclass(frozen=True, slots=True)
class L0SeedRule:
    """Optional pre-pinned L0 node rule for explicit HIT_L0 testing."""

    node_id: str
    title: str
    n1_full: str
    n2_summary: str
    beacon: str
    triggers: tuple[str, ...] = ()
    trust_tier: TrustTier = "U"


@dataclass(frozen=True, slots=True)
class EvalCase:
    """Single replay benchmark case."""

    case_id: str
    category: EvalCategory
    title: str
    source_id: str
    cut_msg_index: int
    query_prompt: str
    evidence_refs: tuple[EvidenceRef, ...] = ()
    required_facts: tuple[tuple[str, ...], ...] = ()
    reference_aftermath: ReferenceAftermath | None = None
    absent_subtype: AbsentSubtype | None = None
    notes: str = ""


@dataclass(frozen=True, slots=True)
class EvalDataset:
    """Validated benchmark dataset loaded from `<suite_dir>/dataset.json`."""

    schema_version: int
    suite_id: str
    dataset_version: str
    dataset_sha256: str
    sources: tuple[SourceSpec, ...]
    l0_seed_rules: tuple[L0SeedRule, ...]
    cases: tuple[EvalCase, ...]

    @property
    def source_by_id(self) -> dict[str, SourceSpec]:
        return {s.id: s for s in self.sources}

    @property
    def sources_ordered(self) -> tuple[SourceSpec, ...]:
        return tuple(sorted(self.sources, key=lambda s: (s.order, s.id)))


@dataclass(frozen=True, slots=True)
class CaseDistanceInfo:
    """Objective distance from nearest prior evidence_ref to T_0."""

    nearest_evidence_source_id: str | None
    nearest_evidence_msg_index: int | None
    same_session: bool
    distance_turns: int | None
    distance_tokens: int | None
    evidence_quotes: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "nearest_evidence_source_id": self.nearest_evidence_source_id,
            "nearest_evidence_msg_index": self.nearest_evidence_msg_index,
            "same_session": self.same_session,
            "distance_turns": self.distance_turns,
            "distance_tokens": self.distance_tokens,
            "evidence_quotes": list(self.evidence_quotes),
        }


@dataclass(frozen=True, slots=True)
class ParsedCorpus:
    """Parsed chronological dialogue messages + deterministic digests & diagnostics."""

    messages_by_source: dict[str, tuple[ParsedMessage, ...]]
    sources_sha256: str
    parsed_messages_sha256: str
    long_turn_warnings: tuple[dict[str, Any], ...]


def _parse_single_source_file(
    path: Path,
    *,
    source_id: str,
) -> tuple[ParsedMessage, ...]:
    """Parse one source file into clean messages (stripping <think> from assistant replies)."""
    if not path.is_file():
        raise ValidationError(f"Source file not found for {source_id!r}: {path}")
    raw_text = path.read_bytes().decode("utf-8-sig")
    detected, loaded_json = _detect_format(path, raw_text, "auto")
    stable_sid = f"eval_src:{source_id}"
    if detected == "md":
        parsed = parse_markdown_dialogue(raw_text, session_id=stable_sid, title=source_id)
    elif detected == "simple_json":
        parsed = parse_simple_json(
            loaded_json, default_session_id=stable_sid, default_title=source_id
        )
    else:
        parsed = parse_chatgpt_json(loaded_json)

    # Mirror importer._prepare_event_records assistant <think> stripping & empty-after-strip skip
    cleaned: list[ParsedMessage] = []
    for msg in parsed:
        content = msg.content
        if msg.role == "assistant":
            stripped_content, _ = strip_think_blocks(content)
            content = stripped_content
            if not content.strip():
                continue
        cleaned.append(
            ParsedMessage(
                session_id=stable_sid,
                session_title=source_id,
                role=msg.role,
                content=content,
                source=msg.source,
                native_external_id=msg.native_external_id,
                tool_name=msg.tool_name,
                created_at=msg.created_at,
                extra_metadata=msg.extra_metadata,
            )
        )
    return tuple(cleaned)


def load_dataset(suite_dir: Path) -> EvalDataset:
    """Load and structurally validate `<suite_dir>/dataset.json`."""
    ds_path = suite_dir / "dataset.json"
    if not ds_path.is_file():
        raise ValidationError(f"dataset.json not found in suite directory: {suite_dir}")

    raw_bytes = ds_path.read_bytes()
    dataset_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        raw = json.loads(raw_bytes.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Invalid dataset.json in {suite_dir}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValidationError("dataset.json root must be a JSON object")

    schema_version = raw.get("schema_version")
    if schema_version != 1 or isinstance(schema_version, bool):
        raise ValidationError(f"Unsupported dataset schema_version: {schema_version!r} (expected 1)")

    suite_id = validate_eval_id(raw.get("suite_id"), field_name="suite_id")
    dataset_version = raw.get("dataset_version")
    if not isinstance(dataset_version, str) or not dataset_version.strip():
        raise ValidationError("dataset_version must be a non-empty string")
    dataset_version = dataset_version.strip()

    raw_sources = raw.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValidationError("dataset.json must contain a non-empty 'sources' array")

    sources: list[SourceSpec] = []
    seen_source_ids: set[str] = set()
    seen_orders: set[int] = set()
    for idx, item in enumerate(raw_sources):
        if not isinstance(item, dict):
            raise ValidationError(f"sources[{idx}] must be an object")
        sid = validate_eval_id(item.get("id"), field_name=f"sources[{idx}].id")
        if sid in seen_source_ids:
            raise ValidationError(f"Duplicate source id: {sid!r}")
        seen_source_ids.add(sid)

        rel_path = item.get("path")
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise ValidationError(f"sources[{idx}].path must be a non-empty relative path")
        # Enforce strict containment inside suite_dir
        resolve_within(suite_dir, rel_path.strip(), field_name=f"sources[{idx}].path")

        sha = item.get("sha256", "")
        if not isinstance(sha, str):
            raise ValidationError(f"sources[{idx}].sha256 must be a string")
        sha_clean = sha.strip().lower()
        if sha_clean and (len(sha_clean) != 64 or any(c not in "0123456789abcdef" for c in sha_clean)):
            raise ValidationError(f"sources[{idx}].sha256 must be a 64-char hex SHA-256 digest")

        order = item.get("order")
        if not isinstance(order, int) or isinstance(order, bool) or order < 1:
            raise ValidationError(f"sources[{idx}].order must be an int >= 1")
        if order in seen_orders:
            raise ValidationError(f"Duplicate sources order: {order}")
        seen_orders.add(order)

        sources.append(SourceSpec(id=sid, path=rel_path.strip(), sha256=sha_clean, order=order))

    raw_l0 = raw.get("l0_seed_rules", [])
    if not isinstance(raw_l0, list):
        raise ValidationError("l0_seed_rules must be a list if provided")
    l0_rules: list[L0SeedRule] = []
    seen_l0_ids: set[str] = set()
    for idx, item in enumerate(raw_l0):
        if not isinstance(item, dict):
            raise ValidationError(f"l0_seed_rules[{idx}] must be an object")
        nid = validate_eval_id(item.get("node_id"), field_name=f"l0_seed_rules[{idx}].node_id")
        if nid in seen_l0_ids:
            raise ValidationError(f"Duplicate l0_seed_rules node_id: {nid!r}")
        seen_l0_ids.add(nid)
        title = str(item.get("title") or "").strip()
        n1_full = str(item.get("n1_full") or "").strip()
        n2_summary = str(item.get("n2_summary") or title).strip()
        beacon = str(item.get("beacon") or title).strip()
        if not title or not n1_full or not n2_summary or not beacon:
            raise ValidationError(f"l0_seed_rules[{idx}] requires non-empty title/n1_full/n2_summary/beacon")
        tier = str(item.get("trust_tier") or "U").strip()
        if tier not in ALLOWED_TRUST_TIERS:
            raise ValidationError(f"l0_seed_rules[{idx}].trust_tier invalid: {tier!r}")
        raw_trigs = item.get("triggers", [])
        if not isinstance(raw_trigs, list) or not all(isinstance(t, str) and t.strip() for t in raw_trigs):
            raise ValidationError(f"l0_seed_rules[{idx}].triggers must be a list of non-empty strings")
        l0_rules.append(
            L0SeedRule(
                node_id=nid,
                title=title,
                n1_full=n1_full,
                n2_summary=n2_summary,
                beacon=beacon,
                triggers=tuple(t.strip() for t in raw_trigs),
                trust_tier=tier,  # type: ignore[arg-type]
            )
        )

    raw_cases = raw.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValidationError("dataset.json must contain a non-empty 'cases' array")

    cases: list[EvalCase] = []
    seen_case_ids: set[str] = set()
    for idx, item in enumerate(raw_cases):
        if not isinstance(item, dict):
            raise ValidationError(f"cases[{idx}] must be an object")
        cid = validate_eval_id(item.get("case_id"), field_name=f"cases[{idx}].case_id")
        if cid in seen_case_ids:
            raise ValidationError(f"Duplicate case_id: {cid!r}")
        seen_case_ids.add(cid)

        cat = item.get("category")
        if not isinstance(cat, str) or cat not in ALLOWED_EVAL_CATEGORIES:
            raise ValidationError(
                f"cases[{idx}].category must be one of {sorted(ALLOWED_EVAL_CATEGORIES)}, got {cat!r}"
            )

        raw_sub = item.get("absent_subtype")
        absent_subtype: AbsentSubtype | None = None
        if cat == "absent":
            if raw_sub is None:
                absent_subtype = "natural_absent"
            elif isinstance(raw_sub, str) and raw_sub in ALLOWED_ABSENT_SUBTYPES:
                absent_subtype = raw_sub  # type: ignore[assignment]
            else:
                raise ValidationError(
                    f"cases[{idx}].absent_subtype must be one of {sorted(ALLOWED_ABSENT_SUBTYPES)}, got {raw_sub!r}"
                )
        elif raw_sub is not None:
            raise ValidationError(
                f"cases[{idx}].absent_subtype is only allowed for category='absent'"
            )

        title = str(item.get("title") or "").strip()
        if not title:
            raise ValidationError(f"cases[{idx}].title must be non-empty")

        src_id = item.get("source_id")
        if not isinstance(src_id, str) or src_id not in seen_source_ids:
            raise ValidationError(f"cases[{idx}].source_id {src_id!r} not found in sources")

        cut_idx = item.get("cut_msg_index")
        if not isinstance(cut_idx, int) or isinstance(cut_idx, bool) or cut_idx < 0:
            raise ValidationError(f"cases[{idx}].cut_msg_index must be a non-negative integer")

        query_prompt = item.get("query_prompt")
        if not isinstance(query_prompt, str) or not query_prompt.strip():
            raise ValidationError(f"cases[{idx}].query_prompt must be a non-empty string")

        raw_evs = item.get("evidence_refs", [])
        if not isinstance(raw_evs, list):
            raise ValidationError(f"cases[{idx}].evidence_refs must be a list")
        ev_refs: list[EvidenceRef] = []
        for eidx, ev in enumerate(raw_evs):
            if not isinstance(ev, dict):
                raise ValidationError(f"cases[{idx}].evidence_refs[{eidx}] must be an object")
            esrc = ev.get("source_id")
            if not isinstance(esrc, str) or esrc not in seen_source_ids:
                raise ValidationError(
                    f"cases[{idx}].evidence_refs[{eidx}].source_id {esrc!r} not in sources"
                )
            emidx = ev.get("msg_index")
            if not isinstance(emidx, int) or isinstance(emidx, bool) or emidx < 0:
                raise ValidationError(
                    f"cases[{idx}].evidence_refs[{eidx}].msg_index must be a non-negative int"
                )
            erole = ev.get("role")
            if not isinstance(erole, str) or erole not in ALLOWED_ROLES:
                raise ValidationError(f"cases[{idx}].evidence_refs[{eidx}].role invalid: {erole!r}")
            equote = ev.get("quote")
            if not isinstance(equote, str) or not equote.strip():
                raise ValidationError(f"cases[{idx}].evidence_refs[{eidx}].quote must be non-empty")
            ev_refs.append(
                EvidenceRef(
                    source_id=esrc,
                    msg_index=emidx,
                    role=erole,  # type: ignore[arg-type]
                    quote=equote.strip(),
                )
            )

        if cat == "recall" and not ev_refs:
            raise ValidationError(f"recall case {cid!r} must have at least one evidence_ref")

        raw_rf = item.get("required_facts", [])
        if not isinstance(raw_rf, list):
            raise ValidationError(f"cases[{idx}].required_facts must be a list of alias groups")
        req_facts: list[tuple[str, ...]] = []
        for gidx, grp in enumerate(raw_rf):
            if (
                not isinstance(grp, list)
                or not grp
                or not all(isinstance(a, str) and a.strip() for a in grp)
            ):
                raise ValidationError(
                    f"cases[{idx}].required_facts[{gidx}] must be a non-empty list of non-empty strings"
                )
            req_facts.append(tuple(a.strip() for a in grp))

        raw_aft = item.get("reference_aftermath")
        aftermath: ReferenceAftermath | None = None
        if raw_aft is not None:
            if not isinstance(raw_aft, dict):
                raise ValidationError(f"cases[{idx}].reference_aftermath must be an object or null")
            aftermath = ReferenceAftermath(
                original_miss=str(raw_aft.get("original_miss") or ""),
                user_followup=str(raw_aft.get("user_followup") or ""),
                recovered_answer=str(raw_aft.get("recovered_answer") or ""),
            )

        notes = str(item.get("notes") or "")
        cases.append(
            EvalCase(
                case_id=cid,
                category=cat,  # type: ignore[arg-type]
                title=title,
                source_id=src_id,
                cut_msg_index=cut_idx,
                query_prompt=query_prompt.strip(),
                evidence_refs=tuple(ev_refs),
                required_facts=tuple(req_facts),
                reference_aftermath=aftermath,
                absent_subtype=absent_subtype,
                notes=notes,
            )
        )

    return EvalDataset(
        schema_version=1,
        suite_id=suite_id,
        dataset_version=dataset_version,
        dataset_sha256=dataset_sha256,
        sources=tuple(sorted(sources, key=lambda s: (s.order, s.id))),
        l0_seed_rules=tuple(l0_rules),
        cases=tuple(cases),
    )


def _compute_case_distance(
    case: EvalCase,
    dataset: EvalDataset,
    messages_by_source: dict[str, tuple[ParsedMessage, ...]],
) -> CaseDistanceInfo:
    """Compute exact distance to nearest prior evidence_ref using TurnPipeline estimate_tokens."""
    if not case.evidence_refs:
        return CaseDistanceInfo(
            nearest_evidence_source_id=None,
            nearest_evidence_msg_index=None,
            same_session=False,
            distance_turns=None,
            distance_tokens=None,
            evidence_quotes=(),
        )

    ordered_sources = dataset.sources_ordered
    pos_by_source = {s.id: idx for idx, s in enumerate(ordered_sources)}
    case_pos = pos_by_source[case.source_id]

    quotes_out: list[dict[str, Any]] = []
    best: tuple[int, int, bool, str, int] | None = None

    for ev in case.evidence_refs:
        ev_pos = pos_by_source[ev.source_id]
        same_session = ev.source_id == case.source_id
        quotes_out.append(
            {
                "source_id": ev.source_id,
                "msg_index": ev.msg_index,
                "role": ev.role,
                "quote": ev.quote,
            }
        )
        if same_session:
            msgs = messages_by_source[case.source_id]
            dist_turns = sum(
                1
                for k in range(ev.msg_index + 1, case.cut_msg_index + 1)
                if msgs[k].role == "user"
            )
            dist_tokens = sum(
                estimate_tokens(msgs[k].content)
                for k in range(ev.msg_index, case.cut_msg_index)
                if msgs[k].role in ("user", "assistant")
            )
        else:
            dist_turns = 0
            dist_tokens = 0
            for pos in range(ev_pos, case_pos + 1):
                sid = ordered_sources[pos].id
                msgs = messages_by_source[sid]
                start_k = ev.msg_index if pos == ev_pos else 0
                end_k = case.cut_msg_index if pos == case_pos else len(msgs)
                dist_tokens += sum(
                    estimate_tokens(msgs[k].content)
                    for k in range(start_k, end_k)
                    if msgs[k].role in ("user", "assistant")
                )
                turn_start = ev.msg_index + 1 if pos == ev_pos else 0
                turn_end = case.cut_msg_index + 1 if pos == case_pos else len(msgs)
                dist_turns += sum(
                    1 for k in range(turn_start, turn_end) if msgs[k].role == "user"
                )

        cand = (dist_tokens, dist_turns, same_session, ev.source_id, ev.msg_index)
        if best is None or cand[0] < best[0]:
            best = cand

    assert best is not None
    dist_tok, dist_trn, same_s, ev_sid, ev_midx = best
    return CaseDistanceInfo(
        nearest_evidence_source_id=ev_sid,
        nearest_evidence_msg_index=ev_midx,
        same_session=same_s,
        distance_turns=dist_trn,
        distance_tokens=dist_tok,
        evidence_quotes=tuple(quotes_out),
    )


def validate_dataset_and_parse(
    suite_dir: Path,
    dataset: EvalDataset,
) -> tuple[ParsedCorpus, dict[str, CaseDistanceInfo]]:
    """Parse all sources and strictly enforce all 4 dataset integrity invariants (§3.4)."""
    messages_by_source: dict[str, tuple[ParsedMessage, ...]] = {}
    sources_hash = hashlib.sha256()
    parsed_hash = hashlib.sha256()
    long_turn_warnings: list[dict[str, Any]] = []

    order_by_source = {s.id: s.order for s in dataset.sources_ordered}

    for src in dataset.sources_ordered:
        abs_path = resolve_within(suite_dir, src.path, field_name=f"source:{src.id}")
        if not abs_path.is_file():
            raise ValidationError(f"Source file missing for {src.id!r}: {abs_path}")
        actual_sha = hashlib.sha256(abs_path.read_bytes()).hexdigest()
        if src.sha256 and actual_sha != src.sha256:
            raise ValidationError(
                f"SHA-256 mismatch for source {src.id!r}: expected {src.sha256}, got {actual_sha}"
            )
        sources_hash.update(f"{src.id}:{src.order}:{actual_sha}\n".encode("utf-8"))

        msgs = _parse_single_source_file(abs_path, source_id=src.id)
        messages_by_source[src.id] = msgs
        for idx, m in enumerate(msgs):
            parsed_hash.update(
                f"{src.id}:{idx}:{m.role}\0{m.content}\n".encode("utf-8")
            )

        # Detect logical turns > 10,000 tokens (n_ctx overflow warning per §3.4)
        cur_turn_start = 0
        cur_turn_tokens = 0
        for idx, m in enumerate(msgs):
            mtok = estimate_tokens(m.content)
            if m.role == "user" and idx > cur_turn_start:
                if cur_turn_tokens > LONG_TURN_WARN_TOKENS:
                    long_turn_warnings.append(
                        {
                            "source_id": src.id,
                            "start_msg_index": cur_turn_start,
                            "end_msg_index": idx - 1,
                            "tokens": cur_turn_tokens,
                        }
                    )
                cur_turn_start = idx
                cur_turn_tokens = mtok
            else:
                cur_turn_tokens += mtok
        if msgs and cur_turn_tokens > LONG_TURN_WARN_TOKENS:
            long_turn_warnings.append(
                {
                    "source_id": src.id,
                    "start_msg_index": cur_turn_start,
                    "end_msg_index": len(msgs) - 1,
                    "tokens": cur_turn_tokens,
                }
            )

    distances: dict[str, CaseDistanceInfo] = {}
    for case in dataset.cases:
        msgs = messages_by_source[case.source_id]
        # Invariant 1: cut_msg_index in bounds and role == "user"
        if case.cut_msg_index >= len(msgs):
            raise ValidationError(
                f"Case {case.case_id!r}: cut_msg_index={case.cut_msg_index} out of range "
                f"(source {case.source_id!r} has {len(msgs)} messages)"
            )
        cut_msg = msgs[case.cut_msg_index]
        if cut_msg.role != "user":
            raise ValidationError(
                f"Case {case.case_id!r}: cut_msg_index={case.cut_msg_index} has role={cut_msg.role!r}, "
                "expected 'user'"
            )

        # Invariant 2: query_prompt matches parsed message at cut_msg_index (normalized)
        norm_expected = normalize_for_quote(case.query_prompt)
        norm_actual = normalize_for_quote(cut_msg.content)
        if not norm_expected or norm_expected != norm_actual:
            raise ValidationError(
                f"Case {case.case_id!r}: query_prompt does not match "
                f"{case.source_id}[{case.cut_msg_index}] after normalization "
                "(possible parser turn-index shift)"
            )

        # Invariants 3 & 4: every evidence_ref strictly precedes T_0 and quote matches content
        case_pos_key = (order_by_source[case.source_id], case.cut_msg_index)
        for eidx, ev in enumerate(case.evidence_refs):
            ev_msgs = messages_by_source[ev.source_id]
            if ev.msg_index >= len(ev_msgs):
                raise ValidationError(
                    f"Case {case.case_id!r} evidence_refs[{eidx}]: msg_index={ev.msg_index} "
                    f"out of range for {ev.source_id!r} ({len(ev_msgs)} messages)"
                )
            ev_pos_key = (order_by_source[ev.source_id], ev.msg_index)
            if not (ev_pos_key < case_pos_key):
                raise ValidationError(
                    f"Case {case.case_id!r} evidence_refs[{eidx}]: chronological violation "
                    f"{ev.source_id}[{ev.msg_index}] is not strictly before "
                    f"{case.source_id}[{case.cut_msg_index}]"
                )
            ev_msg = ev_msgs[ev.msg_index]
            if ev_msg.role != ev.role:
                raise ValidationError(
                    f"Case {case.case_id!r} evidence_refs[{eidx}]: expected role={ev.role!r}, "
                    f"got {ev_msg.role!r} at {ev.source_id}[{ev.msg_index}]"
                )
            norm_quote = normalize_for_quote(ev.quote)
            norm_ev_content = normalize_for_quote(ev_msg.content)
            if not norm_quote or norm_quote not in norm_ev_content:
                raise ValidationError(
                    f"Case {case.case_id!r} evidence_refs[{eidx}]: quote not found in "
                    f"{ev.source_id}[{ev.msg_index}]"
                )

        distances[case.case_id] = _compute_case_distance(case, dataset, messages_by_source)

    corpus = ParsedCorpus(
        messages_by_source=messages_by_source,
        sources_sha256=sources_hash.hexdigest(),
        parsed_messages_sha256=parsed_hash.hexdigest(),
        long_turn_warnings=tuple(long_turn_warnings),
    )
    return corpus, distances


def _render_cut_markdown(
    *,
    case: EvalCase,
    messages: Sequence[ParsedMessage],
    prior_source_ids: Sequence[str],
) -> str:
    role_header = {
        "user": "**User:**",
        "assistant": "**Assistant:**",
        "tool": "**Tool:**",
        "system": "**System:**",
    }
    lines: list[str] = [
        f"# Cut: {case.case_id} ({case.category})",
        f"<!-- source={case.source_id} cut_msg_index={case.cut_msg_index} "
        f"prior_sources={','.join(prior_source_ids) or 'none'} -->",
        "",
    ]
    for msg in messages:
        hdr = role_header.get(msg.role, "**User:**")
        lines.append(f"{hdr} {msg.content}")
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def generate_cuts(
    suite_dir: Path,
    dataset: EvalDataset,
    *,
    include_external: bool = False,
) -> dict[str, Any]:
    """Validate dataset, write autonomous `cuts/<case_id>.md` files, and return diagnostics."""
    corpus, distances = validate_dataset_and_parse(suite_dir, dataset)
    cuts_dir = suite_dir / "cuts"
    cuts_dir.mkdir(parents=True, exist_ok=True)

    order_by_source = {s.id: s.order for s in dataset.sources_ordered}
    written: list[str] = []
    case_summaries: list[dict[str, Any]] = []

    for case in dataset.cases:
        dist = distances[case.case_id]
        src_order = order_by_source[case.source_id]
        prior_sources = [s.id for s in dataset.sources_ordered if s.order < src_order]

        cut_file: str | None = None
        if case.category != "external" or include_external:
            msgs_slice = corpus.messages_by_source[case.source_id][: case.cut_msg_index + 1]
            md_text = _render_cut_markdown(
                case=case,
                messages=msgs_slice,
                prior_source_ids=prior_sources,
            )
            out_path = resolve_within(cuts_dir, f"{case.case_id}.md", field_name="cut_file")
            atomic_write_text(out_path, md_text)
            cut_file = str(out_path)
            written.append(case.case_id)

        case_summaries.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "absent_subtype": case.absent_subtype,
                "source_id": case.source_id,
                "cut_msg_index": case.cut_msg_index,
                "cut_file": cut_file,
                **dist.to_dict(),
            }
        )

    return {
        "suite_id": dataset.suite_id,
        "dataset_version": dataset.dataset_version,
        "sources_sha256": corpus.sources_sha256,
        "parsed_messages_sha256": corpus.parsed_messages_sha256,
        "cases_total": len(dataset.cases),
        "cuts_written": len(written),
        "long_turn_warnings": list(corpus.long_turn_warnings),
        "cases": case_summaries,
    }
