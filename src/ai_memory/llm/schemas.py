"""Strict flat JSON Schemas for Archivist Sleep Phases 0-3 (docs/ARCHITECTURE.md §6.3).

Design invariants for LM Studio constrained decoding (Qwen4-35B-A3B & 7B-14B models):
- Flat typed operation arrays (ZERO polymorphic `oneOf` / `anyOf` branches).
- Every object declares `"additionalProperties": False` and lists ALL properties in `"required"`.
- Optional scalar fields use nullable type arrays `["string", "null"]`.
- `sleep_phase1_extract_v1.add_edges` strictly excludes `'supersedes'` (reserved for
  `supersede_nodes` and `reconsider_rejected`).
- `sleep_phase3_compress_v1` deliberately omits `n1_full`, `rationale`, `trust_tier`,
  `status`, and `l0_status` so Phase 3 can never mutate canonical facts.
"""

from __future__ import annotations

from typing import Any

SLEEP_PHASE0_SCHEMA_NAME = "sleep_phase0_used_in_answer_v1"
SLEEP_PHASE1_SCHEMA_NAME = "sleep_phase1_extract_v1"
SLEEP_PHASE2_SCHEMA_NAME = "sleep_phase2_resolve_v1"
SLEEP_PHASE3_SCHEMA_NAME = "sleep_phase3_compress_v1"

_NODE_TYPE_ENUM: list[str] = [
    "entity",
    "fact",
    "decision",
    "preference",
    "rejected_option",
    "procedure",
]

_EPISTEMIC_ENUM: list[str] = [
    "confirmed",
    "hypothesis",
    "contested",
    "superseded",
]

# Strictly 6 associative relation types for add_edges ('supersedes' excluded by design!)
_ASSOCIATIVE_RELATION_ENUM: list[str] = [
    "relates_to",
    "depends_on",
    "part_of",
    "contradicts",
    "caused_by",
    "rejected_alternative",
]

_ALL_RELATION_ENUM: list[str] = [
    "relates_to",
    "depends_on",
    "part_of",
    "contradicts",
    "supersedes",
    "caused_by",
    "rejected_alternative",
]


def _source_item_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "event_id": {"type": "integer"},
            "quote": {"type": "string"},
        },
        "required": ["event_id", "quote"],
        "additionalProperties": False,
    }


SLEEP_PHASE0_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "turns": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "assistant_event_id": {"type": "integer"},
                    "used_node_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["assistant_event_id", "used_node_ids"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["turns"],
    "additionalProperties": False,
}


SLEEP_PHASE1_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "add_nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "draft_id": {"type": "string"},
                    "node_type": {"type": "string", "enum": list(_NODE_TYPE_ENUM)},
                    "title": {"type": "string"},
                    "n1_full": {"type": "string"},
                    "rationale": {"type": ["string", "null"]},
                    "epistemic_status": {"type": "string", "enum": list(_EPISTEMIC_ENUM)},
                    "cluster_id": {"type": ["string", "null"]},
                    "triggers": {"type": "array", "items": {"type": "string"}},
                    "sources": {"type": "array", "items": _source_item_schema()},
                    "propose_l0_reason": {"type": ["string", "null"]},
                },
                "required": [
                    "draft_id",
                    "node_type",
                    "title",
                    "n1_full",
                    "rationale",
                    "epistemic_status",
                    "cluster_id",
                    "triggers",
                    "sources",
                    "propose_l0_reason",
                ],
                "additionalProperties": False,
            },
        },
        "update_nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string"},
                    "title": {"type": ["string", "null"]},
                    "n1_full": {"type": ["string", "null"]},
                    "rationale": {"type": ["string", "null"]},
                    "epistemic_status": {
                        "type": ["string", "null"],
                        "enum": [*_EPISTEMIC_ENUM, None],
                    },
                    "cluster_id": {"type": ["string", "null"]},
                    "add_triggers": {"type": "array", "items": {"type": "string"}},
                    "sources": {"type": "array", "items": _source_item_schema()},
                },
                "required": [
                    "node_id",
                    "title",
                    "n1_full",
                    "rationale",
                    "epistemic_status",
                    "cluster_id",
                    "add_triggers",
                    "sources",
                ],
                "additionalProperties": False,
            },
        },
        "supersede_nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "old_node_id": {"type": "string"},
                    "new_node_draft_id": {"type": "string"},
                    "sources": {"type": "array", "items": _source_item_schema()},
                },
                "required": ["old_node_id", "new_node_draft_id", "sources"],
                "additionalProperties": False,
            },
        },
        "reconsider_rejected": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "old_rejected_node_id": {"type": "string"},
                    "new_node_draft_id": {"type": "string"},
                    "sources": {"type": "array", "items": _source_item_schema()},
                },
                "required": ["old_rejected_node_id", "new_node_draft_id", "sources"],
                "additionalProperties": False,
            },
        },
        "add_edges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "src_id": {"type": "string"},
                    "dst_id": {"type": "string"},
                    "relation_type": {
                        "type": "string",
                        "enum": list(_ASSOCIATIVE_RELATION_ENUM),
                    },
                    "prior_weight": {"type": "number"},
                    "source_event_id": {"type": "integer"},
                    "evidence_quote": {"type": "string"},
                },
                "required": [
                    "src_id",
                    "dst_id",
                    "relation_type",
                    "prior_weight",
                    "source_event_id",
                    "evidence_quote",
                ],
                "additionalProperties": False,
            },
        },
        "deprecate_edges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "src_id": {"type": "string"},
                    "dst_id": {"type": "string"},
                    "relation_type": {
                        "type": "string",
                        "enum": list(_ALL_RELATION_ENUM),
                    },
                    "sources": {"type": "array", "items": _source_item_schema()},
                },
                "required": ["src_id", "dst_id", "relation_type", "sources"],
                "additionalProperties": False,
            },
        },
        "archive_nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "sources": {"type": "array", "items": _source_item_schema()},
                },
                "required": ["node_id", "reason", "sources"],
                "additionalProperties": False,
            },
        },
        "propose_l0_candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["node_id", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": [
        "add_nodes",
        "update_nodes",
        "supersede_nodes",
        "reconsider_rejected",
        "add_edges",
        "deprecate_edges",
        "archive_nodes",
        "propose_l0_candidates",
    ],
    "additionalProperties": False,
}


SLEEP_PHASE2_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "merges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "keep_id": {"type": "string"},
                    "drop_id": {"type": "string"},
                    "merged_title": {"type": ["string", "null"]},
                    "merged_n1_full": {"type": ["string", "null"]},
                    "merged_rationale": {"type": ["string", "null"]},
                    "add_triggers": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "keep_id",
                    "drop_id",
                    "merged_title",
                    "merged_n1_full",
                    "merged_rationale",
                    "add_triggers",
                ],
                "additionalProperties": False,
            },
        },
        "distinct_marks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "node_a": {"type": "string"},
                    "node_b": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["node_a", "node_b", "reason"],
                "additionalProperties": False,
            },
        },
        "keep_separate": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "node_a": {"type": "string"},
                    "node_b": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["node_a", "node_b", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["merges", "distinct_marks", "keep_separate"],
    "additionalProperties": False,
}


SLEEP_PHASE3_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "compressed_nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string"},
                    "n2_summary": {"type": "string"},
                    "beacon": {"type": "string"},
                    "extra_levels": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "level": {"type": "integer"},
                                "text": {"type": "string"},
                            },
                            "required": ["level", "text"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["node_id", "n2_summary", "beacon", "extra_levels"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["compressed_nodes"],
    "additionalProperties": False,
}


ALL_SLEEP_SCHEMAS: dict[str, dict[str, Any]] = {
    SLEEP_PHASE0_SCHEMA_NAME: SLEEP_PHASE0_SCHEMA,
    SLEEP_PHASE1_SCHEMA_NAME: SLEEP_PHASE1_SCHEMA,
    SLEEP_PHASE2_SCHEMA_NAME: SLEEP_PHASE2_SCHEMA,
    SLEEP_PHASE3_SCHEMA_NAME: SLEEP_PHASE3_SCHEMA,
}


def verify_strict_schema_invariants(schema: dict[str, Any], path: str = "$") -> list[str]:
    """Audit a JSON Schema dict for strict LM Studio compatibility (§0.3, §6.3)."""
    violations: list[str] = []
    if "oneOf" in schema or "anyOf" in schema or "allOf" in schema:
        violations.append(f"{path}: polymorphic combinator (oneOf/anyOf/allOf) forbidden")
    if schema.get("type") == "object":
        if schema.get("additionalProperties") is not False:
            violations.append(f"{path}: additionalProperties must be False")
        props = schema.get("properties")
        req = schema.get("required")
        if not isinstance(props, dict) or not isinstance(req, list):
            violations.append(f"{path}: object must declare properties and required")
        else:
            missing_req = sorted(set(props.keys()) - set(req))
            extra_req = sorted(set(req) - set(props.keys()))
            if missing_req:
                violations.append(f"{path}: properties missing from required: {missing_req}")
            if extra_req:
                violations.append(f"{path}: unknown keys in required: {extra_req}")
            for k, sub in props.items():
                if isinstance(sub, dict):
                    violations.extend(verify_strict_schema_invariants(sub, f"{path}.{k}"))
    if schema.get("type") == "array":
        items = schema.get("items")
        if isinstance(items, dict):
            violations.extend(verify_strict_schema_invariants(items, f"{path}[]"))
    return violations
