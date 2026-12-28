"""Configuration dataclasses, typed runtime settings allowlist, and stdlib loader."""

from __future__ import annotations

import json
import math
import os
import shutil
import tomllib
import uuid
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from ai_memory.errors import ConfigError, ValidationError

StructuredMode = Literal["json_schema", "json_object_fallback"]
ReasoningEffort = Literal["low", "medium", "high"]
ProjectionMode = Literal["gradient", "n1_only", "n2_only", "beacons_only"]
CompressionPreset = Literal["compact_k3", "default_k3", "detailed_k3"]

ALLOWED_STRUCTURED_MODES: frozenset[str] = frozenset(
    {"json_schema", "json_object_fallback"}
)
ALLOWED_REASONING_EFFORTS: frozenset[str] = frozenset({"low", "medium", "high"})
ALLOWED_PROJECTION_MODES: frozenset[str] = frozenset(
    {"gradient", "n1_only", "n2_only", "beacons_only"}
)
ALLOWED_COMPRESSION_PRESETS: frozenset[str] = frozenset(
    {"compact_k3", "default_k3", "detailed_k3"}
)
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

COMPRESSION_PRESET_DEFAULTS: dict[str, dict[str, int]] = {
    "compact_k3": {
        "beacon_from_level": 3,
        "n1_max_tokens": 120,
        "n2_max_tokens": 25,
        "beacon_max_words": 4,
    },
    "default_k3": {
        "beacon_from_level": 3,
        "n1_max_tokens": 200,
        "n2_max_tokens": 40,
        "beacon_max_words": 5,
    },
    "detailed_k3": {
        "beacon_from_level": 3,
        "n1_max_tokens": 320,
        "n2_max_tokens": 65,
        "beacon_max_words": 6,
    },
}

RUNTIME_INT_SETTING_MINS: dict[str, int] = {
    "max_history_tokens": 1024,
    "max_l0_tokens": 100,
    "total_dynamic_token_budget": 0,
    "max_pending_fallback_tokens": 0,
}

RUNTIME_ENUM_SETTINGS: dict[str, frozenset[str]] = {
    "projection_mode": ALLOWED_PROJECTION_MODES,
    "compression_profile": ALLOWED_COMPRESSION_PRESETS,
}

RUNTIME_SETTING_KEYS: frozenset[str] = frozenset(
    set(RUNTIME_INT_SETTING_MINS) | set(RUNTIME_ENUM_SETTINGS)
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _require_int(name: str, value: Any, *, min_value: int | None = None) -> None:
    if not _is_strict_int(value):
        raise ConfigError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ConfigError(f"{name} must be >= {min_value}, got {value}")


def _require_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    min_exclusive: float | None = None,
    max_value: float | None = None,
) -> None:
    if not _is_finite_number(value):
        raise ConfigError(f"{name} must be a finite number, got {value!r}")
    num = float(value)
    if min_value is not None and num < min_value:
        raise ConfigError(f"{name} must be >= {min_value}, got {num}")
    if min_exclusive is not None and num <= min_exclusive:
        raise ConfigError(f"{name} must be > {min_exclusive}, got {num}")
    if max_value is not None and num > max_value:
        raise ConfigError(f"{name} must be <= {max_value}, got {num}")


def _validate_base_url(base_url: str) -> None:
    if not isinstance(base_url, str) or not base_url.strip():
        raise ConfigError("base_url must be a non-empty string")
    parsed = urlsplit(base_url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ConfigError(f"base_url scheme must be http or https, got {parsed.scheme!r}")
    if not parsed.hostname:
        raise ConfigError(f"base_url must contain a valid hostname: {base_url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ConfigError("base_url must not embed credentials (user:pass@)")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ConfigError(f"base_url contains an invalid port: {base_url!r}") from exc
    if port is not None and (port < 1 or port > 65535):
        raise ConfigError(f"base_url port must be in 1..65535, got {port}")
    if parsed.query or parsed.fragment:
        raise ConfigError(
            "base_url must not contain query parameters or URL fragments"
        )
    if parsed.scheme == "http" and parsed.hostname.lower() not in LOOPBACK_HOSTS:
        raise ConfigError(
            "Plain http:// base_url is allowed only for local loopback "
            f"(127.0.0.1 / localhost / ::1); use https:// for {parsed.hostname!r}"
        )


def validate_base_url(base_url: str) -> str:
    """Validate an LLM base_url (loopback http:// or https:// without credentials/query)."""
    _validate_base_url(base_url)
    return base_url.strip()


def is_loopback_base_url(base_url: str) -> bool:
    """Return True iff `base_url` points to a local loopback host."""
    parsed = urlsplit(base_url.strip())
    host = (parsed.hostname or "").lower()
    return host in LOOPBACK_HOSTS


def base_url_origin(base_url: str) -> tuple[str, str, int | None]:
    """Return canonical `(scheme, hostname, normalized_port)` origin tuple."""
    _validate_base_url(base_url)
    parsed = urlsplit(base_url.strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if port is None:
        port = 80 if scheme == "http" else (443 if scheme == "https" else None)
    return (scheme, host, port)


def normalize_base_url_key(base_url: str) -> tuple[str, str, int | None, str, str, str]:
    """Canonical identity tuple for comparing whether two base_url values target the same endpoint."""
    _validate_base_url(base_url)
    parsed = urlsplit(base_url.strip())
    scheme, host, port = base_url_origin(base_url)
    path = parsed.path.rstrip("/")
    return (scheme, host, port, path, parsed.query, parsed.fragment)


def mask_api_key(api_key: str) -> dict[str, Any]:
    """Return safe, non-secret metadata for UI display (never leaks full key)."""
    if not api_key:
        return {
            "api_key_set": False,
            "api_key_is_default": False,
            "api_key_masked": "",
        }
    masked = f"••••{api_key[-4:]}" if len(api_key) >= 8 else "••••"
    return {
        "api_key_set": True,
        "api_key_is_default": api_key == "lm-studio",
        "api_key_masked": masked,
    }


def validate_runtime_setting(key: str, value: Any) -> int | str:
    """Validate a dynamic runtime setting from Block 4.1 allowlist."""
    if not isinstance(key, str) or key not in RUNTIME_SETTING_KEYS:
        raise ValidationError(
            f"Unknown runtime setting key {key!r}; "
            f"allowed keys: {sorted(RUNTIME_SETTING_KEYS)}"
        )
    if key in RUNTIME_INT_SETTING_MINS:
        if not _is_strict_int(value):
            raise ValidationError(
                f"Runtime setting {key!r} requires an int (not bool), "
                f"got {type(value).__name__}"
            )
        min_val = RUNTIME_INT_SETTING_MINS[key]
        if value < min_val:
            raise ValidationError(
                f"Runtime setting {key!r} must be >= {min_val}, got {value}"
            )
        return int(value)

    allowed = RUNTIME_ENUM_SETTINGS[key]
    if not isinstance(value, str) or value not in allowed:
        raise ValidationError(
            f"Runtime setting {key!r} must be one of {sorted(allowed)}, got {value!r}"
        )
    return value


def parse_runtime_setting_str(key: str, raw_value: str) -> int | str:
    """Parse and validate a CLI string value for `ai-memory config set`."""
    if not isinstance(key, str) or key not in RUNTIME_SETTING_KEYS:
        raise ValidationError(
            f"Unknown runtime setting key {key!r}; "
            f"allowed keys: {sorted(RUNTIME_SETTING_KEYS)}"
        )
    if not isinstance(raw_value, str):
        raise ValidationError(f"Expected string raw_value, got {type(raw_value).__name__}")
    stripped = raw_value.strip()
    if key in RUNTIME_INT_SETTING_MINS:
        if stripped.lower() in {"true", "false"}:
            raise ValidationError(
                f"Runtime setting {key!r} requires an integer, not boolean {raw_value!r}"
            )
        try:
            parsed_int = int(stripped, 10)
        except ValueError as exc:
            raise ValidationError(
                f"Runtime setting {key!r} requires a base-10 integer, got {raw_value!r}"
            ) from exc
        return validate_runtime_setting(key, parsed_int)
    return validate_runtime_setting(key, stripped)


@dataclass(frozen=True, slots=True)
class LLMProfileConfig:
    """Profile for an OpenAI-compatible LLM endpoint (LM Studio by default)."""

    base_url: str = "http://127.0.0.1:1234/v1"
    model: str = "qwen4-35b-a3b"
    api_key: str = field(default="lm-studio", repr=False)
    temperature: float = 0.2
    max_tokens: int | None = None
    connect_timeout_sec: float = 10.0
    read_timeout_sec: float = 180.0
    structured_mode: StructuredMode = "json_schema"
    reasoning_effort: ReasoningEffort | None = None

    def __post_init__(self) -> None:
        _validate_base_url(self.base_url)
        if not isinstance(self.model, str) or not self.model.strip():
            raise ConfigError("model must be a non-empty string")
        if not isinstance(self.api_key, str):
            raise ConfigError("api_key must be a string")
        _require_float("temperature", self.temperature, min_value=0.0, max_value=2.0)
        if self.max_tokens is not None:
            _require_int("max_tokens", self.max_tokens, min_value=1)
        _require_float("connect_timeout_sec", self.connect_timeout_sec, min_exclusive=0.0)
        _require_float("read_timeout_sec", self.read_timeout_sec, min_exclusive=0.0)
        if self.structured_mode not in ALLOWED_STRUCTURED_MODES:
            raise ConfigError(
                f"structured_mode must be one of {sorted(ALLOWED_STRUCTURED_MODES)}, "
                f"got {self.structured_mode!r}"
            )
        if (
            self.reasoning_effort is not None
            and self.reasoning_effort not in ALLOWED_REASONING_EFFORTS
        ):
            raise ConfigError(
                "reasoning_effort must be None or one of "
                f"{sorted(ALLOWED_REASONING_EFFORTS)}, got {self.reasoning_effort!r}"
            )


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Parameters for FTS5 candidate retrieval, Zero-Inject Gate, and activation waves."""

    max_query_terms: int = 24
    candidate_limit: int = 30
    w_title: float = 3.0
    w_triggers: float = 4.0
    w_summary: float = 1.5
    w_body: float = 1.0
    k_sat: float = 6.0
    pending_k_sat: float = 5.0
    trigger_floor: float = 0.75
    title_floor: float = 0.65
    overlap_floor_weight: float = 0.55
    single_term_coord_min: float = 0.30
    content_ic_threshold: float = 0.35
    tau_gate: float = 0.45
    rrf_k: int = 60
    max_seeds: int = 5
    seed_min_score: float = 0.35
    alpha_lap: float = 0.5
    bayes_m: float = 3.0
    gamma_hop1: float = 0.65
    gamma_hop2: float = 0.35
    reverse_asymmetric_factor: float = 0.45
    interference_beta: float = 0.35
    interference_max_extra: int = 3
    tau_pending: float = 0.48
    pending_overlap_floor_weight: float = 0.70
    pending_max_fragments: int = 3
    pending_candidate_limit: int = 30
    df_smoothing_prior: float = 100.0
    fts_filler_zipf_threshold: float = 5.80
    fts_filler_df_ratio: float = 0.18
    ic_match_full_weight: float = 0.50

    def __post_init__(self) -> None:
        _require_int("max_query_terms", self.max_query_terms, min_value=1)
        _require_int("candidate_limit", self.candidate_limit, min_value=1)
        _require_float("w_title", self.w_title, min_value=0.0)
        _require_float("w_triggers", self.w_triggers, min_value=0.0)
        _require_float("w_summary", self.w_summary, min_value=0.0)
        _require_float("w_body", self.w_body, min_value=0.0)
        _require_float("k_sat", self.k_sat, min_exclusive=0.0)
        _require_float("pending_k_sat", self.pending_k_sat, min_exclusive=0.0)
        _require_float("trigger_floor", self.trigger_floor, min_value=0.0, max_value=1.0)
        _require_float("title_floor", self.title_floor, min_value=0.0, max_value=1.0)
        _require_float(
            "overlap_floor_weight",
            self.overlap_floor_weight,
            min_value=0.0,
            max_value=1.0,
        )
        _require_float(
            "single_term_coord_min",
            self.single_term_coord_min,
            min_value=0.0,
            max_value=1.0,
        )
        _require_float(
            "content_ic_threshold",
            self.content_ic_threshold,
            min_value=0.0,
            max_value=1.0,
        )
        _require_float("tau_gate", self.tau_gate, min_value=0.0, max_value=1.0)
        _require_int("rrf_k", self.rrf_k, min_value=1)
        _require_int("max_seeds", self.max_seeds, min_value=1)
        _require_float("seed_min_score", self.seed_min_score, min_value=0.0, max_value=1.0)
        _require_float("alpha_lap", self.alpha_lap, min_exclusive=0.0)
        _require_float("bayes_m", self.bayes_m, min_exclusive=0.0)
        _require_float("gamma_hop1", self.gamma_hop1, min_value=0.0, max_value=1.0)
        _require_float("gamma_hop2", self.gamma_hop2, min_value=0.0, max_value=1.0)
        _require_float(
            "reverse_asymmetric_factor",
            self.reverse_asymmetric_factor,
            min_value=0.0,
            max_value=1.0,
        )
        _require_float("interference_beta", self.interference_beta, min_value=0.0)
        _require_int("interference_max_extra", self.interference_max_extra, min_value=0)
        _require_float("tau_pending", self.tau_pending, min_value=0.0, max_value=1.0)
        _require_float(
            "pending_overlap_floor_weight",
            self.pending_overlap_floor_weight,
            min_value=0.0,
            max_value=1.0,
        )
        _require_int("pending_max_fragments", self.pending_max_fragments, min_value=1)
        _require_int(
            "pending_candidate_limit", self.pending_candidate_limit, min_value=1
        )
        _require_float("df_smoothing_prior", self.df_smoothing_prior, min_exclusive=0.0)
        _require_float(
            "fts_filler_zipf_threshold",
            self.fts_filler_zipf_threshold,
            min_value=0.0,
            max_value=10.0,
        )
        _require_float(
            "fts_filler_df_ratio",
            self.fts_filler_df_ratio,
            min_exclusive=0.0,
            max_value=1.0,
        )
        _require_float(
            "ic_match_full_weight",
            self.ic_match_full_weight,
            min_exclusive=0.0,
            max_value=2.0,
        )


@dataclass(frozen=True, slots=True)
class ProjectionConfig:
    """Online context layout, token budgets, and L1 projection gradient settings."""

    projection_mode: ProjectionMode = "gradient"
    max_l0_nodes: int = 12
    max_l0_tokens: int = 800
    max_history_tokens: int = 64000
    max_history_turns: int | None = None
    total_dynamic_token_budget: int = 1800
    max_pending_fallback_tokens: int = 600
    max_n1_nodes: int = 3
    max_n2_nodes: int = 5
    max_beacons: int = 8
    n1_seed_min_score: float = 0.50
    n1_bridge_min_score: float = 0.70
    n2_min_score: float = 0.25
    beacon_min_score: float = 0.12
    tail_cutoff_ratio: float = 0.60
    max_tool_rounds: int = 4
    max_expands_per_turn: int = 6
    max_merge_redirect_hops: int = 16

    def __post_init__(self) -> None:
        if self.projection_mode not in ALLOWED_PROJECTION_MODES:
            raise ConfigError(
                f"projection_mode must be one of {sorted(ALLOWED_PROJECTION_MODES)}, "
                f"got {self.projection_mode!r}"
            )
        _require_int("max_l0_nodes", self.max_l0_nodes, min_value=1)
        _require_int("max_l0_tokens", self.max_l0_tokens, min_value=100)
        _require_int("max_history_tokens", self.max_history_tokens, min_value=1024)
        if self.max_history_turns is not None:
            _require_int("max_history_turns", self.max_history_turns, min_value=1)
        _require_int(
            "total_dynamic_token_budget", self.total_dynamic_token_budget, min_value=0
        )
        _require_int(
            "max_pending_fallback_tokens", self.max_pending_fallback_tokens, min_value=0
        )
        _require_int("max_n1_nodes", self.max_n1_nodes, min_value=0)
        _require_int("max_n2_nodes", self.max_n2_nodes, min_value=0)
        _require_int("max_beacons", self.max_beacons, min_value=0)
        _require_float(
            "n1_seed_min_score", self.n1_seed_min_score, min_value=0.0, max_value=1.0
        )
        _require_float(
            "n1_bridge_min_score", self.n1_bridge_min_score, min_value=0.0, max_value=1.0
        )
        _require_float("n2_min_score", self.n2_min_score, min_value=0.0, max_value=1.0)
        _require_float(
            "beacon_min_score", self.beacon_min_score, min_value=0.0, max_value=1.0
        )
        _require_float(
            "tail_cutoff_ratio", self.tail_cutoff_ratio, min_value=0.0, max_value=0.99
        )
        _require_int("max_tool_rounds", self.max_tool_rounds, min_value=1)
        _require_int("max_expands_per_turn", self.max_expands_per_turn, min_value=1)
        _require_int("max_merge_redirect_hops", self.max_merge_redirect_hops, min_value=1)


@dataclass(frozen=True, slots=True)
class ForgettingConfig:
    """Parameters for Model 3 (cluster-protected event-based ACT-R) and 2-channel dedup."""

    d_u: float = 0.35
    d_t: float = 0.45
    d_a: float = 0.60
    d_a_bridge_bonus: float = 0.15
    d_rejected_ta: float = 0.35
    b_evict: float = -2.20
    petrov_k: int = 50
    min_age_events_u: int = 100
    min_age_events_t: int = 60
    min_age_events_a: int = 20
    min_age_events_rejected_ta: int = 100
    min_sleep_cycles: int = 1
    cluster_retention_floor: int = 15
    jaccard_lambda: float = 1.0
    jaccard_min_co: int = 3
    jaccard_tau: float = 0.72
    max_trigger_doc_freq: int = 3
    min_rare_trigger_len: int = 3
    lemma_jaccard_tau: float = 0.65
    lemma_jaccard_min_shared: int = 2
    max_merge_candidates_per_sleep: int = 15

    def __post_init__(self) -> None:
        _require_float("d_u", self.d_u, min_exclusive=0.0, max_value=0.99)
        _require_float("d_t", self.d_t, min_exclusive=0.0, max_value=0.99)
        _require_float("d_a", self.d_a, min_exclusive=0.0, max_value=0.99)
        _require_float("d_a_bridge_bonus", self.d_a_bridge_bonus, min_value=0.0, max_value=0.5)
        _require_float(
            "d_rejected_ta", self.d_rejected_ta, min_exclusive=0.0, max_value=0.99
        )
        _require_float("b_evict", self.b_evict)
        _require_int("petrov_k", self.petrov_k, min_value=1)
        _require_int("min_age_events_u", self.min_age_events_u, min_value=0)
        _require_int("min_age_events_t", self.min_age_events_t, min_value=0)
        _require_int("min_age_events_a", self.min_age_events_a, min_value=0)
        _require_int(
            "min_age_events_rejected_ta", self.min_age_events_rejected_ta, min_value=0
        )
        _require_int("min_sleep_cycles", self.min_sleep_cycles, min_value=1)
        _require_int("cluster_retention_floor", self.cluster_retention_floor, min_value=1)
        _require_float("jaccard_lambda", self.jaccard_lambda, min_value=0.0)
        _require_int("jaccard_min_co", self.jaccard_min_co, min_value=1)
        _require_float("jaccard_tau", self.jaccard_tau, min_value=0.0, max_value=1.0)
        _require_int("max_trigger_doc_freq", self.max_trigger_doc_freq, min_value=1)
        _require_int("min_rare_trigger_len", self.min_rare_trigger_len, min_value=1)
        _require_float(
            "lemma_jaccard_tau", self.lemma_jaccard_tau, min_value=0.0, max_value=1.0
        )
        _require_int("lemma_jaccard_min_shared", self.lemma_jaccard_min_shared, min_value=1)
        _require_int(
            "max_merge_candidates_per_sleep",
            self.max_merge_candidates_per_sleep,
            min_value=1,
        )


@dataclass(frozen=True, slots=True)
class CompressionConfig:
    """Offline star-compression settings for Archivist Phase 3."""

    preset: CompressionPreset = "default_k3"
    beacon_from_level: int = 3
    n1_max_tokens: int = 200
    n2_max_tokens: int = 40
    beacon_max_words: int = 5

    def __post_init__(self) -> None:
        if self.preset not in ALLOWED_COMPRESSION_PRESETS:
            raise ConfigError(
                f"preset must be one of {sorted(ALLOWED_COMPRESSION_PRESETS)}, "
                f"got {self.preset!r}"
            )
        _require_int("beacon_from_level", self.beacon_from_level, min_value=3)
        _require_int("n1_max_tokens", self.n1_max_tokens, min_value=32)
        _require_int("n2_max_tokens", self.n2_max_tokens, min_value=10)
        _require_int("beacon_max_words", self.beacon_max_words, min_value=2)

    @classmethod
    def from_preset(cls, preset: str) -> CompressionConfig:
        if preset not in COMPRESSION_PRESET_DEFAULTS:
            raise ConfigError(
                f"Unknown compression preset {preset!r}; "
                f"allowed: {sorted(COMPRESSION_PRESET_DEFAULTS)}"
            )
        spec = COMPRESSION_PRESET_DEFAULTS[preset]
        return cls(
            preset=preset,  # type: ignore[arg-type]
            beacon_from_level=spec["beacon_from_level"],
            n1_max_tokens=spec["n1_max_tokens"],
            n2_max_tokens=spec["n2_max_tokens"],
            beacon_max_words=spec["beacon_max_words"],
        )


@dataclass(frozen=True, slots=True)
class SleepConfig:
    """Offline Archivist batching, retry, locking, and ETA heuristic settings."""

    batch_max_events: int = 40
    batch_max_tokens: int = 6000
    max_batches_per_call: int = 10
    max_phase_retries: int = 3
    strict_batch_atomicity: bool = True
    drop_invalid_ops_after_max_retries: bool = False
    pre_retrieval_limit: int = 25
    pre_retrieval_max_tokens: int = 3500
    pre_retrieval_n1_limit: int = 8
    max_retry_context_tokens: int = 18000
    escalation_retries: int = 2
    default_tokens_per_minute: float = 1500.0
    lock_timeout_sec: float = 5.0

    def __post_init__(self) -> None:
        _require_int("batch_max_events", self.batch_max_events, min_value=1)
        _require_int("batch_max_tokens", self.batch_max_tokens, min_value=128)
        _require_int("max_batches_per_call", self.max_batches_per_call, min_value=1)
        _require_int("max_phase_retries", self.max_phase_retries, min_value=1)
        if not isinstance(self.strict_batch_atomicity, bool):
            raise ConfigError("strict_batch_atomicity must be a bool")
        if not isinstance(self.drop_invalid_ops_after_max_retries, bool):
            raise ConfigError("drop_invalid_ops_after_max_retries must be a bool")
        _require_int("pre_retrieval_limit", self.pre_retrieval_limit, min_value=1)
        _require_int(
            "pre_retrieval_max_tokens", self.pre_retrieval_max_tokens, min_value=256
        )
        _require_int(
            "pre_retrieval_n1_limit", self.pre_retrieval_n1_limit, min_value=0
        )
        _require_int(
            "max_retry_context_tokens", self.max_retry_context_tokens, min_value=2048
        )
        _require_int("escalation_retries", self.escalation_retries, min_value=0)
        if self.escalation_retries > 4:
            raise ConfigError(
                f"escalation_retries must be <= 4, got {self.escalation_retries}"
            )
        _require_float(
            "default_tokens_per_minute",
            self.default_tokens_per_minute,
            min_exclusive=0.0,
        )
        _require_float("lock_timeout_sec", self.lock_timeout_sec, min_exclusive=0.0)


@dataclass(frozen=True, slots=True)
class MemoryConfig:
    """Top-level configuration; data_dir is always supplied explicitly."""

    data_dir: Path
    solver_llm: LLMProfileConfig = field(
        default_factory=lambda: LLMProfileConfig(temperature=0.2)
    )
    archivist_llm: LLMProfileConfig = field(
        default_factory=lambda: LLMProfileConfig(temperature=0.0)
    )
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    projection: ProjectionConfig = field(default_factory=ProjectionConfig)
    forgetting: ForgettingConfig = field(default_factory=ForgettingConfig)
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    sleep: SleepConfig = field(default_factory=SleepConfig)

    def __post_init__(self) -> None:
        if isinstance(self.data_dir, str):
            stripped = self.data_dir.strip()
            if not stripped:
                raise ConfigError("data_dir must not be empty")
            object.__setattr__(self, "data_dir", Path(stripped))
        elif isinstance(self.data_dir, Path):
            if not str(self.data_dir).strip():
                raise ConfigError("data_dir must not be empty")
        else:
            raise ConfigError(
                f"data_dir must be a Path or str, got {type(self.data_dir).__name__}"
            )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "memory.db"

    @property
    def profile_json_path(self) -> Path:
        return self.data_dir / "profile.json"

    @property
    def lock_path(self) -> Path:
        return self.data_dir / ".lock"

    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / "snapshots"


def _build_section(
    cls: type[Any],
    raw: Any,
    section_name: str,
    *,
    base_kwargs: dict[str, Any] | None = None,
) -> Any:
    if raw is None:
        return cls(**(base_kwargs or {}))
    if not isinstance(raw, dict):
        raise ConfigError(f"Config section {section_name!r} must be a mapping/table")
    allowed_fields = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - allowed_fields)
    if unknown:
        raise ConfigError(
            f"Unknown keys in config section {section_name!r}: {unknown}"
        )
    merged: dict[str, Any] = dict(base_kwargs or {})
    merged.update(raw)
    return cls(**merged)


def load_config(
    config_path: Path | str | None = None,
    *,
    data_dir: Path | str | None = None,
) -> MemoryConfig:
    """Load MemoryConfig from a .toml or .json file (pure stdlib tomllib/json).

    Explicit `data_dir` overrides `data_dir` from the config file.
    Relative `data_dir` inside a config file is resolved relative to the config
    file's parent directory.
    """
    raw: dict[str, Any] = {}
    config_parent: Path | None = None

    if config_path is not None:
        cfg_file = Path(config_path)
        if not cfg_file.is_file():
            raise ConfigError(f"Config file not found: {cfg_file}")
        suffix = cfg_file.suffix.lower()
        try:
            content_bytes = cfg_file.read_bytes()
        except OSError as exc:
            raise ConfigError(f"Failed to read config file {cfg_file}: {exc}") from exc

        if suffix == ".toml":
            try:
                loaded = tomllib.loads(content_bytes.decode("utf-8-sig"))
            except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
                raise ConfigError(f"Invalid TOML config {cfg_file}: {exc}") from exc
        elif suffix == ".json":
            try:
                loaded = json.loads(content_bytes.decode("utf-8-sig"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ConfigError(f"Invalid JSON config {cfg_file}: {exc}") from exc
        else:
            raise ConfigError(
                f"Unsupported config format {suffix!r} for {cfg_file}; expected .toml or .json"
            )

        if not isinstance(loaded, dict):
            raise ConfigError(f"Top-level config in {cfg_file} must be a mapping/object")
        raw = loaded
        config_parent = cfg_file.resolve().parent

    allowed_top = {
        "data_dir",
        "solver_llm",
        "archivist_llm",
        "retrieval",
        "projection",
        "forgetting",
        "compression",
        "sleep",
    }
    unknown_top = sorted(set(raw) - allowed_top)
    if unknown_top:
        raise ConfigError(f"Unknown top-level config keys: {unknown_top}")

    resolved_data_dir: Path | None = None
    if data_dir is not None:
        if isinstance(data_dir, str) and not data_dir.strip():
            raise ConfigError("data_dir must not be empty")
        resolved_data_dir = Path(data_dir)
    elif "data_dir" in raw:
        raw_dir = raw["data_dir"]
        if not isinstance(raw_dir, str) or not raw_dir.strip():
            raise ConfigError("Config key 'data_dir' must be a non-empty string")
        candidate = Path(raw_dir.strip())
        if not candidate.is_absolute() and config_parent is not None:
            candidate = config_parent / candidate
        resolved_data_dir = candidate

    if resolved_data_dir is None:
        raise ConfigError(
            "data_dir must be specified explicitly (via argument or config file)"
        )

    solver_llm = _build_section(
        LLMProfileConfig,
        raw.get("solver_llm"),
        "solver_llm",
        base_kwargs={"temperature": 0.2},
    )
    archivist_llm = _build_section(
        LLMProfileConfig,
        raw.get("archivist_llm"),
        "archivist_llm",
        base_kwargs={"temperature": 0.0},
    )
    retrieval = _build_section(RetrievalConfig, raw.get("retrieval"), "retrieval")
    projection = _build_section(ProjectionConfig, raw.get("projection"), "projection")
    forgetting = _build_section(ForgettingConfig, raw.get("forgetting"), "forgetting")

    raw_compression = raw.get("compression")
    if isinstance(raw_compression, dict) and "preset" in raw_compression:
        preset_val = raw_compression["preset"]
        if not isinstance(preset_val, str) or preset_val not in COMPRESSION_PRESET_DEFAULTS:
            raise ConfigError(
                f"Unknown compression preset {preset_val!r}; "
                f"allowed: {sorted(COMPRESSION_PRESET_DEFAULTS)}"
            )
        preset_defaults = dict(COMPRESSION_PRESET_DEFAULTS[preset_val])
        preset_defaults["preset"] = preset_val
        compression = _build_section(
            CompressionConfig,
            raw_compression,
            "compression",
            base_kwargs=preset_defaults,
        )
    else:
        compression = _build_section(
            CompressionConfig, raw_compression, "compression"
        )

    sleep = _build_section(SleepConfig, raw.get("sleep"), "sleep")

    return MemoryConfig(
        data_dir=resolved_data_dir,
        solver_llm=solver_llm,
        archivist_llm=archivist_llm,
        retrieval=retrieval,
        projection=projection,
        forgetting=forgetting,
        compression=compression,
        sleep=sleep,
    )


def _format_toml_value(value: Any) -> str:
    """Serialize a typed primitive (str/bool/int/float) into a valid TOML 1.0 literal."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigError(f"Cannot serialize non-finite float to TOML: {value!r}")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    raise ConfigError(f"Unsupported TOML value type: {type(value).__name__}")


def _serialize_toml_section(section_name: str, obj: Any) -> list[str]:
    lines = [f"[{section_name}]"]
    for f in fields(obj):
        val = getattr(obj, f.name)
        if val is None:
            continue
        lines.append(f"{f.name} = {_format_toml_value(val)}")
    return lines


def _format_data_dir_for_toml(data_dir: Path, relative_to: Path | None) -> str:
    if relative_to is not None:
        resolved_dir = data_dir.resolve()
        resolved_base = relative_to.resolve()
        if resolved_dir == resolved_base:
            return "."
        try:
            rel = resolved_dir.relative_to(resolved_base)
            return rel.as_posix()
        except ValueError:
            return str(resolved_dir)
    return str(data_dir)


def dump_config_toml(
    cfg: MemoryConfig,
    *,
    relative_to: Path | None = None,
) -> str:
    """Render a deterministic canonical TOML string for `MemoryConfig` (pure stdlib)."""
    data_dir_str = _format_data_dir_for_toml(cfg.data_dir, relative_to)
    blocks: list[str] = [
        "# ai-memory configuration (managed via canonical TOML serializer)",
        f"data_dir = {_format_toml_value(data_dir_str)}",
    ]
    sections: tuple[tuple[str, Any], ...] = (
        ("solver_llm", cfg.solver_llm),
        ("archivist_llm", cfg.archivist_llm),
        ("retrieval", cfg.retrieval),
        ("projection", cfg.projection),
        ("forgetting", cfg.forgetting),
        ("compression", cfg.compression),
        ("sleep", cfg.sleep),
    )
    for sec_name, sec_obj in sections:
        blocks.append("")
        blocks.extend(_serialize_toml_section(sec_name, sec_obj))
    return "\n".join(blocks) + "\n"


def save_config_toml(
    config_path: Path | str,
    cfg: MemoryConfig,
    *,
    create_backup: bool = True,
) -> Path | None:
    """Validate, round-trip verify, and atomically write `MemoryConfig` to `.toml`.

    Creates a one-time `<config_path>.bak` if an existing file differs and no `.bak`
    exists yet. Returns the backup path when created, otherwise `None`.
    """
    target = Path(config_path)
    if target.suffix.lower() != ".toml":
        raise ConfigError(
            f"Saving configuration requires a .toml path, got {target.suffix!r}: {target}"
        )
    if target.exists() and target.is_dir():
        raise ConfigError(f"Config target path is a directory, not a file: {target}")

    target_parent = target.resolve().parent
    toml_text = dump_config_toml(cfg, relative_to=target_parent)

    # First-pass syntax validation in memory before touching disk
    try:
        tomllib.loads(toml_text)
    except tomllib.TOMLDecodeError as exc:  # pragma: no cover
        raise ConfigError(f"Generated invalid TOML: {exc}") from exc

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = (
        target.parent
        / f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}.toml"
    )
    backup_created: Path | None = None
    try:
        tmp_path.write_text(toml_text, encoding="utf-8", newline="\n")
        # Full round-trip verification via load_config() before os.replace!
        reloaded = load_config(tmp_path)
        if reloaded.data_dir.resolve() != cfg.data_dir.resolve() or (
            reloaded.solver_llm != cfg.solver_llm
            or reloaded.archivist_llm != cfg.archivist_llm
            or reloaded.retrieval != cfg.retrieval
            or reloaded.projection != cfg.projection
            or reloaded.forgetting != cfg.forgetting
            or reloaded.compression != cfg.compression
            or reloaded.sleep != cfg.sleep
        ):
            raise ConfigError("TOML round-trip verification mismatch; aborting save")

        if create_backup and target.is_file():
            bak_path = target.with_name(target.name + ".bak")
            if not bak_path.exists():
                try:
                    existing_text = target.read_bytes().decode("utf-8-sig")
                except (OSError, UnicodeDecodeError):
                    existing_text = ""
                if existing_text != toml_text:
                    shutil.copy2(target, bak_path)
                    backup_created = bak_path

        os.replace(tmp_path, target)
        return backup_created
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
