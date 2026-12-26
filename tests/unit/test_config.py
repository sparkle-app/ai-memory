"""Stage 1 gate tests: config dataclasses, runtime settings allowlist, TOML/JSON loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_memory.config import (
    CompressionConfig,
    LLMProfileConfig,
    MemoryConfig,
    ProjectionConfig,
    load_config,
    parse_runtime_setting_str,
    validate_runtime_setting,
)
from ai_memory.core.models import Node
from ai_memory.errors import ConfigError, ValidationError


def test_default_memory_config_values(tmp_path: Path) -> None:
    cfg = MemoryConfig(data_dir=tmp_path)
    assert cfg.data_dir == tmp_path
    assert cfg.db_path == tmp_path / "memory.db"
    assert cfg.lock_path == tmp_path / ".lock"
    assert cfg.snapshots_dir == tmp_path / "snapshots"
    assert cfg.projection.max_history_tokens == 64000
    assert cfg.projection.max_l0_tokens == 800
    assert cfg.projection.total_dynamic_token_budget == 1800
    assert cfg.projection.max_pending_fallback_tokens == 600
    assert cfg.projection.projection_mode == "gradient"
    assert cfg.retrieval.tau_gate == 0.45
    assert cfg.retrieval.tau_pending == 0.48
    assert cfg.retrieval.pending_overlap_floor_weight == 0.70
    assert cfg.forgetting.d_u == 0.35
    assert cfg.forgetting.d_t == 0.45
    assert cfg.forgetting.d_a == 0.60
    assert cfg.forgetting.b_evict == -2.20
    assert cfg.forgetting.cluster_retention_floor == 15
    assert cfg.compression.preset == "default_k3"
    assert cfg.sleep.strict_batch_atomicity is True
    assert cfg.sleep.drop_invalid_ops_after_max_retries is False


def test_api_key_hidden_in_repr_and_url_security() -> None:
    llm = LLMProfileConfig(
        base_url="http://127.0.0.1:1234/v1",
        api_key="super-secret-token",
    )
    assert "super-secret-token" not in repr(llm)

    with pytest.raises(ConfigError):
        LLMProfileConfig(base_url="https://user:pass@example.com/v1")

    with pytest.raises(ConfigError):
        LLMProfileConfig(base_url="http://example.com/v1")

    with pytest.raises(ConfigError):
        LLMProfileConfig(base_url="ftp://127.0.0.1/v1")

    # Remote HTTPS without credentials is allowed.
    remote = LLMProfileConfig(base_url="https://api.example.com/v1")
    assert remote.base_url == "https://api.example.com/v1"


def test_load_config_from_toml_and_json(tmp_path: Path) -> None:
    toml_path = tmp_path / "memory.toml"
    toml_path.write_text(
        """
data_dir = "profile_data"

[solver_llm]
model = "qwen4-35b-a3b"
temperature = 0.15

[projection]
projection_mode = "n1_only"
max_history_tokens = 32768
max_l0_tokens = 1200

[compression]
preset = "compact_k3"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    cfg = load_config(toml_path)
    assert cfg.data_dir == (tmp_path / "profile_data")
    assert cfg.solver_llm.temperature == 0.15
    assert cfg.projection.projection_mode == "n1_only"
    assert cfg.projection.max_history_tokens == 32768
    assert cfg.compression == CompressionConfig.from_preset("compact_k3")

    # Explicit data_dir overrides config file data_dir.
    override_dir = tmp_path / "override_dir"
    cfg_override = load_config(toml_path, data_dir=override_dir)
    assert cfg_override.data_dir == override_dir

    # JSON loader with UTF-8 BOM.
    json_path = tmp_path / "memory.json"
    json_payload = {
        "data_dir": str(tmp_path / "json_profile"),
        "archivist_llm": {"structured_mode": "json_object_fallback"},
        "sleep": {"max_batches_per_call": 5},
    }
    json_path.write_bytes(
        b"\xef\xbb\xbf" + json.dumps(json_payload).encode("utf-8")
    )
    cfg_json = load_config(json_path)
    assert cfg_json.archivist_llm.structured_mode == "json_object_fallback"
    assert cfg_json.sleep.max_batches_per_call == 5


def test_load_config_rejects_unknown_keys_bad_bool_and_missing_data_dir(
    tmp_path: Path,
) -> None:
    with pytest.raises(ConfigError):
        load_config(None, data_dir=None)

    bad_key_toml = tmp_path / "bad.toml"
    bad_key_toml.write_text('data_dir = "d"\nunknown_key = 1\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_key_toml)

    bad_section_toml = tmp_path / "bad_section.toml"
    bad_section_toml.write_text(
        'data_dir = "d"\n[projection]\nmax_history_tokens = true\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_config(bad_section_toml)

    with pytest.raises(ConfigError):
        ProjectionConfig(max_history_tokens=True)  # type: ignore[arg-type]


def test_runtime_settings_allowlist_and_cli_parsing() -> None:
    assert validate_runtime_setting("max_history_tokens", 16384) == 16384
    assert validate_runtime_setting("total_dynamic_token_budget", 0) == 0
    assert validate_runtime_setting("max_pending_fallback_tokens", 0) == 0
    assert validate_runtime_setting("projection_mode", "beacons_only") == "beacons_only"
    assert (
        validate_runtime_setting("compression_profile", "detailed_k3")
        == "detailed_k3"
    )

    assert parse_runtime_setting_str("max_l0_tokens", "1000") == 1000
    assert parse_runtime_setting_str("projection_mode", "n2_only") == "n2_only"

    # Reject bools, out-of-range ints, invalid enums, and unknown keys.
    for key, val in [
        ("max_history_tokens", True),
        ("max_history_tokens", 512),
        ("max_l0_tokens", 99),
        ("total_dynamic_token_budget", -1),
        ("projection_mode", "invalid"),
        ("compression_profile", "unknown_k9"),
        ("nonexistent_key", 123),
    ]:
        with pytest.raises(ValidationError):
            validate_runtime_setting(key, val)

    for key, raw in [
        ("max_history_tokens", "true"),
        ("max_history_tokens", "12.5"),
        ("max_l0_tokens", "50"),
        ("unknown", "1"),
    ]:
        with pytest.raises(ValidationError):
            parse_runtime_setting_str(key, raw)


def test_node_get_level_accessor() -> None:
    node = Node(
        node_id="n_000000000001",
        node_type="fact",
        title="SQLite WAL",
        beacon="SQLite WAL mode",
        n2_summary="SQLite runs in WAL mode.",
        n1_full="SQLite database always runs in WAL mode with foreign_keys=ON.",
        extra_levels_json='{"3": "Ultra-short level 3 summary"}',
        trust_tier="U",
        created_event_seq=1,
        last_activated_event_seq=1,
        created_at="2026-12-26T00:00:00Z",
        updated_at="2026-12-26T00:00:00Z",
    )
    assert node.get_level(1) == node.n1_full
    assert node.get_level(2) == node.n2_summary
    assert node.get_level(3) == "Ultra-short level 3 summary"
    assert node.get_level(4) == node.beacon
    assert node.get_level("beacon") == node.beacon
    with pytest.raises(ValueError):
        node.get_level(0)
    with pytest.raises(ValueError):
        node.get_level(True)  # type: ignore[arg-type]
