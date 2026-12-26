"""Thin pytest wrapper over the in-package acceptance benchmark (src/ai_memory/bench/)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_memory.bench import SCENARIOS, run_bench


@pytest.mark.parametrize("scenario_id", sorted(SCENARIOS.keys()))
def test_acceptance_scenario_deterministic(scenario_id: str, tmp_path: Path) -> None:
    report = run_bench(
        mode="deterministic",
        scenarios=[scenario_id],
        work_dir=tmp_path,
    )
    assert report.total_count == 1
    result = report.results[0]
    assert result.passed, (
        f"Scenario {scenario_id} ({result.name}) failed: "
        f"error={result.error!r}, checks={result.checks}, metrics={result.metrics}"
    )
