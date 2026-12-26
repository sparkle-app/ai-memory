"""In-package acceptance benchmark harness (S01-S15, deterministic + live modes)."""

from ai_memory.bench.runner import (
    BenchReport,
    LiveBenchConfig,
    MetricsRecordingLLMClient,
    ScenarioResult,
    run_bench,
)
from ai_memory.bench.scenarios import SCENARIOS, ScenarioSpec

__all__ = [
    "BenchReport",
    "LiveBenchConfig",
    "MetricsRecordingLLMClient",
    "SCENARIOS",
    "ScenarioResult",
    "ScenarioSpec",
    "run_bench",
]
