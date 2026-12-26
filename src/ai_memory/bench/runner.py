"""Acceptance benchmark runner for S01-S15 (deterministic and future live modes).

Lives inside `src/ai_memory/bench/` so CLI `ai-memory bench` never imports from `tests/`.
"""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ai_memory.config import LLMProfileConfig
from ai_memory.llm.client import OpenAICompatClient

BenchMode = Literal["deterministic", "live"]


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    """Result of executing a single acceptance scenario."""

    scenario_id: str
    name: str
    mode: BenchMode
    passed: bool
    duration_ms: float
    checks: dict[str, bool] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "name": self.name,
            "mode": self.mode,
            "passed": self.passed,
            "duration_ms": self.duration_ms,
            "checks": dict(self.checks),
            "metrics": dict(self.metrics),
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class BenchReport:
    """Aggregated benchmark run report."""

    mode: BenchMode
    passed_count: int
    failed_count: int
    total_count: int
    duration_ms: float
    results: tuple[ScenarioResult, ...]

    @property
    def all_passed(self) -> bool:
        return self.failed_count == 0 and self.total_count > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "total_count": self.total_count,
            "all_passed": self.all_passed,
            "duration_ms": self.duration_ms,
            "results": [r.to_dict() for r in self.results],
        }


class ScriptedLLMHarness:
    """Records HTTP chat/completions payloads and replays scripted responses over MockTransport."""

    def __init__(
        self,
        responses: Sequence[dict[str, Any] | Callable[[dict[str, Any]], dict[str, Any]]],
        *,
        profile: LLMProfileConfig | None = None,
    ) -> None:
        self._responses = list(responses)
        self._cursor = 0
        self.requests: list[dict[str, Any]] = []
        self._profile = profile or LLMProfileConfig(
            base_url="http://127.0.0.1:1234/v1",
            model="mock-qwen4-35b-a3b",
            temperature=0.0,
        )
        self.client = OpenAICompatClient.from_mock_handler(self._profile, self._handle)

    def _handle(
        self, body: dict[str, Any], _headers: dict[str, str]
    ) -> tuple[int, dict[str, Any]]:
        self.requests.append(body)
        if self._cursor >= len(self._responses):
            return 200, make_chat_response("OK")
        item = self._responses[self._cursor]
        self._cursor += 1
        if callable(item):
            return 200, item(body)
        return 200, item

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> ScriptedLLMHarness:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def make_chat_response(
    content: str,
    *,
    tool_calls: Sequence[dict[str, Any]] | None = None,
    reasoning_content: str | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-compatible `/v1/chat/completions` JSON response envelope."""
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = list(tool_calls)
    if reasoning_content is not None:
        msg["reasoning_content"] = reasoning_content
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
    }


def make_expand_tool_call(call_id: str, node_id: str) -> dict[str, Any]:
    """Build an OpenAI-compatible `expand_node` tool call entry."""
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "expand_node",
            "arguments": json.dumps({"node_id": node_id}, ensure_ascii=False),
        },
    }


def run_bench(
    *,
    mode: BenchMode = "deterministic",
    scenarios: Sequence[str] | None = None,
    work_dir: Path | str | None = None,
) -> BenchReport:
    """Run selected (or all registered) acceptance scenarios and return a BenchReport."""
    from ai_memory.bench.scenarios import SCENARIOS

    if mode not in ("deterministic", "live"):
        raise ValueError(f"Unsupported bench mode: {mode!r}")
    if mode == "live":
        raise NotImplementedError(
            "Bench --mode live is scheduled for Stage 6 (LM Studio live calibration)."
        )

    selected_ids = list(scenarios) if scenarios is not None else sorted(SCENARIOS.keys())
    unknown = [sid for sid in selected_ids if sid not in SCENARIOS]
    if unknown:
        raise ValueError(
            f"Unknown scenario id(s): {unknown}; registered: {sorted(SCENARIOS.keys())}"
        )

    t_all = time.perf_counter()
    results: list[ScenarioResult] = []

    def _run_in_root(root_path: Path) -> None:
        for sid in selected_ids:
            spec = SCENARIOS[sid]
            scenario_dir = root_path / sid
            scenario_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            try:
                checks, metrics = spec.run_deterministic(scenario_dir)
                passed = bool(checks) and all(checks.values())
                err = None
                if not passed:
                    failed_keys = [k for k, v in checks.items() if not v]
                    err = f"Failed checks: {failed_keys}"
            except Exception as exc:  # pragma: no cover - surfaced in report
                checks = {}
                metrics = {}
                passed = False
                err = f"{type(exc).__name__}: {exc}"
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            results.append(
                ScenarioResult(
                    scenario_id=spec.scenario_id,
                    name=spec.name,
                    mode=mode,
                    passed=passed,
                    duration_ms=elapsed_ms,
                    checks=checks,
                    metrics=metrics,
                    error=err,
                )
            )

    if work_dir is not None:
        base_dir = Path(work_dir)
        base_dir.mkdir(parents=True, exist_ok=True)
        _run_in_root(base_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="ai_memory_bench_") as tmp_dir:
            _run_in_root(Path(tmp_dir))

    passed_count = sum(1 for r in results if r.passed)
    failed_count = len(results) - passed_count
    total_ms = round((time.perf_counter() - t_all) * 1000.0, 2)
    return BenchReport(
        mode=mode,
        passed_count=passed_count,
        failed_count=failed_count,
        total_count=len(results),
        duration_ms=total_ms,
        results=tuple(results),
    )
