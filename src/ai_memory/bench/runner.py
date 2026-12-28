"""Acceptance benchmark runner for S01-S15 (deterministic and live LM Studio modes).

Lives inside `src/ai_memory/bench/` so CLI `ai-memory bench` never imports from `tests/`.
"""

from __future__ import annotations

import json
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ai_memory.config import LLMProfileConfig
from ai_memory.core.models import ChatTurnResponse, StructuredResponse
from ai_memory.errors import LLMError, LLMTransportError
from ai_memory.llm.client import OpenAICompatClient

BenchMode = Literal["deterministic", "live"]


@dataclass(frozen=True, slots=True)
class LiveBenchConfig:
    """Endpoint & model profiles for `ai-memory bench --mode live`."""

    solver_llm: LLMProfileConfig
    archivist_llm: LLMProfileConfig
    verify_models_endpoint: bool = True

    @classmethod
    def from_endpoint(
        cls,
        *,
        base_url: str = "http://127.0.0.1:1234/v1",
        model: str = "qwen4-35b-a3b",
        api_key: str = "lm-studio",
        read_timeout_sec: float = 360.0,
        structured_mode: Literal["json_schema", "json_object_fallback"] = "json_schema",
        reasoning_effort: Literal["low", "medium", "high"] | None = None,
        max_tokens: int | None = None,
    ) -> LiveBenchConfig:
        solver = LLMProfileConfig(
            base_url=base_url,
            model=model,
            api_key=api_key,
            temperature=0.2,
            max_tokens=max_tokens,
            read_timeout_sec=read_timeout_sec,
            structured_mode=structured_mode,
            reasoning_effort=reasoning_effort,
        )
        archivist = LLMProfileConfig(
            base_url=base_url,
            model=model,
            api_key=api_key,
            temperature=0.0,
            max_tokens=max_tokens,
            read_timeout_sec=read_timeout_sec,
            structured_mode=structured_mode,
            reasoning_effort=reasoning_effort,
        )
        return cls(solver_llm=solver, archivist_llm=archivist)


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
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def all_passed(self) -> bool:
        return self.failed_count == 0 and self.total_count > 0

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "mode": self.mode,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "total_count": self.total_count,
            "all_passed": self.all_passed,
            "duration_ms": self.duration_ms,
            "results": [r.to_dict() for r in self.results],
        }
        if self.summary:
            payload["summary"] = dict(self.summary)
        return payload


class MetricsRecordingLLMClient:
    """Thin LLMClient wrapper recording live call latency, token usage, and schema counts."""

    def __init__(self, inner: OpenAICompatClient) -> None:
        self._inner = inner
        self.latencies_ms: list[float] = []
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.chat_calls: int = 0
        self.structured_calls: int = 0
        self.schema_counts: Counter[str] = Counter()
        self.think_stripped_calls: int = 0
        self.errors: list[str] = []

    @property
    def profile(self) -> LLMProfileConfig:
        return self._inner.profile

    def _record_usage(self, usage: dict[str, int], elapsed_ms: float, think_stripped: bool) -> None:
        self.latencies_ms.append(round(elapsed_ms, 2))
        self.prompt_tokens += int(usage.get("prompt_tokens", 0))
        self.completion_tokens += int(usage.get("completion_tokens", 0))
        self.total_tokens += int(usage.get("total_tokens", 0))
        if think_stripped:
            self.think_stripped_calls += 1

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ChatTurnResponse:
        t0 = time.perf_counter()
        self.chat_calls += 1
        try:
            resp = self._inner.chat_with_tools(messages, tools=tools)
        except LLMError as exc:
            self.latencies_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
            self.errors.append(f"chat_with_tools:{type(exc).__name__}:{exc}")
            raise
        self._record_usage(resp.usage, (time.perf_counter() - t0) * 1000.0, resp.think_stripped)
        return resp

    def chat_structured(
        self,
        messages: list[dict[str, Any]],
        schema_name: str,
        json_schema: dict[str, Any],
        *,
        temperature: float | None = None,
    ) -> StructuredResponse:
        t0 = time.perf_counter()
        self.structured_calls += 1
        self.schema_counts[schema_name] += 1
        try:
            resp = self._inner.chat_structured(
                messages, schema_name, json_schema, temperature=temperature
            )
        except LLMError as exc:
            self.latencies_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
            self.errors.append(f"{schema_name}:{type(exc).__name__}:{exc}")
            raise
        self._record_usage(resp.usage, (time.perf_counter() - t0) * 1000.0, resp.think_stripped)
        return resp

    def snapshot_metrics(self) -> dict[str, Any]:
        calls = len(self.latencies_ms)
        avg_ms = round(sum(self.latencies_ms) / calls, 2) if calls else 0.0
        peak_ms = round(max(self.latencies_ms), 2) if calls else 0.0
        total_ms = round(sum(self.latencies_ms), 2) if calls else 0.0
        return {
            "llm_calls": calls,
            "chat_calls": self.chat_calls,
            "structured_calls": self.structured_calls,
            "schema_counts": dict(self.schema_counts),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "avg_llm_ms": avg_ms,
            "peak_llm_ms": peak_ms,
            "total_llm_ms": total_ms,
            "latencies_ms": list(self.latencies_ms),
            "think_stripped_calls": self.think_stripped_calls,
            "llm_errors": list(self.errors),
        }

    def close(self) -> None:
        self._inner.close()

    def __enter__(self) -> MetricsRecordingLLMClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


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


def _aggregate_live_summary(
    results: Sequence[ScenarioResult],
    *,
    live_config: LiveBenchConfig,
    available_models: Sequence[str],
) -> dict[str, Any]:
    all_latencies: list[float] = []
    phase_retries_total: Counter[str] = Counter()
    tier2_errors_total: list[dict[str, Any]] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_llm_calls = 0

    for res in results:
        llm_m = res.metrics.get("llm")
        if isinstance(llm_m, dict):
            lats = llm_m.get("latencies_ms")
            if isinstance(lats, list):
                all_latencies.extend(float(x) for x in lats)
            total_prompt_tokens += int(llm_m.get("prompt_tokens", 0))
            total_completion_tokens += int(llm_m.get("completion_tokens", 0))
            total_llm_calls += int(llm_m.get("llm_calls", 0))
        pr = res.metrics.get("phase_retries")
        if isinstance(pr, dict):
            for k, v in pr.items():
                phase_retries_total[str(k)] += int(v)
        t2 = res.metrics.get("tier2_errors")
        if isinstance(t2, list) and t2:
            for item in t2:
                tier2_errors_total.append({"scenario_id": res.scenario_id, **item})

    avg_ms = round(sum(all_latencies) / len(all_latencies), 2) if all_latencies else 0.0
    peak_ms = round(max(all_latencies), 2) if all_latencies else 0.0
    return {
        "solver_base_url": live_config.solver_llm.base_url,
        "solver_model": live_config.solver_llm.model,
        "archivist_base_url": live_config.archivist_llm.base_url,
        "archivist_model": live_config.archivist_llm.model,
        "structured_mode": live_config.archivist_llm.structured_mode,
        "available_models": list(available_models),
        "total_llm_calls": total_llm_calls,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "avg_llm_latency_ms": avg_ms,
        "peak_llm_latency_ms": peak_ms,
        "phase_retries_total": dict(phase_retries_total),
        "tier2_errors_count": len(tier2_errors_total),
        "tier2_errors": tier2_errors_total,
    }


def run_bench(
    *,
    mode: BenchMode = "deterministic",
    scenarios: Sequence[str] | None = None,
    work_dir: Path | str | None = None,
    live_config: LiveBenchConfig | None = None,
) -> BenchReport:
    """Run selected (or all registered) acceptance scenarios and return a BenchReport."""
    from ai_memory.bench.scenarios import SCENARIOS

    if mode not in ("deterministic", "live"):
        raise ValueError(f"Unsupported bench mode: {mode!r}")

    selected_ids = list(scenarios) if scenarios is not None else sorted(SCENARIOS.keys())
    unknown = [sid for sid in selected_ids if sid not in SCENARIOS]
    if unknown:
        raise ValueError(
            f"Unknown scenario id(s): {unknown}; registered: {sorted(SCENARIOS.keys())}"
        )

    effective_live: LiveBenchConfig | None = None
    available_models: list[str] = []
    if mode == "live":
        effective_live = live_config or LiveBenchConfig.from_endpoint()
        if effective_live.verify_models_endpoint:
            # Verify server reachability & exact loaded model IDs via GET /v1/models
            checked_endpoints: dict[tuple[str, str], list[str]] = {}
            for role_name, prof in (
                ("solver_llm", effective_live.solver_llm),
                ("archivist_llm", effective_live.archivist_llm),
            ):
                ep = prof.base_url.rstrip("/")
                cache_key = (ep, prof.api_key)
                if cache_key not in checked_endpoints:
                    with OpenAICompatClient(prof) as probe:
                        checked_endpoints[cache_key] = probe.list_models()
                models = checked_endpoints[cache_key]
                if models and prof.model not in models:
                    raise LLMTransportError(
                        f"Configured {role_name}.model={prof.model!r} not found at "
                        f"{ep}/models; available: {models}"
                    )
            available_models = sorted(
                {m for mlist in checked_endpoints.values() for m in mlist}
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
                if mode == "deterministic":
                    checks, metrics = spec.run_deterministic(scenario_dir)
                else:
                    assert effective_live is not None
                    if spec.run_live is None:
                        raise NotImplementedError(
                            f"Scenario {sid} does not implement live mode"
                        )
                    checks, metrics = spec.run_live(scenario_dir, effective_live)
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
    summary = (
        _aggregate_live_summary(
            results, live_config=effective_live, available_models=available_models
        )
        if mode == "live" and effective_live is not None
        else {}
    )
    return BenchReport(
        mode=mode,
        passed_count=passed_count,
        failed_count=failed_count,
        total_count=len(results),
        duration_ms=total_ms,
        results=tuple(results),
        summary=summary,
    )
