"""Stage 3 gate tests for OpenAICompatClient (httpx encapsulation, think stripping, schemas, errors)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from ai_memory.config import LLMProfileConfig
from ai_memory.errors import (
    LLMError,
    LLMStructuredOutputError,
    LLMTimeoutError,
    LLMTransportError,
)
from ai_memory.llm.client import OpenAICompatClient, strip_think_blocks
from ai_memory.llm.prompts import EXPAND_NODE_TOOL


def test_strip_think_blocks_paired_multiple_and_unclosed() -> None:
    cleaned, stripped = strip_think_blocks(
        "<think>step 1\nstep 2</think>Hello <THINK>side</THINK>world!"
    )
    assert cleaned == "Hello world!"
    assert stripped is True

    cleaned2, stripped2 = strip_think_blocks("Answer before.<think>truncated thought")
    assert cleaned2 == "Answer before."
    assert stripped2 is True

    cleaned3, stripped3 = strip_think_blocks("Plain answer")
    assert cleaned3 == "Plain answer"
    assert stripped3 is False

    # MINOR-3 regression: hyphenated tags like <think-mode> or <think-time> must NOT be stripped!
    cleaned4, stripped4 = strip_think_blocks("Use <think-mode>enabled</think-mode> and <think-time>5s")
    assert cleaned4 == "Use <think-mode>enabled</think-mode> and <think-time>5s"
    assert stripped4 is False

    # Attributes on real <think ...> tag still get stripped
    cleaned5, stripped5 = strip_think_blocks('<think lang="ru">internal</think>Visible')
    assert cleaned5 == "Visible"
    assert stripped5 is True


def test_chat_with_tools_payload_separation_think_and_reasoning_content() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/v1/chat/completions")
        assert request.headers["authorization"] == "Bearer secret-token-xyz"
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "<think>hidden chain</think>  Final answer! ",
                            "reasoning_content": "must never appear in content",
                            "tool_calls": [
                                {
                                    "id": "tc_1",
                                    "type": "function",
                                    "function": {
                                        "name": "expand_node",
                                        "arguments": '{"node_id": "n_1"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            },
        )

    profile = LLMProfileConfig(
        base_url="http://127.0.0.1:1234/v1",
        model="qwen4-35b-a3b",
        api_key="secret-token-xyz",
        temperature=0.2,
        max_tokens=512,
        reasoning_effort="medium",
    )
    with OpenAICompatClient(profile, transport=httpx.MockTransport(handler)) as client:
        resp = client.chat_with_tools(
            messages=[{"role": "user", "content": "hi"}],
            tools=[EXPAND_NODE_TOOL],
        )

    assert len(captured) == 1
    assert "tools" in captured[0]
    assert captured[0]["tool_choice"] == "auto"
    assert "response_format" not in captured[0]
    assert captured[0]["reasoning_effort"] == "medium"
    assert captured[0]["max_tokens"] == 512

    assert resp.content == "Final answer!"
    assert resp.think_stripped is True
    assert "must never appear" not in resp.content
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].call_id == "tc_1"
    assert resp.tool_calls[0].name == "expand_node"
    assert resp.tool_calls[0].arguments_json == '{"node_id": "n_1"}'
    assert resp.usage == {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}


def test_chat_structured_json_schema_vs_json_object_fallback() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        if body["response_format"]["type"] == "json_schema":
            content = '<think>check</think>{"ok": true, "items": [1, 2]}'
        else:
            content = '<think>fallback</think>```json\n{"ok": true, "mode": "fallback"}\n```'
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            },
        )

    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    p_schema = LLMProfileConfig(structured_mode="json_schema")
    p_fallback = LLMProfileConfig(structured_mode="json_object_fallback")

    with OpenAICompatClient(p_schema, transport=httpx.MockTransport(handler)) as c1:
        r1 = c1.chat_structured([{"role": "user", "content": "x"}], "test_v1", schema)
    with OpenAICompatClient(p_fallback, transport=httpx.MockTransport(handler)) as c2:
        r2 = c2.chat_structured([{"role": "user", "content": "x"}], "test_v1", schema)

    assert "tools" not in captured[0]
    assert captured[0]["response_format"]["type"] == "json_schema"
    assert captured[0]["response_format"]["json_schema"]["strict"] is True
    assert captured[0]["response_format"]["json_schema"]["name"] == "test_v1"
    assert r1.data == {"ok": True, "items": [1, 2]}
    assert r1.think_stripped is True

    assert "tools" not in captured[1]
    assert captured[1]["response_format"] == {"type": "json_object"}
    assert r2.data == {"ok": True, "mode": "fallback"}
    assert r2.think_stripped is True


def test_error_mapping_hides_httpx_and_never_leaks_api_key() -> None:
    secret = "sk-super-secret-do-not-leak"
    profile = LLMProfileConfig(api_key=secret, connect_timeout_sec=1.0, read_timeout_sec=2.0)

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out", request=request)

    with OpenAICompatClient(profile, transport=httpx.MockTransport(timeout_handler)) as c_to:
        with pytest.raises(LLMTimeoutError) as exc_info:
            c_to.chat_with_tools([{"role": "user", "content": "hi"}])
        assert not isinstance(exc_info.value, httpx.HTTPError)
        assert exc_info.value.__cause__ is None
        assert secret not in str(exc_info.value)

    def status_500_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal lm studio error")

    with OpenAICompatClient(profile, transport=httpx.MockTransport(status_500_handler)) as c_500:
        with pytest.raises(LLMTransportError, match="HTTP 500") as exc_500:
            c_500.chat_with_tools([{"role": "user", "content": "hi"}])
        assert secret not in str(exc_500.value)

    def bad_json_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "not json at all"}}]},
        )

    with OpenAICompatClient(profile, transport=httpx.MockTransport(bad_json_handler)) as c_bad:
        with pytest.raises(LLMStructuredOutputError):
            c_bad.chat_structured([{"role": "user", "content": "hi"}], "s", {})

    def list_json_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "[1, 2, 3]"}}]},
        )

    with OpenAICompatClient(profile, transport=httpx.MockTransport(list_json_handler)) as c_list:
        with pytest.raises(LLMStructuredOutputError, match="JSON object"):
            c_list.chat_structured([{"role": "user", "content": "hi"}], "s", {})

    # Closed client raises LLMTransportError cleanly (never httpx.RuntimeError)
    c_closed = OpenAICompatClient(profile, transport=httpx.MockTransport(status_500_handler))
    c_closed.close()
    with pytest.raises(LLMError, match="already closed"):
        c_closed.chat_with_tools([{"role": "user", "content": "hi"}])


def test_list_models_and_lmstudio_json_object_to_text_fallback() -> None:
    """list_models queries GET /v1/models; json_object_fallback degrades cleanly to 'text'
    when a server (e.g. LM Studio) returns HTTP 400 rejecting response_format.type='json_object'.
    """
    seen_rf: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "qwen/qwen4-35b-a3b"}]},
            )
        body = json.loads(request.content.decode("utf-8"))
        rf = body.get("response_format")
        seen_rf.append(rf)
        if rf == {"type": "json_object"}:
            return httpx.Response(
                400,
                json={"error": "'response_format.type' must be 'json_schema' or 'text'"},
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '```json\n{"turns": []}\n```',
                        }
                    }
                ]
            },
        )

    profile = LLMProfileConfig(
        base_url="http://127.0.0.1:1235/v1",
        model="qwen/qwen4-35b-a3b",
        structured_mode="json_object_fallback",
    )
    with OpenAICompatClient(profile, transport=httpx.MockTransport(handler)) as client:
        assert client.list_models() == ["qwen/qwen4-35b-a3b"]
        r1 = client.chat_structured([{"role": "user", "content": "go"}], "p0", {})
        r2 = client.chat_structured([{"role": "user", "content": "go2"}], "p0", {})

    assert r1.data == {"turns": []}
    assert r2.data == {"turns": []}
    # First call tried json_object -> HTTP 400 -> degraded to text; second call went straight to text!
    assert seen_rf == [{"type": "json_object"}, {"type": "text"}, {"type": "text"}]


def test_chat_structured_temperature_override_and_truncation_metadata() -> None:
    """Step 2: temperature override in chat_structured + finish_reason/is_truncated/is_empty metadata."""
    seen_temps: list[float] = []
    responses = [
        (
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"ok": true}'},
                    }
                ]
            },
        ),
        (
            200,
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": '{"items": ["unterminated'},
                    }
                ]
            },
        ),
        (
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "<think>loop</think>   "},
                    }
                ]
            },
        ),
        (
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "plain non json text"},
                    }
                ]
            },
        ),
    ]
    idx = {"i": 0}

    def handler(body: dict[str, Any], _headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
        seen_temps.append(body["temperature"])
        res = responses[idx["i"]]
        idx["i"] += 1
        return res

    profile = LLMProfileConfig(temperature=0.0)
    with OpenAICompatClient.from_mock_handler(profile, handler) as client:
        r_ok = client.chat_structured(
            [{"role": "user", "content": "go"}], "s", {}, temperature=0.25
        )
        assert r_ok.data == {"ok": True}
        assert r_ok.finish_reason == "stop"

        with pytest.raises(LLMStructuredOutputError) as exc_trunc:
            client.chat_structured([{"role": "user", "content": "go"}], "s", {})
        assert exc_trunc.value.finish_reason == "length"
        assert exc_trunc.value.is_truncated is True
        assert exc_trunc.value.is_empty is False

        with pytest.raises(LLMStructuredOutputError) as exc_empty:
            client.chat_structured([{"role": "user", "content": "go"}], "s", {}, temperature=0.45)
        assert exc_empty.value.is_empty is True

        with pytest.raises(LLMStructuredOutputError) as exc_bad:
            client.chat_structured([{"role": "user", "content": "go"}], "s", {})
        assert exc_bad.value.is_truncated is False
        assert exc_bad.value.is_empty is False

        with pytest.raises(ValueError):
            client.chat_structured([{"role": "user", "content": "go"}], "s", {}, temperature=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            client.chat_structured([{"role": "user", "content": "go"}], "s", {}, temperature=3.0)

    assert seen_temps == [0.25, 0.0, 0.45, 0.0]

