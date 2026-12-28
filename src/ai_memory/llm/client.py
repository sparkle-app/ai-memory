"""OpenAI-compatible LLM adapter encapsulating a persistent httpx.Client.

Implements docs/ARCHITECTURE.md §0.3 п. 2, §1.2, and §1.6:
- Strictly encapsulates `httpx`: no httpx types or exceptions ever escape this module.
- Reuses a single persistent `httpx.Client` with explicit `close()` and context manager.
- Separate connect and read timeouts tailored for thinking models (e.g. Qwen4-35B-A3B).
- Physically separates `chat_with_tools` (never sends `response_format`) and
  `chat_structured` (never sends `tools`), supporting both `json_schema` (strict: true)
  and `json_object_fallback`.
- Strips `<think>...</think>` blocks and ignores `reasoning_content` / `reasoning`.
- Never logs or leaks `api_key`.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from typing import Any

import httpx

from ai_memory.config import LLMProfileConfig
from ai_memory.core.models import ChatTurnResponse, StructuredResponse, ToolCall
from ai_memory.errors import (
    LLMStructuredOutputError,
    LLMTimeoutError,
    LLMTransportError,
)

_THINK_PAIRED_RE = re.compile(r"<think(?:\s[^>]*)?>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_UNCLOSED_RE = re.compile(r"<think(?:\s[^>]*)?>.*\Z", re.IGNORECASE | re.DOTALL)
_JSON_FENCE_RE = re.compile(
    r"```(?:json)?\s*\n?(.*?)\n?\s*```",
    re.IGNORECASE | re.DOTALL,
)


def strip_think_blocks(text: str) -> tuple[str, bool]:
    """Strip `<think>...</think>` (and any trailing unclosed `<think>...`) blocks.

    Returns `(cleaned_text, think_stripped)`.
    """
    if not text:
        return "", False
    stripped = False
    after_paired, count_paired = _THINK_PAIRED_RE.subn("", text)
    if count_paired > 0:
        stripped = True
    after_unclosed, count_unclosed = _THINK_UNCLOSED_RE.subn("", after_paired)
    if count_unclosed > 0:
        stripped = True
    return after_unclosed.strip(), stripped


def _extract_text_content(raw_content: Any) -> str:
    """Extract plain text from OpenAI message.content (str, None, or content-parts list)."""
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in {"text", "output_text"}:
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "".join(parts)
    return str(raw_content)


def _extract_usage(raw_usage: Any) -> dict[str, int]:
    if not isinstance(raw_usage, dict):
        return {}
    out: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        val = raw_usage.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            out[key] = val
    return out


def _looks_like_truncated_json(
    candidate: str,
    exc: json.JSONDecodeError,
    finish_reason: str | None,
) -> bool:
    if finish_reason == "length":
        return True
    msg_low = exc.msg.lower()
    if "unterminated string" in msg_low:
        return True
    if exc.pos >= max(0, len(candidate) - 2):
        return True
    stripped = candidate.lstrip()
    if stripped.startswith(("{", "[")):
        # Rough unclosed-delimiter heuristic (outside obvious balanced objects)
        if candidate.count("{") > candidate.count("}") or candidate.count("[") > candidate.count("]"):
            return True
    return False


def _parse_json_object(
    cleaned_text: str,
    *,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """Parse a JSON object from cleaned model text (handling markdown code fences)."""
    candidate = cleaned_text.strip()
    if not candidate:
        raise LLMStructuredOutputError(
            "LLM returned empty content for structured output",
            finish_reason=finish_reason,
            is_truncated=(finish_reason == "length"),
            is_empty=True,
        )

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as first_exc:
        # Fallback for json_object_fallback / smaller models wrapping JSON in ```json ... ```
        fence_match = _JSON_FENCE_RE.search(candidate)
        if fence_match is None:
            raise LLMStructuredOutputError(
                f"LLM structured output is not valid JSON: {first_exc.msg}",
                finish_reason=finish_reason,
                is_truncated=_looks_like_truncated_json(candidate, first_exc, finish_reason),
                is_empty=False,
                raw_excerpt=candidate[:300],
            ) from first_exc
        inner = fence_match.group(1).strip()
        try:
            parsed = json.loads(inner)
        except json.JSONDecodeError as second_exc:
            raise LLMStructuredOutputError(
                f"LLM fenced structured output is not valid JSON: {second_exc.msg}",
                finish_reason=finish_reason,
                is_truncated=_looks_like_truncated_json(inner, second_exc, finish_reason),
                is_empty=False,
                raw_excerpt=inner[:300],
            ) from second_exc

    if not isinstance(parsed, dict):
        raise LLMStructuredOutputError(
            f"LLM structured output must be a JSON object, got {type(parsed).__name__}",
            finish_reason=finish_reason,
            is_truncated=(finish_reason == "length"),
            is_empty=False,
            raw_excerpt=candidate[:300],
        )
    return parsed


class OpenAICompatClient:
    """Persistent httpx-based adapter for local LM Studio / OpenAI-compatible endpoints."""

    def __init__(
        self,
        profile: LLMProfileConfig,
        *,
        transport: Any | None = None,
    ) -> None:
        self._profile = profile
        self._base_url = profile.base_url.rstrip("/")
        self._endpoint = f"{self._base_url}/chat/completions"
        self._models_endpoint = f"{self._base_url}/models"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if profile.api_key:
            headers["Authorization"] = f"Bearer {profile.api_key}"
        timeout = httpx.Timeout(
            connect=profile.connect_timeout_sec,
            read=profile.read_timeout_sec,
            write=profile.connect_timeout_sec,
            pool=profile.connect_timeout_sec,
        )
        client_kwargs: dict[str, Any] = {
            "headers": headers,
            "timeout": timeout,
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        self._client = httpx.Client(**client_kwargs)
        self._closed = False
        self._fallback_rf_type: str = "json_object"

    @property
    def profile(self) -> LLMProfileConfig:
        return self._profile

    @classmethod
    def from_mock_handler(
        cls,
        profile: LLMProfileConfig,
        handler: Callable[[dict[str, Any], dict[str, str]], tuple[int, dict[str, Any] | str]],
    ) -> OpenAICompatClient:
        """Create an OpenAICompatClient backed by httpx.MockTransport without leaking httpx."""

        def _transport_handler(request: httpx.Request) -> httpx.Response:
            body_bytes = request.content
            parsed_body = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
            headers_dict = {k.lower(): v for k, v in request.headers.items()}
            status_code, resp_payload = handler(parsed_body, headers_dict)
            if isinstance(resp_payload, dict):
                return httpx.Response(status_code=status_code, json=resp_payload)
            return httpx.Response(status_code=status_code, text=str(resp_payload))

        return cls(profile, transport=httpx.MockTransport(_transport_handler))

    def __enter__(self) -> OpenAICompatClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._client.close()

    def list_models(self) -> list[str]:
        """Query `GET /v1/models` and return available model IDs without leaking httpx."""
        if self._closed:
            raise LLMTransportError("OpenAICompatClient is already closed")
        try:
            response = self._client.get(self._models_endpoint)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"LLM models request timed out ({self._models_endpoint}): {type(exc).__name__}"
            ) from None
        except httpx.HTTPError as exc:
            raise LLMTransportError(
                f"LLM transport error ({self._models_endpoint}): {type(exc).__name__}: {exc}"
            ) from None

        if response.status_code < 200 or response.status_code >= 300:
            body_excerpt = (response.text or "").strip()[:400]
            raise LLMTransportError(
                f"LLM models API returned HTTP {response.status_code}: {body_excerpt}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMTransportError(
                f"LLM models API returned invalid JSON: {exc}"
            ) from None
        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            raise LLMTransportError("LLM models API response missing 'data' list")
        ids: list[str] = []
        for item in data["data"]:
            if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip():
                ids.append(item["id"].strip())
        return ids

    def _base_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._profile.model,
            "messages": messages,
            "temperature": self._profile.temperature,
        }
        if self._profile.max_tokens is not None:
            payload["max_tokens"] = self._profile.max_tokens
        if self._profile.reasoning_effort is not None:
            payload["reasoning_effort"] = self._profile.reasoning_effort
        return payload

    def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._closed:
            raise LLMTransportError("OpenAICompatClient is already closed")
        try:
            response = self._client.post(self._endpoint, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"LLM request timed out ({self._endpoint}): {type(exc).__name__}"
            ) from None
        except httpx.HTTPError as exc:
            raise LLMTransportError(
                f"LLM transport error ({self._endpoint}): {type(exc).__name__}: {exc}"
            ) from None

        if response.status_code < 200 or response.status_code >= 300:
            body_excerpt = (response.text or "").strip()[:400]
            raise LLMTransportError(
                f"LLM API returned HTTP {response.status_code}: {body_excerpt}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMTransportError(
                f"LLM API returned invalid JSON envelope: {exc}"
            ) from None

        if not isinstance(data, dict):
            raise LLMTransportError(
                f"LLM API JSON envelope must be an object, got {type(data).__name__}"
            )
        return data

    @staticmethod
    def _extract_first_choice(envelope: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        choices = envelope.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMTransportError("LLM API response missing non-empty 'choices' array")
        first = choices[0]
        if not isinstance(first, dict):
            raise LLMTransportError("LLM API choices[0] must be an object")
        msg = first.get("message")
        if not isinstance(msg, dict):
            raise LLMTransportError("LLM API choices[0].message must be an object")
        raw_fr = first.get("finish_reason")
        finish_reason = raw_fr.strip() if isinstance(raw_fr, str) and raw_fr.strip() else None
        return msg, finish_reason

    @staticmethod
    def _extract_first_message(envelope: dict[str, Any]) -> dict[str, Any]:
        msg, _fr = OpenAICompatClient._extract_first_choice(envelope)
        return msg

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ChatTurnResponse:
        """Online Solver call: supports `tools`, NEVER sets `response_format`."""
        payload = self._base_payload(messages)
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        envelope = self._post_json(payload)
        msg = self._extract_first_message(envelope)

        # Intentionally ignore reasoning_content / reasoning fields from thinking models
        raw_content = _extract_text_content(msg.get("content"))
        cleaned_content, think_stripped = strip_think_blocks(raw_content)

        parsed_tool_calls: list[ToolCall] = []
        raw_tcs = msg.get("tool_calls")
        if isinstance(raw_tcs, list):
            for idx, tc in enumerate(raw_tcs):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    continue
                name = fn.get("name")
                if not isinstance(name, str) or not name.strip():
                    continue
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    args_json = raw_args
                elif isinstance(raw_args, dict):
                    args_json = json.dumps(raw_args, ensure_ascii=False)
                else:
                    args_json = "{}"
                raw_id = tc.get("id")
                call_id = (
                    raw_id
                    if isinstance(raw_id, str) and raw_id.strip()
                    else f"call_{idx}"
                )
                parsed_tool_calls.append(
                    ToolCall(
                        call_id=call_id,
                        name=name.strip(),
                        arguments_json=args_json,
                    )
                )

        return ChatTurnResponse(
            content=cleaned_content,
            tool_calls=tuple(parsed_tool_calls),
            think_stripped=think_stripped,
            usage=_extract_usage(envelope.get("usage")),
        )

    def chat_structured(
        self,
        messages: list[dict[str, Any]],
        schema_name: str,
        json_schema: dict[str, Any],
        *,
        temperature: float | None = None,
    ) -> StructuredResponse:
        """Offline Archivist call: sets `response_format`, NEVER sets `tools`."""
        if not isinstance(schema_name, str) or not schema_name.strip():
            raise ValueError("schema_name must be a non-empty string")
        payload = self._base_payload(messages)
        if temperature is not None:
            if (
                isinstance(temperature, bool)
                or not isinstance(temperature, (int, float))
                or not math.isfinite(float(temperature))
                or float(temperature) < 0.0
                or float(temperature) > 2.0
            ):
                raise ValueError(
                    f"temperature override must be a finite number in [0.0, 2.0], got {temperature!r}"
                )
            payload["temperature"] = float(temperature)

        if self._profile.structured_mode == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": json_schema,
                },
            }
            envelope = self._post_json(payload)
        else:
            payload["response_format"] = {"type": self._fallback_rf_type}
            try:
                envelope = self._post_json(payload)
            except LLMTransportError as exc:
                msg_low = str(exc).lower()
                if (
                    self._fallback_rf_type == "json_object"
                    and "http 400" in msg_low
                    and ("response_format" in msg_low or "json_object" in msg_low)
                ):
                    # Servers like LM Studio only accept 'json_schema' or 'text' in response_format.
                    self._fallback_rf_type = "text"
                    payload["response_format"] = {"type": "text"}
                    envelope = self._post_json(payload)
                else:
                    raise

        msg, finish_reason = self._extract_first_choice(envelope)

        raw_content = _extract_text_content(msg.get("content"))
        cleaned_content, think_stripped = strip_think_blocks(raw_content)
        parsed_data = _parse_json_object(cleaned_content, finish_reason=finish_reason)

        return StructuredResponse(
            data=parsed_data,
            raw_text=cleaned_content,
            think_stripped=think_stripped,
            usage=_extract_usage(envelope.get("usage")),
            finish_reason=finish_reason,
        )
