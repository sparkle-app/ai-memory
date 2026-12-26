"""LLM adapter, strict JSON schemas, and prompt templates for ai-memory."""

from ai_memory.llm.client import OpenAICompatClient, strip_think_blocks
from ai_memory.llm.prompts import (
    EXPAND_NODE_TOOL,
    build_dynamic_user_message,
    build_phase0_messages,
    build_phase1_messages,
    build_phase2_messages,
    build_phase3_messages,
    build_retry_feedback_message,
    build_solver_system_prompt,
    estimate_tokens,
    render_l0_pinned_block,
)
from ai_memory.llm.schemas import (
    ALL_SLEEP_SCHEMAS,
    SLEEP_PHASE0_SCHEMA,
    SLEEP_PHASE0_SCHEMA_NAME,
    SLEEP_PHASE1_SCHEMA,
    SLEEP_PHASE1_SCHEMA_NAME,
    SLEEP_PHASE2_SCHEMA,
    SLEEP_PHASE2_SCHEMA_NAME,
    SLEEP_PHASE3_SCHEMA,
    SLEEP_PHASE3_SCHEMA_NAME,
    verify_strict_schema_invariants,
)

__all__ = [
    "ALL_SLEEP_SCHEMAS",
    "EXPAND_NODE_TOOL",
    "OpenAICompatClient",
    "SLEEP_PHASE0_SCHEMA",
    "SLEEP_PHASE0_SCHEMA_NAME",
    "SLEEP_PHASE1_SCHEMA",
    "SLEEP_PHASE1_SCHEMA_NAME",
    "SLEEP_PHASE2_SCHEMA",
    "SLEEP_PHASE2_SCHEMA_NAME",
    "SLEEP_PHASE3_SCHEMA",
    "SLEEP_PHASE3_SCHEMA_NAME",
    "build_dynamic_user_message",
    "build_phase0_messages",
    "build_phase1_messages",
    "build_phase2_messages",
    "build_phase3_messages",
    "build_retry_feedback_message",
    "build_solver_system_prompt",
    "estimate_tokens",
    "render_l0_pinned_block",
    "strip_think_blocks",
    "verify_strict_schema_invariants",
]
