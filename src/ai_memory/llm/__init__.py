"""LLM adapter and prompt templates for ai-memory."""

from ai_memory.llm.client import OpenAICompatClient, strip_think_blocks
from ai_memory.llm.prompts import (
    EXPAND_NODE_TOOL,
    build_dynamic_user_message,
    build_solver_system_prompt,
    estimate_tokens,
    render_l0_pinned_block,
)

__all__ = [
    "EXPAND_NODE_TOOL",
    "OpenAICompatClient",
    "build_dynamic_user_message",
    "build_solver_system_prompt",
    "estimate_tokens",
    "render_l0_pinned_block",
    "strip_think_blocks",
]
