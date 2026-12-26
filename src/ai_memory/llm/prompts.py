"""Prompt templates, token estimation, and Solver tool definitions (§4.5).

Stage 3 covers the online Solver prompt, KV-cache-friendly L0 prefix rendering,
dynamic tail assembly, and the sole MVP online tool `expand_node`.
Archivist Sleep Phase 0-3 prompts will be appended in Stage 4.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ai_memory.core.models import Node, estimate_tokens

EXPAND_NODE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "expand_node",
        "description": (
            "Раскрыть узел памяти L1 до полного текста N1 и получить маяки его прямых "
            "активных соседей. Вызывай только для node_id из <recalled_memory> или из "
            "соседей предыдущего expand_node. Не вызывай для <recent_unconsolidated_events>."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "node_id": {
                    "type": "string",
                    "description": "Идентификатор узла памяти (например, n_a1b2c3d4e5f6).",
                }
            },
            "required": ["node_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}

DEFAULT_SOLVER_INSTRUCTIONS: str = (
    "Ты — точный и честный ИИ-ассистент с активной графовой памятью.\n"
    "Иерархия приоритетов контекста (строго соблюдать):\n"
    "1. Правила и факты из закреплённой памяти <l0_pinned_memory> и текущая реплика "
    "пользователя <user_message> ВСЕГДА старше справочных блоков <recalled_memory> и "
    "<recent_unconsolidated_events>.\n"
    "2. <recalled_memory> — справочные узлы из графа L1 с метками доверия: "
    "[U] (подтверждено пользователем), [T] (подтверждено инструментом), "
    "[A] (вывод ассистента). Узлы типа rejected_option содержат ранее отклонённые "
    "варианты и причину отказа (rationale) — не предлагай их повторно без явного "
    "пересмотра пользователем.\n"
    "3. Если среди маяков (Beacons) в <recalled_memory> есть потенциально нужный факт, "
    "вызови инструмент expand_node(node_id) для получения полного текста N1 и соседей.\n"
    "4. Блок <recent_unconsolidated_events> (если присутствует) содержит сырые "
    "неконсолидированные реплики до сна БЕЗ node_id — никогда не вызывай на них expand_node.\n"
    "Отвечай по существу на языке пользователя; если в памяти нет ответа, не выдумывай."
)


def render_l0_pinned_block(l0_nodes: Sequence[Node]) -> str:
    """Render ALL L0 pinned nodes strictly at full N1 (never degraded or dropped, §4.5).

    Sorted deterministically by `node_id` so the static system prefix remains
    byte-identical across turns (preserving LM Studio Prefix/KV-cache).
    """
    if not l0_nodes:
        return ""
    ordered = sorted(l0_nodes, key=lambda n: n.node_id)
    lines: list[str] = ["<l0_pinned_memory>"]
    for node in ordered:
        lines.append(
            f"- [{node.node_id} | {node.trust_tier} | {node.node_type}] {node.title}"
        )
        lines.append(f"  {node.n1_full}")
        if node.rationale and node.rationale.strip():
            lines.append(f"  Причина отказа (rationale): {node.rationale.strip()}")
    lines.append("</l0_pinned_memory>")
    return "\n".join(lines)


def build_solver_system_prompt(
    l0_nodes: Sequence[Node],
    *,
    base_instructions: str | None = None,
) -> tuple[str, int]:
    """Build static system prefix (instructions + full L0 N1) and return `(prompt, l0_tokens_used)`."""
    instructions = (
        base_instructions.strip()
        if base_instructions is not None and base_instructions.strip()
        else DEFAULT_SOLVER_INSTRUCTIONS
    )
    l0_block = render_l0_pinned_block(l0_nodes)
    l0_tokens_used = estimate_tokens(l0_block)
    if l0_block:
        return f"{instructions}\n\n{l0_block}", l0_tokens_used
    return instructions, 0


def build_dynamic_user_message(
    *,
    user_text: str,
    recalled_memory_xml: str | None = None,
    pending_events_xml: str | None = None,
) -> str:
    """Assemble the dynamic tail message sent to LM Studio (NEVER persisted to L2 events.content)."""
    sections: list[str] = []
    if recalled_memory_xml and recalled_memory_xml.strip():
        sections.append(recalled_memory_xml.strip())
    if pending_events_xml and pending_events_xml.strip():
        sections.append(pending_events_xml.strip())
    sections.append(f"<user_message>\n{user_text}\n</user_message>")
    return "\n\n".join(sections)
