"""Prompt templates for online Solver (§4.5) and offline Archivist Sleep Phases 0-3 (§6.2-6.3)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from ai_memory.config import CompressionConfig
from ai_memory.core.models import Conflict, Event, Node, ValidationErrorDetail, estimate_tokens
from ai_memory.llm.schemas import (
    SLEEP_PHASE0_SCHEMA,
    SLEEP_PHASE1_SCHEMA,
    SLEEP_PHASE2_SCHEMA,
    SLEEP_PHASE3_SCHEMA,
)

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


# ----------------------------------------------------------------------
# Offline Archivist Sleep Prompts (Phases 0-3, docs/ARCHITECTURE.md §6.2-6.3)
# ----------------------------------------------------------------------


def _append_fallback_schema(system_prompt: str, schema: dict[str, Any], include_schema: bool) -> str:
    if not include_schema:
        return system_prompt
    schema_str = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    return (
        f"{system_prompt}\n\n"
        "ВАЖНО (режим json_object_fallback): верни СТРОГО один валидный JSON-объект, "
        f"точно соответствующий следующей JSON Schema:\n{schema_str}"
    )


def build_retry_feedback_message(
    errors: Sequence[ValidationErrorDetail],
    *,
    targeted_excerpt_json: str | None = None,
) -> dict[str, Any]:
    """Format structured Tier-2 REJECT_RETRY errors for Archivist self-correction (§6.2)."""
    lines = [
        "Предыдущий JSON отклонён детерминированным валидатором Tier-2. "
        "Исправь ВСЕ перечисленные ошибки и верни полный исправленный JSON-объект:"
    ]
    for err in errors:
        lines.append(
            f"- [{err.op_type}#{err.op_index}] field={err.field!r} "
            f"code={err.error_code}: {err.hint}"
        )
    if targeted_excerpt_json:
        lines.append("")
        lines.append("Проблемные фрагменты предыдущего ответа (для точечного исправления):")
        lines.append(targeted_excerpt_json)
    return {"role": "user", "content": "\n".join(lines)}


def build_overflow_retry_message(
    *,
    shrunk_pre_retrieval: bool = False,
) -> dict[str, Any]:
    """Concise recovery instruction after truncated/empty output without appending broken JSON."""
    if shrunk_pre_retrieval:
        text = (
            "Предыдущий ответ был обрезан по лимиту длины или оказался пустым; "
            "контекст pre-retrieval сокращён. Верни лаконичный, синтаксически полный "
            "JSON-объект строго по схеме без повторений и лишних рассуждений."
        )
    else:
        text = (
            "Предыдущий ответ был обрезан по лимиту длины или оказался пустым. "
            "Верни лаконичный, синтаксически полный JSON-объект строго по схеме "
            "без повторений и лишних рассуждений."
        )
    return {"role": "user", "content": text}


def build_phase0_messages(
    *,
    turn_items: Sequence[Mapping[str, Any]],
    include_schema_in_prompt: bool = False,
) -> list[dict[str, Any]]:
    """Build Phase 0 (RecordUsed) messages for evaluating shown_n1_n2_ids."""
    sys_text = (
        "Ты — Архивариус памяти (Phase 0: RecordUsed).\n"
        "Задача: для каждого хода диалога определить, какие именно узлы из показанного "
        "списка кандидатов (shown_n1_n2_ids) РЕАЛЬНО повлияли на ответ ассистента.\n"
        "Жёсткие правила:\n"
        "1. Разрешено возвращать ТОЛЬКО node_id из белого списка кандидатов конкретного хода.\n"
        "2. Не выдумывай ID и не включай узлы, которые просто лежали в контексте без использования.\n"
        "3. Если ни один узел не был использован в ответе, верни пустой массив used_node_ids: []."
    )
    sys_text = _append_fallback_schema(sys_text, SLEEP_PHASE0_SCHEMA, include_schema_in_prompt)

    blocks: list[str] = []
    for item in turn_items:
        asst_id = item["assistant_event_id"]
        user_txt = item.get("user_content", "")
        asst_txt = item.get("assistant_content", "")
        candidates = item.get("candidates", [])
        lines = [
            f"=== Ход (assistant_event_id={asst_id}) ===",
            f"Пользователь: {user_txt}",
            f"Ассистент: {asst_txt}",
            "Кандидаты shown_n1_n2_ids (белый список):",
        ]
        for c in candidates:
            lines.append(f"  - {c['node_id']} | {c['title']}: {c['n2_summary']}")
        blocks.append("\n".join(lines))

    return [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": "\n\n".join(blocks)},
    ]


def _format_phase1_l1_node_n1(
    n: Node, triggers_by_node: Mapping[str, Sequence[str]]
) -> str:
    trigs = ", ".join(triggers_by_node.get(n.node_id, ()))
    rat_part = f" | rationale={n.rationale}" if n.rationale else ""
    return (
        f"- {n.node_id} [{n.trust_tier} | {n.node_type} | l0={n.l0_status} | "
        f"ep={n.epistemic_status} | cluster={n.cluster_id}] {n.title}\n"
        f"  n1_full: {n.n1_full}{rat_part}\n"
        f"  triggers: [{trigs}]"
    )


def _format_phase1_l1_node_n2(
    n: Node, triggers_by_node: Mapping[str, Sequence[str]]
) -> str:
    raw_trigs = list(triggers_by_node.get(n.node_id, ()))
    trigs = ", ".join(raw_trigs[:6])
    rat_part = (
        f" | rationale={n.rationale}"
        if (n.node_type == "rejected_option" and n.rationale)
        else ""
    )
    return (
        f"- {n.node_id} [{n.trust_tier} | {n.node_type} | l0={n.l0_status} | "
        f"ep={n.epistemic_status} | cluster={n.cluster_id}] {n.title}\n"
        f"  n2_summary: {n.n2_summary}{rat_part}\n"
        f"  triggers: [{trigs}]"
    )


def build_phase1_messages(
    *,
    batch_events: Sequence[Event],
    existing_l1_nodes: Sequence[Node],
    triggers_by_node: Mapping[str, Sequence[str]],
    l0_nodes: Sequence[Node],
    open_conflicts: Sequence[Conflict],
    include_schema_in_prompt: bool = False,
    pre_retrieval_max_tokens: int | None = None,
    pre_retrieval_n1_limit: int | None = None,
) -> list[dict[str, Any]]:
    """Build Phase 1 (Extract) messages with short-confirmation & Trust Ring rules (§6.2)."""
    sys_text = (
        "Ты — Архивариус графовой памяти (Phase 1: Extract).\n"
        "Задача: извлечь устойчивые факты, решения, предпочтения, отклонённые варианты "
        "(rejected_option), процедуры и связи из батча диалога в плоские массивы JSON.\n"
        "Жёсткие правила (нарушение вызовет REJECT_RETRY валидатора Tier-2):\n"
        "1. Пропускай пустую болтовню (chitchat вроде «привет»/«ок» без фактов) — возвращай пустые массивы.\n"
        "2. Доказательная база (sources) и Кольцо доверия (U > T > A):\n"
        "   - У КАЖДОГО элемента add_nodes и update_nodes массив sources ОБЯЗАН быть непустым "
        "(>= 1 запись {event_id, quote} с существующим event_id из батча; если подходящего события "
        "нет — НЕ создавай узел).\n"
        "   - Доверие операции вычисляется как min(tier(sources)) — НЕ смешивай события user и assistant, "
        "если хочешь зафиксировать решение уровня U!\n"
        "   - КРИТИЧЕСКОЕ ПРАВИЛО КОРОТКОГО ПОДТВЕРЖДЕНИЯ: когда пользователь коротко подтверждает "
        "предложение ассистента (например, «да, фиксируем» / «ок, делаем так»), в sources для "
        "U-решения указывай ТОЛЬКО event_id реплики role='user', а цитату quote бери ДОСЛОВНО "
        "из текста ЭТОЙ реплики пользователя (а не из предыдущего сообщения ассистента), и не "
        "дублируй это же решение отдельными A-узлами из предложения ассистента!\n"
        "   - Для всех U/T-операций quote обязана быть дословной подстрокой events.content "
        "указанного event_id (минимум 8 символов или полная короткая реплика).\n"
        "3. Новые узлы получают уникальные draft_id (например, d_1, d_2) без коллизии с existing node_id.\n"
        "   - Для каждого нового узла укажи содержательные triggers (вкл. доменные синонимы, "
        "аббревиатуры и кросс-алфавитные алиасы вроде «докр» ↔ «Docker»).\n"
        "   - В add_edges и propose_l0_candidates ссылайся ТОЛЬКО на существующие активные node_id "
        "из списка L1 либо на draft_id, реально объявленные в add_nodes этого же ответа.\n"
        "4. Замены, пересмотр и архивация:\n"
        "   - rejected_option ОБЯЗАН иметь непустое rationale (причину отказа). Пересмотр rejected_option "
        "делается строго через reconsider_rejected (не через supersede_nodes и не через archive_nodes).\n"
        "   - Каждый draft_id можно использовать НЕ БОЛЕЕ ОДНОГО раза суммарно во всех записях "
        "supersede_nodes и reconsider_rejected (для двух замен создавай два разных draft_id).\n"
        "   - НЕ добавляй в add_edges рёбра к узлам, переданным в supersede_nodes, reconsider_rejected "
        "или archive_nodes в этом же ответе: старый узел сразу становится неактивным, а ребро "
        "supersedes создаётся системой автоматически.\n"
        "5. В add_edges запрещён тип 'supersedes' — замены делай через supersede_nodes/reconsider_rejected.\n"
        "6. Узлы L0 (l0_status='pinned') защищены: не меняй их автоматически без явного основания; "
        "ты можешь лишь предлагать кандидатов в L0 через propose_l0_reason / propose_l0_candidates."
    )
    sys_text = _append_fallback_schema(sys_text, SLEEP_PHASE1_SCHEMA, include_schema_in_prompt)

    sections: list[str] = []

    if l0_nodes:
        l0_lines = ["=== Закреплённые узлы L0 (l0_status=pinned) ==="]
        for n in sorted(l0_nodes, key=lambda x: x.node_id):
            l0_lines.append(f"- {n.node_id} [{n.trust_tier} | {n.node_type}] {n.title}: {n.n2_summary}")
        sections.append("\n".join(l0_lines))

    if existing_l1_nodes:
        header = "=== Релевантные активные узлы L1 (pre-retrieval) ==="
        if pre_retrieval_max_tokens is None and pre_retrieval_n1_limit is None:
            l1_lines = [header]
            for n in existing_l1_nodes:
                l1_lines.append(_format_phase1_l1_node_n1(n, triggers_by_node))
            sections.append("\n".join(l1_lines))
        else:
            n1_cap = (
                len(existing_l1_nodes)
                if pre_retrieval_n1_limit is None
                else max(0, int(pre_retrieval_n1_limit))
            )
            max_tok = (
                None
                if pre_retrieval_max_tokens is None
                else max(64, int(pre_retrieval_max_tokens))
            )
            l1_lines = [header]
            rendered_count = 0
            for idx, n in enumerate(existing_l1_nodes):
                prefer_n1 = idx < n1_cap
                entry = (
                    _format_phase1_l1_node_n1(n, triggers_by_node)
                    if prefer_n1
                    else _format_phase1_l1_node_n2(n, triggers_by_node)
                )
                if max_tok is not None:
                    trial = "\n".join([*l1_lines, entry])
                    if estimate_tokens(trial) > max_tok:
                        if prefer_n1:
                            # Downgrade oversized N1 card to compact N2 before dropping
                            n2_entry = _format_phase1_l1_node_n2(n, triggers_by_node)
                            trial_n2 = "\n".join([*l1_lines, n2_entry])
                            if estimate_tokens(trial_n2) <= max_tok:
                                entry = n2_entry
                            else:
                                break
                        else:
                            break
                l1_lines.append(entry)
                rendered_count += 1
            omitted = len(existing_l1_nodes) - rendered_count
            if omitted > 0:
                note = f"... (+{omitted} узлов опущено по лимиту бюджета pre-retrieval)"
                if max_tok is None or estimate_tokens("\n".join([*l1_lines, note])) <= max_tok:
                    l1_lines.append(note)
            if rendered_count > 0:
                sections.append("\n".join(l1_lines))

    if open_conflicts:
        c_lines = ["=== Открытые конфликты ==="]
        for c in open_conflicts:
            c_lines.append(
                f"- {c.conflict_id} ({c.conflict_type}): node_a={c.node_a_id}, "
                f"node_b={c.node_b_id}: {c.description}"
            )
        sections.append("\n".join(c_lines))

    ev_lines = ["=== События батча L2 (формат [event_id | role | trust_tier]) ==="]
    for ev in batch_events:
        tool_tag = f" tool={ev.tool_name}" if ev.tool_name else ""
        ev_lines.append(
            f"[{ev.id} | {ev.role} | {ev.trust_tier}{tool_tag}] {ev.content}"
        )
    sections.append("\n".join(ev_lines))

    return [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def build_phase2_messages(
    *,
    pair_cards: Sequence[Mapping[str, Any]],
    include_schema_in_prompt: bool = False,
) -> list[dict[str, Any]]:
    """Build Phase 2 (Resolve) messages with FULL bodies of both nodes in every pair (§5.4, §6.2)."""
    sys_text = (
        "Ты — Архивариус графовой памяти (Phase 2: Resolve / Дедупликация).\n"
        "Задача: проверить каждую пару кандидатов на дубликат по их ПОЛНЫМ текстам (n1_full) "
        "и разнести пары строго по трём массивам: merges, distinct_marks или keep_separate.\n"
        "Жёсткие правила (Tier-2):\n"
        "1. Допускается сливать ТОЛЬКО пары из переданного списка кандидатов.\n"
        "2. Старший ранг защиты ВСЕГДА должен быть keep_id (U > T > A; L0 pinned имеет ранг U).\n"
        "3. ЗАМОРОЗКА ТЕКСТОВ ПРИ ПОГЛОЩЕНИИ: если ранг keep_id СТРОГО выше ранга drop_id "
        "(U ← T/A или T ← A для обычных узлов), ВСЕ текстовые поля "
        "merged_title, merged_n1_full и merged_rationale ОБЯЗАНЫ быть null! "
        "(Не пытайся переписывать текст старшего узла.)\n"
        "4. При слиянии двух rejected_option (A+A или T+T) с различающимися rationale "
        "ОБЯЗАТЕЛЬНО заполни merged_rationale, объединив ОБЕ причины отказа!\n"
        "5. Если узлы точно про разное — добавь их в distinct_marks с понятным reason "
        "(чтобы больше не предлагались на слияние). Если просто не уверен — в keep_separate."
    )
    sys_text = _append_fallback_schema(sys_text, SLEEP_PHASE2_SCHEMA, include_schema_in_prompt)

    blocks: list[str] = []
    for idx, card in enumerate(pair_cards, start=1):
        a = card["node_a"]
        b = card["node_b"]
        blocks.append(
            f"=== Пара #{idx} (score={card['pair_score']:.2f}, "
            f"w_dup_a={card['w_dup_a']:.2f}, rare_triggers={card['matched_rare_triggers']}, "
            f"lemma_jaccard={card['lemma_jaccard_b']:.2f}) ===\n"
            f"  [A] {a['node_id']} | type={a['node_type']} | tier={a['trust_tier']} | "
            f"l0={a['l0_status']} | title={a['title']}\n"
            f"      n1_full: {a['n1_full']}\n"
            f"      rationale: {a['rationale']}\n"
            f"      triggers: {a['triggers']}\n"
            f"      edges: {a['edges']}\n"
            f"  [B] {b['node_id']} | type={b['node_type']} | tier={b['trust_tier']} | "
            f"l0={b['l0_status']} | title={b['title']}\n"
            f"      n1_full: {b['n1_full']}\n"
            f"      rationale: {b['rationale']}\n"
            f"      triggers: {b['triggers']}\n"
            f"      edges: {b['edges']}"
        )

    return [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": "\n\n".join(blocks)},
    ]


def build_phase3_messages(
    *,
    nodes_to_compress: Sequence[Mapping[str, Any]],
    compression_cfg: CompressionConfig,
    include_schema_in_prompt: bool = False,
) -> list[dict[str, Any]]:
    """Build Phase 3 (Star Compress: N1 -> {N2, [N3...], beacon}) messages (§0.1, §6.2)."""
    extra_hint = (
        f"Если beacon_from_level={compression_cfg.beacon_from_level} > 3, "
        f"заполни extra_levels для уровней 3..{compression_cfg.beacon_from_level - 1}; "
        "иначе верни extra_levels: []."
    )
    sys_text = (
        "Ты — Архивариус графовой памяти (Phase 3: Star Compress).\n"
        "Задача: выполнить ЗВЕЗДООБРАЗНОЕ сжатие напрямую от канонического N1 (n1_full) "
        "к производным уровням (n2_summary и beacon) для КАЖДОГО переданного узла.\n"
        "Жёсткие правила (Tier-2):\n"
        f"1. Профиль сжатия: {compression_cfg.preset} "
        f"(целевой лимит n2_summary <= {compression_cfg.n2_max_tokens} токенов, "
        f"beacon строго <= {compression_cfg.beacon_max_words} слов).\n"
        "2. Полнота (completeness): в compressed_nodes обязан присутствовать КАЖДЫЙ "
        "переданный node_id ровно 1 раз — без пропусков, дубликатов и лишних ID.\n"
        "3. Для узлов типа rejected_option текст n2_summary ОБЯЗАН ясно передавать "
        "суть причины отказа (rationale).\n"
        "4. ЗАПРЕЩЕНО возвращать поля n1_full, rationale, trust_tier, status или l0_status.\n"
        f"5. {extra_hint}"
    )
    sys_text = _append_fallback_schema(sys_text, SLEEP_PHASE3_SCHEMA, include_schema_in_prompt)

    lines: list[str] = ["=== Узлы для сжатия от канонического N1 ==="]
    for item in nodes_to_compress:
        rat = item.get("rationale")
        rat_line = f"\n  rationale: {rat}" if rat else ""
        lines.append(
            f"- node_id={item['node_id']} | type={item['node_type']} | title={item['title']}\n"
            f"  n1_full: {item['n1_full']}{rat_line}"
        )

    return [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": "\n".join(lines)},
    ]

