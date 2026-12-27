"""Stage 4 integration tests for ImportPipeline (.md/Google Docs, simple_json, chatgpt_json)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_memory.config import MemoryConfig
from ai_memory.core.models import NodeCreateInput, NodeSourceInput, TriggerInput
from ai_memory.errors import ImportFormatError
from ai_memory.nlp.analyzer import RuEnTextAnalyzer
from ai_memory.pipelines.importer import ImportPipeline
from ai_memory.storage.git_snapshots import GitSnapshotStore
from ai_memory.storage.sqlite_store import SQLiteStore


def test_markdown_gdocs_bom_escapes_fenced_code_and_v1_to_v2_idempotency(
    tmp_path: Path,
) -> None:
    """§7.1: Google Docs BOM + escapes + fenced code block protection + repeated 'ок'
    + v1 -> v2 incremental re-import under a DIFFERENT filename (0 duplicates, 0 extra seq ticks).
    """
    cfg = MemoryConfig(data_dir=tmp_path / "data")
    analyzer = RuEnTextAnalyzer()

    md_v1 = (
        "\ufeff"
        "\\*\\*System:\\*\\* Служебная инструкция не для сна.\r\n\r\n"
        "## Пользователь\r\n"
        "Вот пример лога с кодом \\_экранированным\\_:\r\n"
        "```python\r\n"
        "# User: это строка внутри кода, НЕ новый спикер!\r\n"
        "Assistant: тоже внутри кода\r\n"
        "x = 'a\\_b'\r\n"
        "```\r\n\r\n"
        "**Ассистент:** <think>внутренний черновик</think>Принял код с WAL.\r\n\r\n"
        "**Вы:** ок\r\n\r\n"
        "**Gemini:** Продолжаем.\r\n\r\n"
        "**Вы:** ок\r\n"
    )
    f_v1 = tmp_path / "export_v1.md"
    f_v1.write_bytes(md_v1.encode("utf-8"))

    with SQLiteStore(cfg.data_dir, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        imp = ImportPipeline(config=cfg, storage=store, snapshots=snaps)

        # 1) --dry-run is strictly read-only
        dry = imp.import_file(f_v1, dry_run=True, run_sleep=False)
        assert dry.dry_run is True
        assert dry.detected_format == "md"
        assert dry.total_parsed == 6  # system + user(code) + asst + user(ок) + asst + user(ок)
        assert dry.inserted_count == 6
        assert dry.skipped_system_count == 1
        assert store.get_event_seq() == 0
        assert store.get_unprocessed_events() == []

        # 2) Live import of v1 (--seq-mode turns)
        rep1 = imp.import_file(f_v1, seq_mode="turns", run_sleep=False)
        assert rep1.inserted_count == 6
        assert rep1.duplicate_count == 0
        assert rep1.skipped_system_count == 1
        # 3 user logical turns -> 3 ticks (system skipped did NOT add a tick!)
        assert rep1.event_seq_ticks_added == 3
        assert store.get_event_seq() == 3

        # Verify fenced code block was NOT split and NOT unescaped inside ```python
        all_evs = store.conn.execute("SELECT * FROM events ORDER BY id ASC").fetchall()
        assert len(all_evs) == 6
        assert all_evs[0]["role"] == "system" and all_evs[0]["sleep_status"] == "skipped"
        assert store.search_events_fts('"служебная"') == []  # system skipped absent from events_fts!
        assert "# User: это строка внутри кода" in all_evs[1]["content"]
        assert "x = 'a\\_b'" in all_evs[1]["content"]  # Untouched inside code fence!
        assert "_экранированным_" in all_evs[1]["content"]  # Unescaped outside code fence!
        # <think> stripped from assistant + metadata.think_stripped = true
        assert "<think>" not in all_evs[2]["content"]
        assert all_evs[2]["content"] == "Принял код с WAL."
        assert json.loads(all_evs[2]["metadata_json"]).get("think_stripped") is True
        # Repeated "ок" preserved as TWO distinct rows with distinct rolling external_id!
        assert all_evs[3]["content"] == "ок" and all_evs[5]["content"] == "ок"
        assert all_evs[3]["external_id"] != all_evs[5]["external_id"]

        # 3) Re-importing identical file -> 0 inserts, 6 duplicates, 0 event_seq ticks!
        rep_dup = imp.import_file(f_v1, seq_mode="turns", run_sleep=False)
        assert rep_dup.inserted_count == 0
        assert rep_dup.duplicate_count == 6
        assert rep_dup.event_seq_ticks_added == 0
        assert store.get_event_seq() == 3

        # 4) Export v2 under a NEW filename appending 2 new messages -> ONLY tail imported!
        md_v2 = md_v1 + "\r\n**Gemini:** Итог зафиксирован.\r\n\r\n**Вы:** Спасибо!\r\n"
        f_v2 = tmp_path / "renamed_google_doc_v2.md"
        f_v2.write_bytes(md_v2.encode("utf-8"))

        rep2 = imp.import_file(f_v2, seq_mode="turns", run_sleep=False)
        assert rep2.total_parsed == 8
        assert rep2.duplicate_count == 6
        assert rep2.inserted_count == 2
        # New tail has 1 assistant turn (appended to previous user turn, which has 1 new non-skipped msg -> +1)
        # + 1 new user turn ("Спасибо!") -> total 2 new turns with new rows, or exact turn count
        assert rep2.event_seq_ticks_added >= 1
        assert store.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 8


def test_simple_json_chatgpt_json_and_seq_mode_session_and_large_warning(
    tmp_path: Path,
) -> None:
    """Verify simple_json (native IDs + rolling fallback), chatgpt_json active branch walk,
    --seq-mode session (+1 once, 0 on re-import), and >50-turn warning on non-empty DB.
    """
    cfg = MemoryConfig(data_dir=tmp_path / "data")
    analyzer = RuEnTextAnalyzer()

    # 1) simple_json with native conversation_id + message IDs
    simple_path = tmp_path / "simple.json"
    simple_path.write_text(
        json.dumps(
            {
                "conversation_id": "conv_42",
                "title": "Simple Chat",
                "messages": [
                    {"id": "m1", "role": "user", "content": "Привет"},
                    {"id": "m2", "role": "assistant", "content": "<think>t</think>Ответ"},
                    {"id": "m3", "role": "tool", "tool_name": "calc", "content": "42"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 2) chatgpt_json with abandoned side branch (only active branch from current_node imported!)
    chatgpt_path = tmp_path / "conversations.json"
    chatgpt_path.write_text(
        json.dumps(
            [
                {
                    "id": "cg_1",
                    "title": "ChatGPT Tree",
                    "current_node": "n_leaf_good",
                    "mapping": {
                        "n_root": {"id": "n_root", "parent": None, "children": ["n_u1"], "message": None},
                        "n_u1": {
                            "id": "n_u1",
                            "parent": "n_root",
                            "children": ["n_leaf_bad", "n_leaf_good"],
                            "message": {
                                "author": {"role": "user"},
                                "content": {"parts": ["Выбери БД"]},
                                "create_time": 1700000000,
                            },
                        },
                        "n_leaf_bad": {
                            "id": "n_leaf_bad",
                            "parent": "n_u1",
                            "children": [],
                            "message": {
                                "author": {"role": "assistant"},
                                "content": {"parts": ["ОТБРОШЕННАЯ ВЕТКА"]},
                            },
                        },
                        "n_leaf_good": {
                            "id": "n_leaf_good",
                            "parent": "n_u1",
                            "children": [],
                            "message": {
                                "author": {"role": "assistant"},
                                "content": {"parts": ["Активная ветка: SQLite."]},
                            },
                        },
                    },
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 3) Large 55-turn simple_json without explicit seq_mode to trigger warning
    large_path = tmp_path / "large.json"
    large_msgs = []
    for i in range(55):
        large_msgs.append({"role": "user", "content": f"Вопрос номер {i}"})
        large_msgs.append({"role": "assistant", "content": f"Ответ номер {i}"})
    large_path.write_text(json.dumps(large_msgs, ensure_ascii=False), encoding="utf-8")

    with SQLiteStore(cfg.data_dir, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        imp = ImportPipeline(config=cfg, storage=store, snapshots=snaps)

        # simple_json with --seq-mode session -> +1 tick total
        r_s = imp.import_file(simple_path, seq_mode="session", run_sleep=False)
        assert r_s.detected_format == "simple_json"
        assert r_s.inserted_count == 3
        assert r_s.event_seq_ticks_added == 1
        assert store.get_event_seq() == 1
        # Native external_id preserved
        e_m1 = store.conn.execute("SELECT external_id FROM events WHERE content = 'Привет'").fetchone()
        assert e_m1["external_id"] == "conv_42:m1"
        # Re-import -> 0 ticks!
        r_s2 = imp.import_file(simple_path, seq_mode="session", run_sleep=False)
        assert r_s2.inserted_count == 0 and r_s2.event_seq_ticks_added == 0
        assert store.get_event_seq() == 1

        # chatgpt_json -> active branch only (abandoned branch excluded!)
        r_cg = imp.import_file(chatgpt_path, seq_mode="session", run_sleep=False)
        assert r_cg.detected_format == "chatgpt_json"
        assert r_cg.inserted_count == 2
        assert r_cg.event_seq_ticks_added == 1
        contents = [
            r["content"]
            for r in store.conn.execute(
                "SELECT content FROM events WHERE session_id = 'import_chatgpt:cg_1' ORDER BY id ASC"
            ).fetchall()
        ]
        assert contents == ["Выбери БД", "Активная ветка: SQLite."]

        # Add 1 active node so non-empty DB warning triggers on > 50 turns without explicit seq_mode
        first_ev_id = store.conn.execute("SELECT id FROM events ORDER BY id ASC LIMIT 1").fetchone()["id"]
        store.create_node(
            NodeCreateInput(
                node_id="n_exist",
                node_type="fact",
                title="Существующий факт",
                beacon="Факт",
                n2_summary="Факт.",
                n1_full="Существующий факт.",
                trust_tier="U",
                created_event_seq=1,
                sources=(NodeSourceInput(first_ev_id, "Привет"),),
                triggers=(TriggerInput("факт"),),
            )
        )
        r_warn = imp.import_file(large_path, dry_run=True, run_sleep=False)
        assert any("--seq-mode session" in w for w in r_warn.warnings)

        # Missing file raises ImportFormatError
        with pytest.raises(ImportFormatError):
            imp.import_file(tmp_path / "does_not_exist.md")


def test_major2_and_minor2_3_4_escaped_fences_leading_markdown_think_only_and_no_orphan_sessions(
    tmp_path: Path,
) -> None:
    """Regressions for Stage 4 Critic findings:
    - MAJOR-2: Google Docs escaped fences (\\`\\`\\`python ... \\`\\`\\`) protect speaker lines & code body.
    - MINOR-2: Inline speaker headers NEVER eat leading __init__ / *note* / **bold** of content.
    - MINOR-3: Think-only assistant messages are skipped (no empty pending event or seq tick).
    - MINOR-4: Re-importing identical file under a different filename creates 0 orphan sessions.
    """
    cfg = MemoryConfig(data_dir=tmp_path / "data")
    analyzer = RuEnTextAnalyzer()

    md_text = (
        "User: __init__ method and **bold** intro\n"
        "\\`\\`\\`python\n"
        "User: fake speaker inside escaped Google Docs fence!\n"
        "Assistant: also inside code\n"
        "val = 'a\\_b'\n"
        "\\`\\`\\`\n\n"
        "**Assistant**: *important note* preserved\n\n"
        "**User:** Check think only\n\n"
        "**Assistant:** <think>only internal thought, no visible output</think>\n"
    )
    f1 = tmp_path / "doc_first.md"
    f1.write_text(md_text, encoding="utf-8")
    f2_copy = tmp_path / "doc_renamed_duplicate.md"
    f2_copy.write_text(md_text, encoding="utf-8")

    with SQLiteStore(cfg.data_dir, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        imp = ImportPipeline(config=cfg, storage=store, snapshots=snaps)

        r1 = imp.import_file(f1, seq_mode="turns", run_sleep=False)
        # Think-only assistant message dropped -> 3 messages total (not 4, and not split inside escaped fence!)
        assert r1.total_parsed == 3
        assert r1.inserted_count == 3
        assert r1.event_seq_ticks_added == 2

        evs = store.conn.execute("SELECT role, content FROM events ORDER BY id ASC").fetchall()
        assert len(evs) == 3
        # MINOR-2: leading __init__ and *important note* intact!
        assert evs[0]["content"].startswith("__init__ method and **bold** intro")
        # MAJOR-2: escaped fence kept fake speaker lines AND raw 'a\_b' inside the first user message!
        assert "User: fake speaker inside escaped Google Docs fence!" in evs[0]["content"]
        assert "val = 'a\\_b'" in evs[0]["content"]
        assert evs[1]["content"] == "*important note* preserved"
        assert evs[2]["content"] == "Check think only"

        # MINOR-4: Re-importing identical file under a NEW filename creates ZERO orphan session rows!
        sessions_before = [
            r["session_id"] for r in store.conn.execute("SELECT session_id FROM sessions").fetchall()
        ]
        r2 = imp.import_file(f2_copy, seq_mode="turns", run_sleep=False)
        assert r2.inserted_count == 0
        assert r2.duplicate_count == 3
        assert r2.event_seq_ticks_added == 0
        sessions_after = [
            r["session_id"] for r in store.conn.execute("SELECT session_id FROM sessions").fetchall()
        ]
        assert sessions_after == sessions_before


def test_iter2_major1_and_minor1_inline_triple_backtick_span_and_multisession_chatgpt_turns(
    tmp_path: Path,
) -> None:
    """Iter-2 regressions:
    - MAJOR-1: Single-line ```code``` span (normal or escaped) must NOT open a phantom code fence.
    - MINOR-1: Multi-conversation chatgpt_json splits turns cleanly across session boundaries.
    """
    cfg = MemoryConfig(data_dir=tmp_path / "data")
    analyzer = RuEnTextAnalyzer()

    md_span = (
        "**User:** Запусти команду:\n"
        "```SELECT 1```\n\n"
        "**Assistant:** Выполнил `1`, вот второй пример:\n"
        "\\`\\`\\`PRAGMA user_version\\`\\`\\`\n\n"
        "**User:** Отлично, принято!\n"
    )
    f_span = tmp_path / "inline_span.md"
    f_span.write_text(md_span, encoding="utf-8")

    multi_cg = tmp_path / "multi_chatgpt.json"
    multi_cg.write_text(
        json.dumps(
            [
                {
                    "id": "c1",
                    "title": "Conv 1",
                    "current_node": "c1_u",
                    "mapping": {
                        "c1_u": {
                            "id": "c1_u",
                            "parent": None,
                            "children": [],
                            "message": {"author": {"role": "user"}, "content": {"parts": ["Привет c1"]}},
                        }
                    },
                },
                {
                    "id": "c2",
                    "title": "Conv 2",
                    "current_node": "c2_a",
                    "mapping": {
                        "c2_a": {
                            "id": "c2_a",
                            "parent": None,
                            "children": [],
                            "message": {"author": {"role": "assistant"}, "content": {"parts": ["Старт c2 от ассистента"]}},
                        }
                    },
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with SQLiteStore(cfg.data_dir, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        imp = ImportPipeline(config=cfg, storage=store, snapshots=snaps)

        r_span = imp.import_file(f_span, seq_mode="turns", run_sleep=False)
        assert r_span.total_parsed == 3
        assert r_span.inserted_count == 3

        r_cg = imp.import_file(multi_cg, seq_mode="turns", run_sleep=False)
        assert r_cg.logical_turns_parsed == 2
        assert r_cg.event_seq_ticks_added == 2
        ev_c1 = store.conn.execute("SELECT event_seq FROM events WHERE session_id = 'import_chatgpt:c1'").fetchone()
        ev_c2 = store.conn.execute("SELECT event_seq FROM events WHERE session_id = 'import_chatgpt:c2'").fetchone()
        assert int(ev_c1["event_seq"]) != int(ev_c2["event_seq"])


def test_gdocs_gemini_export_format_inline_code_service_urls_and_multimodal_boundaries(
    tmp_path: Path,
) -> None:
    """Step 1 regressions for docs/EVAL_BENCHMARK.md §2:
    - Full-line wrapped `*User prompt: ...*` (including inner `*quoted*` and `**bold**`).
    - `Response:` standalone, inline, and heading-merged `### **Response: ...**`.
    - Space before colon (`**User** : ...`, `**Gemini** : ...`).
    - Symmetric Google Docs unescaping strictly OUTSIDE fenced and inline code spans.
    - Trailing `---` turn separators trimmed while interior `---` and Setext underlines survive.
    - Empty image placeholders (`*![]()*`) and `googleusercontent.com/(lmdx_content|action_card_content)/...`
      collapsed cleanly without breaking boundaries or normal URLs.
    - Consecutive `Response:` -> `Response:` (screenshot-only user turns) and `User` -> `User`.
    """
    cfg = MemoryConfig(data_dir=tmp_path / "data")
    analyzer = RuEnTextAnalyzer()

    md_doc = (
        "# **Demo Chat**\r\n\r\n"
        "[https\\://example.com/chat/demo123](https://example.com/chat/demo123)\r\n\r\n"
        "*User prompt: Проверь *важное* правило \\(1 \\+ 2\\) \\= 3\\. и код `re.compile(r\"\\d+\\.txt\")`*\r\n\r\n"
        "Response:\r\n\r\n"
        "Сначала часть 1: \\<tag\\> \\& \\$100 \\| ok\\!\r\n\r\n"
        "---\r\n\r\n"
        "Часть 2 внутри одного ответа с обычной ссылкой https://example.com/docs "
        "и вложением http\\://googleusercontent.com/lmdx_content/AAAA1111BBBB2222.\r\n\r\n"
        "И карточка [превью](https://googleusercontent.com/action_card_content/CCCC3333) "
        "плюс код `http://googleusercontent.com/lmdx_content/KEEP_IN_CODE`.\r\n\r\n"
        "---\r\n\r\n"
        "Response: Ответ на скриншот без текстового промпта пользователя.\r\n\r\n"
        "---\r\n\r\n"
        "*User prompt: Вот картинка и ссылка http://googleusercontent.com/lmdx_content/DDDD4444*\r\n\r\n"
        "*![]()*  \r\n"
        "---\r\n\r\n"
        "*User prompt: Следующий вопрос сразу после картинки*\r\n\r\n"
        "### **Response: 1\\. Заголовок\\-ответ модели**\r\n\r\n"
        "Подробное объяснение.\r\n\r\n"
        "---\r\n\r\n"
        "**User** : Вопрос с пробелом перед двоеточием\r\n\r\n"
        "**Gemini** : Ответ с Setext заголовком в конце\r\n"
        "Итог\r\n"
        "---\r\n\r\n"
        "*User prompt: * 2 * 3*\r\n\r\n"
        "Response: Ответ с пробельным разделителем без пустой строки\r\n"
        "- - -\r\n"
    )
    f = tmp_path / "gdocs_gemini_export.md"
    f.write_bytes(md_doc.encode("utf-8"))

    with SQLiteStore(cfg.data_dir, analyzer=analyzer) as store:
        snaps = GitSnapshotStore(cfg.snapshots_dir)
        snaps.ensure_initialized()
        imp = ImportPipeline(config=cfg, storage=store, snapshots=snaps)

        rep = imp.import_file(f, seq_mode="turns", run_sleep=False)
        assert rep.detected_format == "md"
        assert rep.total_parsed == 10
        assert rep.inserted_count == 10
        assert rep.roles_breakdown == {"user": 5, "assistant": 5}

        rows = store.conn.execute(
            "SELECT role, content FROM events ORDER BY id ASC"
        ).fetchall()
        assert [(r["role"],) for r in rows] == [
            ("user",),
            ("assistant",),
            ("assistant",),
            ("user",),
            ("user",),
            ("assistant",),
            ("user",),
            ("assistant",),
            ("user",),
            ("assistant",),
        ]

        # 0: Full-line italic `*User prompt: ...*` with inner `*важное*`, symmetric unescape, inline code preserved
        assert rows[0]["content"] == (
            'Проверь *важное* правило (1 + 2) = 3. и код `re.compile(r"\\d+\\.txt")`'
        )

        # 1: Standalone `Response:`, unescaped specials, interior `---` preserved, trailing `---` trimmed,
        #    service URLs collapsed outside inline code, normal URL & inline-code service URL untouched!
        r1 = rows[1]["content"]
        assert "Сначала часть 1: <tag> & $100 | ok!" in r1
        assert "\n---\n" in r1
        assert not r1.rstrip().endswith("---")
        assert "https://example.com/docs" in r1
        assert "и вложением [attachment]." in r1
        assert "И карточка [attachment] плюс код `http://googleusercontent.com/lmdx_content/KEEP_IN_CODE`." in r1
        assert "AAAA1111BBBB2222" not in r1
        assert "CCCC3333" not in r1

        # 2: Consecutive Response -> Response (screenshot-only turn) preserved as separate assistant event
        assert rows[2]["content"] == "Ответ на скриншот без текстового промпта пользователя."

        # 3: Service URL inside `*User prompt: ...*` collapsed without breaking outer `*` delimiter;
        #    `*![]()*` and trailing `---` dropped cleanly.
        assert rows[3]["content"] == "Вот картинка и ссылка [attachment]"

        # 4: Next user prompt after image-only reply
        assert rows[4]["content"] == "Следующий вопрос сразу после картинки"

        # 5: Heading-merged `### **Response: ...**` parsed cleanly
        assert rows[5]["content"] == "1. Заголовок-ответ модели\n\nПодробное объяснение."

        # 6-7: Space before colon + Setext underline (`Итог\n---` without blank line) preserved
        assert rows[6]["content"] == "Вопрос с пробелом перед двоеточием"
        assert rows[7]["content"] == "Ответ с Setext заголовком в конце\nИтог\n---"

        # 8-9: MINOR-1 (`*User prompt: * 2 * 3*` -> `* 2 * 3`) & MINOR-2 (spaced `- - -` HR trimmed)
        assert rows[8]["content"] == "* 2 * 3"
        assert rows[9]["content"] == "Ответ с пробельным разделителем без пустой строки"

