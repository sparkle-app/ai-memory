# Карта проекта `ai-memory` (Project Map)

> **Назначение:** компактный индекс всех модулей, документов, тестов и путей для быстрой ориентации в кодовой базе (в том числе после `/compact` или перерыва в работе). Обновлять при добавлении, удалении или смене роли файлов. Личные данные и пути к персональным архивам сюда не включаются.

---

## 1. Корень репозитория и документация

| Файл | Назначение |
| :--- | :--- |
| `pyproject.toml` | Метаданные пакета (`v0.2.0`), 3 runtime-зависимости (`pymorphy3`, `simplemma`, `httpx`), `package-data` (`nlp/data`, `ui/static`), entrypoint `ai-memory` |
| `README.md` | Обзор проекта, ключевые механики (push+pull, Trust Ring, Star Compression, ACT-R), сравнение с аналогами, архитектура, Quick Start, Web UI, 15 команд CLI, безопасность и лицензии |
| `docs/assets/` | 4 векторные Light/Dark SVG-схемы (`core-mechanics-*.svg`, `architecture-*.svg`) и 2 синтетических PNG-превью Web UI (`ui-chat-trace.png`, `ui-benchmark.png`) для `README.md` |
| `LICENSE` | Лицензия MIT для исходного кода проекта |
| `THIRD_PARTY_NOTICES.md` | Уведомление CC BY-SA 4.0 для встроенного частотного словаря `ru_en_zipf.zlib` (`HermitDave/FrequencyWords`) |
| `start-ui.cmd` | Windows one-click лаунчер: проверка порта, запуск `ai-memory ui` в `%LOCALAPPDATA%`, открытие дефолтного браузера в чистом `--user-data-dir` |
| `scripts/create-shortcut.ps1` | Создание ярлыка `ai-memory UI` на рабочем столе Windows |
| `scripts/build_ru_en_zipf.py` | Воспроизводимая сборка встроенного частотника `ru_en_zipf.zlib` |
| `docs/PROJECT_MAP.md` | Актуальная карта файлов проекта (этот документ) |
| `docs/ARCHITECTURE.md` | Полная утверждённая спецификация `v1.0` (Блоки 0–7, DDL, Trust Ring, онлайн/сон, Phase 2 Post-MVP) |
| `docs/ROADMAP_MVP.md` | Закрытый план Этапов 1–6 ядра MVP (`v0.1.0`) |
| `docs/ui-roadmap.md` | Закрытый план локального Web UI (`U1–U4`), REST API `/api/v1/...` и безопасности |
| `docs/EVAL_BENCHMARK.md` | Спецификация локального replay-бенчмарка (`ai-memory eval`, таксономия кейсов, Failure Attribution) |

---

## 2. Исходный код (`src/ai_memory/`)

### 2.1 Конфигурация и ошибки
- `src/ai_memory/__init__.py` — `__version__` (`0.2.0`) и публичные экспорты.
- `src/ai_memory/config.py` — `MemoryConfig`, `LLMProfileConfig`, `RetrievalConfig`, `ProjectionConfig`, `ForgettingConfig`, `CompressionConfig`, `SleepConfig`, загрузчик `load_config()` (`tomllib`/`json`), сериализатор `dump_config_toml()`/`save_config_toml()`, allowlist URL/runtime-настроек.
- `src/ai_memory/errors.py` — Иерархия исключений (`AIMemoryError`, `ValidationError`, `ConfigError`, `StorageError`, `LockAcquisitionError`, `LLMTransportError`, `LLMTimeoutError`, `ConflictStateError`, `SnapshotError`, `EntityNotFoundError`, `ImportFormatError`).

### 2.2 Чистое доменное ядро (`core/` — Zero I/O)
- `src/ai_memory/core/models.py` — Immutable dataclasses (`Event`, `Node`, `Edge`, `RelationType` 7 типов, `Trigger`, `Conflict`, `RuntimeSettings`, `ContextStatus`, `TurnTrace`, `SleepReport`, `L1SnapshotState`, `estimate_tokens`).
- `src/ai_memory/core/ports.py` — `typing.Protocol` контракты (`StoragePort`, `LLMClient`, `CandidateChannel`, `SnapshotStore`, `TextAnalyzer`).
- `src/ai_memory/core/locks.py` — Кроссплатформенный `<data_dir>/.lock` (`msvcrt`/`fcntl`) с PID/op-метаданными.
- `src/ai_memory/core/validator.py` — `Tier2Validator`, `ShadowState`, Trust Ring (`U > T > A`), `evidence_quote`, защита `L0 pinned` и `rejected_option`, карантин `draft_id`, детерминированные `fingerprint` конфликтов.
- `src/ai_memory/core/retrieval.py` — `Fts5CandidateChannel` (5-весовой BM25 + IC POS/Zipf/L2-DF + trigger IDF), `Zero-Inject Gate`, `ActivationEngine` (2-хоповая волна, байесовский вес ребра, демпфирование, интерференция), `ProjectionBuilder` (градиент `N1/N2/beacon`, `tail_cutoff_ratio`), `retrieve_pending_fallback`.
- `src/ai_memory/core/forgetting.py` — Модель 3: событийный ACT-R (хвост Петрова >50), возрастной иммунитет + `min_sleep_cycles`, `cluster_retention_floor = 15`, защита межкластерных мостиков (`compute_bridge_node_ids`, `d_a_bridge_bonus`), 2-канальный дедуп (Жаккар + Канал Б).

### 2.3 NLP, LLM и Хранилище (`nlp/`, `llm/`, `storage/`)
- `src/ai_memory/nlp/analyzer.py` — `RuEnTextAnalyzer`: ленивый `pymorphy3` (Top-2 + POS-веса + `@lru_cache`), `simplemma`, `ё→е`, дефисные токены, FTS5-санитайзер + фильтр филлеров.
- `src/ai_memory/nlp/zipf.py` + `src/ai_memory/nlp/data/ru_en_zipf.zlib` — Загрузчик встроенного частотника RU+EN (`importlib.resources`).
- `src/ai_memory/llm/client.py` — `OpenAICompatClient` (`httpx`, раздельные `chat_with_tools` и `chat_structured`, очистка `<think>`, `json_schema` / `json_object_fallback`, `list_models`).
- `src/ai_memory/llm/prompts.py` — Системные промпты Solver (`expand_node`) и Archivist (`Phase 0–3`).
- `src/ai_memory/llm/schemas.py` — 4 плоские strict JSON Schema (`phase0..phase3`, без `oneOf`).
- `src/ai_memory/storage/migrations.py` — Полный DDL `v1` (L0/L1/L2, FTS5, триггеры неизменяемости `events`).
- `src/ai_memory/storage/sqlite_store.py` — `SQLiteStore` (`StoragePort`), read-only хелперы для UI (`read_ui_*_readonly`), `get_events_fts_term_df` (`rowid < max_event_id`), `get_trigger_node_df`, `kv_state` runtime settings, L0/conflicts/nodes CRUD.
- `src/ai_memory/storage/git_snapshots.py` — `GitSnapshotStore`: канонический экспорт 7 JSONL в `snapshots/.git` (`git.exe`, `shell=False`), diff, `git show`, rollback-коммит.
- `src/ai_memory/storage/profile_io.py` — Портативность профиля: `VACUUM INTO`, `--bundle .zip`, staging-проверка, allowlist-санитизация `.git/`, `verify_profile`.

### 2.4 Пайплайны, CLI, Bench и Eval (`pipelines/`, `cli/`, `bench/`, `eval/`)
- `src/ai_memory/pipelines/recovery.py` — Crash recovery прерванных снов (`recover_interrupted_sleep_runs`) и 4-шаговый неразрушающий `rollback`.
- `src/ai_memory/pipelines/turn.py` — Онлайн-ход `TurnPipeline`: KV-cache сборка `[System+L0] → [History] → [Tail]`, цикл `expand_node`, `ContextStatus`, `TurnTrace`.
- `src/ai_memory/pipelines/sleep.py` — Офлайн-конвейер сна (`Phase 0–4`), батчер, бюджет P1, разделённый retry + эскалация температуры, поштучный fallback Phase 3, `bisect`, `forgetting_mode`, 2-фазный commit.
- `src/ai_memory/pipelines/importer.py` — Импортёр `.md` (вкл. Google Docs/Gemini), `simple_json`, `chatgpt_json`, скользящий SHA-256, `dry-run`.
- `src/ai_memory/cli/main.py` — CLI из 15 команд (`init`, `chat`, `sleep`, `diff`, `history`, `rollback`, `import`, `l0`, `conflicts`, `node`, `config`, `profile`, `bench`, `ui`, `eval`).
- `src/ai_memory/bench/runner.py`, `scenarios.py`, `live_scenarios.py` — 15 приёмочных сценариев `S01–S15` (`deterministic` + `live`).
- `src/ai_memory/eval/paths.py`, `dataset.py`, `checkpoints.py`, `runner.py`, `scoring.py`, `sweep.py` — Локальный replay-бенчмарк: валидация `dataset.json`, нарезка `cuts/`, хронологические чекпоинты `O(N)` с `resume`, fail-fast проверки, 3 профиля, честный скоринг `+Solver`/`expand_node`, Failure Attribution, A/B `compare_runs`, 1D-свипы.

### 2.5 Локальный Web UI (`src/ai_memory/ui/`)
- `src/ai_memory/ui/server.py` + `state.py` — Loopback `ThreadingHTTPServer`, CSRF/Host/Origin/CSP, маршрутизация `/api/v1/...`, `JobManager`, RAM-буфер `TurnTrace`.
- `src/ai_memory/ui/handlers/system.py` — `status`, `init`, `config` (TOML + runtime `kv_state`), `llm/probe`.
- `src/ai_memory/ui/handlers/profile_import.py` — `verify`, `export`, `attach`, `import/preview`, `import/apply`.
- `src/ai_memory/ui/handlers/chat_sleep.py` — `jobs/*`, `sessions`, `chat/turns`, `traces`, `sleep/plan`, `sleep/start`.
- `src/ai_memory/ui/handlers/review.py` — `l0`, `nodes` + `serialize_ui_node_detail`, `conflicts`, `history`, `diff`, `rollback`.
- `src/ai_memory/ui/handlers/eval.py` — Маршруты `/api/v1/eval/...` (`suites`, `runs`, `compare`, `sweeps`, read-only checkpoint nodes/previews, `run`, `checkpoints/build`, sync `kv_state`).
- `src/ai_memory/ui/static/` — `index.html`, `styles.css`, `forced-colors.css`, `favicon.svg`, `js/api.js`, `js/app.js`, `js/theme-init.js`, `js/components/dialogs.js`, `js/components/help_popover.js`, `js/components/node_drawer.js`, `js/views/settings.js`, `js/views/backup_import.js`, `js/views/chat.js`, `js/views/review.js`, `js/views/eval.js`.

---

## 3. Тесты (`tests/`)
- `tests/unit/` (10 файлов) — `test_analyzer`, `test_config`, `test_forgetting_and_dedup`, `test_git_snapshots`, `test_llm_client`, `test_locks`, `test_migrations_and_store`, `test_recovery_and_rollback`, `test_retrieval`, `test_validator`.
- `tests/integration/` (10 файлов) — `test_cli`, `test_eval_pipeline`, `test_importer`, `test_profile_io`, `test_sleep_pipeline`, `test_turn_pipeline`, `test_ui_u1..u4`, `test_ui_eval`.
- `tests/acceptance/test_s01_s15.py` — pytest-обёртка над `S01–S15`.

---

## 4. Локальные изолированные пути данных (вне репозитория)
- **Рабочий профиль по умолчанию:** `%LOCALAPPDATA%\ai-memory\my_profile\` (`ai-memory.toml`, `memory.db`, `snapshots/`).
- **Чистый профиль браузера лаунчера:** `%LOCALAPPDATA%\ai-memory\browser-profile\` (`chrome/` или `edge/`).
- **Локальные наборы бенчмарков (личные данные, вне Git):** `%LOCALAPPDATA%\ai-memory\benchmarks\<suite_id>\` (`sources/`, `dataset.json`, `cuts/`, `checkpoints/`, `runs/`, `sweeps/`).

---

## 5. Текущие открытые TODO
- **Отложенная тестовая выборка бенчмарка (holdout, 12 кейсов):** подготовлена локально в `%LOCALAPPDATA%\ai-memory\benchmarks\<holdout_suite>\` как спящий `dataset.staged.json` + `cuts/` (`6 recall`: `4 recall-long` + `2 recall-short`; `6 absent`: `2 hard_negative` + `4 small_talk`; полная хронология исходников без вырезания фрагментов; не подключена в активный список UI). Перед тюнингом Фаз 5–6 активировать переименованием в `dataset.json` и собрать чекпоинты **с нуля** на актуальном `sleep.py` (не смешивая старый и новый `archivist_fingerprint`).
