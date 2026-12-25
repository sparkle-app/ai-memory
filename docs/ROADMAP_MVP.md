# План поэтапной реализации MVP (`ai-memory`)

> **Основание:** утверждённая спецификация [`docs/ARCHITECTURE.md`](./ARCHITECTURE.md) (`v1.0`, коммит `6c38de7` на ветке `dev`).
> **Дата:** 26.12.2026
> **Принцип сборки:** строгий инкрементальный подход снизу вверх — каждый этап завершается зелёным `pytest`, независимым Code Critic Gate и отдельным коммитом в ветку `dev` без забегания вперёд.

---

## Общие правила и границы MVP

- **Стек:** Python `3.12+`, встроенный SQLite (`3.49.1`, WAL, FTS5, JSON1), локальный `git.exe` (`subprocess.run(..., shell=False)`), локальный LM Studio (целевая модель — `Qwen4-35B-A3B`, с поддержкой младших 7B–14B моделей через конфиг).
- **Runtime-зависимости (строгий список):** `pymorphy3`, `simplemma`, `httpx` (pure Python). Dev-зависимость: `pytest`.
- **Запрещено в MVP:** векторные сторы, `/v1/embeddings`, BLOB-колонки под эмбеддинги, Ахо–Корасик / триграммный fuzzy, 0.6B reranker, Log-Det, `excavate_l2`, Web UI, OpenAI Proxy, MCP pull (для них заложены только чистые интерфейсы расширения `CandidateChannel` и `StoragePort`).
- **Критерий закрытия каждого этапа:**
  1. Все целевые модули этапа реализованы строго по контрактам `docs/ARCHITECTURE.md`.
  2. Все юнит- и интеграционные тесты этапа + закреплённое подмножество `S01–S15` проходят в `pytest` (`0` падений).
  3. Пройден Code Critic Gate (`VERDICT: PASS`).
  4. Изменения закоммичены в ветку `dev` чистым атомарным коммитом.

---

## Этапы реализации

### Этап 1. Каркас пакета, SQLite DDL `v1`, NLP-морфология и блокировки

**Цель:** поднять воспроизводимый Python-пакет с `pytest`, полностью рабочую схему данных L0/L1/L2, морфологический анализатор RU/EN и файловую блокировку `<data_dir>/.lock`.

- **Модули и файлы:**
  - `pyproject.toml` (`Python >= 3.12`, runtime: `pymorphy3`, `simplemma`, `httpx`; dev: `pytest`; console-script `ai-memory = ai_memory.cli.main:main`)
  - `src/ai_memory/__init__.py`
  - `src/ai_memory/config.py` (конфиги `MemoryConfig`, `LLMProfileConfig`, `RetrievalConfig`, `ProjectionConfig`, `ForgettingConfig`, `CompressionConfig`, `SleepConfig` + stdlib-загрузчик `--config` на `tomllib` / `json`)
  - `src/ai_memory/errors.py` (иерархия доменных и транспортных ошибок, без протекания типов `httpx`)
  - `src/ai_memory/core/models.py` (immutable dataclasses: `Event`, `Node`, `Edge`, `Trigger`, `Conflict`, `ContextStatus`, `TurnTrace`, `SleepReport`, `L1SnapshotState`)
  - `src/ai_memory/core/ports.py` (`Protocol`: `StoragePort`, `LLMClient`, `CandidateChannel`, `SnapshotStore`, `TextAnalyzer`)
  - `src/ai_memory/core/locks.py` (кроссплатформенный `<data_dir>/.lock` на `msvcrt`/`fcntl` + `LockAcquisitionError`)
  - `src/ai_memory/nlp/analyzer.py` (`RuEnTextAnalyzer`: ленивый синглтон `pymorphy3`, агрегация омонимов Top-2 `>= 0.25`, `simplemma`, `ё → е` до и после лемматизации, сохранение аббревиатур/исходных токенов, FTS5-санитайзер с `OR`-группами до `24`)
  - `src/ai_memory/storage/migrations.py` (полный DDL `v1`, `PRAGMA user_version = 1`, идемпотентные миграции)
  - `src/ai_memory/storage/sqlite_store.py` (базовый слой `StoragePort`: RW/RO профили `PRAGMA`, Windows RO URI с percent-encoding, `events` + `events_fts` без `skipped`, базовый CRUD L1 + `nodes_fts`, типизированный allowlist `kv_state`)
- **Гейтовые тесты (`tests/unit/`):**
  - `test_config.py` — дефолты всех конфигов, валидация и stdlib-загрузчик `--config` (`tomllib` / `json`).
  - `test_analyzer.py` — RU/EN леммы (`шёл`/`идти`), `ё`/`е`, омонимы, аббревиатуры (`WAL`/`БД`/`MCP`), враждебный FTS5-ввод (`AND OR NOT NEAR " ( ) : * ^`), стоп-слова.
  - `test_migrations_and_store.py` — полный DDL `v1`, триггеры неизменяемости `events` (вкл. `metadata_json`), триггер `l0_pin` (`role='user', trust_tier='U'`), запрет `archived+pinned` с сохранением `dismissed`, стабильность `nodes_fts.rowid` после `VACUUM`, Windows RO URI со спецсимволами `#`/`%`/пробелами, строгая валидация `kv_state` (отказ на `bool` и неизвестные ключи).
  - `test_locks.py` — конкурентный захват `.lock` (ошибка `LockAcquisitionError` и корректное освобождение в `finally`).
- **Покрытие `S01–S15`:** `S03` (FTS5-санитайзер), компонентный слой `S01` (морфология/индексация) и `S15` (RO URI + `.lock`).

---

### Этап 2. `GitSnapshotStore`, Оркестрация Recovery/Rollback, Кольцо доверия (`Tier2Validator`) и Динамика памяти (ACT-R + Дедуп)

**Цель:** реализовать всё детерминированное ядро защиты данных, версионирования L1, crash recovery/rollback (без LLM) и динамики памяти до подключения LLM.

- **Модули и файлы:**
  - `src/ai_memory/storage/git_snapshots.py` (чистый адаптер `SnapshotStore` без знания о `SQLiteStore`: дамп 7 `*.jsonl` без суррогатных ID и `decay_score`, детерминированные сортировки и `sort_keys=True`, `meta.json` со `snapshot_kind` и `sleep_run_id`, Windows `git.exe` `shell=False` с `core.autocrlf=false`/`core.quotepath=false`/`commit.gpgsign=false`, `ensure_initialized(initial_state, meta)`, `git diff --quiet HEAD`, `git reset --mixed HEAD`, read-only `read_snapshot` через `git show`, канонизация 40-hex SHA через `git rev-parse --verify`, `is_strict_ancestor`, `commit_rollback`)
  - `src/ai_memory/pipelines/recovery.py` (общая оркестрация без LLM поверх `StoragePort` + `SnapshotStore` + `.lock`: `recover_interrupted_sleep_runs()` с roll-forward по `HEAD:meta.json` и read-only откатом через `git show`, а также 4-шаговый неразрушающий `rollback` с канонизацией SHA, ленивым `manual-checkpoint-before-rollback`, проверкой `rolled_back`-предков и фильтром `snapshot_base_sleep_run_id` — исключает зависимость `git_snapshots.py` от `SQLiteStore` и обратную зависимость `turn.py` Этапа 3 от `sleep.py` Этапа 4)
  - `src/ai_memory/core/validator.py` (`Tier2Validator`, Strict Type Guards, `ShadowState` с `created_nodes`, `updated_nodes`, `edges_overlay`, `quarantined_drafts`, `merged_drops`, `archived_nodes`, `added_distinct_pairs`, `seen_conflict_fingerprints`; нормализованная проверка `evidence_quote` с адаптивным минимумом `min(8, len)`; детерминированный `fingerprint`; защита `L0 pinned` и `rejected_option`; детерминированный upsert `add_edge`; `merge_nodes` Вариант 1Б + Опция S1)
  - `src/ai_memory/core/forgetting.py` (Модель 3: событийный ACT-R по `event_seq`, хвост Петрова при `n > 50` с защитой `t_n <= t_K`, `freshness_mult`, возрастной иммунитет + `sleep_cycles_survived`, `cluster_retention_floor = 15`, межкластерные мостики, 4-ступенчатый цикл `A`-гипотез; двухканальная очередь дедупликации `allowed_structural_merge_pairs` — сглаженный Жаккар + Канал Б с фильтром редкого триггера `<= 3`)
  - Расширение `src/ai_memory/storage/sqlite_store.py` (`apply_l1_mutations_atomic`, `export_l1_snapshot`, `restore_l1_snapshot`, `pin_node_l0` / `unpin_node_l0` / `dismiss_l0_candidate`, `resolve_conflict` с проверкой `status = 'active'` всех целевых узлов и детерминированным фолбэком `n2_summary`/`beacon` для карантинных черновиков, `dismiss_conflict` с записью в `distinct_pairs`, `restore_archived_node` с `manual_restore` и пересчётом `decay_score`)
- **Гейтовые тесты (`tests/unit/`):**
  - `test_validator.py` — вся матрица операций `§3.4`, обходы Trust Ring, защита `L0 pinned` (`update_node`, `supersede`, `reconsider`, `merge`, `add_edge(supersedes)`), карантин `draft_id` и кросс-карантинные рёбра, `ShadowState.updated_nodes`/`edges_overlay`/`added_distinct_pairs` (1-hop и 2-hop), `rejected_option` равных и разных рангов, `resolve_conflict` на неактивных узлах.
  - `test_forgetting_and_dedup.py` — математика ACT-R, хвост Петрова (`t_n <= t_K` и `t_n > t_K`), `cluster_retention_floor = 15` (в т.ч. кейс 18 узлов), `U`/`T` и `A`-мостики, `T`/`A` `rejected_option`, `restore_archived_node`, Жаккар + Канал Б (редкий триггер `<= 3`).
  - `test_git_snapshots.py` и `test_recovery_and_rollback.py` — реальный локальный `git.exe`: `no_op`, грязный `.git/index`, ленивые чекпоинты `pre-sleep`/`pre-rollback`, 4 правила `rollback` (`HEAD`, `HEAD~1`, короткий SHA, `rolled_back`-предки), `snapshot_base_sleep_run_id`, `read_snapshot` при `.git/index.lock`, все 3 ветки `recover_interrupted_sleep_runs()` (падение до `COMMIT`, после `COMMIT` до `git commit`, после `git commit` с roll-forward по `HEAD:meta.json`).
- **Покрытие `S01–S15` (уровень ядра/БД):** `S04`, `S06`, `S10`, `S11`, `S12`, `S13`.

---

### Этап 3. LLM-адаптер (`OpenAICompatClient`), Онлайн-контур (`TurnPipeline`) и каркас `bench`

**Цель:** замкнуть живой онлайн-ход диалога с сохранением KV-cache в LM Studio, Zero-Inject Gate, волнами активации, `expand_node`, страховкой `events_fts` и поднять пакетный каркас `src/ai_memory/bench/` с первыми 4 сквозными сценариями.

- **Модули и файлы:**
  - `src/ai_memory/llm/client.py` (`OpenAICompatClient`: инкапсулированный persistent `httpx.Client` с поддержкой `httpx.MockTransport` для тестов, раздельные `connect = 10s` / `read = 180s` таймауты, физически разведённые `chat_with_tools` и `chat_structured`, режимы `json_schema` и `json_object_fallback`, очистка `<think>...</think>` и игнорирование `reasoning_content`)
  - `src/ai_memory/llm/prompts.py` (системный промпт Solver, приоритет правил `L0` > `<user_message>` > `<recalled_memory>`, описание tool `expand_node`)
  - `src/ai_memory/core/retrieval.py` (`Fts5CandidateChannel` с 5-весовым `bm25(nodes_fts, 0.0, :w_title, :w_triggers, :w_summary, :w_body)` + батчевой дочиткой отдельных строк `SELECT node_id, normalized_phrase, lemmatized_phrase FROM triggers WHERE node_id IN (...)`, `lexical_floor` с точным `trigger_floor = 0.75`, `Zero-Inject Gate`, `ActivationEngine` с байесовским весом `P_emp`, клампом `min(1.0, ...)`, `dir_factor` `1.0`/`0.45`, демпфированием `1/sqrt(deg)` и интерференцией; `ProjectionBuilder` с принудительным `rationale` для `rejected_option` на `N2` и недропаемым `L0` с мягким порогом `max_l0_tokens`)
  - `src/ai_memory/pipelines/turn.py` (походовый `.lock` + pre-flight `recover_interrupted_sleep_runs()` из `pipelines/recovery.py`, L2-запись, строго read-only поиск L1 + fast-path `events_fts` pending fallback, KV-cache сборка `[Static System+L0] → [History ≤64K] → [Dynamic Tail]`, цикл `expand_node` с `sleep_status='skipped'`, редиректом `merged_into_node_id` с защитой циклов `>16`, раздельными `transition_count` и `co_activation_count`, записью `shown_n1_n2_ids` в `metadata_json`, расчётом `ContextStatus` + `estimated_sleep_minutes` и `TurnTrace`)
  - `src/ai_memory/bench/` (внутри пакета, без импорта из `tests/`): `runner.py` + `scenarios.py` (сценарии **`S02`, `S03`, `S07`, `S09`** в режиме `deterministic`) + тонкая pytest-обёртка `tests/acceptance/test_s01_s15.py`
- **Гейтовые тесты (`tests/unit/` + `tests/integration/` + `tests/acceptance/`):**
  - `test_llm_client.py` — `httpx.MockTransport`, `<think>` stripping, `reasoning_content`, `json_schema` vs `json_object_fallback`, таймауты и маппинг ошибок.
  - `test_retrieval.py` — 5-весовой `bm25`, `trigger_floor` по отдельным строкам `(node_id, normalized_phrase, lemmatized_phrase)` (не по склейке), малый корпус из `2` узлов, `Zero-Inject Gate`, волны + обратный проход + интерференция, недропаемый `L0`.
  - `test_turn_pipeline.py` — KV-cache порядок, `expand_node` анти-эхо / редирект `merged` / дедупликация `≤ 1/ход`, `events_fts` pending fallback при переполнении окна, `ContextStatus` + `overflow_warning`.
  - `tests/acceptance/test_s01_s15.py` — первые `4` сквозных сценария (`S02`, `S03`, `S07`, `S09`).
- **Покрытие `S01–S15` (deterministic):** `S02`, `S03`, `S07`, `S09` (в `src/ai_memory/bench/`) + онлайн-части `S01`, `S08`, `S10`.

---

### Этап 4. Офлайн-контур сна (`SleepPipeline`), JSON Schema, Импортёр и `14/15` `bench`

**Цель:** полностью замкнуть офлайн-консолидацию памяти (`Phase 0–4`), идемпотентный импорт диалогов `.md`/Google Docs/`.json` и довести `src/ai_memory/bench/` до `14/15` сценариев.

- **Модули и файлы:**
  - `src/ai_memory/llm/schemas.py` (4 плоские строгие JSON Schema `sleep_phase0_used_in_answer_v1`, `sleep_phase1_extract_v1`, `sleep_phase2_resolve_v1`, `sleep_phase3_compress_v1`: без `oneOf`, без `tools`, `additionalProperties: false`, все `required`, без `'supersedes'` в `add_edges`, без `n1_full` в Phase 3)
  - Расширение `src/ai_memory/llm/prompts.py` (промпты `Phase 0–3`, вкл. правило короткого подтверждения `«да, фиксируем»` с цитатой из `role='user'` и правило сохранения обоих `rationale` при слиянии `rejected_option`)
  - `src/ai_memory/pipelines/sleep.py` (упаковщик батча `≤ 40` событий / `6000` токенов по границам логического хода с гарантией `>= 1` целого хода, `bisect` строго на `P0`/`P1`, opt-in `drop_invalid_ops_after_max_retries`, `Phase 0–4` со строгими порядками массивов, `nodes.created_event_seq = max(event_seq sources)` и `last_activated_event_seq = created_event_seq`, 2-фазный commit `status='running'` + `l1_committed: true` → `GitSnapshotStore.save` → `committed`/`no_op`, вызов `recover_interrupted_sleep_runs()` из `pipelines/recovery.py`, `--recompress` при `0` pending, защита `series_created_node_ids` и насыщение `sleep_cycles_survived`)
  - `src/ai_memory/pipelines/importer.py` (чистый stdlib: `.md`/Google Docs с UTF-8 BOM, unescape и защитой fenced-блоков, `simple_json`, `chatgpt_json`, скользящий SHA-256 с пустым зерном `""`, `INSERT OR IGNORE`, `--seq-mode turns|session` с инкрементом `event_seq` строго на `cursor.rowcount == 1`, `--dry-run` read-only)
  - Расширение `src/ai_memory/bench/scenarios.py`: добавление сценариев **`S01`, `S04`, `S05`, `S06`, `S08`, `S10`, `S11`, `S12`, `S13`, `S14`** в режиме `deterministic` (`14/15` активны в `tests/acceptance/test_s01_s15.py`)
- **Гейтовые тесты (`tests/integration/` + `tests/acceptance/`):**
  - `test_sleep_pipeline.py` — полный цикл `P0–P4`, `bisect` на P0/P1 (и отсутствие bisect на P2/P3), симуляция аварийного падения во всех 3 точках (до Phase 4 `COMMIT`, после `COMMIT` до `git commit`, после `git commit` до `UPDATE committed`), чистый `no_op`, `--recompress` на `0` pending, `json_object_fallback`, хронология `created_event_seq` при `--seq-mode turns`.
  - `test_importer.py` — Google Docs `v1 → v2` (кодовые блоки, экранирование, повторы `«ок»`), `simple_json`, `chatgpt_json`, `--seq-mode turns` vs `session`, нулевой тик `event_seq` на повторном импорте, `--dry-run`.
  - `tests/acceptance/test_s01_s15.py` — `14/15` сквозных сценариев (`S01–S14`).
- **Покрытие `S01–S15` (deterministic):** `S01–S14` (`14/15` в `src/ai_memory/bench/`) + `json_object_fallback` из `S15`.

---

### Этап 5. Портативность профилей (`profile_io.py`), CLI-харнес (`cli/main.py`) и честные `15/15` deterministic `bench`

**Цель:** завершить все I/O-адаптеры профиля, единый CLI-интерфейс из 13 команд (включая `ai-memory bench`) и довести `src/ai_memory/bench/` до полных `15/15 PASS` в режиме `deterministic`.

- **Модули и файлы:**
  - `src/ai_memory/storage/profile_io.py` (параметризованный `VACUUM INTO ?` во временный файл + `os.replace`, запрет экспорта поверх открытой БД и при `status = 'running'`, `--bundle .zip`, изолированная staging-проверка для `attach`, защита от `zip-slip`/симлинков/`gitdir:`-файла, чистая Python allowlist-санитизация `snapshots/.git/` с сохранением `packed-refs` + `git fsck --strict` + `git reset --mixed HEAD`, очистка старых `-wal`/`-shm`/`snapshots/` при `--force` строго после staging, настройка `snapshot_base_sleep_run_id` для одиночного `.db` vs сохранение для `--bundle`)
  - `src/ai_memory/cli/main.py` (чистый `argparse`: 13 команд `init`, `chat`, `sleep`, `diff`, `history`, `rollback`, `import`, `l0`, `conflicts`, `node`, `config`, `profile`, `bench`; общие флаги `--data-dir`, `--config`, `--json`; REPL-команды `/sleep`, `/trace`, `/status`, `/exit`; предупреждение при импорте `> 50` ходов без `--seq-mode`; `bench` напрямую вызывает `src/ai_memory/bench/runner.py` без импорта из `tests/`)
  - Завершение `src/ai_memory/bench/scenarios.py`: добавление **`S15`** (`VACUUM INTO` / `attach`, Windows-пути `#`/`%`, `.lock`, `json_object_fallback`) → полные **`15/15`** в `deterministic`
- **Гейтовые тесты (`tests/integration/` + `tests/acceptance/`):**
  - `test_profile_io.py` — экспорт `VACUUM INTO ?` в путь с `#`/`%`/пробелами, отказ при `status = 'running'`, вредоносные `.zip` (`..`, symlink, `.git/commondir`, `.git`-файл `gitdir:`, `objects/info/alternates`), валидный GC-репозиторий с `packed-refs`, одиночный `.db` `attach` + граница `rollback`.
  - `test_cli.py` — прогон всех 13 команд с `--json` (вкл. `ai-memory bench --mode deterministic --json`), `config set`, `l0`, `conflicts resolve/dismiss`, `rollback` с подтверждением `y/N` / `--yes`.
  - `tests/acceptance/test_s01_s15.py` — полный набор **`S01–S15`** (`15/15 PASS`).
- **Покрытие `S01–S15`:** честные **`15/15 PASS`** через `ai-memory bench --mode deterministic` и `pytest`.

---

### Этап 6. Живая валидация `bench --mode live` на LM Studio, калибровка промптов и финализация MVP

**Цель:** подключить живой режим `--mode live` в `src/ai_memory/bench/`, подтвердить прохождение всех 15 структурных инвариантов против локального LM Studio (`Qwen4-35B-A3B`), откалибровать промпты и подготовить `README.md`.

- **Модули и файлы:**
  - Расширение `src/ai_memory/bench/{runner.py,scenarios.py}`: подключение живого режима `--mode live` (`OpenAICompatClient` к LM Studio API с записью расширенных метрик retry/таймингов/токенов в JSON-отчёт и строго структурными инвариантами БД/Trust Ring/счётчиков/`conflicts`/`expand_node`/JSON Schema `≤ 3 retry` без хрупкого сравнения формулировок LLM)
  - Точечная калибровка `src/ai_memory/llm/prompts.py` по фактическому отчёту `bench_live.json` (без изменения архитектуры и контрактов)
  - `README.md` (установка `pip install -e .[dev]`, подключение локального LM Studio, краткий справочник 13 команд CLI и запуск `pytest` / `bench`)
- **Финальная приёмка этапа:**
  1. `pytest` (`unit` + `integration` + `tests/acceptance/test_s01_s15.py` в `deterministic`, `15/15 PASS`).
  2. Живой прогон `ai-memory bench --mode live --report bench_live.json` против локального **LM Studio** (`Qwen4-35B-A3B` и опционально контрольный замер на младшей модели 7B–14B): анализ retry, таймингов фаз и `Zero-Inject Gate`.
  3. Финальный Code Critic Gate и коммит готового MVP на ветке `dev`.

---

## Матрица покрытия приёмочных сценариев `S01–S15`

| Сценарий | Краткое содержание | Базовое покрытие (этап) | Полный E2E `deterministic` | Живой прогон `live` (LM Studio) |
| --- | --- | --- | --- | --- |
| **S01** | Полный цикл + морфология RU/EN + аббревиатуры | Этап 1, 3 | Этап 4 | Этап 6 |
| **S02** | Zero-Inject Gate (малый и средний корпус) | Этап 3 | Этап 3 | Этап 6 |
| **S03** | Санитайзер FTS5 на враждебном вводе | Этап 1 | Этап 3 | Этап 6 |
| **S04** | Trust Ring (`U > T > A`), `evidence_quote`, карантин `draft_id` | Этап 2 | Этап 4 | Этап 6 |
| **S05** | Короткое подтверждение пользователя (`«да, фиксируем»`) | Этап 4 | Этап 4 | Этап 6 |
| **S06** | `rejected_option` против «Дня сурка» | Этап 2 | Этап 4 | Этап 6 |
| **S07** | Градиент `N1/N2/beacon`, `expand_node`, анти-эхо, редирект `merged` | Этап 3 | Этап 3 | Этап 6 |
| **S08** | Отложенный `used_in_answer` без двойного `co_activation_count` | Этап 3 | Этап 4 | Этап 6 |
| **S09** | «Слепое пятно» до сна (`events_fts` pending) + `ContextStatus` | Этап 3 | Этап 3 | Этап 6 |
| **S10** | Управляемый `L0` (кандидаты, `pin`/`dismiss`, защита, мягкий порог) | Этап 2, 3 | Этап 4 | Этап 6 |
| **S11** | Двухканальная дедупликация, заморозка текстов, `distinct_pairs` | Этап 2 | Этап 4 | Этап 6 |
| **S12** | Забывание Модели 3 (ACT-R, retention floor `15`, мостики, `restore`) | Этап 2 | Этап 4 | Этап 6 |
| **S13** | Чистый `no_op`, ленивые чекпоинты, `rollback`, crash recovery | Этап 2 | Этап 4 | Этап 6 |
| **S14** | Идемпотентный импорт `.md`/Google Docs/`.json` + многобатчевый сон | Этап 4 | Этап 4 | Этап 6 |
| **S15** | Портативность (`VACUUM INTO`/`attach`), Windows-пути, `.lock`, fallback | Этап 1, 4 | Этап 5 | Этап 6 |
