# ai-memory

Локальная активная графовая память (`L0` / `L1` / `L2`) для локальных ИИ-агентов поверх Python `3.12+`, встроенного SQLite (`WAL`, `FTS5`, `JSON1`), локального `git` и OpenAI-совместимого API (LM Studio).

Подробная спецификация архитектуры: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). План реализации MVP: [`docs/ROADMAP_MVP.md`](docs/ROADMAP_MVP.md).

---

## Ключевые свойства MVP

- **Три слоя памяти:**
  - `L2` — неизменяемый append-only журнал событий (`events` + лемматизированный `events_fts` с триггерами запрета `DELETE`/`UPDATE` полезной нагрузки).
  - `L1` — активный граф знаний (`nodes`, `node_sources`, `triggers`, `edges`, `distinct_pairs`, `node_activations`, `conflicts`) с версионированием в локальном Git (`snapshots/*.jsonl`) и неразрушающим откатом `rollback`.
  - `L0` — управляемые пользователем закреплённые правила/факты (`l0_status = 'pinned'`), всегда подаваемые целиком на уровне `N1` без автоматического сжатия и без права перезаписи во сне.
- **Кольцо доверия (`U > T > A`) и детерминированный `Tier2Validator`:** модель не может тихо переписать пользовательский факт (`U`) или отклонённый вариант (`rejected_option`) выводом ассистента (`A`) — такие попытки маршрутизируются в `conflicts` с карантином черновиков.
- **Онлайн-контур с сохранением Prefix/KV-cache:** статический префикс `[System + L0]` → чистая растущая история (`max_history_tokens = 64000`) → динамический хвост (`<recalled_memory>` + read-only `<recent_unconsolidated_events>` + `<user_message>`), `Zero-Inject Gate`, волны активации и единственный инструмент `expand_node(node_id)`.
- **Офлайн-консолидация (`SleepPipeline`, Phase 0–4):** изолированные фазы со строгими плоскими JSON Schema (без `oneOf` и без `tools`), двухканальная дедупликация, звездообразное сжатие `N1 → {N2, beacon}`, событийное забывание Модели 3 (ACT-R с `cluster_retention_floor = 15`) и 2-фазный crash-safe коммит в SQLite + Git.
- **Минимальные зависимости:** только pure Python (`pymorphy3`, `simplemma`, `httpx`; dev: `pytest`), без векторных БД и `/v1/embeddings`.

---

## Установка

Требования: **Python `>= 3.12`**, установленный локальный **`git`**.

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
```

Проверка установки:

```bash
ai-memory --help
pytest -v
ai-memory bench --mode deterministic
```

---

## Подключение локального LM Studio

Создайте локальный конфиг, например `ai-memory.toml` (храните его вне Git, если используете собственный токен):

```toml
data_dir = "./my_profile"

[solver_llm]
base_url = "http://127.0.0.1:1235/v1"
model = "qwen/qwen4-35b-a3b"
api_key = "lm-studio"
temperature = 0.2
connect_timeout_sec = 10.0
read_timeout_sec = 360.0
structured_mode = "json_schema"

[archivist_llm]
base_url = "http://127.0.0.1:1235/v1"
model = "qwen/qwen4-35b-a3b"
api_key = "lm-studio"
temperature = 0.0
connect_timeout_sec = 10.0
read_timeout_sec = 360.0
structured_mode = "json_schema"
```

Рекомендации по настройке LM Studio для thinking-моделей (`Qwen4-35B-A3B` и аналоги):
- **Base URL:** используйте `http://127.0.0.1:<port>/v1` (избегает задержек резолва IPv6 `localhost` на Windows).
- **Context Length (`n_ctx`):** от `16384` и выше (`24586+` комфортно для длинных диалогов и батчей сна).
- **Thinking / Reasoning Budget:** оставьте `reasoning_effort` не заданным в конфиге, если бюджет рассуждений задан на сервере LM Studio; поле `max_tokens` по умолчанию не ограничивается (`None`), чтобы не обрезать JSON после `<think>` (при отключённом *Limit Response Length* в LM Studio можно задать защитный предел вроде `max_tokens = 6144` в `ai-memory.toml`, чтобы редкий цикл повторов при `temperature = 0.0` не висел до таймаута).
- **Таймаут (`read_timeout_sec`):** при частичном GPU-оффлоаде и включённом thinking ставьте `180–360` сек.
- **Серверы без `json_schema` `strict: true`:** переключите `structured_mode = "json_object_fallback"` (адаптер автоматически вшивает схему в system-промпт и деградирует с `json_object` на `text` при HTTP 400 от LM Studio).

---

## Справочник 15 команд CLI (`ai-memory`)

Общие флаги для всех команд (можно указывать до или после подкоманды):
`--data-dir <dir>` (или переменная окружения `AI_MEMORY_DATA_DIR`), `--config <path.toml|json>`, `--json`.

| Команда | Назначение и основные флаги |
| --- | --- |
| `ui` | Локальный Web UI поверх стандартной библиотеки Python (`--host 127.0.0.1`, `--port 8765`, `--no-browser`, `--config`, `--data-dir`, `--benchmarks-dir`). |
| `init` | Идемпотентная инициализация профиля (`memory.db`, `profile.json`, `snapshots/`). |
| `chat` | Интерактивный REPL (`/sleep`, `/trace`, `/status`, `/exit`) или одиночный ход (`--message`, `--session`, `--trace`, `--no-memory`, `--projection`). |
| `sleep` | Офлайн-консолидация (`--max-batches N`, `--force-forgetting` / `--maintenance`, `--recompress compact_k3\|default_k3\|detailed_k3`, `--dry-run`). |
| `diff` | Структурированный diff L1 (`[from_ref] [to_ref\|WORKING] [--raw]`). |
| `history` | История `sleep_runs` с проверкой доступности коммитов в локальном Git (`--limit N`). |
| `rollback` | Неразрушающий откат L1 с ленивым `manual-checkpoint-before-rollback` (`<ref> [--no-requeue] [--yes]`). |
| `import` | Идемпотентный импорт `.md` / Google Docs / `simple_json` / `chatgpt_json` (`<file> [--format auto\|md\|simple_json\|chatgpt_json] [--dry-run] [--no-sleep] [--seq-mode turns\|session] [--speaker-map NAME=ROLE]`). |
| `l0` | Управление закреплённым `L0`: `list`, `candidates`, `pin <id> [--reason]`, `unpin <id> [--dismiss]`, `dismiss <id>`. |
| `conflicts` | Разбор конфликтов Кольца доверия и слияний: `list [--status open\|resolved\|dismissed\|all]`, `show <id>`, `resolve <id> [--note]`, `dismiss <id> [--note]`. |
| `node` | Инспекция и управление узлом: `show <id>`, `restore <id>`, `protect <id> --on\|--off`. |
| `config` | Динамические рантайм-настройки в `kv_state`: `show`, `set <key> <value>` (`max_history_tokens`, `max_l0_tokens`, `total_dynamic_token_budget`, `max_pending_fallback_tokens`, `projection_mode`, `compression_profile`). |
| `profile` | Портативность профилей: `export <dest> [--overwrite] [--bundle]`, `attach <src> --data-dir <dir> [--force]`, `verify`. |
| `bench` | Прогон 15 приёмочных сценариев `S01–S15`: `--mode deterministic\|live`, `--scenario S01,S15`, `--report <file.json>`, плюс переопределения `--base-url`, `--model`, `--read-timeout`, `--structured-mode`. |
| `eval` | Изолированный личный replay-бенчмарк качества памяти (`list`, `cut`, `build-checkpoints`, `run`, `compare`; `--benchmarks-dir`, `--profile realistic_post_sleep\|memory_only\|blind_spot_pending\|all`, `--mode retrieval_only\|retrieval_and_solver`, `--checkpoint-fp`). |

---

## Локальный Web UI (`ai-memory ui`) и безопасность

Локальный веб-интерфейс работает поверх встроенного Python `ThreadingHTTPServer` без `node_modules`, сборщиков и новых runtime-зависимостей (подробнее: [`docs/ui-roadmap.md`](docs/ui-roadmap.md)).

### Запуск

```bash
# С профилем и конфигом <data_dir>/ai-memory.toml по умолчанию:
ai-memory ui --data-dir ./my_profile

# Или с явным конфигом и без автооткрытия браузера:
ai-memory ui --config ./ai-memory.toml --port 8765 --no-browser
```

**Запуск в один клик на Windows:**
- Запустите [`start-ui.cmd`](start-ui.cmd) (профиль по умолчанию `%LOCALAPPDATA%\ai-memory\my_profile` — вне репозитория и облачных папок синхронизации, порт `8765`; можно передать путь к другой папке профиля первым аргументом). Скрипт проверяет `HEAD /api/v1/status`, при необходимости мягко запускает `lms server start` (если `lms` в `PATH`), поднимает `ai-memory ui` в свёрнутом окне на панели задач, определяет дефолтный браузер Windows по `UserChoice` (Chrome → Edge → системный URL) и открывает интерфейс в отдельном изолированном окне (`--user-data-dir=%LOCALAPPDATA%\ai-memory\browser-profile\<chrome|edge> --no-first-run --no-default-browser-check --disable-extensions --app=...`), отрезая сторонние расширения браузера от DOM памяти.
- Для создания ярлыка `ai-memory.lnk` на Рабочем столе (и опционально в меню «Пуск» с флагом `-StartMenu`) выполните [`scripts/create-shortcut.ps1`](scripts/create-shortcut.ps1).

В интерфейсе доступны 5 разделов с единой системой структурированных `?`-поповеров (*Что это · Как работает · На что влияет*) и мини-визуализациями:
1. **Чат** — сайдбар сессий, лента диалога, верхняя полоса контекста (`Окно чата % (X / Y ток.)`, мягкий порог `L0`, `Ждут сна`), меню «Дополнительно» для режимов проекции (`gradient`, `n1_only`, `n2_only`, `beacons_only`) и флага «Без памяти», фоновый «Сон памяти» с `<progress>` и кооперативной остановкой между батчами, раскрываемый инспектор `TurnTrace`.
2. **Ревизия** — управление закреплёнными фактами `L0` и кандидатами (с мягким порогом без автосжатия), поиск и фильтрация узлов `L1` (включая архив), универсальная карточка узла (`node_drawer` с байесовской силой связей, мостиками и шкалой `ACT-R`), разбор конфликтов Кольца доверия и слияний (`resolve` / `dismiss`), «История снов памяти», структурированный/сырой `diff` и двухшаговый неразрушающий `rollback` версий графа `L1` (`plan` → `execute` с автоматическим `manual-checkpoint-before-rollback`).
3. **Импорт и бэкапы** — потоковый импорт `.md` / Google Docs / `.json` с обязательным read-only предпросмотром (`dry-run`), проверкой целостности (`verify`), скачиванием `.db` / `.zip` и восстановлением (`attach --force`).
4. **Бенчмарк** — изолированный личный replay-бенчмарк поверх `%LOCALAPPDATA%\ai-memory\benchmarks` (или `--benchmarks-dir`), строго отделённый от рабочего профиля `my_profile` и Git-репозитория: A/B сравнение версий `База → Текущий`, единая полоса KPI (`Composite`, `Pass@Prompt`, `Покрытие фактов`, `Signal / Noise`, `Без ложных вбросов`) с надстрочными дельтами модулей (`¹ +expand_node`, `² Ответ Solver`), 4 фиксированные базовые + опциональная Solver серии на графиках «Тренд версий» и «1D-кривая» (`runs/` и `sweeps/`), фоновый запуск `0 LLM` / `+Solver` / сборки чекпоинтов с кооперативной отменой, инспектор кейса с визуальной шкалой `Zero-Inject Gate` и read-only просмотром узлов напрямую из SQLite-чекпоинта.
5. **Настройки** — 4 логические секции без дублей (подключение `Solver`/`Archivist` с проверкой `GET /v1/models`, окно чата и бюджеты памяти с живой SVG-полосой, параметры ретривера и `Zero-Inject Gate`, параметры сна памяти, сжатия и забывания `ACT-R`) и единая кнопка «Сохранить настройки», атомарно обновляющая `ai-memory.toml` и живые лимиты в `memory.db` (`kv_state`).

### Модель безопасности локального сервера

- **Только loopback:** сервер принимает только `127.0.0.1`, `localhost` или `::1` — попытка привязки к внешнему интерфейсу (`0.0.0.0`) отклоняется на старте.
- **Защита от DNS rebinding и CSRF:** строгий allowlist заголовка `Host`, отсутствие CORS, случайный 256-бит токен процесса `X-AI-Memory-Token` и проверка `Origin` / `Sec-Fetch-Site` на всех мутирующих запросах (`POST`/`PUT`/`PATCH`/`DELETE`), строгий `Content-Security-Policy` без inline-скриптов/стилей.
- **Гигиена секретов и приватности:** `api_key` никогда не отдаётся в `GET /api/v1/config` в открытом виде, не отправляется на изменённый `base_url` при проверке подключения и редактируется в текстах ошибок фоновых задач. По умолчанию используется локальный LM Studio; при указании внешнего `https://` интерфейс явно предупреждает о передаче данных диалогов за пределы устройства.
- **Изоляция хранения и браузера:** рабочий профиль рекомендуется хранить вне репозитория и папок облачной синхронизации (например, в `%LOCALAPPDATA%\ai-memory\my_profile`, как делает `start-ui.cmd` по умолчанию); `ai-memory.toml` и `ai-memory.toml.bak` никогда не включаются в `.zip`-бэкап (`profile export --bundle`) и не затираются при восстановлении (`profile attach --force`). Смена `data_dir` через Web API заблокирована (только через `--data-dir` / `--config` при запуске). Для защиты от сторонних расширений браузера `start-ui.cmd` запускает Edge/Chrome в выделенном профиле с `--disable-extensions`.

---

## Быстрый старт и бенчмарк

```bash
# 1. Инициализация нового профиля
ai-memory init --data-dir ./demo_profile

# 2. Одиночный ход диалога и офлайн-сон
ai-memory chat --config ai-memory.toml --message "Зафиксируй: проект использует SQLite WAL." --trace
ai-memory sleep --config ai-memory.toml

# 3. Просмотр изменений и истории
ai-memory diff --data-dir ./demo_profile
ai-memory history --data-dir ./demo_profile

# 4. Запуск приёмочного стенда (S01–S15)
ai-memory bench --mode deterministic
ai-memory bench --mode live --base-url http://127.0.0.1:1235/v1 --model qwen/qwen4-35b-a3b --read-timeout 360 --report bench_live.json
```

### Тестирование

```bash
# Полный набор юнит-, интеграционных и приёмочных тестов (deterministic)
pytest -v
```

---

## Лицензия и сторонние данные

- Исходный код `ai-memory` распространяется под лицензией **MIT** ([`LICENSE`](LICENSE)).
- Встроенный компактный частотный словарь лемм `src/ai_memory/nlp/data/ru_en_zipf.zlib` (~108 КБ, используется для непрерывной оценки информативности токенов без дополнительных runtime-зависимостей) является производным набором данных от `HermitDave/FrequencyWords` (`ru_50k` / `en_50k`, OpenSubtitles 2018) и распространяется отдельно под лицензией **CC BY-SA 4.0** — подробности и воспроизводимый генератор (`scripts/build_ru_en_zipf.py`) указаны в [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
