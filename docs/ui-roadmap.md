# План реализации локального Web UI (`ai-memory ui`)

> **Основание:** релиз MVP `v0.1.0` (`584db15`), [`docs/ARCHITECTURE.md`](./ARCHITECTURE.md) (`v1.0`), ветка `dev`.
> **Дата:** 26.12.2026
> **Цель:** добавить локальный веб-интерфейс (`ai-memory ui`) поверх существующих портов и пайплайнов ядра без `node_modules`, сборщиков, новых runtime-зависимостей и без изменения схемы SQLite DDL `v1`.

---

## 1. Архитектура, стек и инварианты

### 1.1 Стек и граница модулей (`0` новых зависимостей)
- **Команда CLI (14-я команда в `cli/main.py`):**
  ```bash
  ai-memory ui [--config path.toml] [--data-dir dir] [--host 127.0.0.1] [--port 8765] [--no-browser]
  ```
- **Сервер:** чистый Python `3.12+` stdlib — `http.server.ThreadingHTTPServer` + `BaseHTTPRequestHandler` + `importlib.resources` для раздачи встроенной статики (`src/ai_memory/ui/static/`, прописанной в `pyproject.toml` через `[tool.setuptools.package-data]`).
- **Фронтенд:** семантический HTML5 + современный CSS (CSS Variables, Grid, `<dialog>`, `popover`, `<details>`, `<progress>`, `color-scheme`) + нативные ES-модули (`type="module"`). Без `node_modules`, без CDN, без `innerHTML`/`outerHTML`/`eval` (только `textContent` и DOM API).
- **Тонкие адаптеры поверх ядра:** роуты `ui/handlers/` делегируют всю бизнес-логику существующим `TurnPipeline`, `SleepPipeline`, `ImportPipeline`, `profile_io`, `recovery`, `SQLiteStore`, `GitSnapshotStore` (без дублирования правил Trust Ring, ACT-R, rollback и валидации).

### 1.2 Потокобезопасность, блокировки и фоновые задачи
- **Короткоживущий `SQLiteStore` на запрос/задачу:** `sqlite3` открывается per-request/per-worker (`with SQLiteStore(...) as store:`), исключая ошибки `check_same_thread`. В режиме WAL read-only `GET`-запросы (`status`, `sessions`, `l0`, `conflicts`, `history`, `diff`, `nodes`) выполняются без блокировки даже во время идущего `sleep` или `chat`. `RuEnTextAnalyzer` переиспользуется как потокобезопасный синглтон (`_MORPH_LOCK`).
- **Единый `JobManager` + `<data_dir>/.lock`:** внутрипроцессный `JobManager` (`threading.Lock`) сериализует мутирующие/долгие операции (`chat_turn`, `sleep`, `import_apply`, `profile_attach`, `rollback`, `config_file_save`) и мгновенно возвращает `409 Conflict` с метаданными активной задачи (без 5-секундного зависания на файле `.lock`). Межпроцессный `<data_dir>/.lock` сохраняется на всех операциях для защиты от параллельного CLI.
- **Polling вместо SSE на `ThreadingHTTPServer`:** прогресс длительных задач (`chat` thinking-модели 20–180 с, многобатчевый `sleep` 1–15 мин) отслеживается через `GET /api/v1/jobs/{job_id}` (опрос каждые `1.0–1.5 с` только пока `status == "running"`, `0` запросов в простое) и `GET /api/v1/jobs/active` при перезагрузке страницы. Это не удерживает потоки и пул из 6 соединений HTTP/1.1, работает с CSRF-заголовками и переживает F5/смену вкладки.
- **Потоковая загрузка файлов без удаляемого `cgi`:** в Python `3.12+` (`cgi` удалён в `3.13`) файлы (`.md`, `.json`, `.db`, `.zip`) принимаются сырым потоком `Content-Type: application/octet-stream` со строгим `Content-Length` (лимит `16 MiB` для импорта диалогов, `512 MiB` для `profile attach`, стриминг чанками `64 KiB` во временный файл без загрузки в RAM) и параметрами в query/заголовках.

### 1.3 Безопасность локального сервера
- **Только loopback:** разрешены исключительно `127.0.0.1` / `localhost` / `::1`; запуск с не-loopback `--host` (`0.0.0.0`) отклоняется на старте.
- **Защита от DNS rebinding и CSRF:**
  - проверка заголовка `Host` по строгому allowlist (`127.0.0.1:<port>`, `localhost:<port>`, `[::1]:<port>`);
  - отсутствие `Access-Control-Allow-Origin` (никакого CORS);
  - все мутирующие запросы (`POST`/`PUT`/`PATCH`/`DELETE`) требуют `X-AI-Memory-Token` (случайный 256-бит токен процесса из `<meta name="csrf-token">` в `GET /`) и валидацию `Origin` / `Sec-Fetch-Site` (`same-origin` при наличии).
- **Обязательные заголовки ответов:**
  - `Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'`
  - `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, `Cache-Control: no-store` на `/api/v1/*`.
- **Гигиена секретов и приватности:** `api_key` никогда не отдаётся в `GET /api/v1/config` в открытом виде (только `api_key_set`, `api_key_masked`, `api_key_is_default`) и не логируется; пустое/опущенное `api_key` при сохранении не затирает существующий ключ. При проверке `POST /api/v1/llm/probe` старый сохранённый `api_key` никогда не отправляется на новый `base_url` (отличный от сохранённого), а сам `base_url` валидируется строго по схеме `http` (только loopback) / `https` без встроенных credentials. При смене `base_url` с локального loopback на внешний `https://` UI явно предупреждает о передаче данных диалогов/памяти на сторонний сервер.

### 1.4 Разведение `ai-memory.toml` и рантайм-настроек `kv_state`
- **`ai-memory.toml` (файл конфигурации):** `data_dir` (в UI только для чтения; смена профиля выполняется через `--data-dir` / `--config` при запуске сервера), `solver_llm`, `archivist_llm`, параметры `sleep`, `compression`, `retrieval`, `forgetting`, дефолты `projection`. Сохраняется детерминированным stdlib-сериализатором `dump_config_toml()` с обязательной round-trip проверкой `tomllib.loads` → `load_config` перед атомарным `tmp + os.replace` (при первом перезаписывании вручную созданного файла сохраняется разовая резервная копия `<config>.bak`). Если `ai-memory ui` запущен только с `--data-dir`, целевой путь по умолчанию — `<data_dir>/ai-memory.toml`. **Инварианты портативности:** `profile export --bundle` никогда не включает `ai-memory.toml` / `ai-memory.toml.bak`, а `profile attach --force` никогда не затирает и не удаляет их.
- **`kv_state` (живые настройки профиля в `memory.db`):** 6 рантайм-ключей (`max_history_tokens`, `max_l0_tokens`, `total_dynamic_token_budget`, `max_pending_fallback_tokens`, `projection_mode`, `compression_profile`), которые имеют приоритет над `ai-memory.toml` в `TurnPipeline` и применяются немедленно. В UI оба слоя явно разведены и синхронизированы, чтобы не возникало расхождения между файлом и активной БД.

### 1.5 Точечные неинвазивные дополнения ядра (без изменения DDL `v1`)
1. `config.py`: `dump_config_toml(cfg)` и `save_config_toml(path, cfg)` (этап U1).
2. `storage/sqlite_store.py` + `core/ports.py`: read-only методы `get_profile_summary()` (U1), `list_sessions(limit=50)` (U3), `list_nodes(status, trust_tier, l0_status, query, limit, offset)` (U4).
3. `pipelines/sleep.py`: опциональные неразрушающие коллбэки `progress_callback` (номер батча, фаза P0–P4, обработано/осталось событий) и `should_stop` (кооперативная остановка строго между батчами) в `SleepPipeline.run_sleep()` (U3).

### 1.6 Планируемая структура файлов
```text
src/ai_memory/ui/
  __init__.py
  server.py               # ThreadingHTTPServer, CSRF/Host/CSP middleware, роутер, статика
  state.py                # UIContext, JobManager, RAM-буфер последних TurnTrace (до 50)
  handlers/
    system.py             # U1: status, init, config file, runtime kv_state, LLM probe
    profile_import.py     # U2: verify, export, attach, import preview/apply
    chat_sleep.py         # U3: sessions, chat turn job, trace, sleep jobs
    review.py             # U4: L0, nodes, conflicts, history, diff, rollback
  static/
    index.html
    favicon.svg
    styles.css
    js/
      api.js              # fetch + CSRF + единая обработка ошибок
      app.js              # shell, маршрутизация 4 разделов, тема, глобальный статус/polling
      components/
        dialogs.js        # нативный <dialog> для подтверждений
        node_drawer.js    # инспектор узла (U4, также открывается из Trace/Conflicts/Diff)
      views/
        settings.js       # U1
        backup_import.js  # U2
        chat.js           # U3
        review.js         # U4
```

---

## 2. Единый REST API-контракт (`/api/v1/...`)

**Формат ответов:**
- Успех (JSON): `{"ok": true, ...}` (`200 OK` или `202 Accepted` для фоновых задач).
- Бинарный экспорт: `GET /api/v1/profile/export` → поток `application/octet-stream` / `application/zip` с `Content-Disposition: attachment; filename="..."`.
- Ошибка: `{"ok": false, "error": "<ErrorClass>", "code": "<snake_code>", "message": "...", "details": {...}}`.
  - Маппинг кодов: `400` (`ValidationError`, `ConfigError`, `ImportFormatError`), `403` (CSRF/Host/Origin), `404` (`EntityNotFoundError`, `InvalidSnapshotRefError`), `409` (`LockAcquisitionError`, `ConflictStateError`, `active_job_running`), `413` (превышен лимит файла), `502`/`504` (`LLMTransportError`/`LLMTimeoutError`), `500` (непредвиденная ошибка без утечки `api_key`).

| Этап | Метод и путь | Назначение | Параметры / Тело | Ключевой ответ |
| --- | --- | --- | --- | --- |
| **U1** | `GET /api/v1/status` | Сводка профиля, конфига, счётчиков и активной задачи | — | `initialized`, `data_dir`, `config_path`, `profile_id`, `schema_version`, `counts` (`nodes_active`, `l0_pinned`, `l0_candidates`, `open_conflicts`, `pending_events`, `event_seq`, `sleep_cycle_count`), `l0_tokens_used`, `max_l0_tokens`, `l0_budget_exceeded`, `has_uncommitted_diff`, `active_job` |
| **U1** | `POST /api/v1/profile/init` | Идемпотентная инициализация профиля (`init`) | `{}` | `profile_id`, `schema_version`, `head_ref`, `initialized_new_snapshot` |
| **U1** | `GET /api/v1/config` | Чтение `ai-memory.toml` (маскируя `api_key`) + живых `kv_state` (или `null` до `init`) | — | `initialized`, `config_path`, `config_exists`, `data_dir` (read-only), `file_config` (с `api_key_set`/`api_key_masked`), `runtime_settings` (`kv_state` или `null` при неинициализированном профиле) |
| **U1** | `PUT /api/v1/config/file` | Валидация и атомарное сохранение `ai-memory.toml` (`data_dir` read-only) | JSON-секции `solver_llm`, `archivist_llm`, `sleep`, `compression`, `projection`, `retrieval`, `forgetting` (передача иного `data_dir` отклоняется с `400`) | Обновлённый `file_config`, `backup_path` (если создан `.bak`), `warnings` (вкл. внешний `https://`) |
| **U1** | `PATCH /api/v1/config/runtime` | Обновление 1..6 рантайм-ключей `kv_state` | `{"updates": {"max_history_tokens": 64000, ...}}` | Актуальные `runtime_settings` |
| **U1** | `POST /api/v1/llm/probe` | Проверка доступности `GET /v1/models` (без отправки старого `api_key` на новый `base_url`; только `http` loopback / `https`) | `{"target": "solver"\|"archivist", "base_url"?, "api_key"?, "connect_timeout_sec"?}` | `reachable`, `models: [str]`, `configured_model_present`, `latency_ms`, `is_external_https` |
| **U2** | `GET /api/v1/profile/verify` | Read-only проверка целостности БД и `git fsck` | — | `ProfileVerifyResult.to_dict()` |
| **U2** | `GET /api/v1/profile/export` | Скачивание бэкапа (`VACUUM INTO` или `--bundle .zip`) | `?bundle=0\|1` | Бинарный поток `.db` или `.zip` (`409` при `running` снах или занятом `.lock`) |
| **U2** | `POST /api/v1/profile/attach` | Подключение/восстановление `.db` или `.zip` целиком | Raw body (`application/octet-stream`), `?filename=...&force=0\|1` | `ProfileAttachResult.to_dict()` (`409` без `force=1` на непустой `data_dir`) |
| **U2** | `POST /api/v1/import/preview` | Read-only `dry-run` предпросмотр импорта `.md`/`.json` | Raw body (`application/octet-stream`), `?filename=...&format=auto\|md\|simple_json\|chatgpt_json&seq_mode=turns\|session` + опц. `X-Speaker-Map` (JSON) | `ImportReport` (`dry_run=true`, `inserted_count`, `duplicate_count`, `logical_turns_parsed`, `estimated_tokens`, `estimated_sleep_batches`, `roles_breakdown`, `warnings`) |
| **U2** | `POST /api/v1/import/apply` | Идемпотентный импорт в L2 (`run_sleep=false` в U2; в U3 опц. `&start_sleep=1`) | Raw body + те же query-параметры (`+start_sleep=0\|1` в U3) | `ImportReport` (`+sleep_job_id` в U3) |
| **U3** | `GET /api/v1/jobs/active` | Текущая выполняемая задача + последние 5 завершённых | — | `active_job`, `recent_jobs` |
| **U3** | `GET /api/v1/jobs/{job_id}` | Статус и прогресс фоновой задачи (`chat_turn` / `sleep`) | — | `job_id`, `kind`, `status` (`running`\|`completed`\|`failed`\|`cancelled`), `progress` (`percent`, `stage`, `batch_index`, `batches_total`, `phase`, `elapsed_sec`, `eta_sec`), `result`, `error` |
| **U3** | `POST /api/v1/jobs/{job_id}/cancel` | Кооперативная остановка `sleep` после текущего батча | `{}` | `cancel_requested: true` (`400` для неотменяемой задачи) |
| **U3** | `GET /api/v1/sessions` | Список диалоговых сессий | `?limit=50` | `sessions: [{session_id, title, source, turn_count, last_event_at}]` |
| **U3** | `GET /api/v1/sessions/{session_id}/messages` | История чистых ходов сессии + доступные метаданные trace | `?limit=200` | `messages: [{event_id, event_seq, role, content, created_at, shown_n1_n2_ids, shown_beacon_ids, has_full_trace}]` |
| **U3** | `POST /api/v1/chat/turns` | Запуск онлайн-хода `TurnPipeline` в `JobManager` | `{"session_id", "message", "no_memory"?, "projection_mode"?}` | `202 Accepted` `{job_id}` (по завершении `result`: `answer`, `context_status`, `trace`) |
| **U3** | `GET /api/v1/traces/{assistant_event_id}` | Полный `TurnTrace` из RAM-буфера (или fallback из `metadata_json`) | — | `full_trace_available`, `trace` |
| **U3** | `GET /api/v1/sleep/plan` | Read-only план сна (`dry_run=true`) | `?max_batches=...` | `pending_events`, `estimated_tokens`, `planned_batches`, `estimated_sleep_minutes` |
| **U3** | `POST /api/v1/sleep/start` | Запуск фонового `SleepPipeline` | `{"max_batches"?, "force_forgetting"?, "recompress_preset"?}` | `202 Accepted` `{job_id}` (по завершении `result`: `SleepSeriesReport`) |
| **U4** | `GET /api/v1/l0` | Активные `L0 pinned` + `L0 candidates` + расчёт мягкого бюджета | — | `pinned`, `candidates`, `l0_tokens_used`, `max_l0_tokens`, `l0_budget_exceeded` |
| **U4** | `POST /api/v1/l0/{node_id}/pin` | Закрепить узел в `L0` | `{"reason"?}` | `node`, `l0_tokens_used`, `l0_budget_exceeded`, `warnings` |
| **U4** | `POST /api/v1/l0/{node_id}/unpin` | Снять узел с `L0` | `{"dismiss"?: false}` | `node`, `l0_tokens_used` |
| **U4** | `POST /api/v1/l0/{node_id}/dismiss` | Отклонить кандидата `L0` | `{}` | `node` |
| **U4** | `GET /api/v1/nodes` | Поиск и фильтрация узлов L1 (в т.ч. `archived`) | `?status=active\|archived\|merged\|all&tier=U\|T\|A&q=...&limit=50&offset=0` | `total`, `nodes` |
| **U4** | `GET /api/v1/nodes/{node_id}` | Полная карточка узла (`get_node_with_neighbors` + активации) | — | `node`, `triggers`, `sources`, `outgoing_edges`, `incoming_edges`, `neighbor_nodes`, `activations` |
| **U4** | `POST /api/v1/nodes/{node_id}/restore` | Восстановить архивный узел (`manual_restore`) | `{}` | `node` |
| **U4** | `POST /api/v1/nodes/{node_id}/protect` | Переключить защиту от вытеснения (`is_eviction_protected`) | `{"protected": true\|false}` | `node` |
| **U4** | `GET /api/v1/conflicts` | Список конфликтов Trust Ring и слияний | `?status=open\|resolved\|dismissed\|all` | `count`, `conflicts` (с обогащёнными заголовками `node_a`/`node_b`) |
| **U4** | `POST /api/v1/conflicts/{id}/resolve` | Одобрить отложенную операцию (с проверкой `active`) | `{"note"?}` | `conflict` |
| **U4** | `POST /api/v1/conflicts/{id}/dismiss` | Отклонить конфликт (пишет `distinct_pairs` для слияний) | `{"note"?}` | `conflict` |
| **U4** | `GET /api/v1/history` | История `sleep_runs` + доступность отката и `HEAD` | `?limit=30` | `head_ref`, `snapshot_base_sleep_run_id`, `runs` |
| **U4** | `GET /api/v1/diff` | Структурированный diff L1 (и опциональный `raw_diff`) | `?from=...&to=...&raw=0\|1` | `SnapshotDiff` (обогащённый заголовками затронутых узлов) |
| **U4** | `POST /api/v1/rollback/plan` | Read-only план отката (4 правила, предупреждения, `has_manual_changes`) | `{"ref", "requeue_events": true}` | `RollbackPlan` |
| **U4** | `POST /api/v1/rollback/execute` | Неразрушающий откат L1 (строго по `target_sha` из плана) | `{"target_sha", "requeue_events": true}` | `RollbackResult` |

---

## 3. Требования к строго минималистичному UI

- **Информационная архитектура (4 раздела, без «пустых заглушек»):** `Чат` (U3) · `Ревизия` (U4) · `Импорт и Бэкапы` (U2) · `Настройки` (U1). На этапах U1 и U2 в навигации отображаются только реализованные экраны.
- **Компактная шапка (`< 56px`, `< 12%` экрана):** логотип + навигация + тихий статус профиля (`pending`, бейдж `open_conflicts > 0`, компактный бейдж активного фонового сна) + переключатель темы (`Светлая` / `Тёмная` / `Системная`).
- **Бюджет первого экрана (`1440×900` и `1280×800`):** не более `2` главных взаимодополняющих блоков на вкладку; второстепенные настройки и сырые JSON/diff убраны в `<details>/<summary>` и `popover`; внутри `Ревизии` — единый segmented-переключатель (`L0 и узлы` | `Конфликты` | `История и Rollback`), без визуального графа-паутины.
- **Анти-шум:** без цветных свечений, градиентного текста, emoji вместо иконок, лишних подзаголовков под `<h1>/<h2>`, точек в коротких лейблах/кнопках и `UPPERCASE` с широкой разрядкой. Единое семейство строгих SVG-иконок и оригинальный `favicon.svg`.
- **Токены, ритм и типографика:** CSS-переменные отступов (`--section-gap`, `--card-gap`, `--line-gap`) и вложенных радиусов (`outer - padding >= 4px`); `rem` + безразмерный `line-height: 1.5`; `font-variant-numeric: tabular-nums` для токенов, счётчиков, процентов и таймингов; `max-inline-size: 60ch` для читаемых текстов; `100%`/`100dvw` (запрет `100vw`); `color-mix(in oklab, ...)` (запрет `in oklch`); `overflow: clip`; `scrollbar-gutter: stable`; `overscroll-behavior: contain`.
- **Нативные веб-примитивы и доступность (Modern Web Guidance):**
  - подтверждения опасных/необратимых операций (`attach --force`, `rollback`, `unpin`, `dismiss`) — через нативный `<dialog>` (`showModal()`, `autofocus` на безопасной «Отмене», `dialog:modal`/`::backdrop { overscroll-behavior: contain }`, `display` строго в `dialog[open]`, сброс `returnValue`);
  - подсказки и выпадающие меню — через `popover` (без `aria-haspopup` на триггере) с привязкой к кнопке и явным закрытием;
  - прогресс сна и загрузок — через нативный `<progress value max="100">` + анонс завершения в `role="status"` (без фокуса на `<progress>`);
  - валидация форм на `blur`/`submit`, очистка ошибки на `input`, `:user-invalid` + `aria-describedby`, проверка `KeyboardEvent.isComposing` для `Enter` в чате, не блокировать `paste` для `api_key`;
  - контраст `≥ 4.5:1` (текст) и `≥ 3:1` (границы, иконки, `:focus-visible`) в обеих темах, статусы всегда с иконкой/текстом (не только цветом), `@media (forced-colors: active)` и `@media (prefers-reduced-motion: reduce)`.
- **Безопасные дефолты:** локальный LM Studio по умолчанию; при редактировании `L0` превышение `max_l0_tokens` показывается мягким предупреждением (без автосжатия L0); перед `import`, `attach --force` и `rollback` всегда показывается предпросмотр последствий.

---

## 4. Поэтапный план реализации (`U1` → `U4`)

### Этап U1. Каркас сервера, Shell UI и Настройки (`ai-memory.toml` + `kv_state`)
- **Бэкенд и CLI:**
  - `config.py`: `dump_config_toml()`, `save_config_toml()` с round-trip проверкой и разовым `.bak`.
  - `storage/sqlite_store.py`: read-only `get_profile_summary()`.
  - `ui/server.py`, `ui/state.py`, `ui/handlers/system.py`: `ThreadingHTTPServer` (loopback-only), Host/Origin/CSRF/CSP middleware, раздача статики, эндпоинты U1 (`status`, `profile/init`, `config`, `config/file`, `config/runtime`, `llm/probe`).
  - `cli/main.py`: команда `ai-memory ui` (`--host`, `--port`, `--no-browser`, `--config`, `--data-dir`).
  - `pyproject.toml`: `[tool.setuptools.package-data]` для статики UI.
- **Фронтенд:**
  - `index.html`, `favicon.svg`, `styles.css` (единая дизайн-система светлой и тёмной тем), `js/api.js`, `js/app.js`, `js/components/dialogs.js`, `js/views/settings.js`.
  - Экран **Настройки** (2 блока на первом экране):
    1. *Подключение LLM (`ai-memory.toml`)* — профили Solver / Archivist (в основной карточке без скрытия в `<details>`: `base_url`, `model`, маскированный `api_key`, `temperature`, `max_tokens`, `read_timeout_sec`, `structured_mode`), read-only отображение `data_dir` и `config_path`, кнопка **«Проверить подключение»** (`GET /v1/models` без отправки старого `api_key` на новый `base_url`, с подстановкой доступных моделей и явным предупреждением при внешнем `https://`).
    2. *Живые лимиты памяти (`kv_state`)* — 6 рантайм-параметров с немедленным сохранением и понятными диапазонами (для неинициализированного профиля `GET /api/v1/config` возвращает `runtime_settings: null`, а форма показывает явное состояние до инициализации); в свёрнутом `<details>` — расширенные параметры `sleep` / `compression` / `forgetting` из `ai-memory.toml`.
  - Баннер/кнопка `Инициализировать профиль`, если `memory.db` в `data_dir` ещё не создан.
- **Приёмка U1:**
  - `tests/integration/test_ui_u1.py`: все U1 API-эндпоинты, round-trip запись `ai-memory.toml` + `.bak`, `data_dir` read-only (`400` на попытку сменить через API), маскирование `api_key`, запрет отправки старого `api_key` на новый `base_url` в `llm/probe` и валидация `http`/`https`, `GET /api/v1/config` на неинициализированном профиле (`runtime_settings: null`), отказ при не-loopback host, отказ `403` без CSRF / с чужим `Host`/`Origin`, CSP/security headers, mock `/v1/models`, `pytest` без регрессий (`108+` тестов).
  - `node ui_rule_check.mjs` → `OK`.
  - Code Critic Gate → `VERDICT: PASS`.
  - UI Visual Critic (светлая и тёмная темы, `1440×900` + `1280×800`, неинициализированный и инициализированный профиль) → `VERDICT: PASS`.

### Этап U2. Импорт диалогов и Управление бэкапами профиля
- **Бэкенд:**
  - `ui/handlers/profile_import.py`: эндпоинты U2 (`profile/verify`, `profile/export` со скачиванием `.db`/`.zip`, потоковый `profile/attach` с проверкой лимита и `force`, потоковые `import/preview` и `import/apply`).
- **Фронтенд:**
  - `js/views/backup_import.js` (вкладка **Импорт и Бэкапы**, 2 блока на первом экране):
    1. *Импорт диалогов (`.md` / Google Docs / `.json`)* — выбор файла, опции формата, `seq_mode` (`turns` vs `session` с понятной подсказкой про шкалу ACT-R) и опциональный `speaker_map` в `<details>`; шаг 1 — безопасный `Предпросмотр (dry-run)` (новые/дубликаты/роли/оценка батчей/предупреждения), шаг 2 — кнопка `Импортировать в L2`.
    2. *Профиль и бэкапы* — статус проверки (`verify`), быстрый экспорт `.db` (лёгкий снимок) и `.zip` (полный бэкап с историей Git), безопасное подключение/восстановление (`attach`) с нативным `<dialog>` подтверждения при замене существующего профиля (`force`).
- **Приёмка U2:**
  - `tests/integration/test_ui_u2.py`: `verify`, скачивание `.db` и `.zip` (проверка валидности загруженного файла), `attach` в пустой и занятый `data_dir` (`409` без `force`, успех с `force`), отказ `413` при превышении лимита, `import/preview` (строго read-only) и идемпотентный `import/apply` (`v1 → v2`, `0` тиков на повторе), `409` при `running`-сне.
  - `node ui_rule_check.mjs` → `OK`.
  - Code Critic Gate → `VERDICT: PASS`.
  - UI Visual Critic (вкладка `Импорт и Бэкапы` + превью импорта + модалка подтверждения `attach --force`) → `VERDICT: PASS`.

### Этап U3. Чат, фоновый `sleep` и инспектор `TurnTrace`
- **Бэкенд:**
  - `storage/sqlite_store.py`: `list_sessions(limit=50)`.
  - `pipelines/sleep.py`: опциональные `progress_callback` и `should_stop` (между батчами).
  - `ui/state.py`: RAM-кольцевой буфер `TurnTrace` (последние 50 ходов) и полноценная поддержка длительных задач `chat_turn` и `sleep` в `JobManager`.
  - `ui/handlers/chat_sleep.py`: `sessions`, `sessions/{id}/messages`, `chat/turns` (`202`), `traces/{event_id}`, `sleep/plan`, `sleep/start` (`202`), `jobs/active`, `jobs/{id}`, `jobs/{id}/cancel`; подключение опционального `start_sleep=1` в `import/apply`.
- **Фронтенд:**
  - `js/views/chat.js` (вкладка **Чат** — стартовая по умолчанию с этапа U3):
    - компактный сайдбар сессий (создание новой, переключение, число ходов);
    - лента диалога с чистой типографикой (`max-inline-size: 60ch`), ввод с `Enter` (`!isComposing`), `Shift+Enter` для переноса, компактные переключатели режима проекции и `Без памяти`;
    - компактная верхняя полоса состояния контекста (`history %`, мягкий индикатор `L0`, предупреждение `overflow_warning` с `~мин` сна) + кнопка **«Запустить сон»** (с `popover`-опциями `max_batches` / `maintenance` / `recompress` и планом pending) и нативным `<progress>` + кнопкой «Остановить после батча» во время фонового сна;
    - раскрываемая панель **TurnTrace** (по клику «Трасса» на ответе ассистента): `gate_score`/`reason`, `fts_query`, кандидаты `CandidateHit` с совпавшими термами/триггерами, показанные `N1/N2` и `Beacons`, сработавшие `expand_node`, `pending_fallback`, разбивка `timings_ms`.
- **Приёмка U3:**
  - `tests/integration/test_ui_u3.py`: полный цикл `chat/turns` через mock-LLM (вкл. `expand_node` и `TurnTrace`), `sessions` и история, `sleep/plan` и фоновый `sleep/start` с проверкой прогресса батчей/фаз и кооперативного `cancel`, защита `409 Conflict` при попытке отправить ход во время `sleep` (и наоборот), переживание опроса `jobs/active`.
  - `node ui_rule_check.mjs` → `OK`.
  - Code Critic Gate → `VERDICT: PASS`.
  - UI Visual Critic (экран `Чат` в состоянии диалога, раскрытый `TurnTrace`, активный прогресс фонового `sleep`) → `VERDICT: PASS`.

### Этап U4. Ревизия памяти (`L0`, узлы, конфликты, `diff`, `rollback`)
- **Бэкенд:**
  - `storage/sqlite_store.py`: read-only `list_nodes(status, trust_tier, l0_status, query, limit, offset)`.
  - `ui/handlers/review.py`: все эндпоинты U4 (`l0`, `nodes`, `conflicts`, `history`, `diff`, `rollback/plan`, `rollback/execute`).
- **Фронтенд:**
  - `js/views/review.js` + `js/components/node_drawer.js` (вкладка **Ревизия** с 3 подвкладками внутри единого segmented-переключателя):
    1. **L0 и узлы:** верхняя полоса мягкого бюджета L0 (`l0_tokens_used / max_l0_tokens`, явное предупреждение при превышении, все L0 всегда целиком в `N1`), список `L0 pinned` (`unpin`), блок `Кандидаты L0` (`pin` / `dismiss`), ниже — компактный `<search>`-реестр узлов L1 с фильтрами (`active`/`archived`, `U`/`T`/`A`) и действиями `pin` / `protect` / `restore`.
    2. **Конфликты:** фильтр (`open`/`resolved`/`dismissed`), структурированная карточка конфликта (`conflict_type`, затронутые узлы `A`/`B`, описание, предлагаемое изменение в читаемом виде + сырой payload в `<details>`), действия **«Одобрить (resolve)»** и **«Отклонить (dismiss)»** (с необязательной заметкой и подсказкой про `distinct_pairs` для `ambiguous_merge`).
    3. **История, Diff и Rollback:** таблица `sleep_runs` (статус, события, операции, пометка `pre-attach` / недоступности отката), просмотр структурированного `diff` (добавленные/изменённые/архивированные/слитые узлы + сырой unified diff в `<details>`), кнопка **«Откатить к снимку»** → обязательный `POST /api/v1/rollback/plan` → нативный `<dialog>` с точным числом откатываемых снов, возвращаемых в `pending` событий, флагом `manual-checkpoint-before-rollback` и всеми предупреждениями (вкл. `rolled_back`-предков) до фактического `execute`.
  - **Инспектор узла (`node_drawer.js`):** единый `<dialog>` / боковая панель деталей узла (`n1_full`, `n2_summary`, `beacon`, `rationale`, `triggers`, `sources` с цитатами, соседи, история активаций, `decay_score`) — открывается кликом по любому `node_id` из `TurnTrace`, `L0`, `Конфликтов`, `Diff` и реестра узлов.
- **Приёмка U4:**
  - `tests/integration/test_ui_u4.py`: `L0` (`pin`/`unpin`/`dismiss`, мягкий порог `l0_budget_exceeded`), `nodes` (поиск, карточка, `protect`, `restore`), `conflicts` (`resolve` на активных и `409` на неактивных узлах, `dismiss` с проверкой `distinct_pairs`), `history` (вкл. `pre-attach`), `diff` (`HEAD..WORKING` и между коммитами), 2-шаговый `rollback/plan` → `rollback/execute` с неразрушающим чекпоинтом.
  - `node ui_rule_check.mjs` → `OK` по всем файлам `src/ai_memory/ui/static/`.
  - Обновление `README.md` (раздел запуска и безопасности локального `ai-memory ui`).
  - Code Critic Gate → `VERDICT: PASS`.
  - UI Visual Critic (все 3 подвкладки `Ревизии`, инспектор узла, модалка `Rollback plan`, светлая и тёмная темы) → `VERDICT: PASS`.

---

## 5. Общие правила закрытия каждого этапа

Этап считается завершённым строго после выполнения всех 5 пунктов:
1. **Тесты:** проходят все новые API/unit-тесты этапа + весь существующий набор `pytest` (`0` падений).
2. **UI-линтер:** `ui_rule_check.mjs` по всем изменённым HTML/CSS/JS → `OK`.
3. **Code Critic Gate:** независимый `code-critic-subagent` по `git diff HEAD` + `impact_map_cli.mjs` → `VERDICT: PASS`.
4. **UI Visual Critic Gate:** скриншоты каждого нового/изменённого экрана и модального окна + `saliency_cli.mjs` → `VERDICT: PASS` на каждом экране.
5. **Остановка перед коммитом / следующим этапом:** краткий отчёт пользователю и переход дальше только после подтверждения.
