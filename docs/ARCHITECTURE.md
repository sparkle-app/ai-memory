# Архитектура системы активной графовой памяти (`ai-memory`)

> **Статус документа:** Утверждённая спецификация `v1.0` (ветка `dev`, прошла сквозную проверку и 3-раундовый Red Team аудит, готова к поэтапной реализации).
> **Дата старта:** 25.12.2026 | **Фиксация v1.0:** 26.12.2026
> **Целевая среда MVP:** Windows / Linux / macOS, Python 3.12+, встроенный SQLite (проверено на 3.49.1, FTS5 + JSON1), локальный **LM Studio** (целевая модель — `Qwen4-35B-A3B`, с возможностью переключения на модели ниже классом через конфиг).

## Статус проработки блоков

| № | Блок архитектуры | Статус |
| --- | --- | --- |
| 0 | Контекст, глоссарий осей, границы MVP/Phase 2 и проверенные ограничения | `[APPROVED]` |
| 1 | Границы системы, модульная структура и контракты I/O | `[APPROVED]` |
| 2 | Схема данных SQLite (L0 / L1 / L2) и версионирование | `[APPROVED]` |
| 3 | Кольцо доверия (`U > T > A`), `rejected_option` и Валидатор Tier-2 | `[APPROVED]` |
| 4 | Онлайн-контур: запись L2, поиск семян, граф и Zero-Inject Gate | `[APPROVED]` |
| 5 | Динамика памяти: модель забывания и очередь слияния дублей | `[APPROVED]` |
| 6 | Офлайн-контур: Сон архивариуса, JSON Schema и `SnapshotStore` | `[APPROVED]` |
| 7 | Импорт диалогов, CLI-харнес и 15 приёмочных сценариев | `[APPROVED]` |

---

## 0. Контекст, глоссарий и проверенные инженерные ограничения `[APPROVED]`

### 0.1. Глоссарий: две ортогональные оси памяти (`L` vs `N`) и понятие `I/O`

Чтобы исключить терминологическую путаницу в архитектуре и коде, строго разделяются две оси:

1. **Ось хранения (`L2` / `L1` / `L0`) — *где и как долго* хранятся данные:**
   - **`L2` (вечный сырой журнал):** append-only таблица `events` (+ `events_fts`) со всеми репликами, вызовами и результатами инструментов без сжатия с потерями и без удаления.
   - **`L1` (активный граф знаний):** консолидированные смысловые узлы (`nodes`), направленные рёбра (`edges`), синонимы/алиасы (`triggers`), запреты слияния (`distinct_pairs`), ссылки на источники (`node_sources`), журнал активаций (`node_activations`) и конфликты (`conflicts`).
   - **`L0` (горячий закреплённый подслой `L1`):** подмножество узлов `L1` (`l0_status = 'pinned'`), явно одобренное пользователем; всегда подгружается в системный промпт автоматически, защищено от автозабывания и **не расходует** квоту динамического поиска `max_n1_nodes`. Автозакрепление архивариусом запрещено — он может лишь помечать кандидатов (`l0_status = 'candidate'`) для отдельного окна ревью (при отказе пользователя ставится `dismissed`).
     - **Утверждённое правило для `T` и `A` в `L0` (Вариант А):** в окне кандидатов и при ручном `pin` допускаются узлы `U`, `T` и `A` с явной маркировкой происхождения (`[U]`/`[T]`/`[A]`). Поле `trust_tier` честно сохраняет исходный источник факта, а факт ручного закрепления (`l0_status = 'pinned'` + событие одобрения пользователя в L2) даёт узлу **защиту уровня `U`** и полный запрет любых автоматических изменений (`update_node`), замены (`supersede`/`reconsider`), архивации и слияния во сне без участия человека (даже при `effective_op_tier == 'U'`).
2. **Ось сжатия и проекции (`[условный N0 = L2]` → `N1` → `N2` → … → `beacon` при `N ≥ K`) — *в какой степени склейки* подаётся один факт:**
   - **Отсутствие `N0` в `L1`:** условный `N0` (дословные несклеенные реплики и логи) физически представляет собой слой **`L2`** и в таблице `nodes` не дублируется — доступ к нему идёт по ссылкам `node_sources.event_id`.
   - **`N1` (полная карточка, `n1_full` + `rationale`):** очищенный консолидированный факт, склеенный из нужных записей `L2` (фокус текущего вопроса, `L0`, результат `expand_node`).
   - **Промежуточные уровни сжатия (`N2`, опционально `N3+`):** в стартовой конфигурации MVP используется один промежуточный уровень `N2` (выжимка в 1–2 предложения; для `rejected_option` обязана сохранять суть `rationale`), однако число промежуточных уровней `N` не цементируется навечно — порог перехода к маяку (`beacon_from_level = K`, по умолчанию `K = 3`) и хранение доп. уровней проектируются расширяемо.
   - **`beacon` (периферия, `N ≥ K`, по умолчанию `N ≥ 3`):** короткий маяк в 2–5 слов + `node_id`, который модель может осознанно раскрыть до `N1` через `expand_node(node_id)`.

```mermaid
flowchart LR
    subgraph Storage["Ось хранения (L) — в SQLite"]
        L2["L2: Вечный сырой журнал (events)"]
        subgraph L1Box["L1: Активный граф (nodes + edges)"]
            L1["Обычные узлы L1"]
            L0["L0: Закреплённые узлы (l0_status = pinned)"]
        end
        L2 -- "Сон архивариуса (склейка)" --> L1Box
    end

    subgraph Detail["Ось сжатия / проекции (N)"]
        N0["[Нет отдельного N0] = сырой L2 (доступ по node_sources)"]
        N1["N1: n1_full + rationale (~80–200 ток)"]
        N2["N2: n2_summary (~20–40 ток)"]
        BC["beacon: 2–5 слов + node_id (~5–8 ток)"]
    end

    L2 <-. "эквивалент" .-> N0
    L1Box --> N1
    L1Box --> N2
    L1Box --> BC
    L0 -. "всегда N1 (не деградируется)" .-> N1
```

3. **Принцип звездообразного сжатия (защита от «испорченного телефона»):**
   - Производные уровни (`N2`, опционально `N3+`, `beacon`) **никогда не сжимаются цепочкой** (`N1 → N2 → N3 → beacon`).
   - Единственный источник правды внутри `L1` — канонический **`N1`** (обновляемый из сырого `L2` на фазе `Extract/Update`). Все производные уровни генерируются **напрямую от `N1`** (`N1 → {N2, [N3...], beacon}`) в рамках одного вызова фазы `Compress` (с обязательным сохранением смысла `rationale` для `rejected_option`).
   - Полная пересборка самого `N1` от сырого `L2` (`L2 → N1 → {N2, ..., beacon}`) доступна как явная операция при смене профиля `CompressionConfig`.
4. **Настраиваемые профили сжатия (для сравнения вариантов в CLI и будущем UI):**
   - **`CompressionConfig` (офлайн, во сне):** задаёт пресет или целевые лимиты генерации текстов узлов (`preset`: `compact_k3` | `default_k3` | `detailed_k3`, целевые лимиты токенов для `n1_full` / `n2_summary` / `beacon_max_words`, режим `recompress` из `L2`/`n1_full` с фиксацией в `SleepReport` и Git-диффом для сравнения качества).
   - **`ProjectionConfig` (онлайн, без перезапуска сна):** задаёт режим рендера динамической проекции L1 (`projection_mode`: `gradient` | `n1_only` | `n2_only` | `beacons_only`, лимиты `max_n1_nodes`, `max_n2_nodes`, `max_beacons`, бюджеты `total_dynamic_token_budget`, `max_pending_fallback_tokens`, мягкий порог предупреждения `max_l0_tokens`) — позволяет делать чистые A/B-сравнения на одной и той же базе. (`L0 pinned` всегда рендерится полностью на `N1`.)
5. **Изоляция от I/O (Input/Output):** любое взаимодействие с внешним миром — терминал (`stdin`/`stdout`), сеть (`httpx` к LM Studio), файловая система и SQLite, запуск `git.exe` — вынесено в адаптеры. Доменное ядро `core/` работает строго со структурами данных в памяти через `typing.Protocol`.

### 0.2. Граница MVP (Phase 1) vs Phase 2

| Область | MVP (Phase 1 — реализуем первым) | Phase 2 (точки расширения — только интерфейсы сейчас) |
| --- | --- | --- |
| **Хранилище** | Единая SQLite (WAL, `foreign_keys=ON`, `user_version`), таблицы L0/L1/L2 + FTS5; **без BLOB-колонок под эмбеддинги**; портативный экспорт/подключение профиля целиком через `VACUUM INTO` | Векторные индексы / расширения (`sqlite-vec`), multi-profile workspace switcher |
| **Лингвистика и поиск** | `pymorphy3` (RU, ленивый синглтон) + `simplemma` (EN) + `ё→е` (до и после лемматизации) + сохранение исходных нормализованных токенов (`БД`, `WAL`, `MCP`); синонимы и кросс-алфавитные варианты (`докр` → `Docker`) строго через таблицу `triggers` от архивариуса; модульный список `CandidateChannel` со **строго одним каналом в MVP** — лемматизированный FTS5 по узлам и `triggers` (с приоритетными весами `bm25()`) + калиброванный Zero-Inject Gate | Дополнительные `CandidateChannel`: лексические (Ахо–Корасик, триграммный fuzzy), семантический (эмбеддинги), боковой реранкер (`0.6B`), Log-Det / MMR (`ridge=1e-6`, LOO leverage), PPR / PCST |
| **Граф и динамика** | Распространение активации с демпфированием суперхабов и интерференцией волн, градиент `N1/N2/beacon`, осознанная активация (`expand_node` + отложенный `used_in_answer`), кластерно-защищённый событийный ACT-R (Модель 3), двухканальная дедупликация (сглаженный Жаккар + лексико-триггерный канал) + `distinct_pairs` | Автономная исследовательская петля («цифровой террариум»), конфликтный триггер Active Inference, `exploratory_temperature` |
| **Сон и безопасность** | Пошаговый конвейер сна (отдельные промпты + строгие JSON Schema), детерминированный валидатор Tier-2 с выводом `trust_tier` из L2, версионирование L1 через `SnapshotStore` (Git JSONL) с изолированным откатом | Еженедельный аудит frontier-моделью, `PurePythonSnapshotStore` без `git.exe`, ночной «сон весов» (QLoRA + CI) |
| **Раскопки архива L2** | Чтение L2 для импорта, сна, диагностики и доказательной базы | Инструмент `excavate_l2` (stateful REPL + read-only SQLite с `set_authorizer` и `set_progress_handler`) + процедурные «рецепты вспоминания» |
| **Интерфейсы (Головы)** | Минимальный CLI-харнес (`init`, `chat`, `sleep`, `diff`, `history`, `rollback`, `import`, `l0`, `conflicts`, `node`, `config`, `profile`, `bench`) + 15 приёмочных сценариев (`deterministic` + `live`) | Локальный R&D Web UI («рентген памяти», граф, Git-диффы), OpenAI-совместимый прокси (Memory Gateway), тонкий MCP-сервер (`pull`) |

### 0.3. Проверенные технические ограничения среды (фактчек)
1. **SQLite 3.49.1 / FTS5:**
   - `unicode61 remove_diacritics 2` снимает латинские диакритики (`café → cafe`), не портит `й → и`, но **не** преобразует предкомпозитную `ё → е`. Замена `ё/Ё → е/Е` обязательна в `TextAnalyzer` как на сыром входе, так и **после** лемматизации `pymorphy3` (т.к. `pymorphy3` восстанавливает `ё` в словарных формах: `ежика → ёжик`).
   - `bm25()` возвращает отрицательные числа (`ORDER BY bm25(...) ASC`); при `N <= 2` документах IDF прижимается к `1e-6`, а на `N = 3..10` одиночный термин даёт `raw = 0.51..1.85` (при `raw/(raw+4.0)` это всего `0.11..0.32`). Поэтому `gate_score` обязан учитывать `exact-match / lexical overlap floor`.
   - `file:<percent-encoded>?mode=ro` + `PRAGMA query_only = ON` + `PRAGMA trusted_schema = OFF` корректно работают с FTS5 на Windows при экранировании `#` и `%`.
   - `VACUUM INTO` работает в WAL-режиме, но падает, если целевой файл уже существует (писать во временный файл с явной политикой перезаписи).
2. **Локальный LM Studio + `Qwen4-35B-A3B`:**
   - **Запрещено смешивать `response_format: json_schema` и `tools` в одном запросе:** Online-решатель использует `tools` (без `response_format`), Offline-архивариус использует `response_format: json_schema` (без `tools`).
   - Рассуждающие модели выдают `reasoning_content` / `<think>...</think>`. Адаптер `LLMClient` изолирует рассуждения от финального ответа и JSON-парсинга, поддерживает настройку `reasoning_effort` и раздельные `connect`/`read` таймауты.
   - В JSON Schema для `strict: true` на каждом объекте обязательно `"additionalProperties": false` и все свойства в `"required"` (опциональные поля как `["<type>", "null"]`).
3. **MCP Sampling (`sampling/createMessage`):** официально deprecated (ревизия MCP `2026-07-28`, SEP-2577); не используется.
4. **Git на Windows:** запуск строго через `subprocess.run([...], shell=False)` с `-c core.autocrlf=false -c core.quotepath=false`, запретом аргументов с ведущим `-` и строгой валидацией ref-идентификаторов.

---

## 1. Границы системы, модульная структура и контракты I/O `[APPROVED]`

### 1.1. Слоистая архитектура (Ports & Adapters)

Зависимости направлены строго внутрь — к доменному ядру (`core`). Ядро не импортирует сетевые библиотеки, CLI-парсеры, `subprocess`, `httpx` или `sqlite3`; вся работа с внешним миром идёт через `typing.Protocol` в `core/ports.py`.

```mermaid
flowchart TB
    subgraph Inbound["Внешние головы (Adapters / Inbound)"]
        CLI["CLI Harness (MVP)"]
        P2UI["Web UI / OpenAI Proxy / MCP (Phase 2)"]
    end

    subgraph App["Оркестрация (Pipelines)"]
        TURN["TurnPipeline (Online)"]
        SLEEP["SleepPipeline (Offline)"]
        IMP["ImportPipeline (.md / .json)"]
        PROF["ProfileManager (VACUUM INTO / Attach)"]
    end

    subgraph Core["Чистое доменное ядро (Zero I/O)"]
        VAL["Tier2Validator (U > T > A, rejected_option)"]
        RET["Retrieval & Activation (CandidateChannels, Gate, Waves, N1/N2/Beacon)"]
        FGT["Forgetting & Dedup Engine"]
        MOD["Domain Models + TurnTrace / SleepReport"]
        PORTS["Ports (typing.Protocol)"]
    end

    subgraph Outbound["Инфраструктура (Adapters / Outbound)"]
        SQL["SQLiteStore (L0/L1/L2 + FTS5)"]
        LLM["OpenAICompatClient (httpx -> LM Studio)"]
        NLP["RuEnTextAnalyzer (pymorphy3 + simplemma)"]
        GIT["GitSnapshotStore (Canonical L1 JSONL)"]
        P2CH["Доп. CandidateChannel (Phase 2: векторы / реранкер)"]
    end

    CLI --> App
    P2UI -. "Phase 2" .-> App
    App --> Core
    Core --> PORTS
    SQL -. implements .-> PORTS
    LLM -. implements .-> PORTS
    NLP -. implements .-> PORTS
    GIT -. implements .-> PORTS
    P2CH -. "Phase 2" .-> PORTS
```

### 1.2. Утверждённые зависимости MVP (`pyproject.toml`)
- **Python:** `>= 3.12`
- **Runtime-зависимости (строго pure-Python, 0 C-компиляции на Windows):**
  1. `pymorphy3` — словарная морфология русского языка (`шел → идти`, `людьми → человек`); инициализируется как **ленивый синглтон на процесс**.
  2. `simplemma` — словарная лемматизация английского языка (`went → go`, `children → child`).
  3. `httpx` — HTTP-клиент к LM Studio с раздельными `connect`/`read` таймаутами, заделом под SSE-стриминг и `httpx.MockTransport` для тестов. **Жёсткое правило инкапсуляции:** типы и исключения `httpx` никогда не протекают за пределы `ai_memory/llm/client.py` (маппятся в `ai_memory.errors.*`); переиспользуется один `httpx.Client` с явным `close()` / context manager (`with`), без создания нового клиента на каждый запрос.
- **Dev-зависимости:** `pytest`.
- **Запрещено в MVP:** векторные библиотеки, `sqlite-vec`, локальные эмбеддинг-модели, вызовы `/v1/embeddings`, веб-фреймворки, MCP SDK.

### 1.3. Утверждённые правила морфологии и токенизации (`RuEnTextAnalyzer`)
1. **Ленивый синглтон:** `pymorphy3.MorphAnalyzer` создаётся один раз при первом вызове (защищён `threading.Lock`), разделяется в рамках процесса.
2. **Агрегация омонимов (Top-2):**
   - Для кириллического токена все разборы `morph.parse(token)` сначала **группируются по уникальной `normal_form` с суммированием `p.score`** (чтобы разные падежи/числа одной леммы не дублировались и не сдвигали 2-ю лемму).
   - Берётся 1-я уникальная лемма; если суммарная вероятность 2-й уникальной леммы `>= 0.25`, добавляется и она (с дедупликацией).
3. **Нормализация `ё → е` ПОСЛЕ лемматизации:** замена `ё/Ё → е/Е` выполняется и до разбора, и **обязательно к каждой итоговой `normal_form`**, так как `pymorphy3` восстанавливает `ё` в словарных формах (`"ежика" → "ёжик" → "ежик"`).
4. **Защита технических аббревиатур и сленга (`БД`, `WAL`, `MCP`, `PyTorch`):** при индексации в FTS5 рядом с леммами сохраняется исходный нормализованный токен (lowercase + `ё→е`), если он отличается от леммы (с дедупликацией в позиции/потоке), чтобы аббревиатуры и несловарные термины никогда не терялись при лемматизации.
5. **Безопасная группировка в FTS5 `MATCH`:** если один токен пользовательского запроса раскрылся в несколько форм (омонимы и/или исходный токен), в `MATCH`-запросе они группируются строго через `OR` в скобках — например `("стать" OR "сталь")` — чтобы неявный `AND` в FTS5 не ломал поиск.

### 1.4. Структура репозитория и пакетов (`src`-layout)

```text
ai-memory/
├── docs/
│   └── ARCHITECTURE.md
├── pyproject.toml
├── src/
│   └── ai_memory/
│       ├── __init__.py
│       ├── config.py              # MemoryConfig, LLMProfileConfig, RetrievalConfig, SleepConfig, CompressionConfig, ProjectionConfig, ForgettingConfig
│       ├── errors.py              # Иерархия ошибок (LLMTransportError, LLMTimeoutError, ValidationError, ...)
│       ├── core/                  # Чистое ядро (Zero I/O)
│       │   ├── models.py          # Immutable dataclasses: Event, Node, Edge, Trigger, Conflict, TurnTrace, SleepReport
│       │   ├── ports.py           # Протоколы: StoragePort, LLMClient, CandidateChannel, SnapshotStore, TextAnalyzer
│       │   ├── validator.py       # Tier2Validator (Trust Ring, rejected_option, merge_nodes, type guards)
│       │   ├── retrieval.py       # Модульный поиск по списку CandidateChannel, GateScorer, ActivationEngine, ProjectionBuilder
│       │   ├── forgetting.py      # Модель забывания (Блок 5) + поиск кандидатов на слияние
│       │   └── locks.py           # Координация эксклюзивного доступа (chat походово / sleep / rollback / import / ручные мутации L1 / SnapshotStore)
│       ├── storage/
│       │   ├── migrations.py      # DDL, PRAGMA user_version, идемпотентные миграции
│       │   ├── sqlite_store.py    # Реализация StoragePort (WAL, транзакции, FTS5, RO-сессия)
│       │   ├── profile_io.py      # Экспорт (VACUUM INTO), integrity_check, подключение профиля целиком
│       │   └── git_snapshots.py   # GitSnapshotStore (L1 JSONL, shell=False, защита аргументов)
│       ├── nlp/
│       │   └── analyzer.py        # RuEnTextAnalyzer (ленивый pymorphy3, simplemma, ё->е, FTS5-санитайзер)
│       ├── llm/
│       │   ├── client.py          # OpenAICompatClient (инкапсулированный persistent httpx.Client, <think>/content)
│       │   ├── schemas.py         # Строгие JSON Schema (additionalProperties: false, all required)
│       │   └── prompts.py         # Раздельные промпты Solver и фаз сна Archivist
│       ├── pipelines/
│       │   ├── turn.py            # Полный цикл реплики + tool_calls loop + TurnTrace
│       │   ├── sleep.py           # Пошаговый сон + валидация + атомарный коммит + снапшот
│       │   └── importer.py        # Импорт .md (вкл. Google Docs) и .json в L2 + батчевый сон
│       └── cli/
│           └── main.py            # Единственный слой с консольным I/O (init, chat, sleep, diff, history, rollback, import, l0, conflicts, node, config, profile, bench)
└── tests/
    ├── unit/
    └── acceptance/                # 15 приёмочных сценариев S01–S15 (режимы deterministic + live на LM Studio API)
```

### 1.5. Раскладка каталога данных (`data_dir`) и портативность профиля

Путь `data_dir` всегда задаётся явно в `MemoryConfig`.

```text
<data_dir>/
├── memory.db             # Единая SQLite (L0 + L1 + L2 + FTS5, WAL)
├── memory.db-wal         # Служебный WAL-файл SQLite (не копируется при экспорте)
├── memory.db-shm         # Служебный SHM-файл SQLite (не копируется при экспорте)
├── profile.json          # Метаданные профиля: profile_id, created_at, schema_version
├── .lock                 # Lock-файл координации эксклюзивных операций (chat походово / sleep / rollback / import / ручные мутации L1 / SnapshotStore)
└── snapshots/            # Изолированный Git-репозиторий ТОЛЬКО для L1-дампов (memory.db снаружи!)
    ├── .git/
    ├── meta.json         # schema_version, snapshot_kind (init|attach|manual_checkpoint|sleep|rollback), event_seq, sleep_run_id (int строго для sleep; null для manual_checkpoint/rollback), timestamp
    ├── nodes.jsonl       # Сортировка по node_id (без суррогатного nodes.id и производного кэша nodes.decay_score; sort_keys=True, ensure_ascii=False, LF)
    ├── node_sources.jsonl# Сортировка по (node_id, event_id)
    ├── edges.jsonl       # Сортировка по (src_id, dst_id, relation_type)
    ├── triggers.jsonl    # Сортировка по (node_id, normalized_phrase) (без суррогатного triggers.trigger_id)
    ├── distinct_pairs.jsonl # Сортировка по (node_a, node_b)
    ├── node_activations.jsonl # Сортировка по (node_id, event_seq, event_id is not None, event_id or 0, activation_kind, created_at) (без activation_id)
    └── conflicts.jsonl   # Сортировка по fingerprint (conflict_id — TEXT, суррогатного AUTOINCREMENT нет)
```

### 1.6. Контракты портов (`core/ports.py`)

| Порт (`Protocol`) | Ответственность и ключевые методы | Гарантии / инварианты |
| --- | --- | --- |
| **`StoragePort`** | `append_event`, `get_unprocessed_events`, `mark_events_processed`, `search_nodes_fts`, `search_events_fts`, `get_node_with_neighbors`, `get_l0_nodes`, `list_l0_candidates`, `set_l0_candidate`, `pin_node_l0`, `unpin_node_l0`, `dismiss_l0_candidate`, `resolve_conflict`, `dismiss_conflict`, `restore_archived_node`, `get_runtime_settings`, `set_runtime_setting`, `apply_l1_mutations_atomic`, `export_l1_snapshot`, `restore_l1_snapshot`, `record_activation` | Онлайн-чтение строго read-only; при любой ошибке в пакете L1 — полный rollback транзакции SQLite. |
| **`CandidateChannel`** | `name: str`, `retrieve(analyzed_query, limit) -> list[CandidateHit]` | Модульная точка расширения поиска семян. Каждый `CandidateHit` возвращает `node_id`, `channel`, `raw_score`, `norm_score`, `matched_terms`, `matched_triggers` (для аудита и `TurnTrace`). В MVP подключён **строго один канал** — лемматизированный FTS5 (`nodes` + `triggers` с приоритетом весов `bm25()`); без in-memory кэшей Ахо–Корасик/fuzzy и без векторов. |
| **`LLMClient`** | `chat_with_tools(...) -> ChatTurnResponse`, `chat_structured(...) -> StructuredResponse`, `close()` | Инкапсулирует persistent `httpx.Client`; физически разводит `tools` и `response_format: json_schema`; отделяет `<think>`/`reasoning_content`; раздельные профили `solver_llm` и `archivist_llm`. |
| **`TextAnalyzer`** | `analyze(text) -> AnalyzedText`, `lemmatize_token(token) -> TokenForms`, `build_fts_document(text) -> str`, `build_fts_query(raw) -> str` | Ленивый `pymorphy3` + `simplemma`; агрегация омонимов (Top-2 `>= 0.25`); `ё→е` после лемматизации; сохранение исходных токенов; `OR`-группировка и экранирование FTS5. |
| **`SnapshotStore`** | `ensure_initialized(initial_state: L1SnapshotState \| None = None, meta: dict \| None = None) -> SnapshotInfo`, `has_uncommitted_diff(state) -> bool`, `save(label, meta, state) -> SnapshotInfo`, `diff(from_ref, to_ref) -> SnapshotDiff`, `read_snapshot(ref) -> L1SnapshotState` *(read-only без коммита, для crash recovery)*, `commit_rollback(target_ref, meta, state) -> SnapshotInfo`, `history(limit)` | Пустой прогон (`no-op`) не создаёт коммит и возвращает пустой diff. Откат восстанавливает только таблицы L1 и **не затрагивает неизменяемое содержимое L2** (при `requeue_events=True` сбрасываются только служебные поля очереди сна в `events`, а откаченные прогоны в `sleep_runs` помечаются `rolled_back`). |

---

## 2. Схема данных SQLite (L0 / L1 / L2) и версионирование `[APPROVED]`

### 2.1. ER-диаграмма и граница слоёв L2 (неизменяемый) vs L1/L0 (версионируемый)

```mermaid
erDiagram
    sessions ||--o{ events : "has"
    events ||--|| events_fts : "rowid = events.id"
    sleep_runs ||--o{ events : "processed_by"

    nodes ||--o{ node_sources : "evidenced_by"
    events ||--o{ node_sources : "supports"
    nodes ||--o{ triggers : "matched_by"
    nodes ||--o{ edges : "src_id"
    nodes ||--o{ edges : "dst_id"
    nodes ||--o{ distinct_pairs : "node_a / node_b"
    nodes ||--o{ node_activations : "activated_at"
    events ||--o{ node_activations : "during"
    nodes ||--o{ conflicts : "node_a / node_b"
    events ||--o{ conflicts : "triggered_by"
    nodes ||--o| nodes_fts : "active, rowid = nodes.id"
```

**Жёсткое разделение таблиц на две группы:**
- **L2 и аудит (НЕ удаляются и НЕ перезаписываются при `rollback` L1):** `kv_state`, `sessions`, `events`, `events_fts`, `sleep_runs` (откаченные прогоны помечаются `status = 'rolled_back'`, строки не удаляются).
- **L1 и L0 (дампятся в `snapshots/*.jsonl` и атомарно восстанавливаются при `rollback` L1):** `nodes`, `node_sources`, `triggers`, `edges`, `distinct_pairs`, `node_activations`, `conflicts`.
- **Производный индекс `nodes_fts`:** в `snapshots/*.jsonl` **не дампится**; пересобирается из восстановленных `nodes` (`status = 'active'`) + `triggers` внутри той же транзакции отката.
- **Гарантия целостности при откате:** поскольку `events` (L2) строго append-only и никогда не удаляется, любые внешние ключи `node_sources.event_id`, `edges.source_event_id`, `nodes.l0_pinned_event_id`, `node_activations.event_id` и `conflicts.source_event_id` из старого снапшота L1 гарантированно валидны при откате.

### 2.2. Профили открытия соединения и версионирование (`PRAGMA`)

**1. Основное RW-соединение (обязательно при каждом `sqlite3.connect`):**
```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;
PRAGMA temp_store = MEMORY;
```

**2. Read-only соединение (диагностика, инспекция и будущий `excavate_l2`):**
- Открывается через URI `file:<percent-encoded-posix-path>?mode=ro` (`urllib.parse.quote` экранирует `#`, `%`, пробелы; совместимо с Windows-путями).
```sql
PRAGMA query_only = ON;
PRAGMA trusted_schema = OFF;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 3000;
```

**3. Версионирование схемы (`PRAGMA user_version`):**
- Начальная версия схемы MVP: `PRAGMA user_version = 1;`
- При старте `SQLiteStore`:
  - `user_version == 0` (пустой файл) → применяет миграцию `v1` целиком в одной транзакции и ставит `PRAGMA user_version = 1`.
  - `user_version == CURRENT_SCHEMA_VERSION` → нормальный запуск.
  - `user_version < CURRENT_SCHEMA_VERSION` → последовательный прогон миграций внутри транзакции (предварительно создаётся бэкап `.db` через `VACUUM INTO`).
  - `user_version > CURRENT_SCHEMA_VERSION` → жёсткий отказ (`UnsupportedSchemaVersionError`) — защита от повреждения базы новой версии старым кодом.

### 2.3. Полный утверждённый DDL-скрипт схемы (`v1`)

```sql
-- ============================================================
-- 0. СИСТЕМНОЕ СОСТОЯНИЕ
-- ============================================================
CREATE TABLE kv_state (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
-- Начальные ключи при инициализации:
-- ('event_seq', '0', ...)                   -- монотонный счётчик логических ходов (при rollback НЕ уменьшается)
-- ('sleep_cycle_count', '0', ...)           -- монотонный счётчик завершённых циклов сна
-- ('profile_id', '<uuid4>', ...)            -- уникальный ID профиля
-- ('snapshot_base_sleep_run_id', '0', ...)  -- нижняя граница rollback (при одиночном .db attach = MAX(sleep_run_id))

-- ============================================================
-- 1. ЖУРНАЛ ЗАПУСКОВ СНА (МОНОТОННЫЙ АУДИТ, НЕ УДАЛЯЕТСЯ)
-- ============================================================
CREATE TABLE sleep_runs (
    sleep_run_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at             TEXT NOT NULL,
    finished_at            TEXT,
    status                 TEXT NOT NULL
        CHECK (status IN ('running', 'committed', 'no_op', 'failed', 'rolled_back')),
    events_processed_count INTEGER NOT NULL DEFAULT 0 CHECK (events_processed_count >= 0),
    ops_applied_count      INTEGER NOT NULL DEFAULT 0 CHECK (ops_applied_count >= 0),
    ops_rejected_count     INTEGER NOT NULL DEFAULT 0 CHECK (ops_rejected_count >= 0),
    pre_snapshot_ref       TEXT,
    post_snapshot_ref      TEXT UNIQUE,
    report_json            TEXT,
    error_message          TEXT
);

-- ============================================================
-- 2. СЛОЙ L2 — НЕИЗМЕНЯЕМЫЙ ЖУРНАЛ СОБЫТИЙ
-- ============================================================
CREATE TABLE sessions (
    session_id    TEXT PRIMARY KEY,
    title         TEXT,
    source        TEXT NOT NULL DEFAULT 'cli_chat',
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
        CHECK (json_valid(metadata_json) AND json_type(metadata_json) = 'object')
);

CREATE TABLE events (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id       TEXT NOT NULL REFERENCES sessions(session_id),
    event_seq        INTEGER NOT NULL CHECK (event_seq >= 0),
    role             TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool', 'system')),
    trust_tier       TEXT NOT NULL CHECK (trust_tier IN ('U', 'T', 'A')),
    content          TEXT NOT NULL,
    tool_name        TEXT,
    tool_call_id     TEXT,
    source           TEXT NOT NULL,
    external_id      TEXT,
    content_hash     TEXT NOT NULL,
    sleep_status     TEXT NOT NULL DEFAULT 'pending'
        CHECK (sleep_status IN ('pending', 'processed', 'skipped')),
    sleep_run_id     INTEGER REFERENCES sleep_runs(sleep_run_id),
    processed_at     TEXT,
    created_at       TEXT NOT NULL,
    metadata_json    TEXT NOT NULL DEFAULT '{}'
        CHECK (json_valid(metadata_json) AND json_type(metadata_json) = 'object'),

    -- Жёсткая связь role -> trust_tier прямо в схеме БД
    -- (события role='system' пишутся только с sleep_status='skipped' и запрещены как provenance в L1):
    CHECK (
        (role = 'user'      AND trust_tier = 'U') OR
        (role = 'tool'      AND trust_tier = 'T') OR
        (role = 'assistant' AND trust_tier = 'A') OR
        (role = 'system'    AND trust_tier = 'U' AND sleep_status = 'skipped')
    )
);

-- Индексы L2 (запись строго через INSERT / INSERT OR IGNORE; INSERT OR REPLACE запрещён!)
CREATE UNIQUE INDEX idx_events_source_external_id
    ON events(source, external_id)
    WHERE external_id IS NOT NULL;

CREATE INDEX idx_events_sleep_queue
    ON events(sleep_status, id)
    WHERE sleep_status = 'pending';

CREATE INDEX idx_events_sleep_run
    ON events(sleep_run_id)
    WHERE sleep_run_id IS NOT NULL;

CREATE INDEX idx_events_session_seq
    ON events(session_id, id);

CREATE INDEX idx_events_content_hash
    ON events(content_hash);

-- Производный content-storing FTS5-индекс L2 (без external-content!):
-- rowid = events.id (стабилен при VACUUM благодаря INTEGER PRIMARY KEY).
-- Заполняется через RuEnTextAnalyzer ТОЛЬКО для событий со sleep_status != 'skipped'
-- (служебные события expand_node и role='system' в events_fts НЕ индексируются — защита от эха L1).
-- Добор pending и будущий excavate_l2 ищут rowid по events_fts и ВСЕГДА читают оригинал через JOIN events.content.
CREATE VIRTUAL TABLE events_fts USING fts5(
    body_fts_norm,
    tokenize='unicode61 remove_diacritics 2'
);

-- Аппаратная защита неизменяемости L2 на уровне SQLite (Вариант 2А + 3А):
-- 1) DELETE из events запрещён полностью.
CREATE TRIGGER trg_events_no_delete BEFORE DELETE ON events BEGIN
    SELECT RAISE(ABORT, 'L2 events table is append-only: DELETE is forbidden');
END;

-- 2) UPDATE разрешён СТРОГО для (sleep_status, sleep_run_id, processed_at).
-- Попытка изменить любое другое поле (включая metadata_json и переходы NULL <-> NOT NULL) прерывается.
CREATE TRIGGER trg_events_immutable_fields
BEFORE UPDATE OF
    id, session_id, event_seq, role, trust_tier, content,
    tool_name, tool_call_id, source, external_id, content_hash,
    created_at, metadata_json
ON events
BEGIN
    SELECT RAISE(ABORT, 'L2 event payload is immutable: only sleep_status, sleep_run_id, processed_at may change');
END;

-- ============================================================
-- 3. СЛОЙ L1 / L0 — АКТИВНЫЙ ГРАФ ЗНАНИЙ
-- ============================================================
CREATE TABLE nodes (
    id                        INTEGER PRIMARY KEY AUTOINCREMENT,
    node_id                   TEXT NOT NULL UNIQUE,
    node_type                 TEXT NOT NULL
        CHECK (node_type IN ('entity', 'fact', 'decision', 'preference', 'rejected_option', 'procedure')),
    title                     TEXT NOT NULL CHECK (length(trim(title)) > 0),
    beacon                    TEXT NOT NULL CHECK (length(trim(beacon)) > 0),
    n2_summary                TEXT NOT NULL CHECK (length(trim(n2_summary)) > 0),
    n1_full                   TEXT NOT NULL CHECK (length(trim(n1_full)) > 0),
    extra_levels_json         TEXT NOT NULL DEFAULT '{}'
        CHECK (json_valid(extra_levels_json) AND json_type(extra_levels_json) = 'object'),
    compression_profile       TEXT NOT NULL DEFAULT 'default_k3'
        CHECK (length(trim(compression_profile)) > 0),
    rationale                 TEXT,
    trust_tier                TEXT NOT NULL CHECK (trust_tier IN ('U', 'T', 'A')),
    epistemic_status          TEXT NOT NULL DEFAULT 'confirmed'
        CHECK (epistemic_status IN ('confirmed', 'hypothesis', 'contested', 'superseded')),
    status                    TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'archived', 'merged', 'reconsidered')),
    merged_into_node_id       TEXT REFERENCES nodes(node_id),
    l0_status                 TEXT NOT NULL DEFAULT 'none'
        CHECK (l0_status IN ('none', 'candidate', 'pinned', 'dismissed')),
    l0_candidate_reason       TEXT,
    l0_pinned_event_id        INTEGER REFERENCES events(id),
    is_eviction_protected     INTEGER NOT NULL DEFAULT 0 CHECK (is_eviction_protected IN (0, 1)),
    cluster_id                TEXT,
    activation_count          INTEGER NOT NULL DEFAULT 0 CHECK (activation_count >= 0),
    decay_score               REAL NOT NULL DEFAULT 1.0,
    created_event_seq         INTEGER NOT NULL CHECK (created_event_seq >= 0),
    last_activated_event_seq  INTEGER NOT NULL CHECK (last_activated_event_seq >= 0),
    sleep_cycles_survived     INTEGER NOT NULL DEFAULT 0 CHECK (sleep_cycles_survived >= 0),
    created_at                TEXT NOT NULL,
    updated_at                TEXT NOT NULL,

    -- Инвариант негативного знания: rejected_option обязан иметь непустой rationale
    CHECK (
        node_type != 'rejected_option' OR
        (rationale IS NOT NULL AND length(trim(rationale)) > 0)
    ),
    -- Запрет самослияния и согласованность статуса merged
    CHECK (merged_into_node_id IS NULL OR merged_into_node_id != node_id),
    CHECK (
        (status = 'merged' AND merged_into_node_id IS NOT NULL) OR
        (status != 'merged' AND merged_into_node_id IS NULL)
    ),
    -- Базовая проверка наличия события при закреплении L0 (роль='user'/tier='U' дополнительно проверяют триггеры ниже)
    CHECK (l0_status != 'pinned' OR l0_pinned_event_id IS NOT NULL),
    -- Запрет висячих pinned/candidate на неактивных узлах (при этом dismissed сохраняется на случай restore_archived_node)
    CHECK (status = 'active' OR l0_status NOT IN ('pinned', 'candidate'))
);

-- Триггеры проверки, что l0_pinned_event_id ссылается именно на пользовательское событие (role='user', trust_tier='U')
CREATE TRIGGER trg_nodes_l0_pin_insert
BEFORE INSERT ON nodes
WHEN new.l0_status = 'pinned'
BEGIN
    SELECT CASE
        WHEN new.l0_pinned_event_id IS NULL
          OR NOT EXISTS (
              SELECT 1 FROM events
              WHERE id = new.l0_pinned_event_id
                AND role = 'user'
                AND trust_tier = 'U'
          )
        THEN RAISE(ABORT, 'l0_status=pinned requires l0_pinned_event_id referencing a user (U) event in L2')
    END;
END;

CREATE TRIGGER trg_nodes_l0_pin_update
BEFORE UPDATE OF l0_status, l0_pinned_event_id ON nodes
WHEN new.l0_status = 'pinned'
BEGIN
    SELECT CASE
        WHEN new.l0_pinned_event_id IS NULL
          OR NOT EXISTS (
              SELECT 1 FROM events
              WHERE id = new.l0_pinned_event_id
                AND role = 'user'
                AND trust_tier = 'U'
          )
        THEN RAISE(ABORT, 'l0_status=pinned requires l0_pinned_event_id referencing a user (U) event in L2')
    END;
END;

CREATE INDEX idx_nodes_active_l0
    ON nodes(status, l0_status);

CREATE INDEX idx_nodes_cluster_active
    ON nodes(cluster_id, status)
    WHERE status = 'active';

CREATE INDEX idx_nodes_type_status
    ON nodes(node_type, status);

-- Производный content-storing FTS5-индекс ТОЛЬКО активных узлов L1 (Вариант 1А):
-- rowid = nodes.id (явный INTEGER PRIMARY KEY — гарантированно стабилен при VACUUM / VACUUM INTO!).
-- В snapshots/*.jsonl НЕ дампится; пересобирается из nodes + triggers при rollback.
-- extra_levels_json НЕ индексируется (чтобы пересказы пересказов не искажали BM25).
-- Обновляется транзакционно при каждом изменении nodes или triggers; при уходе из status='active' удаляется.
-- Внимание: col 0 = node_id UNINDEXED, поэтому в bm25(nodes_fts, 0.0, ...) первым весом всегда передаётся 0.0 (иначе SQLite сдвинет веса на 1 колонку).
CREATE VIRTUAL TABLE nodes_fts USING fts5(
    node_id UNINDEXED,
    fts_title,
    fts_triggers,
    fts_summary,
    fts_body,
    tokenize='unicode61 remove_diacritics 2'
);

-- Обязательная привязка узлов L1 к первоисточникам L2 (запрет узлов-сирот)
CREATE TABLE node_sources (
    node_id        TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
    event_id       INTEGER NOT NULL REFERENCES events(id),
    evidence_quote TEXT,
    added_at       TEXT NOT NULL,
    PRIMARY KEY (node_id, event_id)
);

CREATE INDEX idx_node_sources_event
    ON node_sources(event_id);

-- Триггеры, алиасы и доменные синонимы (главный механизм синонимов в MVP)
CREATE TABLE triggers (
    trigger_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    node_id           TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
    raw_phrase        TEXT NOT NULL CHECK (length(trim(raw_phrase)) > 0),
    normalized_phrase TEXT NOT NULL CHECK (length(trim(normalized_phrase)) > 0),
    lemmatized_phrase TEXT NOT NULL CHECK (length(trim(lemmatized_phrase)) > 0),
    trigger_kind      TEXT NOT NULL DEFAULT 'alias'
        CHECK (trigger_kind IN ('canonical', 'alias', 'synonym', 'keyword')),
    weight            REAL NOT NULL DEFAULT 1.0 CHECK (weight > 0.0 AND weight <= 2.0),
    created_at        TEXT NOT NULL,
    UNIQUE (node_id, normalized_phrase)
);

CREATE INDEX idx_triggers_norm
    ON triggers(normalized_phrase);

-- Ориентированные взвешенные рёбра L1 (PRIMARY KEY гарантирует UNIQUE(src_id, dst_id, relation_type))
CREATE TABLE edges (
    src_id                    TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
    dst_id                    TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
    relation_type             TEXT NOT NULL
        CHECK (relation_type IN (
            'relates_to', 'depends_on', 'part_of',
            'contradicts', 'supersedes', 'caused_by', 'rejected_alternative'
        )),
    prior_weight              REAL NOT NULL DEFAULT 0.35
        CHECK (prior_weight >= 0.0 AND prior_weight <= 1.0),
    co_activation_count       INTEGER NOT NULL DEFAULT 0 CHECK (co_activation_count >= 0),
    transition_count          INTEGER NOT NULL DEFAULT 0 CHECK (transition_count >= 0),
    trust_tier                TEXT NOT NULL CHECK (trust_tier IN ('U', 'T', 'A')),
    source_event_id           INTEGER REFERENCES events(id),
    evidence_quote            TEXT,
    status                    TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'deprecated')),
    last_co_activated_seq     INTEGER,
    created_at                TEXT NOT NULL,
    updated_at                TEXT NOT NULL,
    PRIMARY KEY (src_id, dst_id, relation_type),
    -- Жёсткий запрет петель на самого себя (вкл. при merge_nodes)
    CHECK (src_id != dst_id)
);

CREATE INDEX idx_edges_dst_active
    ON edges(dst_id, status);

CREATE INDEX idx_edges_src_active
    ON edges(src_id, status);

-- Симметричная таблица запрета слияния (mark_distinct) — не теряется при deprecate_edge!
CREATE TABLE distinct_pairs (
    node_a     TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
    node_b     TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
    reason     TEXT NOT NULL CHECK (length(trim(reason)) > 0),
    created_at TEXT NOT NULL,
    PRIMARY KEY (node_a, node_b),
    CHECK (node_a < node_b)
);

-- Журнал осознанных активаций (для событийной свежести / ACT-R и телеметрии)
CREATE TABLE node_activations (
    activation_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    node_id         TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
    event_seq       INTEGER NOT NULL CHECK (event_seq >= 0),
    event_id        INTEGER REFERENCES events(id),
    activation_kind TEXT NOT NULL
        CHECK (activation_kind IN ('expand_node', 'used_in_answer', 'sleep_created', 'user_pinned', 'manual_restore')),
    created_at      TEXT NOT NULL
);

CREATE INDEX idx_node_activations_node_seq
    ON node_activations(node_id, event_seq DESC);

-- Конфликты и блокировки Trust Ring (fingerprint исключает бесконечные дубли)
CREATE TABLE conflicts (
    conflict_id           TEXT PRIMARY KEY,
    node_a_id             TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
    node_b_id             TEXT REFERENCES nodes(node_id) ON DELETE CASCADE,
    source_event_id       INTEGER REFERENCES events(id),
    conflict_type         TEXT NOT NULL
        CHECK (conflict_type IN ('contradiction', 'blocked_by_trust', 'ambiguous_merge')),
    fingerprint           TEXT NOT NULL UNIQUE,
    status                TEXT NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'resolved', 'dismissed')),
    description           TEXT NOT NULL,
    proposed_payload_json TEXT,
    resolution_note       TEXT,
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL,
    CHECK (node_b_id IS NULL OR node_a_id != node_b_id)
);

CREATE INDEX idx_conflicts_status_type
    ON conflicts(status, conflict_type);
```

### 2.4. Защита от дублей при импорте (`.md` / Google Docs / `.json`)
- **Запись в `events`:** строго через `INSERT` или `INSERT OR IGNORE` / `ON CONFLICT DO NOTHING` — **`INSERT OR REPLACE` категорически запрещён** (он скрыто выполняет `DELETE` и ломает append-only инвариант).
- **Обычный чат (`source = 'cli_chat'`):** `external_id = NULL` — повторные короткие реплики вроде `"ок"` или `"да"` на разных ходах **не** отбрасываются.
- **Импорт `.json` с нативными ID сообщений:** `external_id = "<conversation_id>:<message_id>"`.
- **Импорт `.md` / Google Docs и `.json` без нативных ID сообщений:** используется **скользящий префиксный хэш** `external_id = "<fmt>:<turn_index>:<rolling_sha256>"` (где `<fmt>` — `'md'` для Markdown/Google Docs и `'json'` для JSON без нативных ID), `rolling_sha256_i = sha256(rolling_sha256_{i-1} + role_i + '\0' + normalized_text_i)` с пустым начальным зерном `rolling_sha256_0 = ""`.

### 2.5. Атомарный протокол `rollback` L1 и инварианты сериализации
1. **Определение откатываемых прогонов (включая защиту ручных правок L1 между снами):**
   - Каждый прогон сна в `sleep_runs` фиксирует пару ссылок в виде **полных 40-символьных SHA**: `pre_snapshot_ref` (состояние L1 непосредственно перед стартом сна, включая ручные `pin`/`unpin`/`resolve_conflict` после прошлого сна) и `post_snapshot_ref` (`UNIQUE`, состояние L1 после коммита сна; `NULL` для `no_op`/`failed`).
   - Сразу после `_validate_git_ref` и **строго ДО создания `manual-checkpoint-before-rollback` и ДО правил 1–4** входной `:target_ref` (вкл. `HEAD`, `HEAD~N`, короткий SHA) канонизируется в полный 40-символьный SHA командой `git rev-parse --verify <validated_ref>^{commit}` → `:target_sha`; далее и правила 1–4, и `git show <target_sha>:<file>` работают строго с `:target_sha`.
   - Отбор откатываемых прогонов идёт строго по монотонному `sleep_runs.sleep_run_id` среди активных прогонов (`status IN ('committed', 'no_op')`) с **общим защитным фильтром `sleep_run_id > snapshot_base_sleep_run_id`** (значение из `kv_state`: `'0'` при `init`, сохраняется при `--bundle` attach, и выставляется в `MAX(sleep_run_id) or 0` строго при одиночном `.db` `profile attach`, чтобы никогда не откатывать до-переносные сны, чей L1 уже вшит в базовый коммит `attach`) по жёсткому приоритету (никогда не по системным часам):
     1. совпадение с `post_snapshot_ref = :target_sha` (`UNIQUE`, среди `status IN ('committed', 'no_op')`) прогона `#K` → откатываются прогоны `sleep_run_id > max(K, snapshot_base_sleep_run_id)`;
     2. иначе совпадение с `pre_snapshot_ref = :target_sha` (среди `status IN ('committed', 'no_op')` и `sleep_run_id > snapshot_base_sleep_run_id`) → берётся `MIN(sleep_run_id)` (`#N`) и откатываются прогоны `sleep_run_id >= N`;
     3. иначе если `:target_sha` — корневой `init`/`attach`-коммит `snapshots/` → откатываются строго прогоны `sleep_run_id > snapshot_base_sleep_run_id`;
     4. иначе (`manual-checkpoint-before-rollback`, откаченный `post_snapshot_ref` или прошлый коммит-откат, отсутствующий среди активных `sleep_runs`): проверяются активные `status IN ('committed', 'no_op')` прогоны с `sleep_run_id > snapshot_base_sleep_run_id` на **строгое** потомство относительно `:target_sha` — для каждого прогона берётся `run_sha = post_snapshot_ref or pre_snapshot_ref` и проверяется **`run_sha != target_sha` И `git merge-base --is-ancestor <target_sha> <run_sha>`** (защита от рефлексивности `--is-ancestor`), и все найденные более поздние прогоны откатываются в `rolled_back` с возвратом их событий в `pending` (чтобы откат к старому чекпоинту после более позднего сна не оставлял события этого сна застрявшими в `processed`). Если активных потомков `0` (например, мгновенный «откат отката») — L1 восстанавливается из `:target_sha`, `0` строк `sleep_runs` меняют статус, а CLI выводит явное предупреждение, что ранее возвращённые в `pending` события L2 не переводятся обратно в `processed`. **Независимо от числа активных потомков**, в правиле 4 всегда проверяется, совпадает ли `:target_sha` с `post_snapshot_ref` или является потомком (`git merge-base --is-ancestor <rb_post_sha> <target_sha>`) любого прогона со `status = 'rolled_back'`, `sleep_run_id > snapshot_base_sleep_run_id` и `post_snapshot_ref IS NOT NULL`: при совпадении в плане отката всегда выводится явное предупреждение (с требованием подтверждения `y/N` / `--yes` в CLI), что L1 из `:target_sha` содержит состояние ранее откаченного сна, чьи события L2 остаются/возвращаются в `pending`.
   - Механика создания ленивых чекпоинтов ручных правок (`manual-checkpoint-before-sleep-<id>` и `manual-checkpoint-before-rollback`, Вариант 1А) зафиксирована в Блоке 6.1 и 6.4.
2. **Единая SQLite-транзакция отката (`requeue_events: bool = True` по умолчанию):**
   - `PRAGMA defer_foreign_keys = ON;` (безопасная загрузка самоссылок `merged_into_node_id` из отсортированного `nodes.jsonl` с полной проверкой всех FK на `COMMIT`);
   - очистка и восстановление таблиц L1 (`nodes`, `node_sources`, `triggers`, `edges`, `distinct_pairs`, `node_activations`, `conflicts`);
   - полная пересборка производного `nodes_fts` из восстановленных `nodes` (`status = 'active'`) + `triggers` с привязкой `rowid = nodes.id` и пересчёт производного кэша `nodes.decay_score` (`freshness_mult`) из восстановленных `node_activations` + `kv_state.event_seq`;
   - пометка откаченных прогонов `UPDATE sleep_runs SET status = 'rolled_back' WHERE sleep_run_id IN (...) AND status IN ('committed', 'no_op')` (строки аудита никогда не удаляются);
   - если `requeue_events = True`: `UPDATE events SET sleep_status = 'pending', sleep_run_id = NULL, processed_at = NULL WHERE sleep_run_id IN (...) AND sleep_status = 'processed'` (события со `sleep_status = 'skipped'`, в т.ч. `role = 'system'`, никогда не переводятся в `pending`);
   - `kv_state.event_seq` при откате **не уменьшается**.
3. **Контрактные требования реализации `StoragePort` и канонические дампы:**
   - **Исключение суррогатных `AUTOINCREMENT`-ключей и производного кэша из `snapshots/*.jsonl`:** внутренние целочисленные ключи `nodes.id`, `triggers.trigger_id`, `node_activations.activation_id`, а также производный кэш `nodes.decay_score` **не дампятся** в JSONL (исключает шум в `git diff` после снов и откатов; `decay_score` пересчитывается при `rollback` вместе с `nodes_fts`); у `conflicts` первичный ключ `conflict_id` — `TEXT` (не `AUTOINCREMENT`), а сортировка `conflicts.jsonl` идёт по `fingerprint`. Все FK и ссылки в графе завязаны строго на `node_id`.
   - **Детерминированные ключи сортировки JSONL:** `nodes.jsonl` → `node_id`; `node_sources.jsonl` → `(node_id, event_id)`; `edges.jsonl` → `(src_id, dst_id, relation_type)`; `triggers.jsonl` → `(node_id, normalized_phrase)`; `distinct_pairs.jsonl` → `(node_a, node_b)`; `node_activations.jsonl` → None-безопасный ключ `(node_id, event_seq, event_id is not None, event_id or 0, activation_kind, created_at)` (`event_id` — `INTEGER REFERENCES events(id)`); `conflicts.jsonl` → `fingerprint`.
   - **Гарантия `PRAGMA foreign_keys = ON`:** выставляется при каждом открытии соединения SQLite (обязательно, чтобы `PRAGMA defer_foreign_keys = ON` при `rollback` реально проверял все FK на `COMMIT`).
   - **Белый список `UPDATE` на `events`:** SQL-запросы `UPDATE events SET ...` формируются строго только по 3 разрешённым колонкам (`sleep_status`, `sleep_run_id`, `processed_at`).
   - **Единая семантика 5 видов `node_activations.activation_kind` и `l0_pin_action`:**
     - `expand_node` и `used_in_answer`: инкрементируют `nodes.activation_count`, обновляют `last_activated_event_seq` через NULL-безопасный максимум (`COALESCE(MAX(a, b), a, b)` или расчёт в Python, т.к. скалярный `MAX(NULL, x)` в SQLite возвращает `NULL`), входят в $B_i$ и дедуплицируются до `≤ 1` строки на `(node_id, event_seq)` в этой паре видов;
     - `user_pinned` и `manual_restore`: **не** инкрементируют `nodes.activation_count` и **не** блокируют дедупликацию `record_used_in_answer`, входят в $B_i$, дедуплицируются до `≤ 1` строки на `(node_id, event_seq, activation_kind)` (защита $B_i$ от повторного `pin`/`unpin` или `restore` в один ход); аудит-событие ручного `l0_pin_action` пишется в `events` с `role = 'user'`, `trust_tier = 'U'`, `event_seq = S_now` (без инкремента `kv_state.event_seq`), `sleep_status = 'skipped'` и без индексации в `events_fts` (удовлетворяет триггер `trg_nodes_l0_pin_*` и не попадает в сон/поиск);
     - `sleep_created`: не инкрементирует `activation_count` и не дублируется в $B_i$ (базовый импульс создания берётся из `nodes.created_event_seq`).
4. **Каноническая сериализация и доменный аксессор уровней:**
   - `extra_levels_json` всегда сериализуется детерминированно (`sort_keys=True`, `ensure_ascii=False`) для чистых `git diff` в `nodes.jsonl` и **не** индексируется в `nodes_fts`.
   - В доменной модели `Node` (Python) потребители обращаются к тексту через единый аксессор `node.get_level(level: int | Literal["beacon"]) -> str`, не завися от физического расклада по колонкам (`n1_full` / `n2_summary` / `extra_levels_json` / `beacon`).

### 2.6. Утверждённые решения Блока 2
- **1А:** обычные content-storing таблицы `nodes_fts` (`rowid = nodes.id`, только `active`) и `events_fts` (`rowid = events.id`, через `RuEnTextAnalyzer`); явный `id INTEGER PRIMARY KEY` в `nodes` и `events` защищает `rowid` от перенумерации при `VACUUM`.
- **2А:** `BEFORE DELETE` и `BEFORE UPDATE OF <immutable_cols>` триггеры на `events` прямо в DDL; белый список изменяемых полей строго `(sleep_status, sleep_run_id, processed_at)`, `metadata_json` неизменяем.
- **3А:** `rollback` с `requeue_events: bool = True` по умолчанию в одной атомарной SQLite-транзакции с привязкой к монотонному `sleep_run_id`.
- **4А:** `n1_full`, `n2_summary`, `beacon` + `extra_levels_json` (`CHECK json_valid & object`, детерминированный JSON, без индексации в FTS) + `compression_profile` (`DEFAULT 'default_k3'`).

---

## 3. Кольцо доверия (`U > T > A`), `rejected_option`, `L0` и Валидатор Tier-2 `[APPROVED]`

Валидатор Tier-2 (`core/validator.py`) — строго детерминированный программный слой между выходом LLM-архивариуса (Эшелон 1 — JSON Schema) и записью в `StoragePort`. Ни одна мутация L1 не попадает в SQLite в обход Tier-2.

### 3.1. Шкала рангов и Provenance-вывод доверия из L2

1. **Иерархия рангов (`TrustRank`):** `U = 3` (User) `> T = 2` (Tool) `> A = 1` (Assistant).
2. **Запрет самодекларации доверия LLM:** валидатор **никогда не верит** строковому `trust_tier`, возвращённому моделью. Максимально допустимый ранг любой фактологической операции **вычисляется детерминированно** из реальных записей `events` (L2) по ссылкам `source_event_ids`:
   - все `event_id` обязаны существовать в `events`, **не** иметь `role = 'system'` и **не** иметь `sleep_status = 'skipped'` (служебные события вроде `expand_node` и `l0_pin_action` никогда не являются допустимым provenance для фактов архивариуса — ссылка на них даёт `REJECT_RETRY`; ручное поле `nodes.l0_pinned_event_id` проверяется отдельно триггером по `role = 'user' AND trust_tier = 'U'`);
   - формула ранга операции (без ослаблений, защита от эскалации привилегий при смешивании `[user, assistant]`):
     $$\text{effective\_op\_tier} = \min_{e \in \text{source\_event\_ids}} \text{tier}(e)$$
   - следствия:
     - ранг `U` достижим **только** если все `source_event_ids` имеют `role = 'user'` (`trust_tier = 'U'`);
     - повышение `A → T` допустимо **только** при наличии подтверждённых событий `role = 'tool'` без примеси `assistant`;
     - смешивание вопроса пользователя и ответа ассистента (`[user, assistant]`) даёт ранг `A`.
   - *Обязательное правило для промпта архивариуса (Блок 6):* когда пользователь коротко подтверждает предложение ассистента («да, делаем так»), для фиксации `U`-решения в `sources` указываются **только `role='user'` события**, иначе `min(tier)` понизит ранг до `A`.
3. **Детерминированная проверка цитаты `evidence_quote` (Вариант 2А):**
   - **Область действия:** обязательна для `U`/`T`-операций, создающих или меняющих факты/статус (`add_node`, `update_node`, `supersede_node`, `add_edge`, `deprecate_edge`, LLM-`archive_node`, `reconsider_rejected`); **не требуется** там, где новые факты из L2 не вносятся (`recompress_node`, структурный `merge_nodes`, `mark_distinct`, `propose_l0_candidate`).
   - **Нормализация перед проверкой подстроки:** `lower()` → `ё → е` → унификация кавычек/тире и замена пунктуации/переносов строк на пробел → схлопывание пробелов (`" ".join(...)`), чтобы слова в `"a,b"` не склеивались и корректно проходили фрагменты JSON/кода из `role='tool'`.
   - **Адаптивный минимум длины:** `len(norm_quote) >= min(8, len(norm_content))` (блокирует пустые предлоги вроде `"в"` на длинной реплике, но допускает короткие реплики `"ок"` / `"да"`).
   - **Привязка к `event_id`:** канонический формат — `sources: [{event_id, quote}]`, каждая `quote` проверяется строго по `events.content` своего `event_id` и сохраняется в `node_sources.evidence_quote`; при одиночной `evidence_quote` на операцию требуется вхождение хотя бы в один `events.content` из `source_event_ids`. При провале → `REJECT_RETRY`.
4. **Эффективный ранг защиты узла (`protection_rank`):**
   - Для обычного узла (`l0_status != 'pinned'`): `protection_rank(node) = rank(node.trust_tier)`.
   - Для закреплённого в `L0` узла (`l0_status == 'pinned'`, даже если исходный `trust_tier` равен `T` или `A` — Вариант А): `protection_rank(node) = rank('U') = 3`.

### 3.2. Конвейер валидации, батчевые правила и четыре исхода

```mermaid
flowchart LR
    BATCH["Батч операций сна (JSON)"] --> TG["1. Strict Type Guards\n(list≠str, int≠bool, isfinite)"]
    TG -- "ошибка типа" --> REJ["REJECT_RETRY\n(весь батч не пишется;\nназад в LLM до 3 retry)"]
    TG --> SH["2. L2 Provenance + Цитаты\n+ Shadow State внутри батча"]
    SH -- "битая ссылка / цитата / drop_id" --> REJ
    SH --> RULE["3. Trust Ring + L0\n+ rejected_option + distinct_pairs"]
    RULE -- "ошибка структуры / distinct_pairs" --> REJ
    RULE -- "младший ранг против старшего" --> BLK["BLOCK_BY_TRUST\n(conflicts + fingerprint)"]
    RULE -- "U+U или L0 pinned merge" --> AMB["AMBIGUOUS_MERGE\n(conflicts + ручное ревью)"]
    RULE -- "валидно" --> OK["ALLOW\n(в атомарную транзакцию L1)"]
```

**Жёсткие батчевые правила (целостность пакета):**
1. **Запрет частичной записи при `REJECT_RETRY`:** пока в батче есть **хотя бы один** `REJECT_RETRY`, в SQLite **ничего не пишется** (включая `conflicts` от `BLOCK_BY_TRUST` / `AMBIGUOUS_MERGE`). Единая транзакция SQLite стартует только после валидации всего батча без единого `REJECT_RETRY` (остаются лишь `ALLOW`, `BLOCK_BY_TRUST` и `AMBIGUOUS_MERGE`).
2. **Промежуточное состояние внутри батча (`ShadowState`):** валидатор последовательно ведёт лёгкий снимок изменений внутри текущего батча, и все последующие проверки `Tier2Validator` (внутри Phase 1 и в Phase 2) обязаны читать **эффективное состояние `DB + ShadowState`**, а не сырые строки из SQLite:
   - `created_nodes` (новые `draft_id` / `node_id` текущего батча с их `node_type`, `trust_tier`, `l0_status`) — чтобы связка `add_node → add_edge` в одном сне не падала как несуществующий `node_id`;
   - `updated_nodes` (`node_id →` эффективный оверлей изменённых полей существующих узлов: `trust_tier`, `title`, `n1_full`, `rationale`, `epistemic_status`, `cluster_id`, добавленные `triggers`/`sources`, а также обновлённые счётчики активаций из Phase 0) — обновляется последовательно после каждой `ALLOW`-операции `update_node` в Phase 1 и каждого `ALLOW`-слияния в Phase 2, чтобы последующие операции Phase 1 (`update_nodes`, `supersede_nodes`, `reconsider_rejected`, `archive_nodes`) и построение очереди/карточек + валидация Phase 2 (`merge_nodes`) всегда видели актуальный повышенный `trust_tier`, тексты и L2-источники;
   - `edges_overlay` (`(src_id, dst_id, relation_type) →` эффективное состояние `status`, `trust_tier`, `prior_weight`, `source_event_id`, `evidence_quote` из Phase 1 `supersede_nodes`, `reconsider_rejected`, `add_edges`, `deprecate_edges`) — чтобы повторные `add_edges` и `deprecate_edges` внутри того же батча соблюдали монотонный Trust Ring;
   - `quarantined_drafts` (`draft_id → conflict_fingerprint`) — при `BLOCK_BY_TRUST` на `supersede_nodes` или `reconsider_rejected` валидатор **явно изымает `new_node_draft_id` из `created_nodes` и переносит его в `quarantined_drafts` ДО обработки `add_edges` и `propose_l0_candidates`** (чтобы зависимые операции не трактовали карантинный черновик как обычный активный узел);
   - `merged_drops` и `archived_nodes` — чтобы последующая правка/слияние уже поглощённого в этом же батче `drop_id` отклонялась с `REJECT_RETRY`;
   - `added_distinct_pairs` — хранит пары из `distinct_marks` (валидируются в Phase 2 строго **до** `merges`), а также все записи из `DB.distinct_pairs ∪ ShadowState.added_distinct_pairs` с участием поглощённого `drop_id`, проецируемые на `keep_id` после каждого `ALLOW`-слияния `(keep_id, drop_id)` с переканонизацией `min(keep_id, X) < max(keep_id, X)` (пропуская `X == keep_id`) — чтобы и `mark_distinct(A, B)` → `merge_nodes(A, B)`, и транзитивные конфликты вроде `distinct_pairs(B, C)` + `merge_nodes(A, B)` + `merge_nodes(A, C)` внутри одного Phase 2 отклонялись с `REJECT_RETRY`;
   - `seen_conflict_fingerprints` — дедупликация конфликтов внутри одного батча.
   - **Инвариант `ShadowState`:** операции со статусами `BLOCK_BY_TRUST` и `AMBIGUOUS_MERGE` **не оставляют мутаций в активной графовой части `ShadowState`** (`created_nodes`, `updated_nodes`, `edges_overlay`, `merged_drops`, `archived_nodes`, `added_distinct_pairs`) — при карантине `new_node_draft_id` изымается из `created_nodes` в `quarantined_drafts`, и фиксируется `fingerprint` в `seen_conflict_fingerprints`.

### 3.3. Strict Type Guards (защита от аномалий JSON-вывода LLM)
Выполняются первым шагом до любой бизнес-логики:
- Списки (`sources`, `source_event_ids`, `triggers`): строго `isinstance(v, list)` — строковый скаляр (`'sqlite'`) или `int` отклоняются с `REJECT_RETRY`.
- Целые числа (`event_id`, `limit`, `level`): строго `isinstance(x, int) and not isinstance(x, bool)` и `x > 0` для ID/лимитов.
- Числа с плавающей точкой (`prior_weight`, `weight`): `isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)` в допустимом диапазоне.
- Идентификаторы (`node_id`): непустая строка без пробелов/управляющих символов.

### 3.4. Полная матрица операций L1 (`Tier2Validator`)

| Операция | Детерминированные условия `ALLOW` | Реакция на нарушение |
| --- | --- | --- |
| **`add_node`** | Двухфазная валидация в конвейере сна: в Phase 1 (`Extract`) проверяются уникальность `draft_id` внутри батча и отсутствие коллизии с существующими `nodes.node_id`, непустые `title`, `n1_full`, `len(sources) >= 1` (запрет сирот), `len(triggers) >= 1`, `trust_tier = min(tier(sources))`, проверка `evidence_quote` для `U`/`T`, `l0_status` строго `'none'` (`propose_l0_reason is None`) или `'candidate'` (непустой `propose_l0_reason`; пустая/пробельная строка `""` → `REJECT_RETRY`), и непустой `rationale` для `rejected_option`; в Phase 3 (`Compress`) проверяется точное совпадение множества ID (`completeness check`) и непустые `n2_summary`, `beacon` до `INSERT INTO nodes` (при ручном/прямом вызове проверяются все поля сразу). | Дубль/коллизия `draft_id` / ошибка структуры / цитаты / сирота / `pinned` из сна / пустой `propose_l0_reason` / пропуск в Phase 3 → `REJECT_RETRY`. |
| **`update_node`** | `node_id` — существующий активный узел БД (не `draft_id` текущего батча; эффективное состояние читается из `DB + ShadowState.updated_nodes`); `effective_op_tier >= protection_rank(node)`; для `U`/`T` пройдена проверка `evidence_quote`. **Защита `L0 pinned` во сне:** если `node.l0_status == 'pinned'`, любое автоматическое изменение во сне запрещено независимо от `effective_op_tier == 'U'` → **`BLOCK_BY_TRUST`** (предложенный payload сохраняется в `conflicts.proposed_payload_json` для ручного подтверждения человеком). Для `rejected_option`: нельзя менять `node_type` и нельзя стирать `rationale`. **Монотонное повышение доверия:** `trust_tier` обновляется до `max(node.trust_tier, effective_op_tier)` (`A → T` при `effective_op_tier == T`, `A/T → U` при `effective_op_tier == U` с обязательной `evidence_quote`; понижение ранга запрещено) и сразу отражается в `ShadowState.updated_nodes` вместе с обновлёнными полями, триггерами и `sources`. | `effective_op_tier < protection_rank` или `node.l0_status == 'pinned'` во сне → `BLOCK_BY_TRUST`. Ссылка на `draft_id` / стирание `rationale` / битые поля / цитата → `REJECT_RETRY`. |
| **`supersede_node`** | Замена устаревшего узла новым (`new --supersedes--> old`, `old` → `status='archived'`, `epistemic_status='superseded'`, удаление `old` из `nodes_fts`). **Однократность `draft_id`:** каждый `new_node_draft_id` обязан ссылаться на существующий в `ShadowState.created_nodes` черновик и использоваться **не более `1` раза суммарно** в `supersede_nodes` + `reconsider_rejected` (иначе `REJECT_RETRY`). Требует `effective_op_tier >= protection_rank(old)` и проверку цитаты для `U`/`T`. Для `old.node_type == 'rejected_option'` запрещено (используется `reconsider_rejected`). **Защита `L0` и `CHECK`:** если `old.l0_status == 'pinned'`, автоматическая замена во сне запрещена → **`BLOCK_BY_TRUST`** (ручное ревью снятия `L0` с возможностью закрепить `new`; при явной ручной команде пользователя `l0_status` сбрасывается в `'none'`, `l0_pinned_event_id = NULL`); если `old.l0_status == 'candidate'`, сбрасывается в `'none'`, `l0_candidate_reason = NULL` (`'dismissed'` сохраняется). **Карантин `new_node_draft_id` при `BLOCK_BY_TRUST`:** валидатор немедленно изымает `new_node_draft_id` из `ShadowState.created_nodes` и переносит его в `ShadowState.quarantined_drafts` до обработки `add_edges`/`propose_l0_candidates`; привязанный `new_node_draft_id` (и зависимые `add_edges`/`propose_l0_candidates` на него) **не** вставляется в `nodes` и пропускает Phase 3, а переносится в `conflicts.proposed_payload_json` (с ремапом ссылок на не-карантинные `draft_id` батча в их реальные `n_<12hex>` до записи конфликта; **кросс-карантинные рёбра**, где оба конца принадлежат разным `quarantined_drafts`, не включаются в исполняемые рёбра `proposed_payload_json`, а отбрасываются с записью в `dropped_cross_quarantine_edges` для защиты FK при ручном `resolve_conflict`); при последующем ручном одобрении в `resolve_conflict` `n2_summary` и `beacon` заполняются детерминированным фолбэком из `n1_full`/`title` (соблюдая SQLite `CHECK`, с возможностью пересжать позже без обязательного вызова LLM). | Младший ранг или `old.l0_status == 'pinned'` во сне → `BLOCK_BY_TRUST` (с карантином `new_node_draft_id`). Повторное использование `draft_id` / `rejected_option` / ошибка структуры → `REJECT_RETRY`. |
| **`merge_nodes(keep_id, drop_id)`** *(Вариант 1Б + Опция S1)* | 1) `keep_id != drop_id`, оба активны; `trust_tier`, `protection_rank`, текстовые поля и `node_sources` обоих узлов читаются строго из **эффективного состояния `DB + ShadowState.updated_nodes`** (учитывая повышения ранга и правки Phase 1 и предыдущих `ALLOW`-слияний Phase 2). 2) Пары нет в эффективном множестве запретов (`DB.distinct_pairs ∪ ShadowState.added_distinct_pairs`, включая `distinct_marks` и перенесённые `distinct_pairs` от предыдущих `ALLOW`-слияний текущего Phase 2), открытых `blocked_by_trust` или открытых `ambiguous_merge`. 3) **Изоляция `rejected_option`:** запрещено сливать `rejected_option` с обычным узлом; для пары двух `rejected_option` автоматическое слияние во сне допустимо **только при равных не-`U` рангах (`A + A`, `T + T`)** с сохранением обоих `rationale` (если нормализованные `rationale` различаются, обязателен непустой `merged_rationale`, пустая/пробельная строка всегда → `REJECT_RETRY`; пары с `protection_rank(keep) > protection_rank(drop)` маршрутизируются в `AMBIGUOUS_MERGE` по п. 5). 4) **Направление доверия:** `protection_rank(drop) > protection_rank(keep)` → **`BLOCK_BY_TRUST`**. 5) **Кураторский гейт (Вариант 1Б, проверяется строго ДО п. 6):** если участвует любой узел с `l0_status == 'pinned'`, ИЛИ оба узла имеют ранг `U` (`U + U`), ИЛИ **оба узла имеют `node_type == 'rejected_option'` и `protection_rank(keep) > protection_rank(drop)`** → автоматическое слияние во сне запрещено → **`AMBIGUOUS_MERGE`** в `conflicts` на ручное подтверждение (с сохранением `proposed_payload_json`, чтобы куратор мог явно объединить оба `rationale` без конфликта с заморозкой текстов п. 6; при ручном одобрении `keep.trust_tier = max(keep, drop)`; если `drop` был `pinned`, а `keep` — нет, переносятся `l0_status='pinned'` и `l0_pinned_event_id` на `keep_id`; если оба были `pinned`, у `keep_id` сохраняется его существующий `l0_pinned_event_id`). 6) **Симметричная заморозка текстов при автоматическом поглощении `protection_rank(keep) > protection_rank(drop)` (`U ← T/A` и `T ← A` для обычных узлов, не ушедших в п. 5):** **замораживаются все текстовые поля `keep`** (`title`, `n1_full`, `n2_summary`, `beacon`, `extra_levels_json`, `rationale`) — попытка передать изменённый текст `keep` → `REJECT_RETRY`; переносятся только `triggers`, `edges`, `node_sources`, `node_activations`, `distinct_pairs`. 7) **Консолидация текстов `keep` разрешена только при равных не-`U` рангах (`A + A`, `T + T`):** `keep.trust_tier = max(keep, drop)`. 8) **Область структурного `merge_nodes` с пустыми `sources` (Опция S1):** допускается **только** для пар из явного множества `allowed_structural_merge_pairs` (двухканальная очередь дедупликации Блока 5: сглаженный Жаккар + лексико-триггерный канал, переданная в фазу Resolve), при проверке наличия подтверждённых L2-источников нужного ранга в `node_sources` обоих узлов (для `T + T` — реальные `T`-события у обоих). Для произвольных пар вне этой очереди пустые `sources` → `REJECT_RETRY`; при наличии новых `sources` применяется `effective_op_tier >= protection_rank(drop)` (при заморозке текстов) либо `>= protection_rank(keep)` (при обновлении текстов). 9) **Инварианты транзакции слияния:** (а) перенос `triggers` (`INSERT OR IGNORE`) и `node_sources` (upsert / `INSERT OR IGNORE` с сохранением непустой `evidence_quote`); (б) перенос `node_activations` от `drop` к `keep` с дедупликацией осознанных активаций `('expand_node', 'used_in_answer')` до `≤ 1` строки на `event_seq` (приоритет `'expand_node'`) и `('user_pinned', 'manual_restore')` до `≤ 1` строки на `(event_seq, activation_kind)`, затем пересчёт `keep.activation_count = COUNT(*) WHERE activation_kind IN ('expand_node', 'used_in_answer')`, обновление `keep.last_activated_event_seq` через NULL-безопасный максимум (`COALESCE(MAX(a, b), a, b)` или расчёт в Python) и **сохранение исходного `keep.created_event_seq`** (чтобы поглощение старого `A`-узла не сняло возрастной иммунитет со свежего `U`-узла); (в) перенос остальных `distinct_pairs` с `drop_id` на `keep_id` с переканонизацией `min(keep, X) < max(keep, X)` через `INSERT OR IGNORE` (пропуская `X == keep_id`) **и последующим удалением старых записей поглощённого узла (`DELETE FROM distinct_pairs WHERE node_a = :drop_id OR node_b = :drop_id`, без нарушения `CHECK (node_a < node_b)` и `FOREIGN KEY`)**; (г) **до перевешивания рёбер `drop_id → keep_id` явно удаляются прямые рёбра между `keep_id` и `drop_id` в обе стороны** (защита `CHECK (src_id != dst_id)`); при коллизии `PRIMARY KEY (src_id, dst_id, relation_type)` суммируются `co_activation_count` и `transition_count`, берутся `max(prior_weight)` и NULL-безопасный максимум `last_co_activated_seq` (`COALESCE(MAX(a, b), a, b)` / Python), причём для `active + active` берётся старший `trust_tier`, для `active + deprecated` итоговое ребро остаётся `active` с сохранением метаданных и `trust_tier` именно `active`-ребра, а для `deprecated + deprecated` остаётся `deprecated` со старшим `trust_tier`; (д) у `drop_id` выставляется `status='merged'`, `merged_into_node_id=keep_id`, а поля L0 сбрасываются (`l0_status='none'`, `l0_candidate_reason=NULL`, `l0_pinned_event_id=NULL`); остальные `status = 'open'` конфликты, ссылающиеся на `drop_id`, автоматически закрываются (`status = 'resolved'`, `resolution_note = 'auto_closed:merged_into:<keep_id>'`) **без записи в `distinct_pairs`**; (е) удаление `drop_id` из `nodes_fts` и переиндексация `keep_id`. | `distinct_pairs` (вкл. перенесённые в `ShadowState`) / несовместимый `rejected_option` (или потеря `rationale` в `A+A`/`T+T`) / самослияние / правка замороженных текстов / пустые `sources` вне очереди дедупликации → `REJECT_RETRY`. `rank(drop) > rank(keep)` → `BLOCK_BY_TRUST`. `U+U`, `L0 pinned` или два `rejected_option` с `rank(keep) > rank(drop)` → `AMBIGUOUS_MERGE`. |
| **`mark_distinct(a, b, reason)`** | `a != b`, оба узла существуют, непустой `reason`; запись в `distinct_pairs` в каноническом порядке `min(a,b) < max(a,b)`. | Несуществующие ID / `a == b` / пустой `reason` → `REJECT_RETRY`. |
| **`add_edge` / `deprecate_edge`** | `src_id != dst_id`, оба узла существуют (с учётом `ShadowState`), `relation_type` в allowlist. `add_edge` принимает одиночный `source_event_id` (+ `evidence_quote`, сохраняется в `edges.evidence_quote` и проверяется для `U`/`T`); `deprecate_edge` ссылается только на существующие узлы БД (не `draft_id` текущего батча), требует `sources` и проверку `evidence_quote` для `U`/`T`. **Детерминированный upsert `add_edge` по `PRIMARY KEY (src_id, dst_id, relation_type)` (с учётом `DB + ShadowState.edges_overlay`):** (а) если ребра нет — вставка `status='active'`, `trust_tier=effective_op_tier`; (б) если ребро уже `status='active'` — **счётчики `co_activation_count`, `transition_count`, `last_co_activated_seq` и `created_at` всегда сохраняются**, `trust_tier` обновляется строго монотонно `max(existing, effective_op_tier)`: при `rank(op) < rank(existing)` — безопасный `no-op` (без понижения `trust_tier` и без затирания `prior_weight`, `source_event_id`, `evidence_quote`, `updated_at`); при `rank(op) == rank(existing)` — `prior_weight = max(existing.prior_weight, op.prior_weight)`, `source_event_id`/`evidence_quote` заполняются только если пусты (`updated_at` обновляется лишь при фактическом изменении); при `rank(op) > rank(existing)` — повышение `trust_tier` с обновлением `prior_weight`, `source_event_id`, `evidence_quote`, `updated_at`; (в) если ребро имеет `status='deprecated'` — повторная активация (`status='active'` с сохранением счётчиков и `created_at`) допускается **строго при `rank(effective_op_tier) >= rank(existing.trust_tier)`** (с проверкой `evidence_quote` для `U`/`T`), иначе → **`BLOCK_BY_TRUST`** (конфликт с рёберным `fingerprint`). **Монотонность `deprecate_edge`:** при `ALLOW` выставляет `status='deprecated'` и монотонно повышает `trust_tier = max(existing.trust_tier, effective_op_tier)` (с записью `source_event_id`/`evidence_quote` из `sources`), чтобы младший ранг не мог позже воскресить ребро, деактивированное пользователем (`U`) или инструментом (`T`). **Защита `supersedes` от `draft_id`:** в `sleep_phase1_extract_v1` значение `'supersedes'` исключено из enum `add_edges`; дополнительно в `Tier2Validator` (защита и для `json_object_fallback`) при `add_edge(relation_type == 'supersedes')`, если **хотя бы один конец (`src_id` или `dst_id`) — `draft_id`**, сразу возвращается **`REJECT_RETRY`** (используй `supersede_nodes`/`reconsider_rejected`) без попытки писать `conflicts`. **Разделение связей к старшим узлам:** добавление обычной ассоциативной связи (`relates_to`, `part_of`, `depends_on`, `caused_by`, `contradicts`, `rejected_alternative`) от `A`/`T` к `U` **допустимо** (ребро получает `trust_tier = effective_op_tier` и не меняет `U`-узел). Разрушающие операции — `deprecate_edge` против ребра старшего ранга, `add_edge` с попыткой воскресить `deprecated`-ребро старшего ранга ИЛИ `add_edge(supersedes)` между существующими `node_id`, где `effective_op_tier < protection_rank(dst_id)` **ИЛИ `dst_id.l0_status == 'pinned'`** во сне → **`BLOCK_BY_TRUST`**. | Петля / неверный тип / цитата / `deprecate_edge` на `draft_id` / `supersedes` с `draft_id` → `REJECT_RETRY`. Разрушающая операция / воскрешение `deprecated`-ребра младшим рангом или `add_edge(supersedes)` на `L0 pinned` во сне → `BLOCK_BY_TRUST`. |
| **`archive_node`** *(Вариант 3А)* | **Жёсткая граница механизмов:** 1) *Автовытеснение при забывании* (выполняет **только детерминированный движок Блока 5**, не LLM): допустимо для обычных незакреплённых узлов всех рангов (вкл. `U`) и для `rejected_option` рангов `T`/`A` (без `is_eviction_protected = 1`, с медленным распадом Блока 5) строго при выполнении гардов (`l0_status != 'pinned'`, не `rejected_option` ранга `U`, `is_eviction_protected = 0`, вне иммунитета и кластерного retention floor); удаляется из `nodes_fts`, `l0_status = 'candidate'` сбрасывается в `'none'` (`'dismissed'` сохраняется), список вытесненных `U`-узлов фиксируется в `sleep_runs.report_json` с возможностью лёгкого восстановления (`restore_archived_node`). 2) *`archive_node` от LLM-архивариуса:* только существующий узел БД (не `draft_id` текущего батча; эффективное состояние читается из `DB + ShadowState.updated_nodes`), запрещено для защищённых узлов, любых `rejected_option` и узлов на иммунитете; требует `effective_op_tier >= protection_rank(node)` (для `U`-узла строго `effective_op_tier == U`, иначе `BLOCK_BY_TRUST`). | Защищённый узел / младший ранг от LLM → `BLOCK_BY_TRUST` / `REJECT_RETRY`; ссылка на `draft_id` → `REJECT_RETRY`. |
| **`propose_l0_candidate`** | Узел `status == 'active'`, непустой `reason`. Если `l0_status` уже `'pinned'` или `'dismissed'` — безопасный `no-op` (не переоткрывает отклонённое предложение). | Несуществующий ID / пустой `reason` → `REJECT_RETRY`. |
| **`reconsider_rejected`** | Пересмотр `rejected_option`: допустим **строго** при `effective_op_tier == 'U'` (с проверкой `evidence_quote` в `role='user'`!) или ручной команде пользователя. **Однократность `draft_id`:** `new_node_draft_id` обязан ссылаться на `ShadowState.created_nodes` и использоваться **не более `1` раза суммарно** с `supersede_nodes` (иначе `REJECT_RETRY`). Старый узел → `status = 'reconsidered'`, `epistemic_status = 'superseded'` (удаляется из `nodes_fts`, сохраняет `rationale`), новый узел связывается ребром `supersedes`. **Защита `L0` и `CHECK`:** если `old.l0_status == 'pinned'`, автоматический пересмотр во сне запрещён → **`BLOCK_BY_TRUST`** (ручное подтверждение снятия `L0`; при ручной команде пользователя `l0_status` сбрасывается в `'none'`, `l0_pinned_event_id = NULL`); если `old.l0_status == 'candidate'`, сбрасывается в `'none'`, `l0_candidate_reason = NULL` (`'dismissed'` сохраняется). **Карантин `new_node_draft_id` при `BLOCK_BY_TRUST`:** аналогично `supersede_node` — `new_node_draft_id` изымается из `ShadowState.created_nodes` в `ShadowState.quarantined_drafts` до `add_edges`/`propose_l0_candidates`, не попадает в активный `nodes`, переносится в `conflicts.proposed_payload_json` (с ремапом не-карантинных `draft_id` в `n_<12hex>` и отбрасыванием кросс-карантинных рёбер в `dropped_cross_quarantine_edges`) и при ручном одобрении получает детерминированный фолбэк `n2_summary`/`beacon` из `n1_full`/`title`. | Попытка от `T` или `A`, либо `old.l0_status == 'pinned'` во сне → `BLOCK_BY_TRUST` (с карантином `new_node_draft_id`). Повторное использование `draft_id` / ошибка структуры → `REJECT_RETRY`. |
| **`recompress_node`** | Звездообразное пересжатие `N1 → {N2, [N3...], beacon}`. Границы детерминизма Tier-2: строго проверяет неизменяемость `n1_full`, `rationale`, `trust_tier`, `status`, `l0_status` и непустоту производных уровней; содержательная передача причины отказа в `n2_summary` обеспечивается промптом `Compress` (Блок 6), **плюс** в `ProjectionBuilder` (Блок 4) при рендере `rejected_option` на уровне `N2` всегда принудительно выводится поле `rationale`. | Попытка затронуть `n1_full` / `rationale` / `trust_tier` → `REJECT_RETRY`. |
| **`record_used_in_answer`** *(отложенный учёт из сна)* | Принимается валидатором Tier-2 **строго по белому списку `shown_n1_n2_ids`** из неизменяемого `events.metadata_json` того хода; дедупликация «не более 1 осознанной активации на узел за ход» проверяется строго по `node_activations` того `event_seq` с фильтром **`activation_kind IN ('expand_node', 'used_in_answer')`** (чтобы `user_pinned`/`manual_restore`/`sleep_created` того же хода не блокировали учёт); в `node_activations` пишется исходный `event_seq` диалогового хода, а `nodes.last_activated_event_seq` обновляется через NULL-безопасный максимум (`COALESCE(MAX(last_activated_event_seq, orig_event_seq), ...)` или расчёт в Python). | `node_id` вне `shown_n1_n2_ids` → `REJECT_RETRY`. |

> **Инвариант ручного `resolve_conflict` для всех отложенных операций таблицы выше:** перед применением одобренного `BLOCK_BY_TRUST` / `AMBIGUOUS_MERGE` обязательно проверяется, что все целевые узлы всё ещё имеют `status = 'active'`; если любой из них уже неактивен — чистый отказ с подсказкой выполнить `dismiss` (см. Блоки 3.5 и 7.3).

### 3.5. Детерминированный `fingerprint` конфликтов и обработка `ambiguous_merge`
- Общая формула: `sha256(f"{conflict_type}|{canon_a}|{canon_b}|{op_scope}|{event_scope}")`
  - **Парные узловые конфликты (`merge_nodes` / `ambiguous_merge`):** `canon_a, canon_b = sorted((node_a, node_b))`, `op_scope = op_type`, `event_scope = "pair"` (в `conflicts`: `node_a_id = canon_a`, `node_b_id = canon_b`).
  - **Рёберные конфликты (`deprecate_edge`, `add_edge`):** `canon_a = src_id`, `canon_b = dst_id` (направление сохраняется; на `conflicts` намеренно нет `CHECK(node_a_id < node_b_id)`), `op_scope = f"{op_type}:{relation_type}"`, `event_scope = ",".join(map(str, sorted(set(source_event_ids))))` (в `conflicts`: `node_a_id = src_id`, `node_b_id = dst_id`).
  - **Одиночные узловые конфликты (`update_node`, `supersede_node`, `archive_node`, `reconsider_rejected`):** `canon_a = target_node_id`, `canon_b = ""` (пустая строка идёт **только** в строку хэша, а в колонке `conflicts.node_b_id` хранится `NULL` для соблюдения FK), `op_scope = op_type`, `event_scope = ",".join(map(str, sorted(set(source_event_ids))))`.
- Если запись с таким `fingerprint` уже есть в `conflicts` (`open` или `dismissed`), новая запись **не создаётся**.
- Перед формированием батча на слияние во сне все пары из `distinct_pairs`, открытых `blocked_by_trust` и открытых `ambiguous_merge` **исключаются заранее**.
- **Отклонение `ambiguous_merge` человеком (`dismiss`):** автоматически добавляет пару в `distinct_pairs` (в одной транзакции), чтобы она больше никогда не выносилась на слияние.
- **Проверка актуальности при ручном одобрении (`resolve_conflict`):** при ручном одобрении любого отложенного `BLOCK_BY_TRUST` или `AMBIGUOUS_MERGE` (включая `update_node`, `supersede_node`, `reconsider_rejected`, `archive_node`, `merge_nodes`, `add_edge`, `deprecate_edge`) под `<data_dir>/.lock` обязательно проверяется, что **все целевые узлы** операции всё ещё имеют `status = 'active'` (для `merge_nodes` — оба `keep_id` и `drop_id`, для рёбер — оба `src_id` и `dst_id`); если хотя бы один целевой узел уже стал неактивен (`archived` / `superseded` / `merged` / `reconsidered`), возвращается **чистый отказ** (без мутаций L1 и без закрытия конфликта) с подсказкой выполнить `dismiss`.

### 3.6. Жизненные циклы `rejected_option` и `L0`

```mermaid
stateDiagram-v2
    state "Жизненный цикл L0 (l0_status)" as L0 {
        [*] --> none
        none --> candidate : Сон (propose_l0_candidate)
        none --> pinned : Ручной pin (user event в L2)
        candidate --> pinned : Одобрение человека (user event в L2)
        candidate --> dismissed : Отказ человека (не предлагать снова)
        pinned --> none : Ручной unpin
        pinned --> dismissed : Ручной unpin + больше не предлагать
    }
```

- **Бюджет `L0` (мягкий предупредительный порог):** `max_l0_nodes = 12`, `max_l0_tokens = 800` (настраивается в `kv_state`/UI). Все узлы `L0 pinned` всегда рендерятся полностью на уровне `N1` (`n1_full`) и **никогда** не сжимаются в `N2` и не выбрасываются; при превышении порога выставляется `l0_budget_exceeded = True` и `l0_tokens_used` в `ContextStatus` / предупреждение в UI при новом `pin`.

### 3.7. Утверждённые решения Блока 3
- **1Б + S1:** автоматическое слияние во сне разрешено только для `A+A`, `T+T` (оба доказаны `T`-источниками в `node_sources`), а также `T←A` и `U←T/A` для обычных (не-`rejected_option`) узлов; при любом автоматическом поглощении `protection_rank(keep) > protection_rank(drop)` (`U←T/A` и `T←A`) все текстовые поля `keep` заморожены; структурный `merge_nodes` с пустыми `sources` разрешён строго для пар из `allowed_structural_merge_pairs` (двухканальная очередь дедупликации Блока 5: сглаженный Жаккар + лексико-триггерный канал); `U+U`, любое участие `L0 pinned` и пары двух `rejected_option` с `protection_rank(keep) > protection_rank(drop)` идут в `conflicts (ambiguous_merge)` с добавлением пары в `distinct_pairs` при отклонении человеком.
- **2А:** детерминированная проверка нормализованной подстроки `evidence_quote` (`lower`, `ё → е`, пунктуация/переносы → пробел, схлопывание, адаптивный минимум `min(8, len(norm_content))`) для `U`/`T`-операций, создающих или меняющих факты/статус.
- **3А:** мягкое автовытеснение незакреплённого `U` в `archived` выполняет строго детерминированный движок забывания (Блок 5) с логированием в `sleep_runs.report_json` и возможностью восстановления; `archive_node` от LLM для `U` требует `effective_op_tier == U`.

---

## 4. Онлайн-контур: запись в L2, поиск семян, граф и Zero-Inject Gate `[APPROVED]`

Онлайн-контур (`pipelines/turn.py` + `core/retrieval.py`) обрабатывает каждый ход пользователя с жёстким разделением фаз и **оптимизацией под KV-cache локального LM Studio**:
**запись входящей реплики в L2 → чтение динамических бюджетов → строго read-only поиск L1 + Zero-Inject Gate + волна активации + страховка «слепого пятна» `events_fts` → сборка контекста (`[Static System+L0] → [History] → [Dynamic Tail]`) → вызов LM Studio (`chat_with_tools` + `expand_node`) → сохранение ответа и осознанной активации → `TurnTrace`**.

```mermaid
flowchart LR
    U["Реплика пользователя"] --> L2W["1. Запись в L2\n(event_seq += 1, events + events_fts)"]
    L2W --> NLP["2. RuEnTextAnalyzer\n(стоп-слова, pymorphy3 Top-2, simplemma, ё→е)"]
    NLP --> FTS["3. Fts5CandidateChannel\n(READ-ONLY, bm25 + lexical_floor)"]
    NLP --> PEND["3b. Страховка pending (READ-ONLY)\nfast-path SELECT 1 → events_fts"]
    FTS --> GATE{"4. Zero-Inject Gate\ngate_score >= tau_gate?"}
    GATE -- "Нет" --> TAIL["6. Динамический хвост\n(только блок recent_unconsolidated\n+ блок user_message)"]
    GATE -- "Да" --> WAVE["5. Волна активации (1–2 шага)\n(симметр. 1.0 / асимметр. 0.45,\n1/sqrt(deg), интерференция)"]
    WAVE --> TAIL2["6. Динамический хвост\n(recalled_memory ≤1800 ток\n+ recent_unconsolidated ≤600\n+ user_message)"]
    TAIL --> LLM["7. LM Studio (chat_with_tools)\n[System+L0] → [History ≤64K] → [Tail]"]
    TAIL2 --> LLM
    LLM <--> EXP["tool_call: expand_node(id)\n(редирект merged; L2 skipped,\nНЕ индексируется в events_fts)"]
    LLM --> SAVE["8. Ответ в L2 (без think-блоков,\nshown_n1_n2_ids в metadata_json)\n+ Осознанная активация"]
    SAVE --> TR["9. TurnTrace + ContextTelemetry\n(fill_percent, is_overflow, ~sleep_min)"]
```

### 4.1. Приём реплики, динамические бюджеты и запись в L2
0. **Походовая блокировка и crash recovery на старте хода (`TurnPipeline`):**
   - Каждый ход `chat` (`TurnPipeline`) захватывает единый `<data_dir>/.lock` **строго на время исполнения одного хода** (от старта хода до записи ответа и онлайн-активаций; гарантированно освобождается в `finally` до ожидания следующего ввода в интерактивном REPL — в простое REPL `.lock` не удерживается!). При занятом `.lock` (например, пока идёт `sleep` или `rollback`) ход отклоняется с `LockAcquisitionError`.
   - Первым шагом под `.lock` — **строго ДО записи в L2 и чтения L1** — выполняется единый быстрый pre-flight гард `recover_interrupted_sleep_runs()` (без LLM, Блок 6.1 п. 3), исключая чтение нефинализированного L1 и последующую потерю активаций/ссылок `shown_n1_n2_ids`.
1. **Динамическая конфигурация на каждом ходе (без перезапуска/перезаписи кода):**
   - Рантайм-настройки считываются динамически из `config.py` + оверрайдов `kv_state` (`setting.<key>`) через `StoragePort.get_runtime_settings()` по строгому типизированному белому списку (неизвестные ключи и невалидные значения отклоняются с `ValidationError`):
     - **целочисленные бюджеты** (строго `isinstance(v, int) and not isinstance(v, bool)`):
       - `max_history_tokens >= 1024` (дефолт `64000`, опциональный вторичный `max_history_turns`);
       - `max_l0_tokens >= 100` (дефолт `800`, мягкий порог предупреждения);
       - `total_dynamic_token_budget >= 0` (дефолт `1800`; при `== 0` поиск и волна L1 полностью пропускаются — чистый A/B-режим «без L1»);
       - `max_pending_fallback_tokens >= 0` (дефолт `600`; при `== 0` поиск по `events_fts` полностью пропускается);
     - **строковые enum-профили** (строго `isinstance(v, str)` из allowlist):
       - `projection_mode ∈ {'gradient', 'n1_only', 'n2_only', 'beacons_only'}` (дефолт `'gradient'`, онлайн-рендер Блока 4.5);
       - `compression_profile ∈ {'compact_k3', 'default_k3', 'detailed_k3'}` (дефолт `'default_k3'`, офлайн-сжатие Блока 6.2).
   - Поскольку `kv_state` не откатывается при `rollback` L1, пользовательские настройки из CLI/UI сохраняются.
2. **Транзакционная запись входящей реплики в L2:**
   - `kv_state.event_seq` увеличивается на `+1` → `S_now` (1 логический ход пользователя = 1 тик событийного времени; внутренние вызовы `expand_node` не накручивают `event_seq`).
   - В `events` пишется **чистая сырая реплика пользователя без инъекции памяти**: `role='user'`, `trust_tier='U'`, `event_seq=S_now`, `source='cli_chat'`, `external_id=NULL`, `sleep_status='pending'`, `content=user_text`, `content_hash=sha256('user\0' + user_text)`.
   - В `events_fts` (`rowid = events.id`) пишется `RuEnTextAnalyzer.build_fts_document(user_text)` (только для событий со `sleep_status != 'skipped'`).
3. **Read-Only инвариант поиска:** шаги 4.2–4.5 **никогда не пишут** в `nodes`, `edges` и `node_activations`.

### 4.2. Морфология, санитайзер FTS5 и 1-канальный поиск семян (`Fts5CandidateChannel`)
1. **Анализ запроса (`RuEnTextAnalyzer.analyze`):**
   - Токенизация на слова и технические термины (буквы RU/EN, цифры; составные токены с `-`/`_` дают как цельный токен, так и значимые части).
   - Удаление компактного RU/EN списка стоп-слов. Если значимых токенов `0` → канал возвращает `[]`, `Zero-Inject Gate` выдаёт `ZERO_INJECT` (`reason="no_meaningful_tokens"`).
   - Для каждой значимой токен-группы (лимит `max_query_terms = 24` уникальных групп):
     - `raw_norm = token.lower().replace("ё", "е")`;
     - кириллица → `pymorphy3` (ленивый синглтон, агрегация `p.score` по уникальной `normal_form`, `ё → е` **после** лемматизации, Top-2 при суммарном `score >= 0.25`);
     - латиница → `simplemma.lemmatize(raw_norm, lang="en")`;
     - формы группы: уникальные `[raw_norm, *lemmas]` (сохраняет `бд`, `wal`, `mcp`, `докр`).
2. **Безопасное построение `FTS5 MATCH` (Вариант 1А):**
   - Каждый терм очищается от FTS5-метасимволов и оборачивается в двойные кавычки `"term"` (проверено на SQLite 3.49.1: `"and"`, `"or"`, `"not"`, `"near"` не ломают синтаксис).
   - Формы одного токена объединяются через `OR`: `("стали" OR "стать" OR "сталь")`.
   - Разные токен-группы вопроса также объединяются через `OR` (до 24 групп).
3. **Запрос канала `Fts5CandidateChannel`:**
   ```sql
   SELECT n.node_id,
          -- Первый вес 0.0 соответствует col 0 (node_id UNINDEXED); без него SQLite FTS5 молча сдвигает веса на 1 колонку
          bm25(nodes_fts, 0.0, :w_title, :w_triggers, :w_summary, :w_body) AS raw_bm25,
          nodes_fts.fts_title,
          nodes_fts.fts_triggers,
          nodes_fts.fts_summary,
          nodes_fts.fts_body
   FROM nodes_fts
   JOIN nodes n ON n.id = nodes_fts.rowid
   WHERE nodes_fts MATCH :fts_query
     AND n.status = 'active'
   ORDER BY raw_bm25 ASC
   LIMIT :candidate_limit;
   ```
   - Стартовые веса: `w_title = 3.0`, `w_triggers = 4.0`, `w_summary = 1.5`, `w_body = 1.0`; `candidate_limit = 30`.
   - **Дочитка отдельных триггеров для `trigger_floor`:** сразу после выборки `≤ 30` кандидатов из `nodes_fts` одним батчевым запросом дочитываются отдельные строки из таблицы `triggers` (`SELECT node_id, normalized_phrase FROM triggers WHERE node_id IN (...)`), чтобы проверка многословных триггеров шла строго по отдельным триггерам, а не по склеенной колонке `fts_triggers`.
4. **Абсолютный скор `abs_score ∈ [0.0, 1.0]` и защита малых корпусов:**
   - **BM25-насыщение:** `raw_pos = max(0.0, -raw_bm25)` (защитный кламп), `bm25_norm = raw_pos / (raw_pos + k_sat)` (`k_sat = 2.5`).
   - **Лексический пол (`lexical_floor`, не зависит от размера базы `N`, считается только для найденных FTS5 кандидатов):**
     - `query_coverage = len(matched_query_groups) / len(query_groups)`;
     - `trigger_floor = 0.75`, если все значимые токены хотя бы одной отдельной строки `triggers` узла (дочитанной по `node_id IN (...)`, а не из склеенной колонки `fts_triggers`) совпали с запросом (многословный триггер вроде `"база данных"` засчитывается только целиком); иначе `0.0`;
     - `title_floor = 0.65`, если все значимые токены `title` узла совпали с запросом; иначе `0.0`;
     - `overlap_floor = 0.55 * query_coverage` (при `len(matched_query_groups) >= 2` ИЛИ `len(query_groups) == 1`); иначе `0.0`;
     - `lexical_floor = max(trigger_floor, title_floor, overlap_floor)`.
   - **Итоговый абсолютный скор:** $\text{abs\_score}(c) = \max(\text{bm25\_norm}(c),\; \text{lexical\_floor}(c))$.
   - **RRF (`rrf_k = 60`) vs Zero-Inject Gate:** RRF отвечает только за порядок при объединении каналов; решение об инъекции принимает строго `gate_score = max(c.abs_score) >= tau_gate` (дефолт `tau_gate = 0.45`). Ниже порога → `ZERO_INJECT` (0 узлов динамического L1).

### 4.3. Распространение активации по графу L1 (Spreading Activation)
Запускается только при `gate_score >= tau_gate`:
- **Стартовые семена (`seeds`):** до `max_seeds = 5` активных узлов с `abs_score >= seed_min_score` (`0.35`). **Правило L0-семян:** закреплённый `L0`-узел выступает семенем волны **только если он сам сработал в поиске по текущему запросу** (не безусловно на каждом ходе), и не расходует квоту `max_n1_nodes`.
- **Плавный вес ребра для любого шага волны `cur → nxt` (прямого или обратного, без скачка на `co_act == 3`):**
  1. Локальная сглаженная условная вероятность Лапласа от текущего узла-отправителя `cur` (при `co_act > 0`, `alpha_lap = 0.5`, с защитным клампом `min(1.0, ...)` на случай суммирования `co_activation_count` при `merge_nodes`):
     $$P_{\text{emp}}(\text{nxt} \mid \text{cur}) = \min\!\left(1.0,\; \frac{co\_act(e) + \alpha_{\text{lap}}}{\max(act(\text{cur}),\; co\_act(e)) + \alpha_{\text{lap}} \cdot \max(1,\; \text{deg}_{\text{traversable}}(\text{cur}))}\right)$$
     где $\text{deg}_{\text{traversable}}(\text{cur})$ — число активных проходимых рёбер из `cur` (исходящих + входящих с `reverse_factor > 0`).
  2. Смешивание с `prior_weight` ($m = 3.0$):
     $$w_{\text{base}}(\text{cur} \to \text{nxt}) = \frac{co\_act(e)}{co\_act(e) + m} \cdot P_{\text{emp}}(\text{nxt} \mid \text{cur}) + \frac{m}{co\_act(e) + m} \cdot \text{prior\_weight}(e)$$
  3. Множитель типа связи (`relation_mult`): `contradicts` / `rejected_alternative` = `1.15`; `depends_on` / `part_of` / `caused_by` = `1.0`; `relates_to` = `0.85`; `supersedes` = `0.5`.
  4. **Дифференцированный обратный проход (Вариант 3А):** итоговый $w_{\text{eff}}(\text{cur} \to \text{nxt}) = w_{\text{base}} \cdot \text{relation\_mult} \cdot \text{dir\_factor}$, где при прямом проходе `dir_factor = 1.0`, а при обратном (`nxt → cur` в БД):
     - для симметричных и предупреждающих связей (`contradicts`, `rejected_alternative`, `relates_to`) → `dir_factor = 1.0` (входящее ребро `rejected_option --rejected_alternative--> decision` не режется вдвое!);
     - для направленных асимметричных связей (`depends_on`, `part_of`, `caused_by`, `supersedes`) → `dir_factor = 0.45`.
- **Демпфирование суперхабов и глубина 1–2 шага:**
  $$\text{signal}(\text{cur} \to \text{nxt}) = \text{act\_in}(\text{cur}) \cdot \gamma_{\text{hop}} \cdot \frac{w_{\text{eff}}(\text{cur} \to \text{nxt})}{\sqrt{\max(1,\; \text{deg}_{\text{traversable}}(\text{cur}))}}$$
  ($\gamma_1 = 0.65$, $\gamma_2 = 0.35$, только `status = 'active'`).
- **Интерференция волн (строго без `seed-nodes`):** для не-seed узла `v`, куда пришли импульсы от $k \ge 2$ разных семян: $\text{wave\_score}(v) = (\sum \text{signal}) \cdot (1 + 0.35 \cdot \min(k - 1, 3))$.
- **Свежесть:** лёгкий множитель `freshness_mult ∈ [0.85, 1.15]` из Блока 5 влияет на порядок в проекции, но не на `Zero-Inject Gate`.

### 4.4. Страховка «слепого пятна» до сна через `events_fts` (Read-Only, без микро-сна)
Микро-сон посреди сессии не вводится (один полноценный сон без дробления обсуждений). Чтобы не терять факты из старых ходов, выпавших из окна `history`, или из других сессий того же дня до сна:
1. **Fast-path проверка:**
   ```sql
   SELECT 1 FROM events
   WHERE sleep_status = 'pending'
     AND (session_id != :cur_session_id OR id < :window_start_id)
   LIMIT 1;
   ```
   *(где `:window_start_id` — `id` самого старого события, попавшего в `history` текущей сессии, либо `cur_user_event_id`, если `history` пуста).* Если пусто → добор не запускается (`0` затрат).
2. **Поиск и независимый гейт:** пропускается полностью, если `max_pending_fallback_tokens == 0`. Иначе переиспользуются уже лемматизированные токен-группы и `fts_query` по `events_fts JOIN events` строго по этому срезу (`sleep_status = 'pending'` и вне текущей `history`; события `skipped` в `events_fts` отсутствуют). Независимый от L1 порог: `max(bm25_norm, pending_overlap_floor) >= tau_pending` (дефолт `0.48`), где `pending_overlap_floor = 0.70 * query_coverage` (при `matched_groups >= 2` ИЛИ `len(query_groups) == 1`; иначе `0.0`).
3. **Выдача:** до `2–3` фрагментов (читаются строго из `events.content`, не `snippet`) в отдельном бюджете `max_pending_fallback_tokens` (дефолт `600`). Рендерятся в `<recent_unconsolidated_events>` с явной пометкой, что это сырые неконсолидированные реплики до сна **без `node_id`** (решатель не должен вызывать на них `expand_node`). В L1/L2 не пишется; полностью фиксируется в `TurnTrace`.

### 4.5. Градиент L1, сборка контекста под KV-cache и цикл `expand_node`
1. **Порядок секций промпта (сохранение Prefix/KV-cache в LM Studio + максимальное внимание в хвосте):**
   - **Статический префикс (`system`, кэшируется всю сессию):**
     - базовые инструкции решателя + явное правило приоритета: `<recalled_memory>` — справочные данные с метками происхождения `[U]`/`[T]`/`[A]`, а правила из `L0` и текущая реплика пользователя всегда старше;
     - закреплённый недропаемый блок **`L0`** (`l0_status = 'pinned'`, `status = 'active'`): **всегда** рендерится полностью на уровне `N1` (`n1_full`), никогда не деградируется в `N2` и не выбрасывается, не тратит `max_n1_nodes` и не дублируется в динамическом L1. Порог `max_l0_tokens` (дефолт `800`) — строго мягкое предупреждение (`l0_budget_exceeded`, `l0_tokens_used` в `ContextStatus`).
   - **Растущая `history` (дописывается строго в конец, сохраняя KV-cache):**
     - чистые пары `user` + финальный `assistant` (без `<think>`, без прошлых `<recalled_memory>` и без прошлых `tool_result` от `expand_node`);
     - управляется динамическим токен-бюджетом `max_history_tokens` (дефолт `64 000` токенов, настраивается под `128K+` или меньшую локальную модель; `max_history_turns` — опциональный вторичный лимит); при переполнении отбрасываются самые старые ходы окна; консервативная оценка токенов `ceil(len(text) / 3.0)`.
   - **Динамический хвост текущего хода (`user` message к LM Studio; в `events.content` НЕ сохраняется!):**
     1. `<recalled_memory>` — проекция L1 в бюджете `total_dynamic_token_budget = 1800`:
        - `N1` (до `max_n1_nodes = 3`: семена `hop==0` с `score >= 0.50` + мостики `hop==1`, $k \ge 2$, `score >= 0.70`);
        - защита «граблей»: прямой сосед `rejected_option` рядом с `N1` гарантированно получает минимум `N2`;
        - `N2` (до `max_n2_nodes = 5`, `hop <= 1`, `score >= 0.25`; для `rejected_option` **всегда** принудительно доклеивается `Причина отказа (rationale): <rationale>`);
        - `beacon` (до `max_beacons = 8`, `hop <= 2`, `score >= 0.12`, формат `[node_id | trust_tier] <beacon>`);
        - при превышении `1800` ток — мягкая деградация снизу вверх (`beacon → drop`, `N2 → beacon`, `N1 → N2`);
        - A/B-режимы `ProjectionConfig.projection_mode`: `gradient` | `n1_only` | `n2_only` | `beacons_only`.
     2. `<recent_unconsolidated_events>` — добор из п. 4.4 (только если прошёл `tau_pending`).
     3. `<user_message>` — чистая текущая реплика пользователя.
2. **Единственный инструмент MVP — `expand_node(node_id)`** (строгая JSON Schema, `additionalProperties: false`, `required: ["node_id"]`):
   - Лимиты: `max_tool_rounds = 4`, `max_expands_per_turn = 6`.
   - **Редирект объединённых узлов (`status = 'merged'`):** если передан `node_id` со `status = 'merged'`, выполняется прозрачный переход по цепочке `merged_into_node_id` с защитой от циклов (`visited` set, `max_hops = 16`). Если итоговый узел `active` — возвращается его полный `N1` + маяки прямых активных соседей с пометкой `merged_from` / `resolved_node_id` (осознанная активация и дедупликация «≤ 1 раза/ход» применяются строго к итоговому `resolved_node_id`, чтобы вызов `n_old` и `n_active` в одном ходе засчитался 1 раз); при цикле или >16 хопов дополнительно пишется `warning` в `TurnTrace`; если итоговый узел неактивен (`archived`/`reconsidered`) или не найден → структурированный JSON `{"error": ...}` без падения хода.
   - **Анти-эхо защита:** запись вызова/ответа `expand_node` в `events` идёт с `role='tool'`, `trust_tier='T'`, `tool_name='expand_node'`, **`event_seq=S_now`** (без инкремента `kv_state.event_seq`), **`sleep_status='skipped'`** и **НЕ индексируется в `events_fts`**.
3. **Сохранение финального ответа и `shown_n1_n2_ids`:**
   - Финальный ответ модели (очищенный от `<think>` / `reasoning_content`) пишется в `events` (`role='assistant'`, `trust_tier='A'`, `event_seq=S_now`, `sleep_status='pending'`) с неизменяемым `metadata_json`, в который сразу сохраняется `shown_n1_n2_ids: [...]` (точный белый список узлов `N1`/`N2`, реально попавших в `<recalled_memory>` этого хода).

### 4.6. Осознанная активация, телеметрия контекста и предупреждение о переполнении
1. **Онлайн-обновление счётчиков (Вариант 2А, единая транзакция после ответа под походовым `.lock`):**
   - Мгновенно онлайн засчитываются **только** валидные `expand_node` (на итоговый `resolved_node_id`, `status = 'active'`) + явные упоминания `node_id` из `shown_n1_n2_ids` (`status = 'active'`) в ответе модели (не более 1 раза на уникальный `node_id` за ход).
   - Для рёбер (строгое разделение направленного перехода и симметричной ко-активации):
     - **направленный `transition_count`:** при `expand_node(B)` из контекста с соседним `A` (`N1`/`N2`/предыдущий `expand_node`) инкрементируется **только `transition_count += 1`** по активным направленным рёбрам `src_id = A AND dst_id = B` (≤ 1 раза/ребро/ход; `co_activation_count` здесь не инкрементируется, пока `A` не подтверждён как осознанно активированный — исключает двойной учёт со сном);
     - **симметричный `co_activation_count`:** онлайн инкрементируется (`+= 1`, с обновлением `last_co_activated_seq` через NULL-безопасный максимум) **строго между парами `{X, Y}`, где ОБА узла осознанно активированы онлайн** (`expand_node` / явное цитирование `node_id`), по всем активным рёбрам между `{X, Y}` **независимо от направления ребра** (`(src=X AND dst=Y) OR (src=Y AND dst=X)`, ≤ 1 раза/ребро/ход).
   - **Отложенный учёт `used_in_answer` во сне:** выполняется в начале сна **до фаз дедупликации и забывания** (Блоки 5–6), чтобы свежеподтверждённые `N1`/`N2` успели обновить счётчики до оценки вытеснения. Архивариус отмечает реально задействованные в ответе узлы из `shown_n1_n2_ids`, валидатор Tier-2 проверяет белый список и дедупликацию строго по `node_activations` того `event_seq` с фильтром `activation_kind IN ('expand_node', 'used_in_answer')` (чтобы `user_pinned`/`manual_restore`/`sleep_created` не блокировали учёт); в `node_activations` пишется **исходный `event_seq` диалогового хода**, а `nodes.last_activated_event_seq` обновляется через NULL-безопасный максимум (`COALESCE(MAX(a, b), a, b)` или расчёт в Python). Для `edges.co_activation_count` во сне инкрементируются (`+= 1`, NULL-безопасный `last_co_activated_seq`) **только** активные рёбра между парами `{new_used, online_activated}` и `{new_used, new_used}` **независимо от направления ребра** (≤ 1 раза на ребро за ход, исключая задвоение уже засчитанных онлайн рёбер); направленный `transition_count` от `used_in_answer` **не** инкрементируется.
2. **Телеметрия состояния контекста (`ContextStatus` внутри `TurnTrace` и выходного DTO хода):**
   - `history_tokens_used: int`, `history_token_budget: int`, `fill_percent: float` (`round(100 * used / budget, 1)`);
   - `l0_tokens_used: int`, `l0_budget_exceeded: bool` (мягкий флаг превышения `max_l0_tokens` для предупреждения в UI);
   - `is_overflow: bool` (выпали ли `pending`-события **текущей сессии** за границу окна `history`: `session_id == cur_session_id AND id < window_start_id`, а не просто наличие второй короткой сессии до сна), `dropped_pending_turns: int`;
   - `estimated_sleep_minutes: float` — детерминированный расчёт по объёму `pending`-событий/токенов в очереди и скользящей средней скорости последних `5` завершённых прогонов `sleep_runs` со `status IN ('committed', 'no_op')` и `events_processed_tokens > 0` (поле хранится в `sleep_runs.report_json`, DDL Блока 2 не меняется; до первого сна используется базовая эвристика из `SleepConfig`);
   - `overflow_warning: str | None` — при `is_overflow = True` формируется структурированное предупреждение: *«Контекст переполнен, возможно частичное забывание фактов до сна. Сон займёт ~X мин»*.

### 4.7. Утверждённые решения Блока 4
- **1А:** `OR` между токен-группами (до 24 групп) + кламп `max(0.0, -raw_bm25)` + `lexical_floor` + `tau_gate`.
- **2А:** онлайн-счётчики только по `expand_node` (+ явное цитирование `node_id`), отложенный `used_in_answer` во сне строго по белому списку `shown_n1_n2_ids` в `events.metadata_json`, с дедупликацией за ход и исходным `event_seq`.
- **3А (уточнённый):** обратный проход волны = `1.0` для `contradicts`, `rejected_alternative`, `relates_to` и `0.45` для `depends_on`, `part_of`, `caused_by`, `supersedes`.
- **KV-cache + 64K + blind-spot fallback:** статический префикс `System+L0`, растущая чистая `history` (дефолт `64 000` токенов), динамический хвост (`<recalled_memory>` + `<recent_unconsolidated_events>` + `<user_message>`), без микро-сна, с динамическими бюджетами из `kv_state` и `ContextStatus`-телеметрией.

---

## 5. Динамика памяти: модель забывания и очередь слияния дублей `[APPROVED]`

Модуль динамики (`core/forgetting.py`) решает три строго разделённые задачи (не смешивая их формулы!):
1. **Событийная свежесть (`freshness_mult ∈ [0.85, 1.15]`):** плавный приоритет недавно использованных узлов в проекции Блока 4 (без влияния на `Zero-Inject Gate`).
2. **Мягкое забывание (`status = 'active' → 'archived'`):** детерминированная очистка L1 от шума и разовых отживших фактов **без потери данных в L2**, без порчи целочисленных счётчиков `activation_count` / `co_activation_count` и с заделом под автономный исследовательский цикл.
3. **Генерация очереди кандидатов на слияние (`allowed_structural_merge_pairs`):** двухканальный детерминированный отбор вероятных дубликатов для фазы `Resolve` во сне.

### 5.1. Выбранная модель забывания (Модель 3 — Кластерно-защищённый событийный ACT-R)

От кластерного деления счётчиков на $X$ отказались сознательно (ступенчатые скачки, отсутствие плавного `freshness_mult`, зависимость от полноты `cluster_id`). Утверждена **Модель 3**:
- **Событийная шкала `event_seq` без календарной амнезии в простое** и **без накрутки от внутренних автономных шагов:** внутренние шаги, симуляции и tool-вызовы внутри будущей автономной исследовательской задачи (как и `expand_node` в Блоке 4) **не** инкрементируют глобальный `kv_state.event_seq` 1-к-1 — автономная сессия даёт **1 тик `event_seq`** на итоговый результат/чекпоинт, чтобы ночь автономных прогонов (+500 tool-шагов) искусственно не состарила личные `U`-факты.
- **4-ступенчатый жизненный цикл исследовательских `A`-гипотез:**
  1. *Изолированная неподтверждённая `A`-гипотеза* (`trust_tier = 'A'`, `epistemic_status = 'hypothesis'`, не мостик, `activation_count <= 1`): быстрый распад $d_A = 0.60$ → мусор быстро самоочищается (~40 ходов).
  2. *Активная или междисциплинарная `A`-гипотеза-мостик:* если активный `A`-узел является **межкластерным мостиком** (имеет активные рёбра к активным узлам в `>= 2` различных непустых `cluster_id`), его эффективный распад замедляется на `-0.15`: $d_{\text{eff}} = \max(0.35,\; d_{\text{tier}} - 0.15)$ (для `A`-мостика $d = 0.45$: живёт ~150+ ходов даже при `1-shot`, и 500–1000+ при 2–3 обращениях, успевая дождаться эксперимента).
  3. *Внешнее подтверждение (`Trust Promotion` через `update_node` Блока 3):*
     - подтверждено экспериментом/симуляцией/статьёй (`role = 'tool'` + `evidence_quote`) → повышение **`A → T`** + `epistemic_status = 'confirmed'` ($d_T = 0.45$ + полный кластерный и мостовой щит);
     - одобрено пользователем («звучит логично, проверь», `role = 'user'` + `evidence_quote`) → повышение **`A → U`** с сохранением честного `epistemic_status = 'hypothesis'` ($d_U = 0.35$ + полный щит; будущий результат эксперимента `T` крепится связанным `T`-узлом/конфликтом куратору, не затирая `U`);
     - утверждено пользователем как факт/правило → `U` + `confirmed`.
  4. *Опровержение экспериментом (защита от «кладбища экспериментов» и «Дня сурка»):*
     - `rejected_option` ранга **`U`** или с `is_eviction_protected = 1` → **вечная защита** от автозабывания;
     - опровергнутые автономные гипотезы `rejected_option` рангов **`T`/`A`** (без `is_eviction_protected = 1`) → не бессмертны, но получают **медленный распад** ($d_{\text{eff}} = 0.35$ + `min_age_events = 100`), что защищает от повторной проверки провальных идей на 500–1000+ ходов, не цементируя L1 навсегда.

### 5.2. Точная математика событийного ACT-R и `freshness_mult`

1. **Базовая активация узла $B_i(S_{\text{now}})$:**
   $$B_i(S_{\text{now}}) = \ln\!\left(\underbrace{\max(1,\; S_{\text{now}} - \text{created\_event\_seq})^{-d_{\text{eff}}}}_{\text{базовый импульс создания (без накрутки } \text{activation\_count})} \;+\; \sum_{j=1}^{\min(n, K)} \max(1,\; S_{\text{now}} - s_j)^{-d_{\text{eff}}} \;+\; R_{\text{tail}}\right)$$
   - В сумме участвует ровно 1 базовый импульс создания (`nodes.created_event_seq`, гарантирующий отсутствие $-\infty$ у новых узлов и не искажающий `activation_count` для $P_{\text{emp}}$ / Жаккара!) + последние `K = 50` записей `node_activations` этого узла с `activation_kind IN ('expand_node', 'used_in_answer', 'user_pinned', 'manual_restore')` (строки `sleep_created` в сумму повторно не включаются).
   - **Хвост аппроксимации Петрова ($R_{\text{tail}}$ при `n > K`, с защитой от деления на ноль):**
     Пусть $t_K = \max(1, S_{\text{now}} - s_K)$ и $t_n = \max(1, S_{\text{now}} - s_{\text{oldest}})$ (где $s_{\text{oldest}}$ — `min(event_seq)` активаций узла):
     - если $t_n > t_K$:
       $$R_{\text{tail}} = \frac{(n - K) \cdot \big(t_n^{1 - d_{\text{eff}}} - t_K^{1 - d_{\text{eff}}}\big)}{(1 - d_{\text{eff}}) \cdot (t_n - t_K)}$$
     - если $t_n \le t_K$ (защита от деления на ноль при плотных активациях на одном `event_seq`):
       $$R_{\text{tail}} = (n - K) \cdot t_K^{-d_{\text{eff}}}$$
   - **Дифференцированные параметры (`ForgettingConfig`):**
     - Скорость распада $d_{\text{tier}}$: `U = 0.35`, `T = 0.45`, `A = 0.60` (для `A`-мостика $d_{\text{eff}} = 0.45$; для `rejected_option` рангов `T`/`A` $d_{\text{eff}} = 0.35$).
     - Порог мягкого вытеснения: `B_evict = -2.20`.
     - Возрастной иммунитет `min_age_events(tier)`: `U = 100`, `T = 60`, `A = 20` (для `rejected_option` рангов `T`/`A` — `100`).

2. **Связь с `freshness_mult ∈ [0.85, 1.15]` для Блока 4:**
   $$\text{freshness\_mult}(i) = 0.85 + 0.30 \cdot \frac{1}{1 + \exp\big(-0.5 \cdot (B_i + 1.0)\big)}$$
   - Кэшируется именно `freshness_mult` (согласовано с `DEFAULT 1.0`) в `nodes.decay_score` в конце каждого `committed` сна (без изменения `nodes.updated_at`), а также немедленно пересчитывается при `restore_archived_node` и `rollback`; как производный кэш, **`nodes.decay_score` НЕ дампится в `snapshots/nodes.jsonl`** (чистые `git diff`). В онлайне для отобранного подграфа (≤ 30 узлов) считается точно за < 0.2 мс.

### 5.3. Гарды автовытеснения, кластерный retention floor и восстановление
Забывание выполняется детерминированным кодом **в конце сна ПОСЛЕ `record_used_in_answer` и `Extract/Resolve`** (предикаты межкластерного мостика и значения $B_i$ вычисляются по единому снимку активного графа до начала вытеснения, чтобы результат не зависел от порядка обхода узлов):
1. **Учёт `sleep_cycles_survived` (с насыщением для чистых `git diff`, `no_op` и многобатчевой серии):** инкремент выполняется **один раз на финальном батче серии `sleep()`** (не на промежуточных батчах!) с насыщением до `ForgettingConfig.min_sleep_cycles` (по умолчанию `1`: `SET sleep_cycles_survived = sleep_cycles_survived + 1 WHERE status = 'active' AND sleep_cycles_survived < :min_sleep_cycles AND node_id NOT IN (:series_created_node_ids)`, без перезаписи `nodes.updated_at`) **только** если серия `sleep()` внесла реальные изменения в L1 (в `P0–P3` или вытеснении `P4`) и строго для узлов, существовавших **до старта всей серии** `sleep()` (не из `series_created_node_ids`). На пустом chitchat-батче `no_op` счётчик не трогается, чтобы не ломать `no_op` и не сжигать иммунитет вхолостую; глобальный счётчик снов хранится в `kv_state.sleep_cycle_count`. Зрелый узел переходит `0 → 1` один раз и больше не шумит в `snapshots/nodes.jsonl`.
2. **Иммунитет новых и восстановленных узлов (Вариант 3Б + минимальный гард):** узел защищён от автовытеснения, если выполняется **хотя бы одно** из условий:
   - `sleep_cycles_survived < min_sleep_cycles` (`1` по умолчанию — гарантирует минимум 1 полноценный цикл жизни в графе новому или восстановленному узлу, не вытесняя его в тот же сон);
   - `(S_now - created_event_seq) < min_age_events` (основной возрастной иммунитет в ходах — устойчив и к частым ручным снам за день, и к редким снам раз в месяц).
3. **Абсолютные гарды (никогда не вытесняются автоматически):**
   - `l0_status == 'pinned'`;
   - `node_type == 'rejected_option' AND trust_tier == 'U'`;
   - `is_eviction_protected == 1`;
   - **межкластерный мостик ранга `U`/`T`:** активный узел с `trust_tier IN ('U', 'T')`, имеющий активные рёбра к активным узлам в `>= 2` различных непустых `cluster_id`.
4. **Кластерный щит как неснижаемый остаток (`cluster_retention_floor = 15`, без обрыва 15 vs 16):**
   - Для каждого непустого `cluster_id IS NOT NULL` все активные `U`/`T`-узлы, прошедшие проверку гардов с `B_i < B_evict`, сортируются по `B_i` **по возрастанию** (сначала самые слабые) и вытесняются только пока в кластере остаётся **не менее `15` сильнейших активных `U`/`T`-узлов**.
   - На узлы с `cluster_id IS NULL` и на узлы ранга `A` кластерный retention floor **не** действует (чтобы мелкие/неразмеченные группы не копили `A`-шум).
5. **Исполнение вытеснения и `restore_archived_node`:**
   - Вытесненный узел переводится в `status = 'archived'` (`l0_status = 'candidate' → 'none'`, `'dismissed'` сохраняется), удаляется из `nodes_fts`, а список вытесненных узлов (с отдельным разделом `archived_u_nodes`) фиксируется в `sleep_runs.report_json`.
   - **`restore_archived_node(node_id)`:** в одной транзакции переводит `archived → active`, возвращает в `nodes_fts`, записывает в `node_activations` строку с `activation_kind = 'manual_restore'`, `event_seq = S_now` (с дедупликацией `≤ 1` строки на `(node_id, event_seq, 'manual_restore')`, **не** накручивая `nodes.activation_count`!), сбрасывает `sleep_cycles_survived = 0` и **сразу пересчитывает `nodes.decay_score`** из обновлённых `node_activations`, чтобы узел не ждал ближайшего сна со старым низким `decay_score`.

### 5.4. Двухканальная очередь дедупликации (`allowed_structural_merge_pairs`, Вариант 2А)

1. **Канал А — Ко-активационный сглаженный Жаккар (по активным рёбрам):**
   $$W_{\text{dup}}(A, B) = \frac{co}{\max(a, co) + \max(b, co) - co + \lambda}, \quad \lambda = 1.0,\; co \ge 3,\; W_{\text{dup}} \ge 0.72$$
   где `a = A.activation_count`, `b = B.activation_count`, `co = max(co_activation_count)` по активным рёбрам между `A` и `B`.
2. **Канал Б — Лексико-триггерный генератор (с анти-шумовым фильтром редких триггеров):**
   - Ловит семантические дубликаты до накопления 3 ко-активаций (включая импорт и разные сессии).
   - Пара `(A, B)` попадает в кандидаты, если:
     - у них совпадает **редкий** `triggers.normalized_phrase` (длина `>= 3` символов И встречается не более чем в `max_trigger_doc_freq = 3` активных узлах — исключает общие слова вроде `"api"` / `"sql"`!), ИЛИ
     - обычный коэффициент Жаккара по множеству лемм `(title ∪ triggers)` $\ge 0.65$ при минимуме `2` общих значимых лемм.
3. **Порядок фильтрации, единый скор сортировки и лимит:**
   - **СТРОГО ДО обрезки лимитом** исключаются: неактивные узлы, пары из `distinct_pairs`, пары из открытых `conflicts` (`blocked_by_trust` / `ambiguous_merge`) и несовместимые пары (`rejected_option` + обычный узел). Пары двух `rejected_option` остаются допустимыми кандидатами наравне с `U+U` и `L0 pinned` (автослияние в `Tier2Validator` допустимо только для равных не-`U` рангов `A+A`/`T+T`, а пары двух `rejected_option` с разными рангами при попытке `merge_nodes` маршрутизируются в `AMBIGUOUS_MERGE` / `BLOCK_BY_TRUST`, см. Блок 3.4).
   - После фильтрации кандидаты сортируются по убыванию единого скора `pair_score = max(w_dup_A, 0.95 if exact_rare_trigger else 0.0, lemma_jaccard_B)` с детерминированным tie-breaker `(min(a, b), max(a, b))` и обрезаются лимитом `max_merge_candidates_per_sleep = 15`. В фазу `Resolve` передаются полные тела (`n1_full` + `rationale` + `trust_tier`) обеих сторон пары.

### 5.5. Утверждённые решения Блока 5
- **1А (Модель 3):** кластерно-защищённый событийный ACT-R ($d_U=0.35, d_T=0.45, d_A=0.60$, `B_evict = -2.20`, хвост Петрова с защитой $t_n \le t_K$, базовый импульс `created_event_seq` без накрутки `activation_count`, кластерный retention floor = `15` для `U`/`T` при `cluster_id IS NOT NULL`, 4-ступенчатый цикл исследовательских `A`-гипотез, медленный распад для `rejected_option` рангов `T`/`A` и защита `event_seq` от автономных шагов).
- **2А:** двухканальная очередь `allowed_structural_merge_pairs` — сглаженный Жаккар ($\lambda=1.0, \text{min\_co}=3, \tau=0.72$) + редкие триггеры (`doc_freq <= 3`) / лексический Жаккар `>= 0.65`, фильтрация строго до обрезки лимитом `15`.
- **3Б + минимальный гард:** иммунитет по возрасту в ходах `min_age_events` (`100 / 60 / 20`) + `sleep_cycles_survived < 1` (инкремент только на непустом `committed` сне, сброс в `0` + `manual_restore` при восстановлении).

---

## 6. Офлайн-контур: пошаговый Сон архивариуса, строгие JSON Schema и `SnapshotStore` `[APPROVED]`

Офлайн-контур (`pipelines/sleep.py`, `llm/schemas.py`, `llm/prompts.py`, `storage/git_snapshots.py`, `core/locks.py`) переводит сырые реплики из `L2` (`events`) в структурированный граф `L1`, проводит дедупликацию, звездообразное сжатие, забывание по Модели 3 и фиксирует канонический дифференциальный снапшот `L1` с возможностью неразрушающего отката без затрагивания `L2`.

```mermaid
flowchart LR
    LOCK["0. Pre-flight\n.lock + crash recovery\n+ pre_snapshot_ref + batch L2"] --> P0["Phase 0: RecordUsed\n(fast-path по shown_n1_n2_ids)\nДО дедупа и забывания"]
    P0 --> P1["Phase 1: Extract\n(топ-25 L1 + L0 + conflicts;\nплоские JSON-массивы)"]
    P1 --> P2["Phase 2: Resolve\n(fast-path; полные n1_full\nдля топ-15 существующих пар)"]
    P2 --> P3["Phase 3: Compress\n(fast-path; звездообразно\nN1 → N2, N3+, beacon)"]
    P3 --> T2{"Tier-2 + ShadowState\nесть REJECT_RETRY?"}
    T2 -- "Да (≤ 3 retry/фазу)" --> P1
    T2 -- "Нет (0 REJECT_RETRY)" --> FGT["Phase 4: Forgetting\n(при пустой очереди pending;\nfloor=15, cycles sat только при diff L1)"]
    FGT --> COMMIT["SQLite COMMIT (running)\nL1 + nodes_fts + decay_score\n+ batch events → processed"]
    COMMIT --> SNAP["GitSnapshotStore.save\n7 *.jsonl → committed / no_op\n(сбой → RO git show rollback)"]
```

### 6.1. Блокировки (`.lock`), crash recovery, политика чекпоинтов и батчинг L2

1. **Эксклюзивная блокировка (`core/locks.py`):**
   - Файловый мьютекс `<data_dir>/.lock` на чистом Python stdlib (`msvcrt.locking` на Windows, `fcntl.flock` на POSIX) с JSON-метаданными владельца (`pid`, `op_name`, `started_at`).
   - **Обязательно захватывается** на `chat` (**походово** — строго на время исполнения одного хода `TurnPipeline`, с немедленным освобождением в `finally` между промптами REPL, исключая гонку L1/L2 со сном/откатом и разрыв незавершённого логического хода), `sleep`, пользовательском `rollback`, `import`, **всех ручных мутациях L1** (`pin`/`unpin`/`resolve_conflict`/`dismiss_conflict`/`restore_archived_node`, исключая гонку с `ShadowState` во время сна) и операциях `SnapshotStore` (`save`/`diff`/`rollback`).
   - При занятом `.lock` ждёт до `lock_timeout_sec = 5.0` и бросает `LockAcquisitionError` с указанием владельца (`pid`, операция).
2. **Политика чекпоинтов ручных правок (`Вариант 1А` — ленивый `pre-sleep` / `pre-rollback` чекпоинт):**
   - Ручные команды (`pin`/`unpin`/`resolve_conflict`/`dismiss_conflict`/`restore_archived_node`) коммитятся сразу в SQLite (под `.lock`, без запуска `git.exe` на каждый клик); просмотр несохранённых ручных правок до сна доступен через `SnapshotStore.diff(HEAD, "WORKING")`.
   - Перед стартом сна `SleepPipeline` сверяет 7 L1 `*.jsonl` с `HEAD`: если есть несохранённые ручные правки — создаёт коммит `manual-checkpoint-before-sleep-<id>` с `meta.json` (`snapshot_kind = "manual_checkpoint"`, `sleep_run_id = null`, никогда не записывая `sleep_run_id = <id>`; именно его SHA записывается в `sleep_runs.pre_snapshot_ref`); иначе `pre_snapshot_ref = head_ref`.
   - Аналогично, пользовательский `rollback(target_ref)` при наличии несохранённых ручных правок поверх `HEAD` сначала создаёт коммит `manual-checkpoint-before-rollback` (`snapshot_kind = "manual_checkpoint"`, `sleep_run_id = null`), чтобы откат оставался на 100% неразрушающим.
3. **Crash recovery (восстановление после обрыва между `SQLite COMMIT` и `GitSnapshotStore.save`):**
   - При старте `sleep_run` (со `status = 'running'`) в `sleep_runs.report_json` сразу сохраняются `"l1_committed": false`, `batch_event_ids` и `pre_sleep_cycle_count` (а в `sleep_runs.pre_snapshot_ref` — валидный полный 40-символьный SHA до старта сна). Внутри атомарной транзакции Phase 4 `BEGIN IMMEDIATE` флаг в `report_json` обновляется на `"l1_committed": true`.
   - **Единый pre-flight гард (`recover_interrupted_sleep_runs()`, без LLM, под `.lock`)** выполняется **ДО начала любой мутирующей команды** (`chat` походово, `sleep`, `rollback`, `import`, `l0`, `conflicts`, `node`; read-only `profile export` при наличии `status = 'running'` завершается отказом, не мутируя БД) и обрабатывает зависшие записи `WHERE status = 'running'`:
     - если `"l1_committed"` отсутствует или `false` (падение до Phase 4 `COMMIT`, L1 не менялся): **L1 из `pre_snapshot_ref` НЕ перезаписывается** (исключает потерю последующих ручных правок!), выполняется best-effort сброс возможного грязного индекса (`git reset --mixed HEAD`, если индекс доступен) и строка переводится в `status = 'failed'`, `error_message = 'interrupted_before_commit'`, `finished_at = :now`;
     - если `"l1_committed": true` (падение после Phase 4 `COMMIT`): сначала выполняется read-only проверка `HEAD` через `git rev-parse HEAD` и `git show HEAD:meta.json` (обе команды не зависят от `.git/index.lock`):
       - **если `head_sha != pre_snapshot_ref` И `meta.snapshot_kind == "sleep"` И `meta.sleep_run_id == run_id`** (Git-коммит этого `sleep_run` уже успешно создан до падения, не успел выполниться только финальный `UPDATE sleep_runs`): SQLite **НЕ откатывается** — 2-я фаза завершается идемпотентно (`UPDATE sleep_runs SET status = 'committed', post_snapshot_ref = :head_sha, finished_at = :now WHERE sleep_run_id = :run_id` + best-effort `git reset --mixed HEAD`), сохраняя полную согласованность Git `HEAD` и SQLite;
       - **иначе** (коммита этого `run_id` в `HEAD` нет — падение до `git commit` или на `no_op` до финализации): выполняется **компенсирующий read-only откат** (п. 6.2.2) — чтение 7 `*.jsonl` через `git show <pre_snapshot_ref>:<file>` **без нового git-коммита** (не зависит от `.git/index.lock`), восстановление L1 + `nodes_fts` + `decay_score`, возврат `batch_event_ids` обратно в `pending` (`sleep_run_id = NULL`, `processed_at = NULL`), восстановление `kv_state.sleep_cycle_count = pre_sleep_cycle_count`, best-effort `git reset --mixed HEAD` (при доступности `.git/index`) и перевод строки в `status = 'failed'`, `error_message = 'interrupted_after_commit'`, `finished_at = :now` (с уведомлением пользователя).
4. **Индивидуальный построчный батчинг L2 и многобатчевый сон (`Вариант 2А`):**
   - Выборка очереди: `SELECT * FROM events WHERE sleep_status = 'pending' ORDER BY id ASC` (события со `sleep_status = 'skipped'` — `expand_node`, `role = 'system'`, `l0_pin_action` — в сон не попадают).
   - Упаковщик батча ограничен `SleepConfig.batch_max_events = 40` **и** `SleepConfig.batch_max_tokens = 6000` (`ceil(len(content) / 3.0)`), группируя по границам **логического хода** (реплика `user` + непосредственно следующие за ней `assistant`/`tool` до следующего `user`, а не слепо по равенству `event_seq` — критично для импорта с `--seq-mode session`, где у 300 ходов один общий `event_seq`!) и **гарантируя включение минимум `1` целого логического хода**, даже если он один превышает `6000` токенов (защита от бесконечного цикла на сверхдлинном сообщении).
   - **Жёсткий инвариант:** `processed` выставляется **строго по `batch_event_ids`** текущего батча (`WHERE id IN (...) AND sleep_status = 'pending'`), хвост очереди никогда не сбрасывается оптом.
   - **Многобатчевый режим (`Вариант 2А`):** `1` батч = `1` атомарный `sleep_run` + свой снапшот (`SleepConfig.max_batches_per_call = 10` как kill-switch; следующий батч сразу видит новые узлы предыдущего). **Фазу Забывания (`P4`) запускаем строго когда очередь `pending` полностью исчерпана** (не при промежуточной остановке по `max_batches_per_call = 10`, чтобы массовый импорт не прогонял забывание каждые 10 батчей; при необходимости запускается явным CLI-флагом `--force-forgetting` / `--maintenance`).
   - При `0` `pending`-событиях (и без `--maintenance`/`--force-forgetting`/`--recompress`): пишется `sleep_runs(status = 'no_op', pre_snapshot_ref = head_ref, post_snapshot_ref = NULL, events_processed_count = 0)`; `GitSnapshotStore` коммит не создаёт, `sleep_cycles_survived` и `sleep_cycle_count` не меняются. При `0` `pending`-событиях и наличии `--recompress <preset>` (без `--force-forgetting`/`--maintenance`): выполняются только Phase 3 (`Compress`, пропуская `l0_status == 'pinned'`) и финализация Phase 4 (обновление производных полей, `nodes_fts` и `GitSnapshotStore.save` без запуска забывания `P4` и без инкремента `sleep_cycles_survived`).

### 6.2. Точный порядок фаз внутри одного `sleep_run`

Каждая LLM-фаза выполняется в **изолированном контекстном окне** (никакого «монолитного промпта»), без `tools`, со строгой JSON Schema (`response_format`), `temperature = 0.0–0.1` и независимым циклом валидации `Tier2Validator` (до `max_phase_retries = 3` попыток на фазу с передачей структурированного списка ошибок `(op_index, field, error_code, hint)` обратно модели). **До прохождения всех фаз с `0` ошибками `REJECT_RETRY` в SQLite не пишется ни одна мутация L1 и ни один конфликт.**

| Фаза | Условие fast-path (`0` LLM) | Вход в промпт | Выход и проверки Tier-2 |
| --- | --- | --- | --- |
| **Phase 0: `RecordUsed`** | В батче нет `assistant`-событий с непустым `metadata_json.shown_n1_n2_ids` (за вычетом уже записанных в `node_activations` этого `event_seq` с `activation_kind IN ('expand_node', 'used_in_answer')`) | Пары `(user, assistant)` + краткие карточки `(node_id, title, n2_summary)` строго из неподтверждённого остатка `shown_n1_n2_ids` | `sleep_phase0_used_in_answer_v1`. Tier-2 проверяет белый список `shown_n1_n2_ids`; принятые активации отражаются в `ShadowState` **до** Phase 2 (Жаккар) и Phase 4 (ACT-R). |
| **Phase 1: `Extract`** | Нет (при `len(batch_events) > 0` запускается всегда) | События батча в формате `[event_id \| role \| trust_tier] content` + детерминированный pre-retrieval: топ-`25` активных узлов L1 по `Fts5CandidateChannel` (с `n1_full`, `rationale`, `triggers`, `trust_tier`, `l0_status`) + краткий список всех `L0 pinned` + открытые `conflicts` по этим узлам | `sleep_phase1_extract_v1` (плоские массивы; новые узлы используют уникальные `draft_id`; в `add_edges` исключён `'supersedes'`). **Строгий порядок валидации и применения массивов:** `add_nodes → update_nodes → supersede_nodes → reconsider_rejected → add_edges → deprecate_edges → archive_nodes → propose_l0_candidates`. **Правило промпта для коротких подтверждений:** при реплике вроде *«да, фиксируем»* / *«ок»* в `sources` для `U`-решения указываются **только `role='user'` события**, а `evidence_quote` **обязана браться дословно из текста этой реплики пользователя** (а не из предыдущего предложения ассистента; допустимо благодаря адаптивному минимуму `min(8, len(norm_content))` Блока 3.1). Tier-2 проверяет Type Guards, уникальность `draft_id` (без коллизии с `nodes.node_id`), однократность `new_node_draft_id` суммарно по `supersede_nodes` + `reconsider_rejected`, запрет `draft_id` в `update_nodes`/`deprecate_edges`/`archive_nodes`, `min(tier)`, `evidence_quote` (вкл. `deprecate_edges` и `archive_nodes`), непустоту не-`null` `propose_l0_reason`, Trust Ring (с последовательным чтением и обновлением **`ShadowState.updated_nodes`** и **`ShadowState.edges_overlay`**, чтобы `supersede_nodes`/`reconsider_rejected`/`archive_nodes`/`add_edges`/`deprecate_edges` видели повышенный `trust_tier` и оверлей рёбер текущего батча), `L0 pinned` (вкл. `update_nodes`), `rejected_option` (с **переносом `new_node_draft_id` из `ShadowState.created_nodes` в `ShadowState.quarantined_drafts`**, переносом зависимых рёбер/кандидатов в `conflicts.proposed_payload_json` и отбрасыванием кросс-карантинных рёбер в `dropped_cross_quarantine_edges` при `BLOCK_BY_TRUST` на `supersede_nodes`/`reconsider_rejected`). |
| **Phase 2: `Resolve`** | Двухканальная очередь `allowed_structural_merge_pairs` (Блок 5.4) пуста | Очередь, карточки пар и `Tier2Validator` работают строго по **эффективному состоянию `DB + ShadowState`** существующих активных узлов (с учётом новых счётчиков из Phase 0, повышений `trust_tier`, правок `title`/`n1_full`/`rationale`/`triggers`/`sources` из Phase 1 и предыдущих `ALLOW`-слияний Phase 2, `ShadowState.added_distinct_pairs` и исключением `archived_nodes`/`merged_drops`; **без** слияния `draft_id` внутри того же батча). До `15` пар `(A, B)` с **полными телами обоих узлов** (`node_id`, `node_type`, `trust_tier`, `l0_status`, `title`, `n1_full`, `rationale`, `triggers`, краткий список рёбер) — решение по одним заголовкам запрещено | `sleep_phase2_resolve_v1` (`merges`, `distinct_marks`, `keep_separate`). **Строгий порядок валидации и применения:** `distinct_marks → merges`. Tier-2 читает эффективное состояние `DB + ShadowState` и проверяет вхождение пары в `allowed_structural_merge_pairs`, отсутствие в `DB.distinct_pairs ∪ ShadowState.added_distinct_pairs`, направление доверия (`BLOCK_BY_TRUST`), кураторский гейт (`U+U`, `L0 pinned` или два `rejected_option` с `rank(keep) > rank(drop)` → `AMBIGUOUS_MERGE`, до проверки заморозки текстов), симметричную заморозку текстов при автоматическом поглощении `rank(keep) > rank(drop)` (`U←T/A`, `T←A`), сохранение обоих `rationale` для `A+A`/`T+T` `rejected_option` и доказанность `T`-источников для `T+T`; после каждого `ALLOW`-слияния `(keep_id, drop_id)` обновляет `ShadowState.updated_nodes`, `merged_drops` и проецирует в `ShadowState.added_distinct_pairs` все записи `DB.distinct_pairs ∪ ShadowState.added_distinct_pairs` с участием `drop_id` на `keep_id` (`min(keep_id, X) < max(keep_id, X)`, пропуская `X == keep_id`). |
| **Phase 3: `Compress`** | Нет новых не-карантинных узлов из Phase 1, нет активных узлов с изменившимся `n1_full` или `rationale` из Phase 1/2 и не включён `--recompress` | Подхватывает не-карантинные новые узлы и оставшиеся активными (не в `archived_nodes`/`merged_drops`) узлы с изменённым **`n1_full` или `rationale`** из Phase 1, а также `keep_id` с изменённым `n1_full`/`rationale` из Phase 2 (при `--recompress` узлы с **`l0_status == 'pinned'` пропускаются**, т.к. они всегда отдаются целиком на `N1`). На вход: `node_id` (или `draft_id`), `node_type`, канонический `n1_full`, `rationale` (для `rejected_option`) и лимиты `CompressionConfig` (`n2_max_tokens`, `beacon_max_words`, `extra_levels` при `K > 3`) | `sleep_phase3_compress_v1` (**звездообразное сжатие** `N1 → {N2, [N3...], beacon}` за один проход, никогда цепочкой; в JSON Schema намеренно **нет поля `n1_full`**!). Tier-2 выполняет **проверку полноты (`completeness check`)** — строгое совпадение множества ID (`set(got) == set(expected)` без пропусков, дубликатов и неизвестных ID → `REJECT_RETRY`), неизменяемость `n1_full`/`rationale`/`trust_tier`, непустоту производных уровней, число слов маяка и соответствие `compression_profile`. |
| **Phase 4: `Finalize & Forgetting`** *(детерминированный)* | — | Весь валидированный план мутаций из Phase 0–3 + `ShadowState` | Единая транзакция SQLite `BEGIN IMMEDIATE` → `GitSnapshotStore.save` → финализация `sleep_runs` (протокол ниже). |

**Стратегия при исчерпании `3` попыток `retry` (`Вариант 3А`):**
- По умолчанию (`SleepConfig.strict_batch_atomicity = True`): батч завершается со `status = 'failed'`, в L1 ничего не пишется, `events` остаются `pending` (`0` потерь!).
- **Автобисекция (`bisect`):** применяется **строго при сбоях Phase 0 / Phase 1**, режет батч **строго по границам логического хода** (`user` + следующие `assistant`/`tool` до следующего `user`, не разрывая пару `user + assistant` и не склеивая весь импорт с `--seq-mode session`) и останавливается на `1` логическом ходе; при сбое Phase 2 / Phase 3 деление батча событий не запускается.
- **Opt-in мягкий режим для малых 7B–14B моделей (`drop_invalid_ops_after_max_retries: bool = False`):** при явном включении в конфиге валидные `ALLOW` операции применяются, а оставшиеся битые `REJECT_RETRY` отбрасываются с записью в `sleep_runs.ops_rejected_count` и `report_json.dropped_ops`; при отбрасывании битого `add_node(draft_id)` **или некомпрессированного в Phase 3 `draft_id`** каскадно отбрасываются все зависимые операции на этот `draft_id` (`supersede_nodes`, `reconsider_rejected`, `add_edges`, `propose_l0_candidates`, `Compress`), чтобы в SQLite никогда не попадала строка с пустыми `n2_summary`/`beacon`.

**Точный протокол Phase 4 (2-фазная crash-safe согласованность `SQLite COMMIT ↔ GitSnapshotStore.save`):**
1. Внутри единой транзакции SQLite `BEGIN IMMEDIATE` (`sleep_runs.status` на этом шаге **остаётся `'running'`**!):
   - присвоение канонических уникальных `node_id` (`n_<12-hex-chars>`) для всех **не-карантинных** `draft_id` из Phase 1 и детерминированный ремап во всех зависимых операциях, `CompressResult`, а также в карантинных `add_edges` внутри `conflicts.proposed_payload_json` (чтобы при ручном одобрении конфликта рёбра указывали на реальные `n_<12hex>`);
   - применение Phase 0 (`record_used_in_answer`: `node_activations` с исходным `event_seq`, `nodes.activation_count`, NULL-безопасный `last_activated_event_seq`, симметричные `edges.co_activation_count` + `last_co_activated_seq`);
   - применение Phase 1 в строгом порядке массивов (`add_nodes → update_nodes → supersede_nodes → reconsider_rejected → add_edges → deprecate_edges → archive_nodes → propose_l0_candidates`), причём **`INSERT INTO nodes` выполняется единым запросом, уже склеенным с `CompressResult` (`n2_summary`, `beacon`, `extra_levels_json` с `sort_keys=True`, `compression_profile`)** для соблюдения `NOT NULL / CHECK` в SQLite, **с явной инициализацией `nodes.created_event_seq = max(event_seq источников узла)` и `nodes.last_activated_event_seq = created_event_seq`** (чтобы `--seq-mode turns` из Блока 7.1 реально сохранял внутреннюю хронологию архива для ACT-R; при этом в текущем сне такие новые узлы защищены от вытеснения через `sleep_cycles_survived = 0` и `series_created_node_ids`), **`add_edges` выполняется через детерминированный `INSERT INTO edges ... ON CONFLICT(src_id, dst_id, relation_type) DO UPDATE`** с сохранением счётчиков и монотонным `trust_tier` (Блок 3.4, без `IntegrityError` на повторных рёбрах), `deprecate_edges` монотонно повышает `trust_tier`, + запись `conflicts` (`BLOCK_BY_TRUST` с карантинными payload, дедупликация по `fingerprint`);
   - применение Phase 2 в строгом порядке `distinct_marks → merge_nodes` (со всеми инвариантами Блока 3.4 п. 9, вкл. перенос и очистку старых `distinct_pairs` с `drop_id`) и запись `conflicts` (`AMBIGUOUS_MERGE`, `BLOCK_BY_TRUST`);
   - применение Phase 3 для обновлённых/слитых существующих узлов (`update_nodes` с изменённым `n1_full`/`rationale`, `merge_nodes` `A+A`/`T+T`, `--recompress`) и транзакционное обновление `nodes_fts` для всех добавленных, слитых и обновлённых узлов (включая `title`/`add_triggers`-only правки без Phase 3; только `status = 'active'`);
   - пометка строго текущего батча L2: `UPDATE events SET sleep_status = 'processed', sleep_run_id = :run_id, processed_at = :now WHERE id IN (:batch_event_ids) AND sleep_status = 'pending'`;
   - **детерминированное забывание (Модель 3, Блок 5) и чистый `no_op`:** при `run_forgetting = True` (очередь `pending` полностью исчерпана после обработки `>= 1` батча событий ИЛИ передан `--force-forgetting` / `--maintenance`; одиночный `--recompress` при `0` `pending` забывание не запускает):
     - рассчитываем предикаты мостика и $B_i$ по единому снимку активного графа и вычисляем кандидатов на вытеснение (с гардами и `cluster_retention_floor = 15`);
     - **защита `no_op` и многобатчевого иммунитета:** насыщение `sleep_cycles_survived` (`0 → 1`, без изменения `nodes.updated_at`) выполняется **один раз на финальном батче серии `sleep()`** (не на промежуточных батчах), **только если серия внесла реальные изменения в L1** (в `P0–P3` или вытеснении `P4`), и **строго для узлов не из `series_created_node_ids`** (на пустом chitchat-батче *«привет / ок»* счётчик не трогается, `nodes.jsonl` не меняется и иммунитет не сжигается вхолостую!);
     - исполняем вытеснение (`archived`, удаление из `nodes_fts`, запись `archived_u_nodes` в `report_json`) и обновляем кэш `nodes.decay_score` (`freshness_mult`, без изменения `nodes.updated_at`);
   - обновление `kv_state.sleep_cycle_count += 1` (только если L1 реально изменился) и запись полного `report_json` с атомарной установкой **`"l1_committed": true`** (`l1_committed`, `batch_event_ids`, `pre_sleep_cycle_count`, `events_processed_tokens`, `ops_applied_by_type`, `dropped_ops`, `conflicts_added`, `archived_u_nodes`, `phase_timings_ms`, `retry_counts`, `compression_profile`);
   - `COMMIT` транзакции SQLite (`sleep_runs.status` по-прежнему `'running'`, но `"l1_committed": true` уже зафиксирован в БД).
2. **Фиксация снапшота (под удерживаемым `.lock`):** вызывается `GitSnapshotStore.save(label, meta, current_l1)` (для коммита сна в `meta.json` записываются `snapshot_kind = "sleep"` и `sleep_run_id = :run_id`):
   - если 7 L1 `*.jsonl` файлов изменились → создаётся Git-коммит `sha` (полный 40-символьный SHA) → финализирующий `UPDATE sleep_runs SET status = 'committed', post_snapshot_ref = :sha, finished_at = :now WHERE sleep_run_id = :run_id`;
   - если 7 L1 `*.jsonl` файлов не изменились (chitchat-батч) → Git-коммит **не** создаётся (`is_empty = True`) → `UPDATE sleep_runs SET status = 'no_op', post_snapshot_ref = NULL, finished_at = :now WHERE sleep_run_id = :run_id`;
   - **при любом сбое `GitSnapshotStore.save` (диск / антивирус / `.git/index.lock` / таймаут):** сначала проверяется read-only `git rev-parse HEAD` + `git show HEAD:meta.json` — если `head_sha != pre_snapshot_ref` И `meta.snapshot_kind == "sleep"` И `meta.sleep_run_id == run_id` (Git-коммит уже успел завершиться до исключения), выполняется финализация `status = 'committed', post_snapshot_ref = :head_sha`; иначе выполняется немедленный **компенсирующий read-only откат** через `git show <pre_snapshot_ref>:<file>` **без создания нового git-коммита** (не зависит от `.git/index.lock`): в одной SQLite-транзакции восстанавливаются L1 + `nodes_fts` + `decay_score`, `batch_event_ids` возвращаются из `processed` в `pending` (`sleep_run_id = NULL`, `processed_at = NULL`), `kv_state.sleep_cycle_count` откатывается к `pre_sleep_cycle_count`, выполняется best-effort `git reset --mixed HEAD` (если индекс доступен), а `sleep_runs` получает `status = 'failed'`, `error_message = 'snapshot_save_failed: ...'`, `finished_at = :now`.

### 6.3. Строгие JSON Schema (`llm/schemas.py`) и адаптация под LM Studio (`Qwen4-35B-A3B` и младшие модели)

1. **Единые правила Эшелона 1 (Constrained Decoding / Xgrammar / GBNF):**
   - `OpenAICompatClient.chat_structured` отправляет `response_format = {"type": "json_schema", "json_schema": {"name": "...", "strict": true, "schema": ...}}` и **физически не передаёт `tools`**.
   - На каждом объекте схемы обязательно `"additionalProperties": false` и **все** ключи перечислены в `"required"`; опциональные значения кодируются как `["string", "null"]` / `["integer", "null"]`.
   - **Плоские типизированные массивы вместо полиморфных `oneOf`:** вместо единого массива с тяжёлым `oneOf` по 8 веткам (на котором квантованные 7B–14B модели в `llama.cpp` часто тормозят или ошибаются в полях), корень каждой схемы содержит раздельные типизированные массивы операций — порядок их применения детерминирован самой схемой.
   - **Два режима `LLMProfileConfig.structured_mode`:**
     - `json_schema` (дефолт для LM Studio / `Qwen4-35B-A3B` / `llama.cpp` / `vLLM`);
     - `json_object_fallback` (для совместимых серверов без `strict: true json_schema` — схема вшивается в system-промпт, парсится JSON после очистки `<think>...</think>`, затем прогоняется та же схема + Tier-2).
   - **Изоляция рассуждений:** `OpenAICompatClient` игнорирует `reasoning_content`, вырезает любые `<think>...</think>` блоки до `json.loads()`, поддерживает `reasoning_effort` и раздельные `connect_timeout_sec = 10.0` / `read_timeout_sec = 180.0` под thinking-модели.
2. **Контракты 4 схем фаз сна:**
   - **`sleep_phase0_used_in_answer_v1`:**
     `{ "turns": [{ "assistant_event_id": int, "used_node_ids": [str] }] }`
   - **`sleep_phase1_extract_v1`:**
     - `add_nodes`: `[{ "draft_id": str, "node_type": enum, "title": str, "n1_full": str, "rationale": str|null, "epistemic_status": enum, "cluster_id": str|null, "triggers": [str], "sources": [{ "event_id": int, "quote": str }], "propose_l0_reason": str|null }]`
     - `update_nodes`: `[{ "node_id": str, "title": str|null, "n1_full": str|null, "rationale": str|null, "epistemic_status": enum|null, "cluster_id": str|null, "add_triggers": [str], "sources": [{ "event_id": int, "quote": str }] }]`
     - `supersede_nodes`: `[{ "old_node_id": str, "new_node_draft_id": str, "sources": [{ "event_id": int, "quote": str }] }]`
     - `reconsider_rejected`: `[{ "old_rejected_node_id": str, "new_node_draft_id": str, "sources": [{ "event_id": int, "quote": str }] }]`
     - `add_edges`: `[{ "src_id": str, "dst_id": str, "relation_type": enum(6 ассоциативных: relates_to|depends_on|part_of|contradicts|caused_by|rejected_alternative; 'supersedes' исключён!), "prior_weight": number, "source_event_id": int, "evidence_quote": str }]`
     - `deprecate_edges`: `[{ "src_id": str, "dst_id": str, "relation_type": enum, "sources": [{ "event_id": int, "quote": str }] }]`
     - `archive_nodes`: `[{ "node_id": str, "reason": str, "sources": [{ "event_id": int, "quote": str }] }]`
     - `propose_l0_candidates`: `[{ "node_id": str, "reason": str }]`
   - **`sleep_phase2_resolve_v1`:**
     - `merges`: `[{ "keep_id": str, "drop_id": str, "merged_title": str|null, "merged_n1_full": str|null, "merged_rationale": str|null, "add_triggers": [str] }]` *(при автоматическом поглощении `rank(keep) > rank(drop)` для обычных узлов поля `merged_*` обязаны быть `null`; пары `U+U`, с участием `L0 pinned` и два `rejected_option` с `rank(keep) > rank(drop)` маршрутизируются Tier-2 в `AMBIGUOUS_MERGE` до проверки заморозки текстов, а для `A+A`/`T+T` `rejected_option` с разными `rationale` обязателен непустой `merged_rationale`!)*
     - `distinct_marks`: `[{ "node_a": str, "node_b": str, "reason": str }]`
     - `keep_separate`: `[{ "node_a": str, "node_b": str, "reason": str }]`
   - **`sleep_phase3_compress_v1`:** *(поля `n1_full` и `rationale` намеренно отсутствуют в схеме!)*
     - `compressed_nodes`: `[{ "node_id": str, "n2_summary": str, "beacon": str, "extra_levels": [{ "level": int, "text": str }] }]`

### 6.4. `SnapshotStore` и реализация `GitSnapshotStore` (`storage/git_snapshots.py`)

1. **Изоляция и инициализация `<data_dir>/snapshots/`:**
   - Отдельный Git-репозиторий строго под 7 канонических L1 `*.jsonl` + `meta.json` (`memory.db`, `-wal`, `-shm`, `.lock` лежат на уровень выше и никогда не коммитятся).
   - `ensure_initialized(initial_state: L1SnapshotState | None = None, meta: dict | None = None) -> SnapshotInfo`: если `<data_dir>/snapshots/.git` уже существует — идемпотентно возвращает текущий `HEAD` (полный 40-символьный SHA); иначе выполняет `git init -b main`, выставляет локально `user.name = "ai-memory"`, `user.email = "local@ai-memory.invalid"`, `core.autocrlf = false`, `core.quotepath = false`, `commit.gpgsign = false` (защита от глобальных GPG/CRLF настроек Windows!) и создаёт корневой коммит: при `initial_state is None` — `init`-коммит с 7 пустыми `.jsonl` + `meta.json` (`snapshot_kind = "init"`, `sleep_run_id = null`), а при переданном `initial_state` (одиночный `.db` `profile attach`) — базовый `attach`-коммит с каноническим дампом подключённого L1 и переданным `meta` (`snapshot_kind = "attach"`, `sleep_run_id = null`, `snapshot_base_sleep_run_id`).
2. **Атомарная каноническая запись и точный `no-op` детектор:**
   - В начале любой мутирующей операции `GitSnapshotStore` (`save`, `commit_rollback`) под `.lock` выполняется `git reset --mixed HEAD`, очищающий возможный зависший `.git/index` после предыдущего аварийного обрыва между `git add` и `git commit`. Все возвращаемые и сохраняемые в `sleep_runs` ссылки `ref` — строго полные 40-символьные SHA (`git rev-parse HEAD`).
   - Запись 7 L1 `*.jsonl` идёт в UTF-8 без BOM, с `newline="\n"`, `json.dumps(..., ensure_ascii=False, sort_keys=True)`, в утверждённых порядках сортировки Блока 2.5 и **без** `nodes.id`, `nodes.decay_score`, `triggers.trigger_id`, `node_activations.activation_id`, через временные файлы + `os.replace`.
   - **Критическая защита от фальшивых коммитов из-за `meta.json` и грязного индекса:** проверка изменений выполняется **строго относительно `HEAD`** (`git diff --quiet HEAD -- nodes.jsonl ... conflicts.jsonl`) по 7 файлам данных L1 **ДО перезаписи `meta.json`**! Если ни один из 7 `*.jsonl` не изменился относительно `HEAD` — `meta.json` не переписывается, коммит **не** создаётся, возвращается `SnapshotInfo(committed=False, ref=head_ref, diff=SnapshotDiff(is_empty=True))`.
3. **Безопасность вызова `git.exe` (Windows + POSIX):**
   - Строго `subprocess.run(argv, cwd=snapshots_dir, shell=False, capture_output=True, text=True, encoding="utf-8", timeout=30)` с явными `-c core.autocrlf=false -c core.quotepath=false -c commit.gpgsign=false`.
   - Валидация всех ref-идентификаторов (`_validate_git_ref`): запрет пустых строк, пробелов, `..`, `@{`, любых аргументов с ведущим `-` (`InvalidSnapshotRefError`); допускаются только SHA (`^[0-9a-fA-F]{7,40}$`) или allowlist (`HEAD`, `HEAD~<1..999>`); разделитель `--` перед всеми путями файлов. Сразу после `_validate_git_ref` входной `ref` резолвится в канонический 40-символьный SHA через `git rev-parse --verify <validated_ref>^{commit}`.
4. **Структурированный `SnapshotDiff` и неразрушающий `rollback`:**
   - `diff(from_ref, to_ref)` (где `to_ref = "WORKING"` сравнивает `HEAD` с текущим живым L1 из SQLite без коммита) возвращает как unified-текст, так и структурированный разбор (`nodes_added`, `nodes_updated` с изменёнными полями, `nodes_archived`, `nodes_merged`, `edges_changed`, `triggers_added`, `conflicts_added`, `distinct_pairs_added`, `is_empty`).
   - Пользовательский `rollback(target_ref)` (под `.lock`, после pre-flight `recover_interrupted_sleep_runs()`): сначала валидирует и канонизирует `target_ref` в полный 40-символьный `target_sha` через `git rev-parse --verify <validated_ref>^{commit}` **строго ДО чекпоинта и правил Блока 2.5** (чтобы создание чекпоинта не сдвинуло `HEAD`/`HEAD~N`), затем при наличии несохранённых ручных правок поверх `HEAD` делает ленивый коммит `manual-checkpoint-before-rollback` (`snapshot_kind = "manual_checkpoint"`, `sleep_run_id = null`), читает 7 `*.jsonl` из `target_sha` через `git show <target_sha>:<file>`, передаёт в атомарную транзакцию восстановления `StoragePort` (Блок 2.5) и фиксирует **прямой неразрушающий коммит-откат** `rollback to <short_sha>` (`snapshot_kind = "rollback"`, `sleep_run_id = null`) поверх `HEAD` (никогда `git reset --hard`, чтобы история откаченных снов оставалась в `git log` для аудита и сам откат тоже можно было откатить). При аварийном/компенсирующем откате используется строго read-only `git show` без создания git-коммита.
   - **Точка расширения Phase 2:** всё ядро и CLI работают строго через протокол `SnapshotStore`, что позволяет позже добавить `PurePythonSnapshotStore` без зависимости от `git.exe`.

### 6.5. Утверждённые решения Блока 6
- **1А (ленивый чекпоинт):** `chat` (походово), `sleep`, `import`, все ручные мутации L1 и `rollback` берут `<data_dir>/.lock`; ленивые коммиты `manual-checkpoint-before-sleep-<id>` и `manual-checkpoint-before-rollback` (`snapshot_kind = "manual_checkpoint"`, `sleep_run_id = null`) сохраняют 100% неразрушаемость без замедления ручных команд.
- **2А (1 батч = 1 `sleep_run`):** упаковщик группирует по границам логического хода (`user` + следующие `assistant`/`tool`, совместимо с `--seq-mode session`) и гарантирует минимум `1` полный логический ход даже свыше `6000` токенов; фаза Забывания (`P4`) запускается строго при полном исчерпании очереди `pending` (или явным CLI-флагом `--force-forgetting` / `--maintenance`).
- **3А (строгая атомарность + bisect + opt-in флаг):** `strict_batch_atomicity = True` по умолчанию; `bisect` применяется только на сбоях Phase 0/1 по границам логического хода до `1` хода; при `drop_invalid_ops_after_max_retries = True` отбрасывание `add_node(draft_id)` каскадно отбрасывает зависимые операции с логированием `dropped_ops`.
- **Crash-safety & чистый `no_op`:** `status` остаётся `'running'` до успешного `GitSnapshotStore.save`, причём в Phase 4 `BEGIN IMMEDIATE` в `report_json` атомарно выставляется `"l1_committed": true`; единый pre-flight `recover_interrupted_sleep_runs()` (без LLM, под `.lock`) перед **любой** мутирующей командой (вкл. походовый `chat`) не перезаписывает L1 при `"l1_committed": false`, а при `"l1_committed": true` сначала проверяет read-only `git rev-parse HEAD` + `git show HEAD:meta.json` (если `HEAD` уже содержит `snapshot_kind == "sleep"` и `sleep_run_id == run_id`, финализирует `committed` без отката SQLite; иначе откатывает через read-only `git show <pre_snapshot_ref>` без git-коммита с возвратом `batch_event_ids`, `pre_sleep_cycle_count` и сбросом индекса `git reset --mixed HEAD`); `no_op`-детектор сравнивает 7 `*.jsonl` строго относительно `HEAD` (`git diff --quiet HEAD -- ...`); насыщение `sleep_cycles_survived` выполняется только при реальных изменениях L1 в `P0–P3`/`P4`; в промпте Phase 1 закреплена дословная `evidence_quote` из реплики пользователя на коротких подтверждениях; в схеме Phase 3 нет `n1_full`, а `--recompress` пропускает `L0 pinned` и работает при `0` `pending`-событиях без запуска забывания.

---

## 7. Импорт диалогов, портативность профилей, CLI-харнес и 15 приёмочных сценариев `[APPROVED]`

Внешний контур MVP (`pipelines/importer.py`, `storage/profile_io.py`, `cli/main.py`, `tests/acceptance/`) — единственный слой с консольным и файловым пользовательским I/O. Все команды вызывают строго контракты `TurnPipeline`, `SleepPipeline`, `StoragePort` и `SnapshotStore`, не дублируя бизнес-логику ядра.

```mermaid
flowchart LR
    subgraph In["Входные источники"]
        MD[".md / Google Docs"]
        JS[".json / ChatGPT export"]
        USR["Терминал (stdin/stdout)"]
        DBX["Внешний профиль .db / .zip"]
    end

    subgraph B7["Внешние головы MVP (Блок 7)"]
        IMP["ImportPipeline\n(парсеры, rolling SHA-256,\nINSERT OR IGNORE)"]
        CLI["CLI Harness (argparse)\nchat / sleep / diff / rollback\nl0 / conflicts / node / config"]
        PIO["ProfileManager\n(VACUUM INTO / integrity_check /\nattach без слияния графов)"]
        BNC["Bench Runner\n(S01–S15: deterministic + live)"]
    end

    subgraph Core["Ядро Блоков 1–6"]
        LOCK[".lock + SQLite L0/L1/L2"]
        SLP["SleepPipeline + Tier-2"]
        TRN["TurnPipeline + LM Studio"]
        GIT["GitSnapshotStore"]
    end

    MD --> IMP
    JS --> IMP
    USR --> CLI
    DBX --> PIO
    IMP --> LOCK
    IMP --> SLP
    CLI --> TRN
    CLI --> SLP
    CLI --> GIT
    PIO --> LOCK
    PIO --> GIT
    BNC --> TRN
    BNC --> SLP
```

### 7.1. Импортёр диалогов (`pipelines/importer.py`, чистый Python stdlib)

1. **Поддерживаемые форматы (`--format auto|md|simple_json|chatgpt_json`):**
   - **Markdown и экспорт Google Docs (`.md`):**
     - корректная обработка UTF-8 с BOM (`utf-8-sig`), `\r\n`, типичных экранирований Google Docs (`\*`, `\_`, `\[`, `\]`, `\—`) и заголовков/маркеров спикеров (`## User` / `**User:**` / `### Пользователь` / `**Вы:**` / `**Assistant:**` / `**Ассистент:**` / `**ChatGPT:**` / `**Gemini:**` / `**Claude:**` / `**Tool:**` / `**System:**`, с опциональным `--speaker-map` для кастомных имён);
     - **защита кодовых блоков:** парсер отслеживает открытые fenced-блоки (` ``` ` / `~~~`), поэтому строки вида `User: test` внутри примеров кода **никогда** не разрывают реплику!
   - **Простой JSON (`simple_json`):** массив `[{"role", "content", "id"?, "timestamp"?, "tool_name"?}]` или объект `{"conversation_id", "title"?, "messages": [...]}`.
   - **Экспорт ChatGPT (`chatgpt_json`):** `conversations.json` с древовидным полем `mapping` — линейный обход активной ветки от `current_node` вверх к корню с разворотом в хронологический порядок, фильтрацией пустых/скрытых служебных узлов и сохранением нативных `conversation_id:node_id`.
2. **Маппинг ролей, очистка и защита L2 (строго по DDL Блока 2):**
   - `user` → `trust_tier = 'U'`, `sleep_status = 'pending'`;
   - `tool` → `trust_tier = 'T'`, `sleep_status = 'pending'`;
   - `assistant` → `trust_tier = 'A'`, `sleep_status = 'pending'`; любые блоки `<think>...</think>` вырезаются из `content` до записи (факт обрезки фиксируется в `metadata_json.think_stripped = true`), чтобы сырые рассуждения не засоряли `events_fts` и Phase 1;
   - `system` → `trust_tier = 'U'`, **`sleep_status = 'skipped'`** (не индексируется в `events_fts`, не попадает в сон и запрещён как provenance в Tier-2).
3. **Идемпотентная дедупликация (`INSERT OR IGNORE`, Блок 2.4):**
   - **JSON с нативными ID:** `source = 'import_json'`, `external_id = "<conversation_id>:<message_id>"`.
   - **`.md` / Google Docs и JSON без нативных ID:** `source = 'import_md'` (или `'import_json'`), **скользящий префиксный хэш** `external_id = "<fmt>:<turn_index>:<rolling_sha256>"` (`<fmt>` = `'md'` для Markdown/Google Docs и `'json'` для JSON без нативных ID) с пустым начальным зерном `rolling_sha256_0 = ""` (не зависит от имени файла — повторный экспорт того же Google Doc под новым именем `doc_v2.md` пропускает уже загруженные реплики `1..20` и дозагружает строго новые `21..35`!).
   - Запись в `events` выполняется строго через `INSERT OR IGNORE` (никогда `INSERT OR REPLACE`!), а в `events_fts` добавляются **только** реально вставленные строки (`cursor.rowcount == 1`) со `sleep_status != 'skipped'`.
4. **Атомарность, `--dry-run`, начисление `event_seq` (`Вариант 1А`) и связь со сном:**
   - `--dry-run` выполняется **строго в read-only режиме**: парсит файл и выводит сводку (формат, число реплик по ролям, сколько новых vs дублей, оценка токенов и батчей сна), не записывая ни байта в SQLite.
   - Боевой `import` удерживает `<data_dir>/.lock` и выполняется в **единой транзакции SQLite `BEGIN IMMEDIATE`**: создаёт запись в `sessions` (`source = 'import_md'|'import_json'`), вставляет новые события в `events` (`INSERT OR IGNORE`) + `events_fts` (только для `cursor.rowcount == 1` и `sleep_status != 'skipped'`).
   - **Режимы начисления `event_seq` (`--seq-mode turns|session`, Вариант 1А):**
     - `turns` (по умолчанию): логический ход начинается с реплики `user` (либо с первой не-`skipped` реплики, если файл начинается с `assistant`/`tool`); `kv_state.event_seq += 1` выполняется строго для каждого логического хода, в котором реально вставлена хотя бы `1` не-`skipped` строка (`cursor.rowcount == 1`);
     - `session` (`--seq-mode session`): `+1` тик `kv_state.event_seq` на весь импортируемый файл **только если реально вставлена хотя бы `1` не-`skipped` строка** (повторный идемпотентный импорт неизменённого файла не крутит часы ACT-R!). Упаковщик батча и `bisect` в Блоке 6 режут строго по границам логического хода (не по равенству `event_seq`), поэтому 300-ходовый импорт с `--seq-mode session` корректно нарезается на батчи `≤ 40` событий / `6000` токенов;
     - если в базе уже есть активные узлы и в импортируемом файле `> 50` ходов без явно переданного `--seq-mode`, CLI выводит предупреждение и предлагает выбрать `session` (чтобы старый архив не состарил текущие живые узлы).
   - После коммита импорта (если не передан `--no-sleep`) запускается многобатчевый `SleepPipeline` (Вариант 2А Блока 6: забывание только по полному исчерпанию `pending`).

### 7.2. Портативность профилей (`storage/profile_io.py`: `VACUUM INTO`, `--bundle` и `attach`)

1. **Экспорт профиля (`ai-memory profile export <dest> [--overwrite] [--bundle]`, Вариант 2А):**
   - Захватывает `<data_dir>/.lock`, **явно запрещает экспорт поверх текущего открытого `memory.db`** (сравнение канонизированных `Path.resolve()`), проверяет `PRAGMA integrity_check == 'ok'` и **для обоих режимов (одиночный `.db` и `--bundle`) проверяет отсутствие зависших `sleep_runs.status = 'running'`** (при наличии — read-only отказ с подсказкой сначала завершить crash recovery через `sleep`, чтобы не экспортировать полузакоммиченное состояние).
   - Выполняет **параметризованный `VACUUM INTO ?`** во временный файл `<dest>.tmp.<pid>` (корректно работает с путями Windows со спецсимволами `#`, `%`, пробелами и обходит отказ SQLite на существующем файле), проверяет временный файл в RO (`PRAGMA integrity_check == 'ok'` и `PRAGMA user_version`), затем переносит через `os.replace` (если `<dest>` уже существует и не передан `--overwrite` — чистый отказ и удаление временного файла).
   - По умолчанию выдаёт один самодостаточный файл `.db` (полные L0+L1+L2); при флаге `--bundle` дополнительно упаковывает `.zip` с `memory.db`, `profile.json` и `snapshots/` (исключая временные/lock-файлы вроде `.git/index.lock`).
2. **Подключение готового профиля целиком (`ai-memory profile attach <src> --data-dir <dir> [--force]`):**
   - Подключение идёт **целиком без слияния графов** (жёсткое требование Раздела 0.2 и Брифа), строго под `<data_dir>/.lock`.
   - **Изолированная staging-проверка (защита живого профиля при `--force`):** вся распаковка `--bundle` (`.zip`), санитизация `snapshots/.git/`, запуск `git fsck --strict` и read-only валидация `.db` выполняются **в отдельной временной staging-директории** до любых изменений в `<dir>`. Если любая проверка падает, временная директория удаляется, а существующий профиль в `<dir>` остаётся полностью нетронутым.
   - **Безопасность распаковки `--bundle` (`.zip`) в staging:** строгая защита от zip-slip (запрет `..`, абсолютных путей, обратных слэшей, Windows-букв дисков/`:` и симлинков `S_ISLNK`) и проверка допустимой структуры корня `snapshots/` — строго только 7 `*.jsonl` (обычные файлы), `meta.json` (обычный файл) и **реальный каталог `.git/`** (`is_dir() and not is_symlink()`, явный отказ если `snapshots/.git` — обычный файл с `gitdir:`); далее **строгая allowlist-санитизация `snapshots/.git/` чистым Python строго ДО первого вызова `git.exe`**: внутри `.git/` разрешаются **только** `HEAD` (обычный файл, валидированный как 40-hex SHA или `ref: refs/...` без `..`, `\`, управляющих символов и ведущего `-`), `config` (полностью перезаписывается чистым Python по минимальному жёсткому allowlist: `core.repositoryformatversion=0`, `core.filemode=false`, `core.bare=false`, `core.logallrefupdates=true`, `core.autocrlf=false`, `core.quotepath=false`, `user.name=ai-memory`, `user.email=local@ai-memory.invalid`, `commit.gpgsign=false`), `objects/` (реальный каталог, с обязательным удалением `objects/info/` — вкл. `alternates` и `http-alternates` — и любых `*.lock`), `refs/` (реальный каталог, без `*.lock`) и опциональный `packed-refs` (обычный файл, необходимый для валидных репозиториев после `git gc`); **всё остальное** внутри `.git/` (включая `commondir`, `gitdir`, `worktrees/`, `hooks/`, `info/`, `modules/`, `config.worktree`, `index`, `*.lock` и любые неизвестные файлы/подкаталоги) удаляется до первого вызова `git.exe`; затем верификация через `git fsck --strict` (`shell=False`), `git rev-parse --verify HEAD^{commit}` и `git reset --mixed HEAD` (чисто пересобирает `.git/index` из `HEAD`).
   - Валидация `.db`-источника в staging строго в read-only режиме (`file:<percent-encoded>?mode=ro`, `PRAGMA query_only = ON`, `PRAGMA trusted_schema = OFF`): проверка `integrity_check == 'ok'`, `user_version <= CURRENT_SCHEMA_VERSION` и обязательных таблиц L0/L1/L2.
   - Отказ перезаписывать непустой `<dir>/memory.db` без подтверждения / `--force`. **Защита от повреждения WAL при `--force`:** под `.lock` **строго ПОСЛЕ успешного прохождения всех проверок в staging** и после закрытия соединений — и **ДО замены `memory.db`** — обязательно удаляются старые `memory.db-wal`, `memory.db-shm` и прежняя директория `snapshots/` (иначе SQLite накатит старый WAL поверх новой БД и побьёт её!).
   - После переноса проверенного профиля из staging прогоняются миграции при младшей `user_version`, синхронизируется `profile.json` из `kv_state.profile_id` и инициализируется `<dir>/snapshots/`:
     - при подключении `--bundle` — подключается проверенная и санитизированная история `snapshots/` из staging, а исходное значение `kv_state.snapshot_base_sleep_run_id` **сохраняется** (т.к. вся история `snapshots/` перенесена целиком);
     - при подключении одиночного `.db` — в `kv_state` записывается **`snapshot_base_sleep_run_id = str(MAX(sleep_run_id) or 0)`** (и дублируется в `snapshots/meta.json`), а `GitSnapshotStore.ensure_initialized(initial_state=current_l1, meta=...)` создаёт базовый `attach`-коммит подключённого L1; таблица `sleep_runs` сохраняется для аудита и `estimated_sleep_minutes`, команды `history`/`rollback` проверяют существование коммита в локальном Git (`git cat-file -e <ref>^{commit}`) и явно помечают до-переносные сны как недоступные для отката (общий фильтр `sleep_run_id > snapshot_base_sleep_run_id` в Блоке 2.5 гарантирует, что откат к базовому коммиту `attach` никогда не затронет до-переносные сны).

### 7.3. Минимальный CLI-харнес (`cli/main.py`, чистый stdlib `argparse`)

Единственный модуль с консольным I/O. Общие флаги для всех подкоманд: `--data-dir <path>` (или env `AI_MEMORY_DATA_DIR`), `--config <toml/json>`, `--json` (машиночитаемый вывод для скриптов и тестов). Все мутирующие команды (`chat` походово, `sleep`, `rollback`, `import`, `l0`, `conflicts`, `node`) перед началом работы под `<data_dir>/.lock` запускают единый pre-flight гард `recover_interrupted_sleep_runs()` (Блок 6.1 п. 3).

| Команда | Назначение и ключевые флаги | Инварианты и вывод |
| --- | --- | --- |
| **`init`** | `init --data-dir <dir>` | Идемпотентно создаёт `memory.db` (`v1`), `profile.json` и `snapshots/` (`init`-коммит). |
| **`chat`** | `chat [--session <id>] [--message "..."] [--trace] [--no-memory] [--projection gradient\|n1_only\|n2_only\|beacons_only]` | Интерактивный REPL (внутренние слэш-команды `/sleep`, `/trace`, `/status`, `/exit`) или одиночный ход `--message`. На каждом ходе захватывает `<data_dir>/.lock` и запускает `recover_interrupted_sleep_runs()` до чтения L1/записи L2 (освобождает `.lock` в `finally` до ожидания следующего ввода в REPL). Всегда показывает компактный статус `ContextStatus` (`history %`, `L0 tok`, предупреждение `overflow_warning` с `~X мин` и `l0_budget_exceeded`). При `--trace` печатает полный `TurnTrace` (FTS5 hits, `lexical_floor`, Gate, волны, `events_fts` fallback, `expand_node` и `merged`-редиректы, токены, мс). |
| **`sleep`** | `sleep [--max-batches N] [--force-forgetting] [--maintenance] [--recompress <preset>] [--dry-run]` | Запускает `SleepPipeline`, печатает структурированный `SleepReport` (число батчей, `events`, токены, операции по типам, retry, добавленные `conflicts`, `archived_u_nodes`, `post_snapshot_ref` или `no_op`). |
| **`diff`** | `diff [<from_ref>] [<to_ref>] [--raw]` | По умолчанию: `HEAD` vs `WORKING` (если есть ручные правки) или `HEAD~1` vs `HEAD`. Структурированный разбор изменений узлов/рёбер/триггеров/конфликтов + опциональный unified diff. |
| **`history`** | `history [--limit N]` | Таблица `sleep_runs` со связкой `pre_snapshot_ref` / `post_snapshot_ref`, `status`, числом событий и операций; для каждого `ref` проверяет наличие коммита в локальном Git (`git cat-file -e <ref>^{commit}`) и явно помечает до-переносные сны (после одиночного `.db` `attach`) как недоступные для отката. |
| **`rollback`** | `rollback <ref> [--no-requeue] [--yes]` | Валидирует и канонизирует `<ref>` через `git rev-parse --verify <validated_ref>^{commit}` строго ДО чекпоинта и вывода плана (отклоняет недоступные до-переносные `ref` после одиночного `.db` `attach`), показывает план (какие `sleep_runs` перейдут в `rolled_back`, сколько событий вернётся в `pending`, и предупреждения правила 4 Блока 2.5 о ранее откаченных снах), требует подтверждения `y/N` (или `--yes`), делает `manual-checkpoint-before-rollback` и неразрушающий коммит-откат. |
| **`import`** | `import <file> [--format auto\|md\|simple_json\|chatgpt_json] [--dry-run] [--no-sleep] [--max-batches N] [--seq-mode turns\|session]` | Импорт `.md`/Google Docs/`.json` в L2 с идемпотентностью и батчевым сном. |
| **`l0`** | `l0 list \| candidates \| pin <node_id> \| unpin <node_id> [--dismiss] \| dismiss <node_id>` | Отдельное окно ревью `l0_status = 'candidate'`; `pin` пишет `l0_pin_action` в L2 (`skipped`), предупреждает при превышении `max_l0_tokens`. Все мутации берут `.lock`. |
| **`conflicts`** | `conflicts list \| show <id> \| resolve <id> [--note "..."] \| dismiss <id> [--note "..."]` | Просмотр и разрешение `blocked_by_trust` / `ambiguous_merge` / `contradiction`; `resolve` проверяет, что все целевые узлы всё ещё `status = 'active'` (иначе чистый отказ с подсказкой выполнить `dismiss`), и для карантинного `draft` применяет детерминированный фолбэк `n2_summary`/`beacon`; `dismiss` на `ambiguous_merge` атомарно пишет пару в `distinct_pairs`. |
| **`node`** | `node show <id> \| restore <id> \| protect <id> --on\|--off` | Инспекция узла, источников L2, активаций и рёбер; `restore` вызывает `restore_archived_node` (с `manual_restore` и пересчётом `decay_score`). |
| **`config`** | `config show \| set <key> <value>` | Просмотр и изменение динамических рантайм-настроек в `kv_state` по строгому типизированному белому списку Блока 4.1 (`int`, не `bool`, диапазоны для `max_history_tokens`, `max_l0_tokens`, `total_dynamic_token_budget`, `max_pending_fallback_tokens`; enum-строки для `projection_mode`, `compression_profile`; отказ на неизвестные ключи). |
| **`profile`** | `profile export <dest> [--overwrite] [--bundle] \| attach <src> --data-dir <dir> [--force] \| verify` | Портативный экспорт `VACUUM INTO ?` / `--bundle`, проверка целостности, безопасное подключение профиля целиком с зачисткой WAL/SHM и проверкой `zip-slip`/`git fsck`. |
| **`bench`** | `bench [--mode deterministic\|live] [--scenario S01..S15] [--report <path.json>]` | Двухуровневый прогон 15 сквозных приёмочных сценариев (Вариант 3А: `deterministic` на `httpx.MockTransport` + `live` на LM Studio API) с детальным JSON-отчётом. |

### 7.4. Спецификация 15 сквозных приёмочных сценариев (`tests/acceptance/`, Вариант 3А)

Стенд работает в двух режимах на одном и том же наборе `S01–S15`:
- **`--mode deterministic` (дефолт для быстрого регресса / `pytest`):** реальные SQLite, `RuEnTextAnalyzer`, `Tier2Validator` и `GitSnapshotStore` поверх `httpx.MockTransport`; детерминированно закрывает в т.ч. ветки crash recovery, `bisect`, конкурентный `.lock` и `json_object_fallback`.
- **`--mode live` (живой LM Studio API — `Qwen4-35B-A3B` или младшие модели):** критерии `PASS/FAIL` проверяют **строго структурные инварианты БД**, `Trust Ring`, счётчики, `conflicts`, `expand_node` и прохождение JSON Schema за `≤ 3` retry — **без хрупкого сравнения точных формулировок LLM** — с записью метрик в JSON-отчёт.

| ID | Сценарий и проверяемая подсистема | Детерминированный критерий `PASS` |
| --- | --- | --- |
| **S01** | **Полный цикл + морфология RU/EN + аббревиатуры:** диалог → L2 → `sleep` → вопрос в новой сессии со словоформами (`шёл`/`идти`, `ё`/`е`, падежи) и аббревиатурой (`WAL`/`БД`). | Узел создан с `trust_tier='U'`, `sources` и `triggers`; в новой сессии `Fts5CandidateChannel` находит узел на `N1`, ответ опирается на факт. |
| **S02** | **Zero-Inject Gate (малый и средний корпус):** посторонний запрос (*«сколько планет в Солнечной системе?»* / *«привет»*) vs прямой запрос на базе из `2` узлов. | На постороннем запросе `gate_score < 0.45` → `0` узлов в `<recalled_memory>` (`L0` на месте); на базе из `2` узлов `lexical_floor` пробивает гейт. |
| **S03** | **Санитайзер FTS5 на враждебном вводе:** запрос с `AND OR NOT NEAR "кавычки" (скобки): * ^` и пустой запрос из одних стоп-слов. | `0` исключений SQLite; значимые токены находятся; на стоп-словах возвращается `ZERO_INJECT (no_meaningful_tokens)`. |
| **S04** | **Кольцо доверия (`U > T > A`), `evidence_quote` и карантин `draft_id`:** ассистент (`A`) пытается перезаписать/заменить `U`-узел; затем повторный сон; затем повышение `A → T` через `role='tool'` + цитата. | `U`-узел нетронут; `supersede` уходит в `conflicts (blocked_by_trust)` с карантином `new_node_draft_id` (не попал в активный `nodes`); повторный сон не плодит дубль (`fingerprint`); ручной `resolve` работает с фолбэком `n2`/`beacon`; `A → T` проходит только с валидной `tool`-цитатой. |
| **S05** | **Короткое подтверждение пользователя (`«да, фиксируем»`):** ассистент предлагает архитектуру, пользователь отвечает `«да, фиксируем»`. | Phase 1 создаёт `U`-узел строго с `sources = [user_event_id]` и цитатой из реплики пользователя (`len >= min(8, len)`), `0` откатов по Tier-2. |
| **S06** | **Негативное знание (`rejected_option`) против «Дня сурка»:** пользователь отклонил вариант с `rationale`; новый близкий вопрос → затем попытка пересмотра от `A` → затем явный пересмотр от `U`. | `rejected_option` гарантированно всплывает минимум на `N2` с принудительно выведенным `rationale`; `A` блокируется (`BLOCK_BY_TRUST`); `U` переводит узел в `status='reconsidered'`, `epistemic_status='superseded'` с ребром `supersedes` и сохранением `rationale`. |
| **S07** | **Градиент `N1/N2/beacon`, `expand_node`, анти-эхо и редирект `merged`:** периферийный узел подаётся как `beacon`; модель вызывает `expand_node`; затем вызов `expand_node` по старому `merged`-ID. | Инструмент возвращает `N1` + маяки соседей; событие пишется в L2 с `sleep_status='skipped'` и **отсутствует** в `events_fts`; сон не создаёт эхо-узлов; `transition_count` инкрементирован направленно; `merged`-ID прозрачно редиректится к активному `keep_id` (с дедупликацией `≤ 1/ход`). |
| **S08** | **Отложенный `used_in_answer` без двойного `co_activation_count`:** узел `A` показан в `N1` (`shown_n1_n2_ids`), сосед `B` раскрыт через `expand_node(B)` онлайн; затем `sleep` (Phase 0). | `A` получает `node_activations(used_in_answer)` с исходным `event_seq` хода; `edges(A, B).co_activation_count == 1` (строго не `2`!); попытка отметить узел вне `shown_n1_n2_ids` → `REJECT_RETRY`. |
| **S09** | **«Слепое пятно» до сна (`events_fts` pending) + телеметрия `ContextStatus`:** `config set max_history_tokens` занижен до переполнения окна без сна. | `ContextStatus.is_overflow == True`, `dropped_pending_turns > 0`, есть `overflow_warning` с `~estimated_sleep_minutes`; вопрос по выпавшему ходу подтягивает реплику в `<recent_unconsolidated_events>` строго read-only без `node_id`. |
| **S10** | **Управляемый `L0` (кандидаты, `pin`/`dismiss`, защита от автозамены и мягкий порог):** архивариус предлагает `candidate`; тест `dismiss`; ручной `pin` на `T`/`A`-узел; превышение `max_l0_tokens`. | Сон никогда не ставит `pinned`; после `dismiss` кандидат не переоткрывается; `pin` сохраняет исходный `trust_tier` и создаёт `l0_pin_action` (`role='user', skipped`); узел всегда рендерится целиком на `N1`, не тратит `max_n1_nodes`, выставляет `l0_budget_exceeded = True` без сжатия в `N2` и защищён от автоизменений (`update_node`), автослияния и автозамены во сне (даже при `U`-реплике). |
| **S11** | **Двухканальная дедупликация, заморозка текстов и `distinct_pairs`:** Канал А (Жаккар `co >= 3, W >= 0.72`) и Канал Б (редкий триггер `doc_freq <= 3` / лексический Жаккар); кейсы `U ← A`, `U + U`, `dismiss` конфликта. | Обе стороны передаются с полным `n1_full`; `U ← A` сохраняет тексты `U` неизменными, переносит триггеры/рёбра/активации (без петель, с пересчётом `activation_count`); `U + U` → `AMBIGUOUS_MERGE`; ручной `dismiss` добавляет пару в `distinct_pairs` и навсегда исключает её из очереди. |
| **S12** | **Забывание Модели 3 (ACT-R, retention floor = 15, мостики, `restore`):** старение на `120+` ходов с миксом `A`-шума, `A`-мостика, `T`-`rejected_option`, `U`-кластера из `18` узлов и `L0 pinned`. | `A`-шум вытеснен в `archived` (удалён из `nodes_fts`, сохранён в L2); `L0`, `U`-`rejected_option`, `U`/`T`-мостик и ровно `15` сильнейших `U`/`T` узлов кластера выжили (вытеснены 3 слабейших, занесены в `archived_u_nodes`); `restore_archived_node` возвращает узел в `active` + `nodes_fts` со свежим `decay_score` и `sleep_cycles_survived = 0`. |
| **S13** | **Чистый `no_op`, ленивые чекпоинты, неразрушающий `rollback` и crash recovery:** chitchat-сон → ручной `pin` → сон `#N` → `rollback` к `pre_snapshot_ref` → симуляция падения `GitSnapshotStore.save`. | Chitchat-сон даёт `no_op` без git-коммита и без сжигания `sleep_cycles_survived`; `rollback` к `pre_snapshot_ref` сохраняет ручной `pin`, переводит сон `#N` в `rolled_back` и возвращает его `processed`-события в `pending` (не трогая `skipped`), делая прямой коммит-откат; сбой `save` запускает read-only откат через `git show` без git-коммита. |
| **S14** | **Идемпотентный импорт `.md` (Google Docs) и `.json` + многобатчевый сон:** импорт файла из `80+` реплик (кодовые блоки, экранирование, повторы `«ок»`), затем дозагрузка расширенного файла `v2`. | Повторный импорт даёт `0` дублей старых событий и догружает только хвост; в многобатчевом сне хвост не теряется; забывание запускается строго 1 раз по исчерпании `pending` без вытеснения узлов этой серии (`series_created_node_ids`). |
| **S15** | **Портативность (`VACUUM INTO` / `attach`), Windows-пути, `.lock` и `json_object_fallback`:** экспорт в путь с `#`, `%`, пробелами → `attach` в чистый `data_dir` → конкурентный `.lock` → сон в `json_object_fallback`. | `integrity_check == 'ok'`, RO URI с `#`/`%` открывается без ошибок на Windows, `attach` инициализирует `snapshots/`; второй процесс получает `LockAcquisitionError`; `json_object_fallback` + Tier-2 проходят штатно. |

### 7.5. Утверждённые решения Блока 7
- **1А (`--seq-mode turns|session`):** `turns` по умолчанию (`+1` за каждый реально вставленный логический ход), `session` (`+1` за весь файл при вставке `>= 1` не-`skipped` строки, с предупреждением CLI при `> 50` ходах в непустой базе); батчер и `bisect` Блока 6 синхронизированы на границы логического хода (`user` + следующие `assistant`/`tool`); `import` выполняется в `BEGIN IMMEDIATE` под `.lock` (`--dry-run` строго read-only).
- **2А (`.db` через `VACUUM INTO ?` + `--bundle .zip`):** запрет экспорта поверх открытого `memory.db`; вся распаковка `--bundle`, проверка `zip-slip`/симлинков и реального каталога `snapshots/.git/` (не `gitdir:`-файл), строгая allowlist-санитизация `.git/` чистым Python **до** первого вызова `git.exe` (оставляются только валидированный `HEAD`, перезаписанный по allowlist `config`, `objects/` без `objects/info/`, `refs/` без `*.lock` и опциональный `packed-refs`; `commondir`, `gitdir`, `worktrees/`, `hooks/`, `info/`, `modules/`, `config.worktree`, `index`, `*.lock` и неизвестные пути удаляются), `git fsck --strict` и RO-проверка `.db` выполняются в изолированной staging-директории; при `profile attach --force` под `.lock` старые `memory.db-wal`, `memory.db-shm` и `snapshots/` удаляются строго после прохождения всех проверок в staging; при одиночном `.db` `attach` `ensure_initialized(initial_state=current_l1, meta=...)` создаёт базовый коммит подключённого L1, а `history`/`rollback` проверяют наличие коммита в локальном Git и помечают до-переносные сны как недоступные для отката.
- **3А (`--mode deterministic` + `--mode live` на `S01–S15`):** `config set` использует строгие проверки Блока 4.1 (отказ на неизвестные ключи и `bool`); `--mode live` проверяет структурные инварианты БД/Trust Ring/счётчиков/`conflicts`/`expand_node`/JSON Schema (`≤ 3` retry) без хрупкой проверки формулировок LLM, а `--mode deterministic` детерминированно закрывает crash recovery, `bisect` и `json_object_fallback`.

