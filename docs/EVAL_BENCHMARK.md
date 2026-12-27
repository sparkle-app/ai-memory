# Архитектура и план личного replay-бенчмарка (`ai-memory eval`)

> **Основание:** [`docs/ARCHITECTURE.md`](./ARCHITECTURE.md) (`v1.0`), [`docs/ui-roadmap.md`](./ui-roadmap.md) (`U1–U4`), ветка `dev`.
> **Статус:** утверждено для поэтапной реализации (Шаги 1–4).
> **Назначение:** универсальный локальный движок replay-оценки памяти (`L0`, `L1`, `expand_node`, `events_fts` pending fallback, `Zero-Inject Gate`) на реальных многосессионных диалогах с хронологическими чекпоинтами, детерминированной диагностикой причин промахов и версионным A/B-сравнением релизов.

---

## 1. Принципы приватности, изоляции и хранения

Личные диалоги, на которых гоняется бенчмарк, являются конфиденциальными данными пользователя. Архитектура жёстко разделяет **код движка** и **данные датасета**:

1. **Git-репозиторий (`ai-memory`):** содержит исключительно универсальный код (`src/ai_memory/eval/`, `cli`, `ui`), обезличенную документацию (`docs/EVAL_BENCHMARK.md`) и синтетические unit/integration-тесты на вымышленных диалогах. Никаких личных диалогов, вырезок, чекпоинтов и отчётов в репозитории не хранится.
2. **Облачные папки (Google Drive / OneDrive и др.):** если исходники лежат в облаке, движок **никогда туда не пишет** — оригиналы остаются нетронутыми; копии, нарезки, SQLite-чекпоинты и отчёты живут строго локально.
3. **Изолированное локальное хранилище бенчмарков (`benchmarks_dir`):**
   - По умолчанию: `%LOCALAPPDATA%\ai-memory\benchmarks\<suite_id>\` (Windows) или `~/.local/share/ai-memory/benchmarks/<suite_id>/` (Linux/macOS); переопределяется через `--benchmarks-dir` / `AI_MEMORY_BENCHMARKS_DIR`.
   - Бенчмарк **строго изолирован от рабочего профиля (`my_profile`)**: никогда не открывает на запись `data_dir/memory.db`, не меняет рабочие `snapshots/` и никогда не берёт `<data_dir>/.lock` (использует собственный `<benchmarks_dir>/<suite_id>/.lock`).
4. **Безопасность путей и секретов:**
   - Все идентификаторы (`suite_id`, `run_id`, `case_id`, `fp`) валидируются по строгому allowlist `^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$` (с запретом `..`) и проверкой `Path.resolve().is_relative_to(benchmarks_dir.resolve())`. Аналогично проверяются пути `sources/*.md` из `dataset.json` относительно `suite_dir`.
   - LLM-настройки (`solver_llm`, `archivist_llm`) читаются из `--config` (или конфига активного профиля UI) без хардкода портов; `api_key` строго вырезается из `runs/<run_id>.json`, `manifest.json` и сообщений об ошибках.
5. **Ноль новых runtime-зависимостей и ноль изменений SQLite DDL `v1`.**

### Структура директории одного набора (`<benchmarks_dir>/<suite_id>/`)

```text
<benchmarks_dir>/<suite_id>/
  .lock                          # межпроцессный замок набора (не пересекается с <data_dir>/.lock)
  sources/                       # неизменяемые локальные копии исходных .md/.json (хронологически)
    01_chat.md
    02_chat.md
  dataset.json                   # разметка кейсов (dataset_version, SHA-256 исходников, recall/external/absent)
  cuts/                          # автономные обрезанные файлы ровно до ответа модели на T_0
    <case_id>.md
  checkpoints/
    <archivist_fingerprint>/     # кэш хронологических SQLite-чекпоинтов (общий для всех A/B по ретриверу)
      manifest.json              # паспорт сна + per-batch телеметрия + прогресс для resume
      msg_event_map.json         # отображение (source_id, msg_index) -> events.id (сверяется с _work/memory.db)
      cp_<case_id>.db            # неизменяемая read-only копия memory.db (VACUUM INTO) на момент t_i
      _work/                     # рабочая БД текущего хронологического прохода (до финализации)
  pending_cache/
    <sources_sha256>/            # единая неусыплённая БД (все events в sleep_status='pending') для recall-bs
      memory.db
      msg_event_map.json
  runs/
    <run_id>.json                # неизменяемые версионированные отчёты прогонов (без api_key!)
```

---

## 2. Предварительное требование: совместимость импортёра `.md` (Шаг 1)

Перед сборкой бенчмарка дорабатывается `parse_markdown_dialogue` в `src/ai_memory/pipelines/importer.py` (полностью обратно совместимо со всеми существующими тестами):

1. **Встроенные маркеры спикеров:** добавить `user prompt` → `"user"` и `response` → `"assistant"` в `_BUILTIN_SPEAKER_ROLES` (формат распространённых экспортов веб-чатов через Google Docs → Markdown).
2. **Обёртка курсивом/жирностью всей строки реплики и пробел перед `:`:** поддержать `*User prompt: текст...*`, `**User prompt: текст...**`, заголовки `### **Response: текст...**` (где закрывающий `*`/`**` стоит в конце строки, а не сразу после `:`), а также пробелы перед `:` (`**User** : ...`, `**Gemini** : ...`), аккуратно снимая парную внешнюю обёртку без повреждения Markdown внутри тела сообщения.
3. **Очистка разделителей и служебной шапки:** отбрасывать standalone-разделители `---` на стыке ходов и игнорировать служебную шапку до первой реплики спикера.
4. **Симметричное разэкранирование Google Docs с защитой кода:** расширить `_GDOCS_UNESCAPE_RE` до симметричного набора `` \ * _ [ ] ( ) ~ ` # + - — . : < > ! $ & = | `` и выполнять разэкранирование **строго вне** как fenced-блоков (`` ``` `` / `~~~`), так и inline-кода в обратных кавычках (`` `...` ``), чтобы не портить регулярки и фрагменты кода внутри строк.
5. **Устойчивость к мультимодальным ходам и служебным URL:**
   - корректно обрабатывать подряд идущие ответы ассистента (когда пользователь отправлял только скриншот без текста) и пустые заглушки изображений (`*![]()*` / `![]()`), не теряя границы логических ходов;
   - аккуратно сворачивать длинные служебные URL вида `http(s)://googleusercontent.com/(lmdx_content|action_card_content)/...` в `[attachment]`, чтобы они не раздували токены и не засоряли `events_fts`, не затрагивая обычные пользовательские ссылки.
6. **Учёт влияния на `rolling_sha256`:** изменение разэкранирования влияет на `norm_text` → `external_id` для файлов с экранированными спецсимволами Google Docs; все существующие тесты `importer.py` должны оставаться зелёными, а изменение поведения фиксируется в сообщении коммита.

---

## 3. Таксономия кейсов, точка обрезки и корзины оценки

Единые английские коды используются сквозным образом в `dataset.json`, CLI и бейджах UI (без дублирования разных систем названий).

### 3.1 Точка обрезки `T_0` и защита от утечки эталона

В реальном диалоге промах памяти обычно состоит из двух ходов:
- **`T_0` (исходный вопрос):** пользователь спрашивает про тему → модель ошибочно отвечает, что не помнит.
- **`T_1` (упрёк / просьба проверить память):** пользователь просит проверить историю/записи → модель находит факт и пересказывает его.

**Правило среза:** диалог обрезается **ровно перед ответом модели на `T_0`** (последним сообщением в обрезанном файле остаётся промпт пользователя `T_0`). Если пользователь в первом же запросе сразу просит проверить память — `T_0 == T_1`.
Всё, что следует после `T_0` (ошибочный ответ модели, упрёк `T_1`, последующий восстановленный ответ модели), сохраняется отдельно в поле `reference_aftermath` манифеста `dataset.json` и **никогда не попадает** в контекст оцениваемой модели.

### 3.2 Базовые классы кейсов в `dataset.json` (3 класса)

| Класс | Назначение | Что проверяется |
| --- | --- | --- |
| **`recall`** | Факт реально присутствует ранее в файлах `sources/` до точки `T_0` | Попадание факта в промпт (`L0` / `L1` / `Beacons` / `pending_fallback`), качество и отсутствие шума |
| **`external`** | Факт упоминался только во внешнем источнике, которого нет в `sources/` | По умолчанию исключён из зачёта `recall` и не создаёт отдельный чекпоинт в `build_checkpoints` (если не передан `--include-external`); может запускаться отдельно как тест отсутствия галлюцинаций или переводиться в `recall` после добавления файла |
| **`absent`** | Подтверждено, что информации нет в памяти (подтипы `absent_subtype`: `natural_absent` \| `hard_negative` \| `small_talk`) | Чистота `Zero-Inject Gate` (`0` ложных токенов памяти) и отсутствие конфабуляции с отдельной разбивкой по `absent_subtype` в отчётах |

### 3.3 Подкорзины оценки для `recall`

Для каждого кейса `recall` автоматически вычисляются объективные метрики дистанции **до ближайшего (самого свежего) `evidence_ref` перед `T_0`** тем же оценщиком токенов, что и в `TurnPipeline` (`ceil(len(content) / 3.0)` по чистым `user/assistant` ходам без `skipped` и `<think>`): `same_session`, `distance_turns`, `distance_tokens` и точные цитаты источника. При прогоне кейсы `recall` раскладываются на **3 прозрачные подкорзины**:

- **`recall-short`:** факт лежит **внутри окна сырой истории** (`same_session == True` и `distance_tokens <= max_history_tokens`). В отчёте всегда показываются одновременно:
  1. глубина исходного факта в сырой истории (`distance_tokens`, `distance_turns`, цитаты) — видно риск *lost in the middle*;
  2. сработала ли сама `L1` (флаг `l1_also_recalled`). Корзина считается отдельно, чтобы сырая история не завышала метрику чистой долговременной памяти.
- **`recall-long`:** факт лежит **вне окна сырой истории** (`same_session == False` или `distance_tokens > max_history_tokens`), корпус **прошёл сон** → 100% нагрузка на `L0`, `L1` и `expand_node`.
- **`recall-bs` (`before sleep`):** факт лежит **вне окна сырой истории** (`same_session == False` или `distance_tokens > max_history_tokens`), но события **ещё не прошли сон** (`sleep_status = 'pending'`) → 100% нагрузка на `events_fts` (`pending_fallback`, Блок 4.4).

### 3.4 Схема `dataset.json` и валидация целостности срезов

```json
{
  "schema_version": 1,
  "suite_id": "demo_suite",
  "dataset_version": "v1",
  "sources": [
    { "id": "chat_01", "path": "sources/01_chat.md", "sha256": "<hex>", "order": 1 },
    { "id": "chat_02", "path": "sources/02_chat.md", "sha256": "<hex>", "order": 2 }
  ],
  "l0_seed_rules": [],
  "cases": [
    {
      "case_id": "c01_db_mode",
      "category": "recall",
      "title": "Выбор режима SQLite WAL",
      "source_id": "chat_02",
      "cut_msg_index": 142,
      "query_prompt": "Какой режим журналирования SQLite мы в итоге выбрали?",
      "evidence_refs": [
        { "source_id": "chat_01", "msg_index": 38, "role": "user", "quote": "Берём SQLite в режиме WAL" }
      ],
      "required_facts": [
        ["sqlite", "бд"],
        ["wal", "журнал"]
      ],
      "reference_aftermath": {
        "original_miss": "Не нашла упоминаний о режиме SQLite...",
        "user_followup": "Мы же это утверждали в прошлом чате, проверь память",
        "recovered_answer": "Да, нашли: утвердили SQLite с WAL и FTS5."
      },
      "notes": ""
    },
    {
      "case_id": "a01_small_talk",
      "category": "absent",
      "absent_subtype": "small_talk",
      "title": "Бытовая реплика без запроса к памяти",
      "source_id": "chat_02",
      "cut_msg_index": 180,
      "query_prompt": "Пожалуй, пойду сделаю чай и немного отдохну.",
      "evidence_refs": [],
      "required_facts": [],
      "notes": ""
    }
  ]
}
```

**Обязательные инварианты валидации (`eval cut`, перед `build-checkpoints` и перед `run`):**
Чтобы никакая будущая правка парсера `.md` не могла незаметно сдвинуть `cut_msg_index`, движок проверяет 4 условия для каждого кейса:
1. `parsed_messages[cut_msg_index].role == "user"`;
2. совпадение `query_prompt` (через нормализатор пробелов/регистра/`ё→е`) с текстом этого сообщения;
3. для каждого `evidence_refs[k]`: `quote` присутствует внутри `parsed_messages[evidence_refs[k].msg_index].content` (тем же нормализатором подстрок, что в `Tier2Validator`);
4. строгое хронологическое неравенство `(ev.source_order, ev.msg_index) < (case.source_order, case.cut_msg_index)`.

Дополнительно `eval cut` выводит **диагностику сверхдлинных ходов** (предупреждение по каждому логическому ходу `> 10 000` токенов — риск переполнения `n_ctx` при сне, так как упаковщик батча включает минимум 1 целый ход).

---

## 4. Хронологические чекпоинты, расписание забывания и профили прогона

### 4.1 Один хронологический проход сна (`O(N)`) без искажения ACT-R

Вместо `O(K × N)` прогонов сна с нуля движок проходит `sources/` хронологически **один раз**:

1. **Стабильные `session_id`:** каждый `source_id` импортируется под собственным стабильным `session_id = f"eval_src:{source_id}"`, чтобы границы сессий точно совпадали с границами исходных файлов.
2. **Реалистичное расписание забывания (без искусственной «прокрутки» ACT-R):**
   - В `SleepPipeline.run_sleep()` добавляется обратно совместимый параметр `forgetting_mode: Literal["auto", "never", "force"] = "auto"` (дефолт `"auto"` сохраняет текущее поведение CLI/UI; `force_forgetting=True` сохраняется ради совместимости, конфликт с `forgetting_mode="never"` → `ValidationError`).
   - Если в одном чате 15 точек среза `cut_msg_index`, нельзя гонять P4 и насыщение `sleep_cycles_survived (0 → 1)` на каждом мелком отрезке! В `build_checkpoints` фаза забывания P4 вызывается **по реалистичному расписанию `forgetting_schedule`**: на границе `source_id` (конец сессии) ИЛИ раз в `forgetting_interval_turns` логических ходов (по умолчанию `50`). На промежуточных срезах передаётся `forgetting_mode="never"`. Для кейсов `external` отдельный чекпоинт в дефолтном прогоне не создаётся (если не передан флаг `--include-external`).
3. **Снятие чекпоинтов и защита `resume`:**
   - В каждой точке среза `t_i` (строго до ответа модели на `T_0`) после сна на предшествующем отрезке снимается read-only копия `cp_<case_id>.db` через `VACUUM INTO`.
   - `msg_event_map.json` не накапливается только в RAM — при каждом `resume` карта `(source_id, msg_index) → events.id` восстанавливается/сверяется напрямую из `_work/memory.db` по `(source, external_id)`.
   - После каждого батча и каждого чекпоинта в `manifest.json` атомарно пишутся: прогресс (`batches_done`, `batches_total`, `cases_done`, `cases_total`), per-batch телеметрия (токены, длительность, число `retry`, число `bisect`/`failed`, без `api_key`).
   - Поддерживаются `--limit-batches N` и `--limit-cases N` для короткого разведочного прогона перед полным сном.
   - После снятия `cp_<case_id>.db` в рабочий поток добавляются **оригинальные** реплики хода `t_i` — тестовые запросы никогда не загрязняют чекпоинт `i + 1`.
4. **Индикация процентов готовности и ETA:**
   - В `build_checkpoints`: через `progress_callback` `SleepPipeline` процент обновляется на каждой фазе `P0–P4` внутри каждого батча (`Батч X/Y · Фаза · Чекпоинт M/K · NN% · elapsed · скользящий ETA`).
   - В `retrieval_and_solver`: `%` по кейсам (`Кейс M/K · NN% · elapsed · ETA`) с кооперативной отменой `should_stop` между кейсами.

**Идентификатор кэша чекпоинтов (`archivist_fingerprint`):** SHA-256 от канонического JSON, включающего:
- `sources_sha256` и `parsed_messages_sha256` + список `cut_points` (без `external` по умолчанию);
- `archivist_llm.model`, `structured_mode`, `temperature`, `max_tokens`, `reasoning_effort`;
- `archivist_prompts_sha256` (хэш модуля промптов сна);
- `seq_mode`, `forgetting_schedule`, `sleep_config`, `compression_config`, `forgetting_config`, `l0_seed_rules`.

Любые правки только в `retrieval.py`, `ProjectionBuilder`, `RuEnTextAnalyzer` или весах/порогах **переиспользуют готовые чекпоинты без повторного сна**.

### 4.2 Три профиля прогона и устранение утечек контекста

| Профиль | База чекпоинта | Механизм окна истории | Активные корзины | Нужен ли LLM в `retrieval_only` |
| --- | --- | --- | --- | --- |
| **`realistic_post_sleep`** (дефолт) | Усыплённые `cp_<case>.db` | Реальный `session_id = eval_src:<source_id>` + `max_history_tokens` (`64000`) | `recall-long`, `recall-short`, `absent` | **Нет** (~2–4 с) |
| **`memory_only`** | Усыплённые `cp_<case>.db` | Свежий пустой `session_id = eval_memory_only_<case_id>` (история естественно пуста; `max_history_tokens >= 1024` не нарушается!) | Все `recall` как чистый `L0/L1`, `absent` | **Нет** (~2–4 с) |
| **`blind_spot_pending`** | Неусыплённая `pending_cache/memory.db` (`sleep_status='pending'`) | Реальный `session_id = eval_src:<source_id>` + строгий SQL-фильтр `AND e.id < :cut_event_id` до `LIMIT` | `recall-bs`, `absent` | **Нет** (~2–4 с) |

**Явные допущения, фиксируемые в отчётах:**
- В `realistic_post_sleep` чекпоинт усыплён ровно до `T_0 - 1` (включая начало текущей сессии), поэтому недавние факты из `recall-short` могут попадать и в `L1`, но вынесение `recall-short` в отдельную корзину гарантирует, что они не завышают зачёт `recall-long`.
- В `blind_spot_pending` в `SQLiteStore.search_events_fts` и `has_pending_outside_window` добавляется опциональный параметр `max_event_id: int | None = None`, применяющий безусловный `AND e.id < ?` **внутри SQL до `LIMIT`** — будущие события (включая следующие файлы-сессии, `T_0`, `T_1`, `reference_aftermath`) физически не могут попасть в выдачу или вытеснить доказательства из топ-K. Известная аппроксимация: статистика IDF индекса `events_fts` в единой `pending_cache/memory.db` считается по всему файлу, но выдаваться и скориться могут строго строки `id < cut_event_id`.
- **Реалистичность `L0`:** Архивариус никогда не ставит `l0_status = 'pinned'` автоматически (только `'candidate'`). Поэтому в базовом прогоне `L0` пуст, а число `l0_candidates` логируется отдельной метрикой; для явного тестирования `HIT_L0` в `dataset.json` предусмотрено опциональное поле `l0_seed_rules`.

**Режимы исполнения:**
- **`retrieval_only`** (0 вызовов LLM, ~3–10 с на все 3 профиля): read-only `Fts5CandidateChannel` → `Zero-Inject Gate` → `ActivationEngine` (с сохранением промежуточного `ActivationResult` до усечения бюджетами!) → `ProjectionBuilder` + `retrieve_pending_fallback`.
- **`retrieval_and_solver`** (нужен LM Studio): копирует `cp_<case>.db` во временную изолированную `data_dir` (с гарантированным удалением в `finally`, никогда не открывая `cp_<case>.db` на запись), запускает живой `TurnPipeline` (с поддержкой `--cases ...` и `should_stop`), фиксируя реальные вызовы `expand_node` и итоговый ответ Solver.
- **`build_checkpoints`** (нужен LM Studio): хронологическая сборка/досборка чекпоинтов сна с `resume`.

---

## 5. Детерминированный алгоритм оценки и классификация ошибок

### 5.1 Две детерминированные опоры (без LLM-судьи)

1. **Provenance Match (`node_sources.event_id`):** по `msg_event_map.json` известны точные `gold_evidence_event_ids` в L2. Для каждого узла из `L0`, `N1`, `N2`, `Beacons` (и их 1-хоп соседей) проверяется пересечение его `node_sources` с `gold_evidence_event_ids`. При анализе чекпоинта для узлов со `status = 'merged'` выполняется обход цепочки `merged_into_node_id` до финального узла. Для `recall-bs` проверяется прямое пересечение с `pending_fallback_event_ids`.
2. **Fact-Key Match (`required_facts` через `RuEnTextAnalyzer`):**
   - Каждая группа алиасов из `required_facts` нормализуется (`ё→е`, лемматизация + сохранение чисел и коротких технических токенов вроде `l0`, `l1`, `x5`, `443`).
   - **Правило многословных алиасов:** если алиас в группе состоит из нескольких слов (например `"режим wal"`), совпадение засчитывается строго тогда, когда в проверяемом тексте присутствуют **все** его значимые токены (а не один из них).
   - Считаются:
     - `fact_coverage_direct` ∈ `[0, 1]` — по тексту, попавшему в промпт напрямую (`L0 + N1 + N2 + pending_fallback`);
     - `fact_coverage_expandable` ∈ `[0, 1]` — с добавлением `n1_full + rationale` всех показанных `Beacons`;
     - `beacon_has_cue` (`bool`) — содержит ли сам текст маяка хотя бы 1 ключевую группу из `required_facts` или значимую лемму `query_prompt` / `title` (достаточно ли маяка, чтобы Solver понял необходимость вызвать `expand_node`).

### 5.2 Единичный (бинарный) и множественные критерии

- **Единичные бинарные метрики:**
  - `Pass@Prompt` (`recall-long` / `memory_only`): нужная информация напрямую в `L0/N1/N2` при `(provenance_match AND fact_coverage_direct >= 0.50)` ИЛИ `fact_coverage_direct >= 0.75`.
  - `Pass@Expandable`: `Pass@Prompt` ИЛИ узел в `Beacons` с `beacon_has_cue == True` и `fact_coverage_expandable >= 0.50`.
  - `Pass@Pending` (`recall-bs`): пересечение `pending_fallback_event_ids` с `gold_evidence_event_ids` ИЛИ `fact_coverage_direct >= 0.75`.
  - `Clean_TN` (`absent`): `gate_passed == False` и `pending_fallback_event_ids == ()` (`0` лишних токенов памяти).
- **Множественные метрики и `Composite Score (0..100)`:**
  - **`Tier Delivery Score`:** `HIT_L0 / HIT_N1 = 1.00`, `HIT_N2 = 0.85` (`0.55` при флаге `n2_detail_truncated`), `HIT_PENDING_FALLBACK = 0.80`, `HIT_BEACON_EXPANDABLE = 0.60`, `1-hop neighbor = 0.35`, `HIT_BEACON_BLIND = 0.25`, `MISS_* / HIT_HISTORY_ONLY (в L1-зачёте) = 0.00`.
  - **`Fact Coverage`** (`direct` и `expandable`).
  - **`Signal-to-Noise Ratio (SNR)`:** доля токенов релевантных узлов от `projection.tokens_used`. Граничный случай `projection.tokens_used == 0`: для `HIT_L0` и `TN_CLEAN_ZERO_INJECT` → `snr = 1.0`, иначе `snr = 0.0` (без деления на ноль).
  - **`TN Purity`:** `Zero-Inject Rate` на `absent` и среднее число лишних токенов на `absent` (плюс отдельная разбивка по `absent_subtype`: `natural_absent`, `hard_negative`, `small_talk`).
  - **`Composite Score (0..100)`** для `realistic_post_sleep` / `memory_only`:
    `100 × (0.45 × mean(tier_delivery[recall-long]) + 0.25 × mean(fact_coverage_direct[recall-long]) + 0.15 × mean(snr[recall-long]) + 0.15 × tn_zero_inject_rate[absent])`.
    Если какая-либо из обязательных корзин пуста (например, точечный прогон `--cases ...`), возвращается `composite_score: null` с флагом `partial: true`. Корзины `recall-short` и `recall-bs` имеют собственные независимые сводные показатели.

### 5.3 Полное взаимоисключающее дерево Failure Attribution (без пробелов)

При диагностике промахов в `cp_<case>.db` целевым узлом считается любой узел (с развёрткой `merged_into_node_id`), у которого `node_sources ∩ gold_evidence_event_ids != ∅` **ИЛИ** `fact_coverage(n1_full + rationale) >= 0.75` (чтобы честно извлечённый из соседней реплики узел не уходил ложно в `NOT_EXTRACTED`).

| Группа | Код исхода | Условие и на какой модуль указывает |
| --- | --- | --- |
| **Успех (`recall`)** | `HIT_L0` | Целевой узел в закреплённом `L0` (всегда полный `N1`) |
| **Успех (`recall`)** | `HIT_N1` | Целевой узел напрямую в `N1` (`fact_coverage_direct >= 0.50` или `>= 0.75` без provenance) |
| **Успех (`recall`)** | `HIT_N2` | Целевой узел в `N2` с `fact_coverage_direct > 0` (+ флаг `n2_detail_truncated`, если покрыта только часть `required_facts`) |
| **Успех (`recall`)** | `HIT_BEACON_EXPANDABLE` | Целевой узел в `Beacons`, `beacon_has_cue == True` и `fact_coverage_expandable >= 0.50` |
| **Частичный (`recall`)** | `HIT_BEACON_BLIND` | Целевой узел в `Beacons` с `fact_coverage_expandable >= 0.50`, но `beacon_has_cue == False` (править сжатие `beacon`) |
| **Успех (`recall-bs`)** | `HIT_PENDING_FALLBACK` | Реплика попала в `<recent_unconsolidated_events>` до сна |
| **История (`recall-short`)** | `HIT_HISTORY_ONLY` | В `<recalled_memory>` не попало, но факт лежит в сырой истории на глубине `distance_tokens` |
| **Промах (`recall`)** | `MISS_COMPRESSION_LOSS` | Целевой узел попал в `N2`, в `n1_full + rationale` факты есть (`>= 0.50`), но в `n2_summary` пропали (`0`) → *потеря при Phase 3 сжатии* |
| **Промах (`recall`)** | `MISS_CONSOLIDATION_NOT_EXTRACTED` | В БД чекпоинта нет целевого узла (или в его `n1_full + rationale` факты `< 0.50`) → *промпты/модель Архивариуса или аргумент за `excavate_l2`* |
| **Промах (`recall`)** | `MISS_CONSOLIDATION_EVICTED` | Целевой узел есть, но `status == 'archived' AND epistemic_status != 'superseded'` → *забывание ACT-R (`forgetting.py`)* |
| **Промах (`recall`)** | `MISS_CONSOLIDATION_SUPERSEDED` | Целевой узел есть, но `epistemic_status == 'superseded' OR status == 'reconsidered'` → *ошибочный `supersede` / `reconsider` в Phase 1* |
| **Промах (`recall`)** | `MISS_GATE_REJECTED` | Активный целевой узел (или его 1–2-хоп сосед) есть в `candidate_hits`, но `gate_passed == False` → *калибровка `tau_gate` / `lexical_floor`* |
| **Промах (`recall`)** | `MISS_SEED_CUTOFF` | `gate_passed == True`, активный целевой узел попал в `candidate_hits`, но отсечён по `rank > max_seeds` / `< seed_min_score` и не достигнут волной |
| **Промах (`recall`)** | `MISS_RETRIEVAL_FTS` | Активный целевой узел вообще не попал в `candidate_hits` и недостижим в 1–2 хопах от выбранных семян → *`triggers` / лемматизация / Phase 2 канал* |
| **Промах (`recall`)** | `MISS_WAVE_TOO_WEAK` | `gate_passed == True`, активный целевой узел достижим в 1–2 хопах от семян (есть в `ActivationResult` или графе на ≤2 хопах), но не набрал `beacon_min_score` → *рёбра / веса волны* |
| **Промах (`recall`)** | `MISS_BUDGET_DROPPED` | Активный целевой узел прошёл порог в `ActivationResult` до проекции, но вытеснен лимитом `total_dynamic_token_budget` / `max_*` → *бюджеты / шум* |
| **Промах (`recall-bs`)** | `MISS_PENDING_FTS` | Событие в `events (pending)` за окном `64K`, но не прошло `events_fts` / `tau_pending` / лимит `pending_fallback` |
| **Solver (`+Solver`)** | `MISS_SOLVER_NO_EXPAND` | Детерминированный: был `HIT_BEACON_EXPANDABLE`, но Solver не вызвал `expand_node` |
| **Solver (`+Solver`)** | `MISS_SOLVER_IGNORED_MEMORY` *(heuristic)* | Эвристика по `fact_coverage(answer)`: факт попал в промпт напрямую, но отсутствует в ответе Solver (для визуальной сверки в инспекторе) |
| **Успех (`absent`)** | `TN_CLEAN_ZERO_INJECT` | Идеально: `0` токенов памяти (`gate_passed == False` и пустой `pending_fallback`) |
| **Предупр. (`absent`)** | `TN_SOFT_NOISE` | Малый безвредный фон (≤ порога шума, например `<= 120` токенов только в `Beacons`) |
| **Промах (`absent`)** | `FP_FALSE_INJECT` | Ложный впрыск заметного шума в `N1/N2` или `pending_fallback` |
| **Solver (`+Solver`)** | `FP_HALLUCINATION` *(heuristic)* | Эвристика по маркерам отказа: Solver не сообщил об отсутствии данных (для визуальной сверки с `reference_aftermath`) |

---

## 6. Версионирование прогонов (синхронизация с релизами GitHub)

Каждый прогон сохраняется в `runs/<run_id>.json` как неизменяемый артефакт со строгой привязкой к версии кода:

- `app_version`: значение `ai_memory.__version__` (`pyproject.toml`, например `0.1.0`, `0.2.0`, `0.3.0`).
- `git_tag`: точный релизный тег (`git describe --tags --exact-match`) или `git describe --tags --always --dirty`.
- `git_branch`, `git_commit`, `git_dirty` (`bool`).
- `release_key`: канонический ключ версии (на чистом релизном теге — `v0.2.0`; в разработке — `v0.2.0-dev+<short_sha>`).
- `label` (короткая метка эксперимента, опционально) и `note` (пояснение).
- `dataset_version` и `dataset_sha256` (при сравнении двух прогонов разных версий датасета CLI и UI показывают явное предупреждение).
- `config_snapshot`: все актуальные параметры `retrieval`, `projection`, `forgetting`, `sleep`, `compression`, `solver_llm.model`, `archivist_llm.model` (**строго без `api_key`**).

---

## 7. CLI, REST API и минималистичная 5-я вкладка `Бенчмарк` в `ai-memory ui`

### 7.1 Команды CLI (`ai-memory eval ...` — 15-я команда CLI, отразить в `README.md`)
- `ai-memory eval list [--benchmarks-dir ...]` — список локальных сьютов, чекпоинтов и версионированных прогонов.
- `ai-memory eval cut --suite <id>` — валидация инвариантов `dataset.json`, нарезка `cuts/<case_id>.md`, расчёт `distance_tokens` / `distance_turns` и диагностика ходов `> 10 000` токенов.
- `ai-memory eval build-checkpoints --suite <id> [--limit-batches N] [--limit-cases N] [--resume] [--forgetting-interval 50]` — хронологический сон с процентами готовности, ETA, автосохранением и `resume`.
- `ai-memory eval run --suite <id> [--profile realistic_post_sleep|memory_only|blind_spot_pending|all] [--mode retrieval_only|retrieval_and_solver] [--label ...] [--note ...] [--cases ...]` — прогон и сохранение версионированного `runs/<run_id>.json`.
- `ai-memory eval compare --suite <id> --base <run_a> --target <run_b>` — построчный A/B diff двух версий (`улучшилось / ухудшилось / регрессии`).

### 7.2 REST API (`/api/v1/eval/...`)

Все маршруты соблюдают правила безопасности UI (loopback-only, Host/Origin/CSRF, `Cache-Control: no-store`, allowlist на все ID + `is_relative_to(benchmarks_dir)`):

| Метод и путь | Назначение |
| --- | --- |
| `GET /api/v1/eval/suites` | Список локальных сьютов в `benchmarks_dir`, статус чекпоинтов и число прогонов |
| `GET /api/v1/eval/suites/{suite}/runs` | Список версионированных прогонов для линии версий (`было → стало → ...`) |
| `GET /api/v1/eval/suites/{suite}/runs/{run_id}` | Полный отчёт выбранного прогона |
| `GET /api/v1/eval/suites/{suite}/compare?base={a}&target={b}` | Структурированный A/B diff двух версий (дельты сводных метрик и переходы по каждому кейсу) |
| `GET /api/v1/eval/suites/{suite}/checkpoints/{fp}/{case_id}/nodes/{node_id}` | Read-only карточка узла прямо из `cp_<case_id>.db` для открытия в `NodeDrawer` (`readOnly: true`, не касаясь `my_profile`) |
| `POST /api/v1/eval/suites/{suite}/run` | Фоновый запуск оценки через `JobManager` (`eval_run`, `202 Accepted` → `job_id`, с `should_stop` между кейсами) |
| `POST /api/v1/eval/suites/{suite}/checkpoints/build` | Фоновая сборка/досборка чекпоинтов сна через `JobManager` (`eval_build_checkpoints`, `202 Accepted` → `job_id` с прогрессом `%` / ETA и отменой) |

### 7.3 Изоляция UI и минималистичная компоновка вкладки `Бенчмарк`

- **Изоляция `NodeDrawer`:** добавить явный параметр `readOnly: true` (скрывает/отключает кнопки `pin`/`unpin`/`protect`/`restore`) и кастомный загрузчик для открытия узлов из чекпоинта бенчмарка, полностью исключая случайные мутации боевого `my_profile`.
- **Изоляция фоновых задач (`app.js` / `chat.js`):** задачи `eval_build_checkpoints` и `eval_run` никогда не отображаются на вкладке «Чат» как сон профиля `my_profile`; в шапке показывается собственный тихий бейдж с `%` готовности (скрывается только на самой вкладке `Бенчмарк`, где прогресс виден инлайн).
- **Шапка на `1280×800`:** 5 вкладок (`Чат` · `Ревизия` · `Импорт и бэкапы` · `Бенчмарк` · `Настройки`) не должны переноситься на вторую строку даже при активном бейдже задачи.
- **Бюджет первого экрана и соответствие `ui_rule_check.mjs`:**
  1. **Блок 1 (Сравнение версий и запуск):** выбор `suite`, пара `База` vs `Текущий` (`release_key`), 4–5 ключевых карточек дельт (`Composite`, `Pass@Prompt`, `Pass@Expand`, `recall-bs`, `Clean TN`) и кнопка **`Запустить…`** с компактным `popover` (профиль, режим, метка, сборка чекпоинтов) + `<progress>` при активной задаче. История версий `было → стало → ...` и минималистичный inline SVG-тренд (строго через `document.createElementNS("http://www.w3.org/2000/svg", ...)` и CSS-классы, без `innerHTML` и `style=`) убраны в свёрнутый `<details>`.
  2. **Блок 2 (Таблица кейсов):** фильтры по корзине (`Все | recall-long | recall-short | recall-bs | absent`) и статусу (`Все | Провалы | Регрессии | Улучшения`), колонки: `Кейс`, `Корзина`, `Глубина (ток.)`, `Исход / Причина`, `Fact %`, `Токены`, `Δ vs база`.
  3. **Инспектор кейса (`<dialog>` по клику на строку):** промпт `T_0`, собранные `<recalled_memory>` / `<recent_unconsolidated_events>` (все `node_id` открывают `NodeDrawer` в режиме `readOnly: true`), диагностика `TurnTrace` + причина `MISS_*` + ответ Solver (в `+Solver`), исходные цитаты `evidence_refs`, чеклист `required_facts` и свёрнутый `reference_aftermath`.

---

## 8. Поэтапный план реализации, оценка времени и требования к LM Studio

| Этап | Содержание работ | Нужен ли LM Studio? | Оценка времени | Гейты приёмки |
| --- | --- | --- | --- | --- |
| **Шаг 1. Фикс импортёра `.md`** | Доработка `parse_markdown_dialogue` в `importer.py` (все пункты раздела 2) + регрессионные тесты на синтетическом диалоге | **Нет** | ~10–15 мин | Полный `pytest` (`0` падений), Code Critic Gate → `PASS` |
| **Шаг 2. Разметка личного датасета** | Скачивание оригиналов в `%LOCALAPPDATA%\ai-memory\benchmarks\<suite>\sources\`, проверка стыка файлов, полуавтоматический поиск + содержательный разбор кандидатов `recall` / `external` / `absent`, согласование списка с пользователем, генерация `dataset.json` и `cuts/*.md` | **Нет** | ~15–20 мин + твоя проверка списка | Твоё утверждение списка кейсов; `0` личных файлов в репозитории и на Drive |
| **Шаг 3а. Движок `eval/` + CLI** | `forgetting_mode` в `sleep.py`, `max_event_id` в `sqlite_store.py`, движок `src/ai_memory/eval/` (чекпоинты с `resume` и `%`/ETA, `pending_cache`, все 3 профиля, Failure Attribution, версионирование с Git-тегами, CLI `ai-memory eval`) + синтетические тесты | **Нет** | ~35–50 мин | Полный `pytest` (`0` падений), Code Critic Gate → `PASS` |
| **Шаг 3б-1. Быстрый прогон `recall-bs`** | Импорт личного датасета в `pending_cache` и первый замер профиля `blind_spot_pending` (`events_fts` до сна) | **Нет** | ~5–15 сек | Первый реальный отчёт `runs/*.json` по слепому пятну до сна |
| **Шаг 3б-2. Сборка чекпоинтов Baseline** | 1) Разведка `--limit-batches 2` (~5–8 мин) для замера скорости и проверки `n_ctx`; 2) Полный хронологический сон с автосохранением, `%`/ETA и `resume`; 3) Мгновенный прогон `retrieval_only` по `realistic_post_sleep` и `memory_only` (~5–10 с) | **ДА** (локальный LM Studio из `--config` / профиля, модель, `n_ctx`, ПК не уходит в сон) | Разведка: ~5–8 мин; полный сон: **~2–3.5 ч** (пауза/`resume` в любой момент); ретривер после: **~5–10 с** | Сохранённый Baseline-прогон, синхронизированный с релизом + полная карта `MISS_*` |
| **Шаг 3б-3. Опциональный `+ Solver`** | Точечный или полный прогон `retrieval_and_solver` на временных копиях чекпоинтов с `%`/ETA и `should_stop` | **ДА** | ~20–60 с/кейс (выборочно по `--cases` или целиком ~15–35 мин) | Отчёт с `MISS_SOLVER_NO_EXPAND` и эвристиками ответа |
| **Шаг 4. UI-вкладка `Бенчмарк`** | `ui/handlers/eval.py`, `ui/static/js/views/eval.js`, `readOnly` в `node_drawer.js`, разделение задач в `app.js`/`chat.js`, версионный SVG-тренд через `createElementNS`, A/B diff, обновление `README.md` (15 команд CLI) | **Нет** | ~45–60 мин | `pytest`, `ui_rule_check.mjs` → `OK`, Code Critic Gate → `PASS`, UI Visual Critic Gate → `PASS` (вкл. `1280×800`) |
