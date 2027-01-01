# ai-memory

Local active graph memory (`L0` / `L1` / `L2`) for local AI agents built on Python `3.12+`, embedded SQLite (`WAL`, `FTS5`, `JSON1`), local `git`, and an OpenAI-compatible API (LM Studio).

Detailed architecture specification: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) *(in Russian)*. MVP implementation plan: [`docs/ROADMAP_MVP.md`](docs/ROADMAP_MVP.md) *(in Russian)*.

---

## Core MVP Capabilities

- **Three memory layers:**
  - `L2` — immutable append-only event log (`events` + lemmatized `events_fts` with triggers blocking payload `DELETE`/`UPDATE`).
  - `L1` — active knowledge graph (`nodes`, `node_sources`, `triggers`, `edges`, `distinct_pairs`, `node_activations`, `conflicts`) versioned in local Git (`snapshots/*.jsonl`) with non-destructive `rollback`.
  - `L0` — user-managed pinned rules/facts (`l0_status = 'pinned'`), always injected verbatim at level `N1` without auto-compression or overwrite during Sleep.
- **Trust Ring (`U > T > A`) & deterministic `Tier2Validator`:** the model cannot silently overwrite a user fact (`U`) or a `rejected_option` with assistant output (`A`) — such attempts are routed to `conflicts` with draft quarantine.
- **Prefix/KV-cache-friendly online turn:** static prefix `[System + L0]` → growing clean history (`max_history_tokens = 64000`) → dynamic tail (`<recalled_memory>` + read-only `<recent_unconsolidated_events>` + `<user_message>`), `Zero-Inject Gate`, activation waves, and a single `expand_node(node_id)` tool.
- **Offline Sleep (`SleepPipeline`, Phase 0–4):** isolated phases using strict flat JSON Schemas (no `oneOf`, no `tools`), two-channel deduplication, star-shaped compression `N1 → {N2, Beacon}`, Model 3 event-based forgetting (`ACT-R` with `cluster_retention_floor = 15`), and a two-phase crash-safe SQLite + Git commit.
- **Minimal dependencies:** pure Python only (`pymorphy3`, `simplemma`, `httpx`; dev: `pytest`) — no vector databases or `/v1/embeddings`.

---

## Installation

Requirements: **Python `>= 3.12`**, local **`git`** installed.

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
```

Verify installation:

```bash
ai-memory --help
pytest -v
ai-memory bench --mode deterministic
```

---

## Connecting Local LM Studio

Create a local config file, e.g., `ai-memory.toml` (keep it out of Git if using a custom token):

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

LM Studio recommendations for thinking models (`Qwen4-35B-A3B` and similar):
- **Base URL:** use `http://127.0.0.1:<port>/v1` (avoids Windows IPv6 `localhost` resolution delays).
- **Context Length (`n_ctx`):** `16384` or higher (`24576+` is comfortable for long dialogues and Sleep batches).
- **Thinking / Reasoning Budget:** leave `reasoning_effort` unset in the config when reasoning budget is managed on the LM Studio server; `max_tokens` is uncapped (`None`) by default so JSON after `<think>` is not truncated (if *Limit Response Length* is disabled in LM Studio, you may set a safety cap such as `max_tokens = 6144` in `ai-memory.toml` to prevent rare `temperature = 0.0` repetition loops from hanging until timeout).
- **Timeout (`read_timeout_sec`):** use `180–360` sec with partial GPU offload and thinking enabled.
- **Servers without `json_schema` `strict: true`:** switch to `structured_mode = "json_object_fallback"` (the adapter injects the schema into the system prompt and falls back from `json_object` to `text` on HTTP 400 from LM Studio).

---

## CLI Reference — 15 Commands (`ai-memory`)

Global flags for all commands (may be placed before or after the subcommand):
`--data-dir <dir>` (or environment variable `AI_MEMORY_DATA_DIR`), `--config <path.toml|json>`, `--json`.

| Command | Purpose & Key Flags |
| --- | --- |
| `ui` | Local Web UI powered by Python stdlib (`--host 127.0.0.1`, `--port 8765`, `--no-browser`, `--config`, `--data-dir`, `--benchmarks-dir`). |
| `init` | Idempotent profile initialization (`memory.db`, `profile.json`, `snapshots/`). |
| `chat` | Interactive REPL (`/sleep`, `/trace`, `/status`, `/exit`) or single turn (`--message`, `--session`, `--trace`, `--no-memory`, `--projection`). |
| `sleep` | Offline Sleep (`--max-batches N`, `--force-forgetting` / `--maintenance`, `--recompress compact_k3\|default_k3\|detailed_k3`, `--dry-run`). |
| `diff` | Structured `L1` diff (`[from_ref] [to_ref\|WORKING] [--raw]`). |
| `history` | `sleep_runs` history with local Git commit availability checks (`--limit N`). |
| `rollback` | Non-destructive `L1` rollback with lazy `manual-checkpoint-before-rollback` (`<ref> [--no-requeue] [--yes]`). |
| `import` | Idempotent import of `.md` / Google Docs / `simple_json` / `chatgpt_json` (`<file> [--format auto\|md\|simple_json\|chatgpt_json] [--dry-run] [--no-sleep] [--seq-mode turns\|session] [--speaker-map NAME=ROLE]`). |
| `l0` | Manage pinned `L0` facts: `list`, `candidates`, `pin <id> [--reason]`, `unpin <id> [--dismiss]`, `dismiss <id>`. |
| `conflicts` | Review Trust Ring and merge conflicts: `list [--status open\|resolved\|dismissed\|all]`, `show <id>`, `resolve <id> [--note]`, `dismiss <id> [--note]`. |
| `node` | Inspect and manage a node: `show <id>`, `restore <id>`, `protect <id> --on\|--off`. |
| `config` | Live runtime settings in `kv_state`: `show`, `set <key> <value>` (`max_history_tokens`, `max_l0_tokens`, `total_dynamic_token_budget`, `max_pending_fallback_tokens`, `projection_mode`, `compression_profile`). |
| `profile` | Profile portability: `export <dest> [--overwrite] [--bundle]`, `attach <src> --data-dir <dir> [--force]`, `verify`. |
| `bench` | Run 15 acceptance scenarios `S01–S15`: `--mode deterministic\|live`, `--scenario S01,S15`, `--report <file.json>`, plus overrides `--base-url`, `--model`, `--read-timeout`, `--structured-mode`. |
| `eval` | Isolated local replay benchmark for memory quality (`list`, `cut`, `build-checkpoints`, `run`, `compare`; `--benchmarks-dir`, `--profile realistic_post_sleep\|memory_only\|blind_spot_pending\|all`, `--mode retrieval_only\|retrieval_and_solver`, `--checkpoint-fp`). |

---

## Local Web UI (`ai-memory ui`) & Security

The local web interface runs on Python's built-in `ThreadingHTTPServer` with zero `node_modules`, bundlers, or extra runtime dependencies (details: [`docs/ui-roadmap.md`](docs/ui-roadmap.md) *(in Russian)*).

### Launch

```bash
# Default profile and config at <data_dir>/ai-memory.toml:
ai-memory ui --data-dir ./my_profile

# Or with an explicit config file and without auto-opening a browser:
ai-memory ui --config ./ai-memory.toml --port 8765 --no-browser
```

**One-click Windows launch:**
- Run [`start-ui.cmd`](start-ui.cmd) (default profile `%LOCALAPPDATA%\ai-memory\my_profile` — outside the repository and cloud sync folders, port `8765`; pass another profile directory as the first argument to override). The script checks `HEAD /api/v1/status`, gently starts `lms server start` if `lms` is in `PATH`, launches `ai-memory ui` minimized on the taskbar, detects the default Windows browser via `UserChoice` (Chrome → Edge → system URL fallback), and opens the UI in a dedicated isolated window (`--user-data-dir=%LOCALAPPDATA%\ai-memory\browser-profile\<chrome|edge> --no-first-run --no-default-browser-check --disable-extensions --app=...`), keeping third-party browser extensions isolated from the memory DOM.
- To create a desktop shortcut `ai-memory.lnk` (and optionally a Start Menu entry via `-StartMenu`), run [`scripts/create-shortcut.ps1`](scripts/create-shortcut.ps1).

The interface provides 5 tabs with structured `?` help popovers (*What it is · How it works · Impact*) and inline mini-visualizations:
1. **Chat** — session sidebar, message feed, top context bar (`Chat window % (X / Y tok)`, soft `L0` budget, `Pending Sleep`), an "Options" menu for projection modes (`gradient`, `n1_only`, `n2_only`, `beacons_only`) and "No memory", background Sleep with `<progress>` and cooperative stop between batches, and an expandable `TurnTrace` inspector.
2. **Review** — manage pinned `L0` facts and candidates (soft threshold without auto-compression), search and filter `L1` nodes (including archive), unified node inspector (`node_drawer` with Bayesian edge weights, bridges, and `ACT-R` strength bar), Trust Ring and merge conflict resolution (`resolve` / `dismiss`), Sleep history, structured/raw `diff`, and two-step non-destructive `L1` `rollback` (`plan` → `execute` with automatic `manual-checkpoint-before-rollback`).
3. **Import & Backups** — streaming `.md` / Google Docs / `.json` import with mandatory read-only preview (`dry-run`), integrity check (`verify`), `.db` / `.zip` export, and restore (`attach --force`).
4. **Benchmark** — isolated personal replay benchmark over `%LOCALAPPDATA%\ai-memory\benchmarks` (or `--benchmarks-dir`), strictly separated from `my_profile` and Git: A/B version comparison (`Baseline → Current`), unified KPI strip (`Composite`, `Pass@Prompt`, `Fact Coverage`, `Signal / Noise`, `Clean TN`) with superscript module deltas (`¹ +expand_node`, `² Solver Answer`), 4 fixed base series + optional Solver series across Version Trend and 1D Sweep charts (`runs/` and `sweeps/`), background `0 LLM` / `+Solver` / checkpoint builds with cooperative cancel, and a case inspector with a visual `Zero-Inject Gate` bar and read-only node drawer directly over SQLite checkpoints.
5. **Settings** — 4 non-overlapping sections (`Solver`/`Archivist` connection with `GET /v1/models` probe, chat window and memory budgets with live `n_ctx` breakdown bar, retrieval & `Zero-Inject Gate` controls, and Sleep / compression / `ACT-R` forgetting controls) with a single Save action that atomically updates `ai-memory.toml` and live `memory.db` (`kv_state`) limits.

### Local Server Security Model

- **Loopback only:** the server binds strictly to `127.0.0.1`, `localhost`, or `::1` — attempting to bind to an external interface (`0.0.0.0`) fails on startup.
- **DNS rebinding & CSRF protection:** strict `Host` allowlist, no CORS, random 256-bit per-process `X-AI-Memory-Token`, `Origin` / `Sec-Fetch-Site` validation on all mutating requests (`POST`/`PUT`/`PATCH`/`DELETE`), and strict `Content-Security-Policy` with no inline scripts or styles.
- **Secret & privacy hygiene:** `api_key` is never returned in plaintext by `GET /api/v1/config`, is not forwarded to a modified `base_url` during probe checks, and is redacted from background job error messages. Local LM Studio is the default; entering an external `https://` endpoint displays an explicit warning that dialogue data will leave the device.
- **Storage & browser isolation:** keep your working profile outside Git repositories and cloud-synced directories (e.g., `%LOCALAPPDATA%\ai-memory\my_profile`, used by `start-ui.cmd` by default); `ai-memory.toml` and `ai-memory.toml.bak` are never included in `.zip` backups (`profile export --bundle`) and are never overwritten by restore (`profile attach --force`). Changing `data_dir` via the Web API is blocked (only via `--data-dir` / `--config` at startup). To isolate from browser extensions, `start-ui.cmd` launches Chrome/Edge with a dedicated profile and `--disable-extensions`.

---

## Quick Start & Benchmark

```bash
# 1. Initialize a new profile
ai-memory init --data-dir ./demo_profile

# 2. Run a single chat turn and offline Sleep
ai-memory chat --config ai-memory.toml --message "Remember: this project uses SQLite WAL." --trace
ai-memory sleep --config ai-memory.toml

# 3. Inspect graph changes and Sleep history
ai-memory diff --data-dir ./demo_profile
ai-memory history --data-dir ./demo_profile

# 4. Run acceptance suite (S01–S15)
ai-memory bench --mode deterministic
ai-memory bench --mode live --base-url http://127.0.0.1:1235/v1 --model qwen/qwen4-35b-a3b --read-timeout 360 --report bench_live.json
```

### Testing

```bash
# Full unit, integration, and acceptance suite (deterministic)
pytest -v
```

---

## License & Third-Party Data

- `ai-memory` source code is licensed under the **MIT License** ([`LICENSE`](LICENSE)).
- The embedded compact lemma frequency table `src/ai_memory/nlp/data/ru_en_zipf.zlib` (~108 KB, used for continuous token Information Content scoring with zero extra runtime dependencies) is derived from `HermitDave/FrequencyWords` (`ru_50k` / `en_50k`, OpenSubtitles 2018) and distributed separately under **CC BY-SA 4.0** — details and the reproducible generator (`scripts/build_ru_en_zipf.py`) are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
