# ai-memory

**Local active graph memory (`L0` / `L1` / `L2`) for local AI agents — with proactive push recall and on-demand pull.**  
Built on Python `3.12+`, embedded SQLite (`WAL`, `FTS5`, `JSON1`), local `git`, and any OpenAI-compatible LLM API (LM Studio by default) — with **zero vector databases**, **zero embedding servers**, and **zero `node_modules`**.

`Python >= 3.12` · `3 runtime deps (pymorphy3, simplemma, httpx)` · `167 pytest · 15/15 bench` · `Local Web UI` · `MIT License`

---

## Core Mechanics

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/core-mechanics-dark.svg">
  <img alt="Core Guards Against Memory Corruption, Drift &amp; Decay: Trust Ring, Layers (L) vs. Detail (N) with Push-First Recall &amp; Star Compression, and Event-Based ACT-R Forgetting" src="docs/assets/core-mechanics-light.svg" width="100%">
</picture>

<details>
<summary><strong>Read detailed breakdown of all 6 core mechanics</strong></summary>

- **Trust Ring (`U > T > A`) & Rejected-Option Locks:** a deterministic validation layer (`Tier2Validator`) checks every offline Sleep mutation against source authority and verbatim `evidence_quote`. Assistant hypotheses (`A`) can never silently overwrite user decisions (`U`) or revive a `rejected_option` — blocked edits are quarantined in `conflicts` for explicit review.
- **Layers (`L`) vs. Detail (`N`) & Star Compression (`N1 → N2`, `N1 → Beacon`):** `L2` is the **lossless** append-only raw event log; offline Sleep distills facts once into canonical `N1` node cards inside `L1` (`L0` pins chosen `L1` nodes permanently at `N1`). Both the compact summary (`N2`) and 1-line anchor (`Beacon`) are built directly from `N1` — never chained `N1 → N2 → Beacon` — eliminating telephone-game drift on re-compression.
- **Proactive Push + 2-Stage On-Demand Pull:** on every turn, weighted FTS5 BM25 (`title`, `triggers`, `summary`, `body`) combined with continuous Information Content (`POS`, built-in RU+EN Zipf frequency table, `L2`-DF, trigger IDF) and the `Zero-Inject Gate` automatically pushes only relevant nodes via a 2-hop Bayesian activation wave (injecting `0` tokens on small talk). When the Solver needs deeper detail, it pulls full `N1` via `expand_node(node_id)` today, with `excavate_l2` *(planned)* adding read-only drill-down straight into raw `L2` originals.
- **Event-Based `ACT-R` Forgetting:** base activation decays by **event ticks**, not calendar days (a two-week break causes `0` decay), with an `O(1)` long-horizon tail approximation for frequently recalled nodes, age immunity before pruning new nodes, a cluster retention floor (preserving up to 15 strongest `U`/`T` nodes per cluster so small projects survive), and **inter-cluster bridge protection**.
- **Two-Channel Deduplication + Distinct Pairs:** combines lexical Jaccard matching with semantic Archivist review, while remembering rejected merge pairs so the Archivist stops re-proposing them.
- **Personal Replay Benchmark (`ai-memory eval`):** measures retrieval and Solver quality on chronological dialogue cuts (`0 LLM` and `+Solver` modes, `Zero-Inject Gate` cleanliness, failure attribution, and 1D parameter sweeps) in an isolated local directory outside Git.

</details>

---

## Why Not Flat `.md` Files, Vector RAG / Passive Pull, or a Naive Graph?

Most local agent memory setups work fine for a week and quietly break after 1–2 months of real dialogues:

| Approach | What Breaks Over Months of Real Use | How `ai-memory` Solves It |
| --- | --- | --- |
| **Flat `.md` memory files** (`MEMORY.md`, Obsidian notes) | Grow linearly until they eat context or force lossy manual editing; no relationships between facts, no protection against the LLM contradicting past decisions, and no selective recall without loading walls of text. | **3-layer lifecycle (`L2 → L1 → L0`):** raw dialogues stay immutable in `L2`; offline **Sleep** distills them into a compact graph (`L1`); only user-pinned rules live permanently in `L0`. |
| **Classic Vector RAG & passive pull tools** (embeddings / MCP search) | Vector RAG injects noisy "similar" chunks on casual chat and breaks prompt KV-cache; passive pull tools rely on the model remembering to call search — which it often forgets. | **Proactive push + on-demand pull:** deterministic `FTS5` + Information Content + `Zero-Inject Gate` pushes relevant nodes automatically (`0` tokens on small talk), preserves KV-cache prefix, needs **0 vector DBs**, and lets the model pull full detail via `expand_node(node_id)`. |
| **Naive Knowledge Graph / GraphRAG** (auto-updating triples) | Assistant hallucinations silently overwrite user decisions; duplicates and stale nodes pile up forever; chained summaries degrade into a "telephone game"; bad consolidations cannot be undone safely. | **Guarded bio-inspired graph:** **Trust Ring (`U > T > A`) + Conflicts Quarantine**, **Star Compression (`N1 → N2`, `N1 → Beacon`)**, **Event-Based `ACT-R` Forgetting** with cluster & bridge protection, and **Git JSONL snapshots + non-destructive `rollback`**. |

---

## Architecture at a Glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img alt="ai-memory Architecture — Clockwise Loop: Online Turn, L1/L0/L2 Layers, and Offline Sleep Pipeline" src="docs/assets/architecture-light.svg" width="100%">
</picture>

- **`L2` (Immutable Event Log):** lossless append-only SQLite `WAL` (`events` + lemmatized `events_fts`) with SQLite triggers blocking payload `UPDATE`/`DELETE`, verbatim `evidence_quote` provenance, and a read-only `<recent_unconsolidated_events>` pre-Sleep fallback bridging fresh turns.
- **`L1` (Active Knowledge Graph):** `nodes`, `node_sources`, `triggers`, `edges`, `distinct_pairs`, `node_activations`, and `conflicts`, exported as canonical JSONL into a local Git repo for structured `diff` and crash-safe non-destructive `rollback`.
- **`L0` (Pinned Core):** user-approved rules and core facts (`l0_status = 'pinned'`), always injected verbatim at level `N1` in the static KV-cache prefix without auto-compression or Sleep overwrite.

---

## Quick Start

**Requirements:** Python `>= 3.12`, local `git` in `PATH`, and an OpenAI-compatible local server (e.g., [LM Studio](https://lmstudio.ai/)).

### 1. Install

```bash
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
```

### 2. Verify (0 LLM calls)

```bash
pytest -v
ai-memory bench --mode deterministic   # acceptance suite S01-S15
```

### 3. Launch the Local Web UI

```bash
# Default loopback UI at http://127.0.0.1:8765/
ai-memory ui --data-dir ./my_profile
```

**Windows one-click launch:**
- Run [`start-ui.cmd`](start-ui.cmd) — stores the working profile outside Git and cloud sync folders in `%LOCALAPPDATA%\ai-memory\my_profile`, gently starts `lms server start` if available, runs `ai-memory ui` minimized, and opens your default browser (Chrome → Edge → fallback) in an isolated app window (`--user-data-dir` + `--disable-extensions`).
- Create a Desktop (and optional `-StartMenu`) shortcut via [`scripts/create-shortcut.ps1`](scripts/create-shortcut.ps1).

<details>
<summary><strong>LM Studio Configuration &amp; Example <code>ai-memory.toml</code></strong></summary>

Create `ai-memory.toml` inside your profile folder (or pass `--config <path>`):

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

**Recommended LM Studio settings for thinking models (`Qwen4-35B-A3B` and similar):**
- **Base URL:** use `http://127.0.0.1:<port>/v1` (avoids Windows IPv6 `localhost` resolution delays).
- **Context Length (`n_ctx`):** `16384+` minimum (`24576+` comfortable for long dialogues and Sleep batches).
- **Thinking / `max_tokens`:** leave `reasoning_effort` unset when budget is managed on the LM Studio server; `max_tokens` defaults to uncapped (`None`) so JSON after `<think>` is not cut off (optional safety cap e.g. `max_tokens = 6144` if *Limit Response Length* is off).
- **Timeout (`read_timeout_sec`):** default is `180` sec; raise to `180–360` sec with partial GPU offload and thinking enabled.
- **Servers without `json_schema` `strict: true`:** switch to `structured_mode = "json_object_fallback"`.

</details>

<details>
<summary><strong>CLI Quick Start (<code>init</code>, <code>chat</code>, <code>sleep</code>, <code>diff</code>, <code>bench</code>)</strong></summary>

```bash
# 1. Initialize a profile
ai-memory init --data-dir ./demo_profile

# 2. Run a single turn and offline Sleep
ai-memory chat --config ai-memory.toml --message "Remember: this project uses SQLite WAL." --trace
ai-memory sleep --config ai-memory.toml

# 3. Inspect L1 graph diff and Sleep history
ai-memory diff --data-dir ./demo_profile
ai-memory history --data-dir ./demo_profile

# 4. Run live acceptance benchmark S01-S15 against LM Studio
ai-memory bench --mode live --base-url http://127.0.0.1:1235/v1 --model qwen/qwen4-35b-a3b --read-timeout 360 --report bench_live.json
```

</details>

---

## Local Web UI (`ai-memory ui`)

Powered by Python's stdlib `ThreadingHTTPServer` and plain ES modules — zero frontend build step, structured `?` help popovers on every technical parameter, and 5 focused tabs:

![Local Web UI — Chat with Live Turn Trace X-Ray (UI Preview, synthetic dialogue)](docs/assets/ui-chat-trace.png)

*UI preview using a synthetic demo dialogue (no real user data) to illustrate live `TurnTrace`, `Zero-Inject Gate`, and on-demand `expand_node` inspection.*

![Local Web UI — Isolated Replay Benchmark with A/B Comparison (UI Preview, synthetic 4-case fixture)](docs/assets/ui-benchmark.png)

*UI preview using a synthetic 4-case fixture for layout visualization only (not live benchmark results). On a private 21-case real-chat replay benchmark (`v0.2.0`), Composite scores are **59.91** for zero-LLM deterministic retrieval (up from 47.86 baseline) and **72.24** with live Solver `expand_node` pull in strict `memory_only` mode (0 chat history), and **79.45** end-to-end in `realistic_post_sleep` mode.*

| Tab | Capabilities |
| --- | --- |
| **Chat** | Session sidebar, live context strip (`Chat window %`, soft `L0`, `Pending Sleep`), projection overrides (`gradient` / `n1_only` / `n2_only` / `beacons_only` / `No memory`), background Sleep with `<progress>` and cooperative stop, and expandable `TurnTrace` inspector. |
| **Review** | Pin/unpin `L0` facts & candidates, search/filter `L1` nodes (active + archive), `NodeDrawer` inspector (Bayesian edge weights, bridge flags, `ACT-R` strength), Trust Ring/merge conflict resolution, Sleep history, structured/raw Git `diff`, and two-step non-destructive `rollback`. |
| **Import & Backups** | Streaming `.md` / Google Docs / `.json` import with mandatory read-only dry-run preview, profile `verify`, `.db` / `.zip` export, and restore (`attach --force`). |
| **Benchmark** | Isolated personal replay benchmark (`%LOCALAPPDATA%\ai-memory\benchmarks` or `--benchmarks-dir`), A/B comparison (`Baseline → Current`), unified KPI strip with module deltas (`¹ +expand_node`, `² Solver Answer`), Version Trend & 1D Parameter Sweep charts, and case inspector with `Zero-Inject Gate` bar. |
| **Settings** | Unified 4-section editor (`Model Connection` with `/v1/models` probe, `Chat Window & Memory Limits` with live `n_ctx` breakdown bar, `Search & Noise Filter`, `Sleep / Compression / ACT-R`) saving atomically to `ai-memory.toml` and live `memory.db` (`kv_state`). |

---

## Security & Privacy Model

- **Loopback only:** binds strictly to `127.0.0.1`, `localhost`, or `::1` (`0.0.0.0` is rejected on startup).
- **CSRF, DNS-rebinding & XSS defense:** strict `Host` allowlist, zero CORS, per-process 256-bit `X-AI-Memory-Token`, `Origin` / `Sec-Fetch-Site` checks on all mutating calls, strict `Content-Security-Policy` (no inline scripts/styles), and zero `innerHTML`.
- **Secret hygiene & local-first defaults:** `api_key` is never echoed by `GET /api/v1/config`, never sent to a modified `base_url` during probe checks, and redacted from job errors; external `https://` endpoints show an explicit warning that dialogue data leaves the device.
- **Storage & extension isolation:** `ai-memory.toml` is excluded from `.zip` backups and never overwritten on restore; changing `data_dir` via the Web API is disabled; `start-ui.cmd` stores profiles in `%LOCALAPPDATA%\ai-memory\` and opens Chrome/Edge with a dedicated `--user-data-dir` and `--disable-extensions`.

---

## Roadmap (Planned)

Features architected as extension points beyond `v0.2.0`:

**Near-Term (Memory Depth & Retrieval)**
- **`excavate_l2` & procedural recall recipes:** sandboxed read-only SQLite REPL (`set_authorizer` + `set_progress_handler`) letting the model drill down into raw lossless `L2` logs when even `N1` isn't granular enough.
- **Richer edge intelligence:** specialized cross-domain edge roles and gradual decay/pruning of weak edges.
- **Pluggable retrieval channels & Stage-2 reranker:** additional `CandidateChannel` adapters (trigram fuzzy / Aho-Corasick, optional `sqlite-vec` semantic channel), optional local cross-encoder reranker (`~0.6B`), and diversity selection (`MMR` / `PPR`).

**Longer-Term (Gateways, Privacy & Research)**
- **Drop-in external gateways:** OpenAI-compatible **Memory Gateway** proxy (attach `ai-memory` to any existing chat client/agent) and a thin **MCP server (`pull`)**.
- **Privacy & zero-Git portability:** local at-rest profile encryption (key stored outside working folders), `PurePythonSnapshotStore` (no `git.exe` dependency), and a multi-profile workspace switcher.
- **Research extensions:** weekly frontier-model graph audits, autonomous exploration loop (*Active Inference*), and experimental offline "weight sleep" (`QLoRA + CI`).

---

## CLI Reference (15 Commands)

Global flags for all subcommands (before or after the subcommand): `--data-dir <dir>` (or `AI_MEMORY_DATA_DIR`), `--config <path.toml|json>`, `--json`.

<details>
<summary><strong>Expand full table of all 15 <code>ai-memory</code> commands</strong></summary>

| Command | Purpose & Key Flags |
| --- | --- |
| `ui` | Local Web UI (`--host 127.0.0.1`, `--port 8765`, `--no-browser`, `--config`, `--data-dir`, `--benchmarks-dir`). |
| `init` | Idempotent profile initialization (`memory.db`, `profile.json`, `snapshots/`). |
| `chat` | Interactive REPL (`/sleep`, `/trace`, `/status`, `/exit`) or single turn (`--message`, `--session`, `--trace`, `--no-memory`, `--projection`). |
| `sleep` | Offline Sleep (`--max-batches N`, `--force-forgetting` / `--maintenance`, `--recompress compact_k3\|default_k3\|detailed_k3`, `--dry-run`). |
| `diff` | Structured `L1` diff (`[from_ref] [to_ref\|WORKING] [--raw]`). |
| `history` | `sleep_runs` history with local Git commit availability checks (`--limit N`). |
| `rollback` | Non-destructive `L1` rollback with lazy `manual-checkpoint-before-rollback` (`<ref> [--no-requeue] [--yes]`). |
| `import` | Idempotent import of `.md` / Google Docs / `simple_json` / `chatgpt_json` (`<file> [--format auto\|md\|simple_json\|chatgpt_json] [--dry-run] [--no-sleep] [--seq-mode turns\|session] [--speaker-map NAME=ROLE]`). |
| `l0` | Manage pinned `L0` facts: `list`, `candidates`, `pin <id> [--reason]`, `unpin <id> [--dismiss]`, `dismiss <id>`. |
| `conflicts` | Review Trust Ring & merge conflicts: `list [--status open\|resolved\|dismissed\|all]`, `show <id>`, `resolve <id> [--note]`, `dismiss <id> [--note]`. |
| `node` | Inspect and manage a node: `show <id>`, `restore <id>`, `protect <id> --on\|--off`. |
| `config` | Live runtime settings in `kv_state`: `show`, `set <key> <value>` (`max_history_tokens`, `max_l0_tokens`, `total_dynamic_token_budget`, `max_pending_fallback_tokens`, `projection_mode`, `compression_profile`). |
| `profile` | Profile portability: `export <dest> [--overwrite] [--bundle]`, `attach <src> --data-dir <dir> [--force]`, `verify`. |
| `bench` | Acceptance scenarios `S01–S15`: `--mode deterministic\|live`, `--scenario S01,S15`, `--report <file.json>`, plus `--base-url`, `--model`, `--read-timeout`, `--structured-mode`. |
| `eval` | Isolated local replay benchmark (`list`, `cut`, `build-checkpoints`, `run`, `compare`; `--benchmarks-dir`, `--profile realistic_post_sleep\|memory_only\|blind_spot_pending\|all`, `--mode retrieval_only\|retrieval_and_solver`, `--checkpoint-fp`). |

</details>

---

## Documentation & Specifications

| Document | Scope |
| --- | --- |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) *(in Russian)* | Full v1.0 specification: `L0`/`L1`/`L2` DDL, Trust Ring, online turn, offline Sleep Phases 0–4, event-based ACT-R forgetting. |
| [`docs/ROADMAP_MVP.md`](docs/ROADMAP_MVP.md) *(in Russian)* | Completed 6-stage MVP implementation plan (`v0.1.0`). |
| [`docs/ui-roadmap.md`](docs/ui-roadmap.md) *(in Russian)* | Completed local Web UI plan (`U1–U4`), `/api/v1/...` contracts, and security checklist. |
| [`docs/EVAL_BENCHMARK.md`](docs/EVAL_BENCHMARK.md) *(in Russian)* | Local replay benchmark design, case taxonomy, and failure attribution. |
| [`docs/PROJECT_MAP.md`](docs/PROJECT_MAP.md) *(in Russian)* | Compact module-by-module map of the codebase. |

---

## License & Third-Party Data

- **`ai-memory` source code:** **MIT License** ([`LICENSE`](LICENSE)).
- **Embedded frequency table (`src/ai_memory/nlp/data/ru_en_zipf.zlib`, ~108.5 KB):** derived from `HermitDave/FrequencyWords` (`ru_50k` / `en_50k`, OpenSubtitles 2018) and distributed separately under **CC BY-SA 4.0** — attribution and reproducible builder ([`scripts/build_ru_en_zipf.py`](scripts/build_ru_en_zipf.py)) are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
