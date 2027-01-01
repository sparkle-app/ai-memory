/**
 * Universal structured help & preview popover engine (WCAG 1.4.13 compliant).
 * - Singleton #help-popover (popover="manual") reparented into topmost open modal <dialog>
 *   so showModal() never renders help tips inert.
 * - Supports hover (160ms delay, 0ms while switching), keyboard focus-visible, and click/tap pin.
 * - Strictly DOM API + SVG createElementNS (zero innerHTML, zero inline style attributes).
 */

const SVG_NS = "http://www.w3.org/2000/svg";
const OPEN_DELAY_MS = 160;
const CLOSE_DELAY_MS = 140;

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) {
      el.setAttribute(k, String(v));
    }
  }
  return el;
}

/**
 * Structured knowledge base for all core terms, metrics, controls, and settings across all 5 tabs.
 * Each topic follows the 3-part pattern: what / how / action (+ optional badge & svgVisual).
 */
export const HELP_TOPICS = {
  // --- Core memory layers & concepts ---
  l0: {
    title: "L0 Layer (Pinned Memory)",
    badge: "L0",
    what: "Core rules and facts that are always passed to the model on every dialogue turn in full (level N1).",
    how: "Injected into the static system prefix, preserving Prefix/KV-cache in LM Studio. The soft threshold (default 800 tokens) only warns — truncating L0 is never allowed.",
    action: "Pin only stable rules and key personal facts here so every request stays lean.",
  },
  l1: {
    title: "L1 Memory Graph",
    badge: "L1",
    what: "Structured knowledge graph of fact/decision cards (nodes), relationships between them (edges), and search triggers.",
    how: "Populated and updated during Sleep from the L2 message archive. Each card has 3 compression levels: N1, N2, and Beacon.",
    action: "Inspect nodes, edges, and conflicts in the Review tab, and measure retrieval quality in Benchmark.",
  },
  l2: {
    title: "L2 Event Log",
    badge: "L2",
    what: "Immutable history of all chat messages and imported dialogues (append-only in SQLite).",
    how: "Stores verbatim quotes referenced by L1 graph nodes. New messages wait for Sleep in pending status.",
    action: "Even if an L1 node is compressed or archived, original quotes in L2 stay intact and guard against truth drift.",
  },
  n1: {
    title: "Level N1 (Full Card)",
    badge: "N1",
    what: "Complete detailed description of an L1 graph node with all specifics, numbers, and rationale.",
    how: "In gradient projection mode, the most relevant nodes enter the prompt verbatim at level N1.",
    action: "When a fact lands in N1, the model sees it directly without extra tool calls.",
    svgVisual: "projection_tiers",
  },
  n2: {
    title: "Level N2 (Compact Summary)",
    badge: "N2",
    what: "Compressed summary of an L1 graph node (1–2 short sentences, ~25–65 tokens).",
    how: "Used for mid-relevance nodes in gradient mode to save context while preserving core meaning.",
    action: "If details in N2 are insufficient, the model can fetch the full N1 text via expand_node.",
    svgVisual: "projection_tiers",
  },
  beacons: {
    title: "Beacons",
    badge: "Beacons",
    what: "Ultra-short node label (3–6 words) giving the model a cue that a topic exists in memory.",
    how: "Uses minimal tokens in the dynamic tail of the prompt. When details are needed, the model fetches the full card via expand_node.",
    action: "A good Beacon includes the topic's key term so the model knows when to call expand_node.",
    svgVisual: "projection_tiers",
  },
  expand_node: {
    title: "expand_node Tool",
    badge: "expand_node",
    what: "Tool that lets the model (Solver) request the full N1 text and links of a specific L1 graph node.",
    how: "Called by the model during its response when only a Beacon, compact N2 summary, or neighbor reference reached the prompt. Boosts node ACT-R strength and edge transition count.",
    action: "In Benchmark, the real contribution of expand_node calls is shown with superscript ¹ on the KPI strip.",
  },
  zero_inject_gate: {
    title: "Zero-Inject Gate",
    badge: "Zero-Inject Gate",
    what: "Entry noise filter that decides whether to inject an L1 memory block into the current request at all.",
    how: "Computes a normalized Gate score (0…1) from the top FTS5 candidate (combining POS weights, Zipf frequency, and triggers). Below threshold τ (tau_gate), nothing is injected (0 tokens).",
    action: "Raise tau_gate if casual messages pull irrelevant context; lower it if rare phrasings miss relevant facts.",
    svgVisual: "gate_threshold",
  },
  actr: {
    title: "Memory Strength (ACT-R)",
    badge: "ACT-R",
    what: "Event-based cognitive forgetting model: frequently used facts stay strong while unused ones gradually cool down.",
    how: "Driven by turn count (event_seq), not calendar time — a month-long break does not erase memory. If base strength B_i drops below B_evict and the node is unprotected, Sleep archives it.",
    action: "Protect critical nodes manually in Node Details; cross-cluster bridges and L0 are protected automatically.",
    svgVisual: "actr_decay",
  },
  trust_ring: {
    title: "Trust Ring (U / T / A)",
    badge: "U / T / A",
    what: "Three-tier source hierarchy that prevents assistant hypotheses from silently overwriting user facts.",
    how: "U (User) — highest priority, cannot be overwritten by model inference; T (Tool/file) — medium; A (Assistant hypothesis) — lowest, decays faster.",
    action: "When the model tries to alter a tier U fact, the system creates a conflict in the Review tab instead of silently overwriting it.",
  },
  sleep_memory: {
    title: "Sleep",
    badge: "Sleep",
    what: "Background processing of accumulated L2 messages: fact and edge extraction, deduplication, compression (N1/N2/Beacon), and ACT-R forgetting.",
    how: "Runs in batches through the Archivist model with Tier-2 invariant validation. Each successful Sleep creates a new L1 graph version (Git snapshot) supporting non-destructive rollback.",
    action: "Run after long sessions or imports so new facts enter the L1 graph.",
  },
  git_snapshot: {
    title: "L1 Graph Version (Git Snapshot)",
    badge: "Git L1",
    what: "Canonical text snapshot of the L1 graph (7 JSONL files) stored in the local Git repository snapshots/.",
    how: "Created automatically before and after each Sleep run and prior to rollback. Lets you inspect exact diffs and roll back the graph to any step without deleting L2 history.",
    action: "Use Review → History & Rollbacks to view diffs and safely restore earlier versions.",
  },

  // --- Projection modes (untranslated core identifiers!) ---
  projection_mode: {
    title: "L1 Projection Mode",
    badge: "Projection",
    what: "Controls how recalled L1 graph nodes are packed into the current prompt (gradient, n1_only, n2_only, beacons_only).",
    how: "Determines how the token budget is split among full N1 cards, N2 summaries, and short Beacons.",
    action: "Use gradient for daily use — it automatically gives N1 to top matches and compresses the tail.",
    svgVisual: "projection_tiers",
  },
  mode_gradient: {
    title: "gradient Mode (Default)",
    badge: "gradient",
    what: "Adaptive detail gradient: top nodes use full N1 text, mid-ranked nodes use N2 summaries, and tail nodes use Beacons.",
    how: "Automatically packs the activation wave into the L1 token budget while preserving breadth of coverage.",
    action: "Recommended mode for most workloads and local models.",
    svgVisual: "projection_tiers",
  },
  mode_n1_only: {
    title: "n1_only Mode",
    badge: "n1_only",
    what: "Injects only full N1 cards, with no N2 summaries or Beacons.",
    how: "Maximum detail for top nodes, but fewer cards fit inside the same token budget.",
    action: "Useful for diagnosing compression loss or with models that rarely call expand_node.",
  },
  mode_n2_only: {
    title: "n2_only Mode",
    badge: "n2_only",
    what: "Injects all recalled nodes as compact N2 summaries.",
    how: "Saves context and fits more topics, while finer details remain accessible via expand_node.",
    action: "Good fit under a tight context window (n_ctx).",
  },
  mode_beacons_only: {
    title: "beacons_only Mode",
    badge: "beacons_only",
    what: "Injects only ultra-short Beacons (3–6 words) — minimal tokens in the prompt.",
    how: "Designed for active Solver use of expand_node to selectively open needed nodes.",
    action: "Best for experiments or models with strong tool-calling.",
  },

  // --- Benchmark KPIs, controls, table & charts ---
  composite: {
    title: "Composite (0–100)",
    badge: "Composite",
    what: "Overall memory quality score from 0 to 100 combining delivery accuracy, fact coverage, signal purity, and clean refusals.",
    how: "Post-Sleep / Memory Only: 45% Delivery (N1=1.0, N2=0.85/0.55, Beacon=0.60) + 25% Fact Coverage + 15% Signal / Noise + 15% Clean TN. Pre-Sleep: 55% Pass + 25% Facts + 20% Clean TN.",
    action: "Primary headline metric when comparing versions. In +Solver runs, superscripts ¹ and ² show gains from expand_node and the final model answer.",
    svgVisual: "composite_weights",
  },
  pass_prompt: {
    title: "Pass@Prompt",
    badge: "Pass@Prompt",
    what: "Share of recall cases where the target fact reached the prompt directly (in L0, N1, or full N2) before any expand_node call.",
    how: "Scored deterministically via source provenance match and required fact keys (≥ 50–75%).",
    action: "Superscript ¹ shows the lift after real expand_node calls (total shown on hover), and ² shows final Solver answer pass rate.",
  },
  pass_expand: {
    title: "Pass@Expand",
    badge: "Pass@Expand",
    what: "Potential fact reachability: delivered directly OR via a Beacon with a clear cue for expand_node.",
    how: "Shows the upper bound of what the model can recover from the current L1 projection.",
    action: "If Pass@Expand is much higher than Pass@Prompt, the fact was found in L1 but demoted to a Beacon due to budget or rank.",
  },
  fact_coverage: {
    title: "Fact Coverage",
    badge: "Fact Coverage",
    what: "Average share of required semantic facts per case found in the delivered memory context.",
    how: "Each case defines synonym groups (e.g., \"sqlite / wal\"). Scored as the matched share of groups from 0% to 100%.",
    action: "In +Solver runs, superscript ¹ shows coverage after expand_node, and ² shows how many facts appeared in the model's final answer.",
  },
  signal_noise: {
    title: "Signal / Noise (Context Purity)",
    badge: "SNR",
    what: "Share of injected memory tokens belonging to the target fact rather than surrounding background cards.",
    how: "Computed as (target node tokens / total L1 projection tokens). 100% means zero extra tokens; 25% means three quarters of the injection was background context.",
    action: "Low Signal / Noise often pulls Composite down even with high Pass@Prompt. Improve it via tail_cutoff_ratio and the filler filter.",
  },
  clean_refusals: {
    title: "Clean Refusals (Clean TN)",
    badge: "Clean TN",
    what: "Share of absent control cases (questions not in memory and small talk) where the retriever injected exactly 0 memory tokens.",
    how: "The base retriever layer counts only strict Zero-Inject (0 tokens). In +Solver runs, superscript ² also credits cases where the model spotted a false injection and honestly refused.",
    action: "Watch alongside Pass@Prompt: an overly strict gate hits 100% here but hurts recall.",
  },
  dataset_version: {
    title: "Benchmark Dataset Version",
    badge: "Dataset",
    what: "Pinned revision of the benchmark case list and reference facts (dataset.json).",
    how: "Every run stores the SHA-256 of the dataset and source files so A/B comparisons stay apples-to-apples.",
    action: "Comparing runs from different dataset versions displays a warning banner.",
  },
  dirty_repo: {
    title: "Uncommitted Repository Changes",
    badge: "git dirty",
    what: "One of the compared runs was captured while uncommitted edits existed in the workspace (marked with * on the commit hash).",
    how: "The run itself is valid, but its exact code state is not pinned to a Git commit.",
    action: "For a reproducible baseline, commit your changes to dev before capturing a clean run.",
  },
  profile_post_sleep: {
    title: "Post-Sleep Profile (realistic_post_sleep)",
    badge: "Post-Sleep",
    what: "Realistic post-Sleep scenario: the model has both the recent chat history window and the L1 graph.",
    how: "Cases split into recall-long (outside history window — tests L1) and recall-short (still in history — kept separate so it does not inflate L1 score).",
    action: "Primary profile for measuring real-world behavior in long conversations.",
  },
  profile_memory_only: {
    title: "Memory Only Profile (memory_only)",
    badge: "Memory Only",
    what: "Strict L1/L0 memory stress test with chat history completely disabled (0 history tokens).",
    how: "All recall cases become recall-long and must be solved solely through L0/L1 and expand_node.",
    action: "Ideal for pure L1 graph evaluation and local models with smaller n_ctx (no history overflow risk).",
  },
  profile_blind_spot: {
    title: "Pre-Sleep Profile (blind_spot_pending)",
    badge: "Pre-Sleep",
    what: "Tests the pre-Sleep blind-spot fallback: messages have not been processed by Sleep yet (L1 empty), so search runs over raw events_fts.",
    how: "Uses a read-only slice strictly before the query turn (rowid < cut_event_id), preventing future leakage.",
    action: "Shows how reliably the system catches fresh facts before Sleep runs.",
  },
  profile_disabled: {
    title: "Profile Not Included in This Run",
    badge: "Unavailable",
    what: "The selected Current run did not execute this evaluation profile, so switching to it is disabled.",
    how: "The UI never silently swaps your selected run behind your back, ensuring you always inspect exact data from the chosen run.",
    action: "Pick another run in Current or start a new run with this profile enabled.",
  },
  gate_score: {
    title: "Zero-Inject Gate score (0.00 … 1.00 Scale)",
    badge: "Gate score",
    what: "Normalized retriever confidence in the best query candidate: from 0.00 (no match) to 1.00 (strong match).",
    how: "If Gate score ≥ threshold τ (tau_gate), the gate opens and launches the L1 graph activation wave. Candidates above seed_min become wave seeds.",
    action: "Check headroom against τ: strong margin above τ on recall and scores below τ on absent indicate a healthy filter boundary.",
    svgVisual: "gate_threshold",
  },
  required_facts_block: {
    title: "Required Facts (Fact-Key Match)",
    badge: "Facts",
    what: "Checklist of key semantic elements that must reach the model to answer accurately.",
    how: "Each line is a group of accepted synonyms separated by \"/\". A group passes when at least one term/phrase matches (with lemmatization).",
    action: "In +Solver runs, each fact shows its path: directly in prompt, revealed via expand_node, present in answer, or missed.",
  },
  evidence_quotes_block: {
    title: "Reference Quotes from Original Dialogue",
    badge: "L2 Quotes",
    what: "Excerpts from the original L2 messages where the fact was first stated.",
    how: "Used for Provenance Match: the scorer verifies whether the recalled L1 node links back to these source events.",
    action: "Lets you quickly verify by eye what the model was expected to recall for this case.",
  },
  sweep_param: {
    title: "1D Parameter Sensitivity Curve",
    badge: "1D Sweep",
    what: "Retriever sweep across a grid of values for one parameter while holding all others fixed (0 LLM calls).",
    how: "Reveals a wide stability plateau instead of overfitting a single fragile peak. All 4 base lines (Composite, Pass@Prompt, Clean TN, Signal / Noise) remain fixed.",
    action: "Pick a working value in the middle of a broad plateau with positive margin rather than on a sharp cliff.",
  },
  sweep_margin: {
    title: "Separation Margin",
    badge: "Margin",
    what: "Gap between the weakest recall case and the highest false absent case (excluding hard_negative) on the Gate score scale.",
    how: "margin = min(Gate score on recall) − max(Gate score on absent). Positive values mean recall and noise are cleanly separable by τ.",
    action: "Higher margin across a plateau means better robustness to unseen queries.",
  },
  run_label_note: {
    title: "Run Label & Note",
    badge: "Optional",
    what: "Optional annotations to make runs easy to find and compare in the run selector and trend chart.",
    how: "If Run label is left empty, it defaults to the Git version/commit (e.g., v0.2.0-dev). Note is stored inside the JSON report.",
    action: "Use short meaningful experiment labels (e.g., tau-045 or solver-qwen4).",
  },
  external_cases: {
    title: "External Cases (external)",
    badge: "external",
    what: "Control questions about documents that were never present in the imported chats (e.g., an external file outside the corpus).",
    how: "Verify that memory does not hallucinate facts from missing sources. Running them requires checkpoints built with external cases enabled.",
    action: "Disabled automatically if the selected checkpoint was built without external cases.",
  },
  col_case: {
    title: "Benchmark Case",
    what: "A checkpointed moment from a real conversation cut strictly before the model's reply (turn T₀).",
    how: "Hover for a quick preview of the prompt and outcome; click the row to open the full Case Inspector.",
    action: "Review failing rows first using the \"Failures only\" filter.",
  },
  col_bucket: {
    title: "Case Bucket",
    what: "Evaluation group: recall-long (long-term L1 memory), recall-short (recent window), recall-bs (pre-Sleep), absent (not in DB / small talk / lexical collision).",
    how: "Prevents recent chat history from masking L1 misses and prevents casual chitchat from skewing hard lexical collisions.",
    action: "Filter by bucket above the table for focused analysis.",
  },
  col_depth: {
    title: "Depth to Fact (Tokens)",
    what: "How many dialogue tokens elapsed between the original mention of the fact and query turn T₀.",
    how: "When depth exceeds max_history_tokens, the fact has scrolled out of chat history and can only be recovered via L1/L0 memory.",
    action: "Hidden in Memory Only profile since chat history is always disabled (0 tok).",
  },
  col_outcome: {
    title: "Outcome / Miss Reason",
    what: "Exact deterministic diagnosis: where the fact landed (HIT L0 / N1 / N2 / Beacon) or which stage lost it (MISS_* / FP_*).",
    how: "Gap-free classification separating unextracted Sleep facts, FTS/gate cutoffs, weak activation waves, budget drops, and N2 compression loss.",
    action: "In +Solver mode, real expand_node calls and a \"rescued\" tag appear when the tool recovered a missed fact.",
  },
  col_facts: {
    title: "Required Fact Coverage (%)",
    what: "Percentage of the case's required facts found in the delivered memory context.",
    how: "In +Solver mode, the percentage of facts in the model's answer (or honest refusal on absent) is displayed below the base retriever score.",
    action: "Cross-check with outcome: HIT N2 at 50% facts points to details dropped during N2 summarization.",
  },
  col_tokens: {
    title: "Injected Memory Tokens",
    what: "Total size of the L1 memory block (and/or pre-Sleep buffer) inserted into the prompt for this case.",
    how: "For absent cases, ideal is exactly 0 tokens (Clean Refusal). For recall cases, look for compact size with high Signal / Noise.",
    action: "Large token counts on absent cases indicate a false gate trigger.",
  },
  col_delta: {
    title: "Comparison vs Base (Δ vs Base)",
    what: "Outcome change for this case in the Current run compared to the selected Base run.",
    how: "Compares outcome rank (e.g., MISS → HIT N1 = \"↑ Impr.\", HIT N1 → MISS = \"↓ Regr.\").",
    action: "Use the \"Regressions\" and \"Improvements\" filters after every code or parameter change.",
  },

  // --- NodeDrawer edges & technical fields ---
  edge_weights: {
    title: "Graph Edge Strength & Bayesian Weight",
    badge: "L1 Edges",
    what: "Numeric link strength (0…1) controlling how much signal flows to a neighbor during the activation wave.",
    how: "Starts from base prior_weight and updates smoothly via a Bayesian formula as co-activations and expand_node transitions grow. Reverse asymmetric edges are attenuated by a factor.",
    action: "Strong edges pull related context 1–2 hops away; weak edges fall below the wave threshold.",
  },
  bridge_node: {
    title: "Cross-Cluster Bridge",
    badge: "Bridge",
    what: "A node whose active edges connect 2 or more distinct topical clusters in the L1 graph.",
    how: "During ACT-R forgetting, tier U/T bridges get absolute eviction protection, while tier A hypotheses receive a decay slowdown bonus (−d_a_bridge_bonus).",
    action: "Bridges preserve graph connectivity and surface non-obvious cross-domain connections.",
  },
  node_activations: {
    title: "Node Activation Count",
    what: "How many times the node proved useful: expanded via expand_node, used in an answer, pinned to L0, or restored manually.",
    how: "Each activation adds a fresh impulse to the ACT-R strength formula, reinforcing long-term retention.",
    action: "Frequently activated nodes stay fresher longer and may be suggested as L0 candidates.",
  },
  node_actr_freshness: {
    title: "ACT-R Strength (B_i) & B_evict Threshold",
    badge: "ACT-R",
    what: "Current base-level activation B_i: higher values (closer to 0 or positive) mean a stronger, fresher memory.",
    how: "Compared against eviction threshold B_evict (default −2.2). Unprotected nodes below B_evict (after initial age immunity expires) are archived during Sleep.",
    action: "The gauge shows remaining strength headroom above the archival threshold.",
    svgVisual: "actr_decay",
  },
  node_sleep_cycles: {
    title: "Sleep Cycles Survived",
    what: "Number of completed Sleep runs this node has existed in the active L1 graph.",
    how: "Newly created nodes with 0 survived cycles have immunity and cannot be forgotten during the same Sleep that created them.",
    action: "Indicates how established the node is in the memory graph.",
  },
  node_cluster: {
    title: "Topic Cluster (cluster_id)",
    what: "Logical topic group (e.g., \"work\", \"storage\", \"health\") assigned by Archivist.",
    how: "Within every non-empty cluster, cluster_retention_floor (default 15) protects the 15 strongest U/T nodes from archival.",
    action: "Preserves the core backbone of each important area of work or life.",
  },
  node_compression_profile: {
    title: "Node Compression Profile",
    what: "Preset (compact_k3 / default_k3 / detailed_k3) used to generate N1, N2, and Beacon for this node.",
    how: "Sets target token lengths for full cards and summaries during Sleep.",
    action: "When switching presets in Settings, you can recompress existing nodes during the next Sleep.",
  },
  node_created_seq: {
    title: "Created at Turn (event_seq)",
    what: "Logical dialogue turn sequence number when this node's source event was recorded.",
    how: "Used by the event-driven ACT-R clock instead of wall-clock time so idle breaks do not erode memory.",
    action: "Difference from the current event_seq gives the node's age in turns.",
  },
  node_last_seq: {
    title: "Last Activated (event_seq)",
    what: "Turn sequence number when this node was last touched (activated, expanded, or created).",
    how: "Fewer turns since last access means higher ACT-R strength and stronger retrieval boost.",
    action: "Shows how recently the node participated in conversation.",
  },

  // --- Chat, Review, Import & Settings topics (used in Step 4.3 too) ---
  chat_history_pct: {
    title: "Chat History Window (%)",
    badge: "History",
    what: "How full the sliding window of recent messages in the active conversation is (in tokens out of max_history_tokens).",
    how: "Keeps requests within the model's context window (n_ctx) while preserving KV-cache. At 100%, the oldest turns smoothly leave the direct chat window — while staying permanently in L2.",
    action: "Near 80–100%, run Sleep to extract important facts from older chat turns into the L1 graph.",
    svgVisual: "context_budget",
  },
  chat_l0_budget: {
    title: "L0 Layer Usage (Tokens)",
    badge: "L0",
    what: "Total tokens used by all L0 pinned cards relative to the soft guideline max_l0_tokens.",
    how: "L0 is always injected verbatim at level N1 and is never truncated automatically.",
    action: "If highlighted amber (soft threshold exceeded), unpin outdated cards in the Review tab.",
  },
  chat_pending_queue: {
    title: "Pending Sleep Queue (Messages)",
    badge: "Pending L2",
    what: "Number of new or imported L2 messages not yet processed into the L1 graph.",
    how: "While awaiting Sleep, the Pre-Sleep events_fts fallback covers them, but structured cards, edges, and triggers appear only after Sleep.",
    action: "Click Sleep in the header bar once a meaningful batch of new messages accumulates.",
  },
  speaker_map: {
    title: "Role Mapping (speaker_map)",
    badge: "speaker_map",
    what: "Optional hint telling the importer which speaker labels in the file belong to user vs assistant.",
    how: "Standard headers (User / Assistant / Gemini / ChatGPT / localized labels) are detected automatically.",
    action: "Leave blank for standard exports; fill in as \"Name: user\" / \"Bot: assistant\" only if roles look wrong in Preview.",
  },
  import_run_sleep: {
    title: "Process Import into L1 Immediately",
    badge: "Sleep",
    what: "Automatically launches background Sleep right after saving imported messages to L2.",
    how: "Archivist extracts facts, decisions, triggers, and links from the uploaded dialogue into the L1 graph.",
    action: "Enable if your local LLM server (LM Studio) is running; otherwise uncheck and run Sleep later.",
  },
  seq_mode_import: {
    title: "Import Timeline Scale (event_seq)",
    badge: "ACT-R",
    what: "Controls how imported messages advance the ACT-R event clock (turns or session).",
    how: "turns gives each turn its own tick (preserves internal file chronology). session assigns one tick to the whole file (avoids aging existing nodes when loading a large archive).",
    action: "Choose session when importing large archives into an existing graph; choose turns for initial population.",
  },
  export_formats: {
    title: "Backup Formats (.db / .zip)",
    badge: "Backup",
    what: "Two safe profile export formats that never include LLM credentials or config secrets.",
    how: ".db is a clean SQLite snapshot (VACUUM INTO) without Git version history. .zip is a full portable bundle including snapshots/.git. ai-memory.toml is never included.",
    action: "Use Full .zip when moving between machines or preserving L1 rollback history.",
  },
  llm_base_url: {
    title: "OpenAI-Compatible API Base URL",
    badge: "Endpoint",
    what: "URL of your local (LM Studio / llama.cpp / Ollama) or external HTTPS model server.",
    how: "Plain http:// is permitted only for localhost / 127.0.0.1. External servers require https:// without embedded credentials in the URL.",
    action: "On Windows, prefer http://127.0.0.1:<port>/v1 over localhost to avoid IPv6 lookup delays.",
  },
  llm_solver: {
    title: "Solver Model (Online Chat)",
    badge: "Solver",
    what: "Model that chats with you, reads injected L0/L1 memory, and calls expand_node when more detail is needed.",
    how: "Uses an OpenAI-compatible API (local LM Studio by default, keeping all data on-device).",
    action: "Make sure its context length (n_ctx in LM Studio) exceeds L0 + history window + L1 budget + service overhead + reply headroom.",
  },
  llm_archivist: {
    title: "Archivist Model (Sleep)",
    badge: "Archivist",
    what: "Model used for background Sleep: extracts facts, resolves duplicates, and compresses cards into N1/N2/Beacons.",
    how: "Uses strict structured JSON output (json_schema) at temperature 0.0 with automatic retries on validation errors.",
    action: "May be the same model as Solver; set read timeout to 360–600s for local models.",
  },
  llm_structured_mode: {
    title: "Strict JSON Mode (structured_mode)",
    badge: "JSON Schema",
    what: "Controls how valid JSON is enforced from Archivist during Sleep.",
    how: "json_schema (recommended for LM Studio / llama.cpp) constrains output via schema grammar. json_object_fallback is for servers without response_format.json_schema support.",
    action: "Keep json_schema whenever the server supports it (verified on LM Studio).",
  },
  llm_reasoning_effort: {
    title: "Reasoning Effort",
    badge: "Reasoning",
    what: "Optional parameter for models with configurable thinking budgets.",
    how: "When set to Server default, the parameter is omitted so LM Studio's server-side Reasoning Budget takes precedence.",
    action: "Keep Server default when managing Reasoning Budget inside LM Studio.",
  },
  context_window_total: {
    title: "Total Request Context Size (n_ctx)",
    badge: "n_ctx",
    what: "Actual Context Length needed in LM Studio so a full chat window never triggers exceed_context_size_error.",
    how: "Beyond your 4 budgets (L0 + History + L1 + Pre-Sleep), every request also includes: system prompt & expand_node tool schema (~600 tok), current turn & possible expand_node calls (~1,800 tok), ChatML framing & BPE tokenizer variance (~6%), plus room for the reply and <think> (Solver Max Tokens or ~4,000 tok estimate).",
    action: "Set Context Length in LM Studio at or above this figure (or lower Chat History Window to fit available VRAM).",
    svgVisual: "context_budget",
  },
  rt_max_history: {
    title: "Chat History Window (max_history_tokens)",
    badge: "Tokens",
    what: "Maximum tokens of recent dialogue in the current session passed directly to the model.",
    how: "Works alongside L0 and the dynamic L1 budget. Older turns beyond this window are recalled via the L1 graph.",
    action: "Keep comfortably below your server's n_ctx (e.g., 16,000–24,000 for n_ctx = 40,960).",
    svgVisual: "context_budget",
  },
  rt_max_l0: {
    title: "Soft L0 Threshold (max_l0_tokens)",
    badge: "L0",
    what: "Recommended ceiling in tokens for all pinned L0 cards combined.",
    how: "Exceeding it displays a warning in the UI, but never truncates pinned L0 rules.",
    action: "Default 800 tokens — enough for 4–8 dense profile rules and core facts.",
    svgVisual: "context_budget",
  },
  rt_dynamic_budget: {
    title: "L1 Memory Budget (total_dynamic_token_budget)",
    badge: "L1",
    what: "Maximum tokens the <recalled_memory> block (N1 + N2 + Beacons) may occupy per turn.",
    how: "When recalled cards exceed this budget, gradient mode smoothly demotes lower-ranked nodes from N1 to N2 and Beacons. 0 disables L1 injection.",
    action: "Typical range: 1,500–3,500 tokens (default 1,800).",
    svgVisual: "context_budget",
  },
  rt_pending_budget: {
    title: "Pre-Sleep Buffer (max_pending_fallback_tokens)",
    badge: "Pre-Sleep",
    what: "Token cap for the blind-spot fallback — excerpts from L2 messages not yet processed by Sleep.",
    how: "Activates only for messages that have scrolled out of the history window while still pending Sleep.",
    action: "Typically 600–1,000 tokens (0 disables pre-Sleep fallback).",
    svgVisual: "context_budget",
  },
  ret_tau_gate: {
    title: "Gate Threshold tau_gate (τ)",
    badge: "tau_gate",
    what: "Minimum Gate score (0…1) required for the retriever to open L1 memory injection.",
    how: "Queries below τ receive exactly 0 memory tokens (Zero-Inject), shielding casual turns from noise.",
    action: "Default 0.45. Raise to reduce false injections; lower if rare phrasings are missed.",
    svgVisual: "gate_threshold",
  },
  ret_k_sat: {
    title: "BM25 Saturation (k_sat)",
    badge: "k_sat",
    what: "Scaling constant mapping raw SQLite FTS5 BM25 rank to 0…1: score = bm25 / (bm25 + k_sat).",
    how: "Calibrated for 5 weighted columns (title, triggers, summary, body) so Gate score keeps a healthy dynamic range.",
    action: "Default 6.0. Larger k_sat makes scoring stricter (lowers weak match scores).",
  },
  ret_tail_cutoff: {
    title: "Wave Tail Cutoff (tail_cutoff_ratio)",
    badge: "tail_cutoff",
    what: "Relative threshold pruning weak tail nodes compared to the top-ranked recalled node.",
    how: "Nodes far weaker than the leader are dropped instead of cluttering the prompt, improving Signal / Noise.",
    action: "Default 0.60. Higher values make injected context tighter and cleaner.",
  },
  ret_tau_pending: {
    title: "Pre-Sleep Threshold (tau_pending)",
    badge: "tau_pending",
    what: "Minimum events_fts match score required to inject unprocessed L2 messages before Sleep.",
    how: "Works like tau_gate, but specifically for raw pending L2 excerpts.",
    action: "Default 0.48 — slightly stricter than L1 so raw turns rarely inject noise.",
  },
  ret_max_seeds: {
    title: "Max Wave Seeds (max_seeds)",
    badge: "max_seeds",
    what: "Maximum top candidate nodes that launch the 2-hop activation wave across L1 graph edges.",
    how: "Signal propagates outward from these seeds using Bayesian edge weights and hub damping.",
    action: "Default 5. More seeds widen associations at the cost of lower Signal / Noise.",
  },
  ret_filler_zipf: {
    title: "Zipf Filler Threshold (fts_filler_zipf_threshold)",
    badge: "Zipf",
    what: "General-language frequency cutoff (RU+EN) excluding high-frequency filler words from FTS5 MATCH when rarer content words exist.",
    how: "Backed by an embedded lemma frequency dictionary (Zipf scale 0…8). Ultra-common verbs like \"can / think / make\" no longer crowd out candidate limits.",
    action: "Default 5.80. Lower values filter common words more aggressively (safe fallback for short queries is preserved).",
  },
  ret_trigger_floor: {
    title: "Trigger Floor (trigger_floor)",
    badge: "trigger_floor",
    what: "Guaranteed minimum score on an exact match against a node's multi-word trigger phrase.",
    how: "Protects domain-specific phrases and project names from being underscored by BM25 statistics (weighted by trigger rarity).",
    action: "Default 0.75.",
  },
  sleep_batch: {
    title: "Sleep Batch Size (Events / Tokens)",
    badge: "Batch",
    what: "Maximum messages and tokens Archivist processes in a single Sleep pass.",
    how: "Splits strictly on logical turn boundaries. On phase failure, automatic bisect halves the batch.",
    action: "Defaults: 40 events / 6,000 tokens. Lower if your local model has a small n_ctx.",
  },
  sleep_pre_retrieval: {
    title: "Phase 1 Existing Memory Budget",
    badge: "Pre-retrieval",
    what: "Token limit and count of full N1 cards shown to Archivist in Phase 1 for updates and deduplication.",
    how: "Prevents Sleep prompts from overflowing n_ctx on large archives (tail cards degrade automatically to N2).",
    action: "Defaults: 3,500 tokens and 8 N1 cards — safe for n_ctx ≥ 24K.",
  },
  sleep_retry_budget: {
    title: "Retry Budget & Temperature Escalation",
    badge: "Retry",
    what: "Controls Archivist self-correction on Tier-2 validation errors or greedy decoding loops (T=0.0).",
    how: "Retry context is capped at max_retry_context_tokens; if an error repeats after 0.0 retries, 1–2 extra attempts run at elevated temperature (0.25 → 0.45), with per-node fallback in Phase 3.",
    action: "Keep escalation_retries = 2 for local thinking models.",
  },
  comp_preset: {
    title: "Card Compression Profile (N1 / N2 / Beacon)",
    badge: "Compression",
    what: "Sets target card verbosity: compact_k3 (concise), default_k3 (balanced), detailed_k3 (detailed).",
    how: "Controls N1/N2 token limits and Beacon word count generated in Sleep Phase 3.",
    action: "Synced simultaneously to ai-memory.toml and live database runtime settings.",
  },
  forg_b_evict: {
    title: "Archival Threshold B_evict",
    badge: "B_evict",
    what: "Lower ACT-R strength bound below which an unprotected node moves from active L1 to archive.",
    how: "Typical range is −3.0 (very gentle forgetting) to −0.5 (aggressive pruning). Archived nodes are never deleted — restore them anytime in Review.",
    action: "Default −2.2.",
    svgVisual: "actr_decay",
  },
  forg_cluster_floor: {
    title: "Cluster Floor (cluster_retention_floor)",
    badge: "Cluster Floor",
    what: "Minimum number of strongest tier U/T nodes protected from archival inside each topic cluster.",
    how: "Ensures even long-untouched important topics (e.g., health or older projects) keep their essential backbone.",
    action: "Default 15 nodes per cluster.",
  },
  forg_decay: {
    title: "ACT-R Decay Rate (d_U / d_A)",
    badge: "d_U / d_A",
    what: "Power-law decay exponent over turns: higher d (0…0.99) makes idle nodes cool down faster.",
    how: "User facts use d_U = 0.35 (slow decay), while assistant hypotheses use d_A = 0.60 (pruned quickly if unconfirmed).",
    action: "Keep d_U significantly below d_A so user facts outlast model guesses.",
    svgVisual: "actr_decay",
  },
};

function buildMiniVisual(kind) {
  if (!kind) return null;
  const wrap = document.createElement("div");
  wrap.className = "hp-visual";

  if (kind === "composite_weights") {
    const svg = svgEl("svg", { viewBox: "0 0 280 50", class: "hp-svg hp-svg-soft", "aria-hidden": "true" });
    const segs = [
      { w: 126, cls: "is-accent", lbl: "45% Deliv." },
      { w: 70, cls: "is-ok", lbl: "25% Facts" },
      { w: 42, cls: "is-warn", lbl: "15% S/N" },
      { w: 42, cls: "is-tn", lbl: "15% Clean" },
    ];
    let x = 0;
    segs.forEach((s, idx) => {
      svg.append(svgEl("rect", { x: x + 1, y: 6, width: s.w - 2, height: 11, rx: 3, class: `hp-bar ${s.cls}` }));
      const cx = idx === 3 ? x + s.w - 2 : idx === 0 ? x + s.w / 2 : x + s.w / 2;
      const anc = idx === 3 ? "end" : "middle";
      const yPos = idx === 2 ? 33 : idx === 3 ? 45 : 34;
      const t = svgEl("text", { x: cx, y: yPos, class: "hp-svg-lbl", "text-anchor": anc });
      t.textContent = s.lbl;
      svg.append(t);
      x += s.w;
    });
    wrap.append(svg);
    return wrap;
  }

  if (kind === "gate_threshold") {
    const svg = svgEl("svg", { viewBox: "0 0 260 48", class: "hp-svg", "aria-hidden": "true" });
    svg.append(svgEl("rect", { x: 8, y: 14, width: 108, height: 10, rx: 3, class: "hp-bar is-muted" }));
    svg.append(svgEl("rect", { x: 118, y: 14, width: 134, height: 10, rx: 3, class: "hp-bar is-ok" }));
    svg.append(svgEl("line", { x1: 117, y1: 6, x2: 117, y2: 30, class: "hp-thresh-line" }));
    const labels = [
      [10, 41, "0.00 (0 tok)", "start"],
      [117, 41, "τ (tau_gate)", "middle"],
      [252, 41, "1.00 (L1)", "end"],
    ];
    for (const [x, y, txt, anc] of labels) {
      const t = svgEl("text", { x, y, class: "hp-svg-lbl", "text-anchor": anc });
      t.textContent = txt;
      svg.append(t);
    }
    wrap.append(svg);
    return wrap;
  }

  if (kind === "projection_tiers") {
    const svg = svgEl("svg", { viewBox: "0 0 260 44", class: "hp-svg", "aria-hidden": "true" });
    const segs = [
      { x: 4, w: 108, cls: "is-accent", lbl: "N1 (full)" },
      { x: 115, w: 80, cls: "is-ok", lbl: "N2 (summary)" },
      { x: 198, w: 58, cls: "is-warn", lbl: "Beacons" },
    ];
    for (const s of segs) {
      svg.append(svgEl("rect", { x: s.x, y: 4, width: s.w, height: 14, rx: 3, class: `hp-bar ${s.cls}` }));
      const t = svgEl("text", { x: s.x + s.w / 2, y: 34, class: "hp-svg-lbl" });
      t.textContent = s.lbl;
      svg.append(t);
    }
    wrap.append(svg);
    return wrap;
  }

  if (kind === "context_budget") {
    const svg = svgEl("svg", { viewBox: "0 0 260 48", class: "hp-svg", "aria-hidden": "true" });
    const segs = [
      { x: 4, w: 24, cls: "is-accent", lbl: "L0" },
      { x: 30, w: 94, cls: "is-muted", lbl: "History" },
      { x: 126, w: 28, cls: "is-ok", lbl: "L1" },
      { x: 156, w: 26, cls: "is-warn", lbl: "Pre" },
      { x: 184, w: 36, cls: "is-tn", lbl: "Res." },
      { x: 222, w: 34, cls: "is-reply", lbl: "Reply" },
    ];
    for (const s of segs) {
      svg.append(svgEl("rect", { x: s.x, y: 6, width: s.w, height: 14, rx: 3, class: `hp-bar ${s.cls}` }));
      const t = svgEl("text", { x: s.x + s.w / 2, y: 36, class: "hp-svg-lbl" });
      t.textContent = s.lbl;
      svg.append(t);
    }
    wrap.append(svg);
    return wrap;
  }

  if (kind === "actr_decay") {
    const svg = svgEl("svg", { viewBox: "0 0 260 56", class: "hp-svg", "aria-hidden": "true" });
    // Threshold line B_evict
    svg.append(svgEl("line", { x1: 8, y1: 38, x2: 252, y2: 38, class: "hp-evict-line" }));
    // Slow decay curve U (d_U=0.25)
    svg.append(svgEl("path", { d: "M12 10 Q100 18 248 26", class: "hp-curve is-accent" }));
    // Fast decay curve A (d_A=0.65)
    svg.append(svgEl("path", { d: "M12 12 Q85 32 248 48", class: "hp-curve is-warn" }));
    const tU = svgEl("text", { x: 246, y: 21, class: "hp-svg-lbl", "text-anchor": "end" });
    tU.textContent = "U (d=0.35)";
    const tA = svgEl("text", { x: 246, y: 53, class: "hp-svg-lbl", "text-anchor": "end" });
    tA.textContent = "A (d=0.60)";
    const tB = svgEl("text", { x: 10, y: 34, class: "hp-svg-lbl", "text-anchor": "start" });
    tB.textContent = "B_evict";
    svg.append(tU, tA, tB);
    wrap.append(svg);
    return wrap;
  }

  return null;
}

class HelpPopoverManager {
  constructor() {
    this._el = null;
    this._activeTrigger = null;
    this._pinned = false;
    this._dockedBesideModal = false;
    this._openTimer = null;
    this._closeTimer = null;
    this._bound = false;
    this._previewRegistry = new WeakMap();
    this._activeCloseCb = null;
    this._dockedBesideModal = false;
  }

  _ensureElement() {
    if (this._el && this._el.isConnected) return this._el;
    let el = document.getElementById("help-popover");
    if (!el) {
      el = document.createElement("div");
      el.id = "help-popover";
      el.className = "help-rich-popover";
      el.setAttribute("popover", "manual");
      el.setAttribute("role", "dialog");
      el.setAttribute("aria-label", "Help");
      document.body.append(el);
    }
    this._el = el;
    if (!el._hpBound) {
      el._hpBound = true;
      el.addEventListener("pointerenter", () => {
        this._cancelClose();
      });
      el.addEventListener("pointerleave", () => {
        if (!this._pinned) {
          this._scheduleClose();
        }
      });
      el.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
      });
    }
    return el;
  }

  _getTopOpenModalDialog() {
    const openDialogs = Array.from(document.querySelectorAll("dialog[open]")).filter((d) => {
      try {
        return d.matches(":modal");
      } catch (_) {
        return true;
      }
    });
    return openDialogs.length ? openDialogs[openDialogs.length - 1] : null;
  }

  _isVisible() {
    const el = this._el;
    if (!el) return false;
    try {
      if (el.matches(":popover-open")) return true;
    } catch (_) {
      // Fallback below
    }
    return el.classList.contains("is-fallback-open");
  }

  _cancelOpen() {
    if (this._openTimer !== null) {
      window.clearTimeout(this._openTimer);
      this._openTimer = null;
    }
  }

  _cancelClose() {
    if (this._closeTimer !== null) {
      window.clearTimeout(this._closeTimer);
      this._closeTimer = null;
    }
  }

  _scheduleClose() {
    this._cancelOpen();
    this._cancelClose();
    const delay = this._dockedBesideModal ? 420 : CLOSE_DELAY_MS;
    this._closeTimer = window.setTimeout(() => {
      this._closeTimer = null;
      if (!this._pinned) {
        this.hide();
      }
    }, delay);
  }

  _resolveTriggerSpec(triggerEl) {
    if (!triggerEl) return null;
    const customFn = this._previewRegistry.get(triggerEl);
    if (typeof customFn === "function") {
      return customFn();
    }
    const topicKey = triggerEl.getAttribute("data-help-topic");
    if (topicKey && HELP_TOPICS[topicKey]) {
      return HELP_TOPICS[topicKey];
    }
    return null;
  }

  _renderContent(spec) {
    const el = this._ensureElement();
    el.replaceChildren();

    const head = document.createElement("div");
    head.className = "hp-head";

    const titleWrap = document.createElement("div");
    titleWrap.className = "hp-title-wrap";

    const title = document.createElement("span");
    title.className = "hp-title";
    const titleText = spec.title || "Help";
    title.textContent = titleText;
    titleWrap.append(title);

    // Skip redundant badge when the badge term already appears verbatim in the title
    const badgeText = spec.badge ? String(spec.badge).trim() : "";
    const isRedundantBadge =
      badgeText && titleText.toLowerCase().includes(badgeText.toLowerCase());
    if (badgeText && !isRedundantBadge) {
      const badge = document.createElement("span");
      badge.className = "hp-badge";
      badge.textContent = badgeText;
      titleWrap.append(badge);
    }

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "hp-close";
    closeBtn.setAttribute("aria-label", "Close help");
    closeBtn.textContent = "×";
    closeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      this.hide();
    });

    head.append(titleWrap, closeBtn);
    el.append(head);

    if (Array.isArray(spec.sections)) {
      const body = document.createElement("div");
      body.className = "hp-body";
      for (const sec of spec.sections) {
        if (!sec || !sec.text) continue;
        const row = document.createElement("div");
        row.className = "hp-block";
        if (sec.label) {
          const lbl = document.createElement("span");
          lbl.className = "hp-block-label";
          lbl.textContent = sec.label;
          row.append(lbl);
        }
        const p = document.createElement("p");
        p.className = "hp-block-text";
        p.textContent = sec.text;
        row.append(p);
        body.append(row);
      }
      el.append(body);
    } else {
      const body = document.createElement("div");
      body.className = "hp-body";
      const triples = [
        ["What it is", spec.what],
        ["How it works", spec.how],
        ["Impact", spec.action],
      ];
      for (const [lblText, text] of triples) {
        if (!text) continue;
        const row = document.createElement("div");
        row.className = "hp-block";
        const lbl = document.createElement("span");
        lbl.className = "hp-block-label";
        lbl.textContent = lblText;
        const p = document.createElement("p");
        p.className = "hp-block-text";
        p.textContent = text;
        row.append(lbl, p);
        body.append(row);
      }
      el.append(body);
    }

    if (spec.svgVisual) {
      const vis = buildMiniVisual(spec.svgVisual);
      if (vis) el.append(vis);
    }

    if (spec.actionBtn && typeof spec.actionBtn.onClick === "function") {
      const foot = document.createElement("div");
      foot.className = "hp-footer";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-secondary btn-xs";
      btn.textContent = spec.actionBtn.label || "Details";
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        this.hide();
        spec.actionBtn.onClick();
      });
      foot.append(btn);
      el.append(foot);
    }
  }

  _positionNear(triggerEl) {
    const el = this._ensureElement();
    const rect = triggerEl.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const margin = 10;
    const gap = 8;

    // Measure natural box size after opening
    const boxRect = el.getBoundingClientRect();
    const popW = Math.min(344, Math.max(240, boxRect.width || 320));
    const popH = Math.min(vh - margin * 2, boxRect.height || 220);

    // If trigger lives inside a centered modal <dialog> (not a right-anchored drawer),
    // prefer docking the preview beside the modal in the free backdrop margin so it
    // never obscures diagnostics inside the modal.
    const enclosingDlg = triggerEl.closest("dialog[open]");
    let left = null;
    let top = null;
    this._dockedBesideModal = false;
    if (enclosingDlg && !enclosingDlg.classList.contains("node-drawer-dialog")) {
      const dRect = enclosingDlg.getBoundingClientRect();
      const sideGap = 12;
      if (vw - dRect.right - sideGap - margin >= popW) {
        left = dRect.right + sideGap;
        top = Math.max(margin, Math.min(vh - popH - margin, rect.top - 12));
        this._dockedBesideModal = true;
      } else if (dRect.left - sideGap - margin >= popW) {
        left = dRect.left - popW - sideGap;
        top = Math.max(margin, Math.min(vh - popH - margin, rect.top - 12));
        this._dockedBesideModal = true;
      }
    }

    if (left === null || top === null) {
      // Prefer below trigger; flip above if not enough space below and more space above
      const spaceBelow = vh - rect.bottom - gap - margin;
      const spaceAbove = rect.top - gap - margin;
      if (spaceBelow >= popH || spaceBelow >= spaceAbove) {
        top = Math.min(vh - popH - margin, rect.bottom + gap);
      } else {
        top = Math.max(margin, rect.top - popH - gap);
      }
      top = Math.max(margin, top);

      left = rect.left;
      if (left + popW > vw - margin) {
        left = vw - popW - margin;
      }
      left = Math.max(margin, left);
    }

    el.style.setProperty("--hp-x", `${Math.round(left)}px`);
    el.style.setProperty("--hp-y", `${Math.round(top)}px`);
  }

  showFor(triggerEl, { pinned = false } = {}) {
    if (!triggerEl || !triggerEl.isConnected) return;
    const spec = this._resolveTriggerSpec(triggerEl);
    if (!spec) return;

    this._cancelOpen();
    this._cancelClose();

    const el = this._ensureElement();
    this._renderContent(spec);

    // Reparent into topmost open modal <dialog>, or enclosing open auto popover (so light-dismiss never kills it), or body
    let host = this._getTopOpenModalDialog();
    if (!host) {
      let autoHost = null;
      try {
        autoHost = triggerEl.closest('[popover="auto"]:popover-open');
      } catch (_) {
        autoHost = null;
      }
      host = autoHost || document.body;
    }
    if (el.parentElement !== host) {
      if (this._isVisible()) {
        this._hideRaw();
      }
      host.append(el);
    }

    const isHelpBtn = (node) =>
      Boolean(
        node &&
          (node.classList.contains("help-trigger") ||
            node.classList.contains("help-term"))
      );
    if (
      this._activeTrigger &&
      this._activeTrigger !== triggerEl &&
      isHelpBtn(this._activeTrigger)
    ) {
      this._activeTrigger.setAttribute("aria-expanded", "false");
    }
    this._activeTrigger = triggerEl;
    this._pinned = Boolean(pinned);
    if (isHelpBtn(triggerEl)) {
      triggerEl.setAttribute("aria-expanded", "true");
    }

    if (typeof el.showPopover === "function") {
      try {
        if (!this._isVisible()) {
          el.showPopover();
        }
      } catch (_) {
        el.classList.add("is-fallback-open");
      }
    } else {
      el.classList.add("is-fallback-open");
    }

    this._positionNear(triggerEl);
  }

  _hideRaw() {
    const el = this._el;
    if (!el) return;
    el.classList.remove("is-fallback-open");
    if (typeof el.hidePopover === "function") {
      try {
        el.hidePopover();
      } catch (_) {
        // Already closed
      }
    }
  }

  hide() {
    this._cancelOpen();
    this._cancelClose();
    this._hideRaw();
    if (
      this._activeTrigger &&
      (this._activeTrigger.classList.contains("help-trigger") ||
        this._activeTrigger.classList.contains("help-term"))
    ) {
      this._activeTrigger.setAttribute("aria-expanded", "false");
    }
    this._activeTrigger = null;
    this._pinned = false;
    this._dockedBesideModal = false;
    if (this._el && this._el.parentElement !== document.body) {
      document.body.append(this._el);
    }
  }

  bindPreview(el, getSpecFn) {
    if (!el || typeof getSpecFn !== "function") return;
    this._previewRegistry.set(el, getSpecFn);
    el.setAttribute("data-help-preview", "1");
  }

  init() {
    if (this._bound) return;
    this._bound = true;
    this._ensureElement();

    const TRIGGER_SELECTOR = "[data-help-topic], [data-help-preview]";
    const findTrigger = (target) => {
      if (!(target instanceof Element)) return null;
      return target.closest(TRIGGER_SELECTOR);
    };

    document.addEventListener(
      "pointerenter",
      (event) => {
        if (event.pointerType === "touch") return;
        // pointerenter does not bubble: react strictly on the trigger boundary itself
        // so cursor movement across descendant spans/buttons never re-fires or flickers.
        const trig =
          event.target instanceof Element && event.target.matches(TRIGGER_SELECTOR)
            ? event.target
            : null;
        if (!trig) return;
        if (this._activeTrigger === trig && this._isVisible()) {
          this._cancelClose();
          return;
        }
        this._cancelClose();
        this._cancelOpen();
        const delay = this._isVisible() ? 0 : OPEN_DELAY_MS;
        this._openTimer = window.setTimeout(() => {
          this._openTimer = null;
          this.showFor(trig, { pinned: false });
        }, delay);
      },
      true
    );

    document.addEventListener(
      "pointerleave",
      (event) => {
        if (event.pointerType === "touch") return;
        const trig =
          event.target instanceof Element && event.target.matches(TRIGGER_SELECTOR)
            ? event.target
            : null;
        if (!trig) return;
        if (event.relatedTarget instanceof Node && trig.contains(event.relatedTarget)) {
          return;
        }
        if (this._activeTrigger === trig && !this._pinned) {
          this._scheduleClose();
        } else if (!this._activeTrigger || this._activeTrigger !== trig) {
          this._cancelOpen();
        }
      },
      true
    );

    // Hide nested help popover cleanly when an enclosing [popover="auto"] closes
    document.addEventListener(
      "toggle",
      (event) => {
        if (
          event.newState === "closed" &&
          event.target instanceof Element &&
          event.target !== this._el &&
          this._el &&
          event.target.contains(this._el)
        ) {
          this.hide();
        }
      },
      true
    );

    document.addEventListener("focusin", (event) => {
      const trig = findTrigger(event.target);
      if (!trig) return;
      let focusVisible = true;
      try {
        focusVisible = trig.matches(":focus-visible");
      } catch (_) {
        focusVisible = true;
      }
      if (!focusVisible) return;
      this.showFor(trig, { pinned: false });
    });

    document.addEventListener("focusout", (event) => {
      const trig = findTrigger(event.target);
      if (!trig || this._activeTrigger !== trig) return;
      if (this._pinned) return;
      const next = event.relatedTarget;
      if (next instanceof Node && this._el && this._el.contains(next)) return;
      this._scheduleClose();
    });

    document.addEventListener("click", (event) => {
      const target = event.target;
      if (target instanceof Node && this._el && this._el.contains(target)) {
        return;
      }
      const trig = findTrigger(target);
      if (
        trig &&
        (trig.classList.contains("help-trigger") ||
          trig.classList.contains("help-term") ||
          trig.classList.contains("is-disabled-tab"))
      ) {
        event.preventDefault();
        event.stopPropagation();
        if (this._isVisible() && this._activeTrigger === trig && this._pinned) {
          this.hide();
        } else {
          this.showFor(trig, { pinned: true });
        }
        return;
      }
      if (this._isVisible()) {
        this.hide();
      }
    });

    // Escape closes the help popover FIRST without dismissing underlying <dialog>
    document.addEventListener(
      "keydown",
      (event) => {
        if (event.key === "Escape" && this._isVisible()) {
          event.preventDefault();
          event.stopPropagation();
          this.hide();
        }
      },
      true
    );

    window.addEventListener(
      "scroll",
      (event) => {
        if (event.target instanceof Node && this._el && this._el.contains(event.target)) {
          return;
        }
        if (this._isVisible() && !this._pinned) {
          this.hide();
        } else if (this._isVisible()) {
          if (!this._activeTrigger || !this._activeTrigger.isConnected) {
            this.hide();
            return;
          }
          this._positionNear(this._activeTrigger);
        }
      },
      true
    );

    window.addEventListener("resize", () => {
      if (this._isVisible()) {
        if (!this._activeTrigger || !this._activeTrigger.isConnected) {
          this.hide();
          return;
        }
        this._positionNear(this._activeTrigger);
      }
    });

    for (const dlg of document.querySelectorAll("dialog")) {
      dlg.addEventListener("close", () => {
        if (this._isVisible()) {
          this.hide();
        }
      });
    }
  }
}

const manager = new HelpPopoverManager();

export function initHelpPopovers() {
  manager.init();
}

export function hideHelpPopover() {
  manager.hide();
}

export function bindPreviewPopover(el, getSpecFn) {
  manager.bindPreview(el, getSpecFn);
}

/**
 * Create a clean interactive term button with subtle dotted underline (hover + focus + click)
 * that exposes full structured help without repeating round "?" circles on every column/row.
 */
export function createHelpTerm(text, topicKey, { className = "" } = {}) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = className ? `help-term ${className}` : "help-term";
  btn.setAttribute("data-help-topic", topicKey);
  btn.setAttribute("aria-expanded", "false");
  btn.textContent = text;
  return btn;
}

/**
 * Create a standardized compact "?" toggletip button (hover + focus + click, WCAG 24x24px).
 */
export function createHelpBtn(topicKey, { ariaLabel = null, subtle = false } = {}) {
  const topic = HELP_TOPICS[topicKey];
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = subtle ? "help-trigger is-subtle" : "help-trigger";
  btn.setAttribute("data-help-topic", topicKey);
  btn.setAttribute("aria-expanded", "false");
  btn.setAttribute(
    "aria-label",
    ariaLabel || (topic ? `Help: ${topic.title}` : "Help")
  );
  btn.textContent = "?";
  return btn;
}
