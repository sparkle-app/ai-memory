/**
 * Phase 4.2 Personal Replay Benchmark view:
 * - Unified extensible KPI dashboard (base L1 retriever + superscript module deltas ¹ +expand_node, ² Solver + legend).
 * - Full date/time formatting (DD.MM, HH:MM), clean suite selector + Dataset version chip, honest disabled profile tabs.
 * - Fixed 4-series charts (Composite, Pass@Prompt, Clean Refusals, Signal / Noise) + optional Solver answer series,
 *   collision-free X ticks, non-jumping CSS Grid hover bar, Chart | Table toggle, informative default 1D sweep (tau_gate).
 * - Cases table with hover previews, Solver badges, column help triggers, and dynamic depth column hiding on memory_only.
 * - Case Inspector with lazy checkpoint node previews (readable titles + hover cards), visual Gate Score 0..1 gauge
 *   with τ / seed_min lines, separated Facts vs Reference Quotes, and read-only NodeDrawer stack.
 */

import {
  cancelJob,
  compareEvalRuns,
  getEvalCheckpointPreviews,
  getEvalRun,
  getEvalSweep,
  listEvalRuns,
  listEvalSuites,
  listEvalSweeps,
  startEvalCheckpointsBuild,
  startEvalRun,
} from "../api.js";
import {
  bindPreviewPopover,
  createHelpBtn,
  createHelpTerm,
  hideHelpPopover,
} from "../components/help_popover.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const STRICT_INT_RE = /^\d+$/;

const PROFILE_LABELS = {
  realistic_post_sleep: "Post-Sleep",
  memory_only: "Memory Only",
  blind_spot_pending: "Pre-Sleep",
};

const PROFILE_HELP_TOPICS = {
  realistic_post_sleep: "profile_post_sleep",
  memory_only: "profile_memory_only",
  blind_spot_pending: "profile_blind_spot",
};

const PROFILE_RUN_HINTS = {
  all: "Runs all 3 profiles sequentially: Post-Sleep, Memory Only, and Pre-Sleep.",
  realistic_post_sleep:
    "Realistic post-Sleep conversation: includes both the chat history window (see Settings) and the L1 graph.",
  memory_only:
    "Chat history disabled (0 tok) — tests pure L1/L0 memory recall; safe for any n_ctx.",
  blind_spot_pending:
    "Pre-Sleep scenario: L1 is bypassed to test catching fresh events via events_fts.",
};

const MODE_LABELS = {
  retrieval_only: "0 LLM",
  retrieval_and_solver: "+Solver",
};

const MODULE_LABELS = {
  expand_node: "+expand_node",
  solver_answer: "Solver Answer",
};

const SUBTYPE_LABELS = {
  natural_absent: "not in DB",
  hard_negative: "hard neg.",
  small_talk: "small talk",
};

const EVENT_ROLE_LABELS = {
  user: "user",
  assistant: "assistant",
  tool: "tool",
  system: "system",
};

const TIER_LABELS = {
  U: "User (U)",
  T: "Tool (T)",
  A: "Hypothesis (A)",
};

const OUTCOME_META = {
  HIT_L0: { label: "HIT L0", sym: "✓", tone: "ok" },
  HIT_N1: { label: "HIT N1", sym: "✓", tone: "ok" },
  HIT_N2: { label: "HIT N2", sym: "✓", tone: "ok" },
  HIT_PENDING_FALLBACK: { label: "HIT Pre-Sleep", sym: "✓", tone: "ok" },
  HIT_BEACON_EXPANDABLE: { label: "Beacon (expand)", sym: "◎", tone: "warn" },
  HIT_BEACON_BLIND: { label: "Blind Beacon", sym: "△", tone: "warn" },
  HIT_HISTORY_ONLY: { label: "History only", sym: "○", tone: "muted" },
  TN_CLEAN_ZERO_INJECT: { label: "Clean TN", sym: "✓", tone: "ok" },
  TN_SOFT_NOISE: { label: "Soft noise", sym: "△", tone: "warn" },
  FP_FALSE_INJECT: { label: "False inject", sym: "✕", tone: "danger" },
  MISS_COMPRESSION_LOSS: { label: "Compression loss", sym: "✕", tone: "danger" },
  MISS_BUDGET_DROPPED: { label: "Budget dropped", sym: "✕", tone: "danger" },
  MISS_WAVE_TOO_WEAK: { label: "Weak wave", sym: "✕", tone: "danger" },
  MISS_SEED_CUTOFF: { label: "Seed cutoff", sym: "✕", tone: "danger" },
  MISS_GATE_REJECTED: { label: "Gate rejected", sym: "✕", tone: "danger" },
  MISS_RETRIEVAL_FTS: { label: "FTS miss", sym: "✕", tone: "danger" },
  MISS_PENDING_FTS: { label: "Pre-Sleep miss", sym: "✕", tone: "danger" },
  MISS_CONSOLIDATION_SUPERSEDED: { label: "Superseded", sym: "✕", tone: "danger" },
  MISS_CONSOLIDATION_EVICTED: { label: "Evicted (ACT-R)", sym: "✕", tone: "danger" },
  MISS_CONSOLIDATION_NOT_EXTRACTED: { label: "Not extracted", sym: "✕", tone: "danger" },
};

const SUPERSCRIPT_DIGITS = ["⁰", "¹", "²", "³", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹"];

function toSup(num) {
  return String(num)
    .split("")
    .map((ch) => SUPERSCRIPT_DIGITS[Number(ch)] || ch)
    .join("");
}

function isFailureOutcome(outcome) {
  const s = String(outcome || "");
  return s.startsWith("MISS_") || s.startsWith("FP_") || s === "HIT_BEACON_BLIND";
}

function formatInt(val) {
  const num = Number(val);
  if (!Number.isFinite(num)) return "—";
  return Math.round(num).toLocaleString("en-US");
}

function formatPct(rate, digits = 1) {
  if (typeof rate !== "number" || !Number.isFinite(rate)) return "—";
  return `${(rate * 100).toFixed(digits)}%`;
}

function formatShortDateTime(isoStr) {
  if (!isoStr) return "";
  const dt = new Date(isoStr);
  if (Number.isNaN(dt.getTime())) return "";
  return dt.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  });
}

function formatDateTime(isoStr) {
  if (!isoStr) return "—";
  const dt = new Date(isoStr);
  if (Number.isNaN(dt.getTime())) return String(isoStr);
  return dt.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  });
}

function truncateText(text, maxLen) {
  const s = String(text || "").trim();
  if (s.length <= maxLen) return s;
  return `${s.slice(0, Math.max(1, maxLen - 1)).trimEnd()}…`;
}

function formatRunOptionLabel(run) {
  const dt = formatShortDateTime(run.created_at);
  const modeTag = run.mode === "retrieval_and_solver" ? " +S" : "";
  const rawName = String(
    run.label
      ? run.label
      : ((run.release && run.release.release_key) || run.run_id || "—")
          .replace(/^v\d+\.\d+\.\d+-dev\+/, "")
          .replace(/-dirty$/, "*")
  ).trim();
  const maxNameLen = modeTag ? 8 : 10;
  let shortName;
  if (rawName.length > maxNameLen && rawName.endsWith("*") && rawName.length > 1) {
    const base = rawName.slice(0, -1);
    shortName = `${truncateText(base, Math.max(2, maxNameLen - 1))}*`;
  } else {
    shortName = truncateText(rawName, maxNameLen);
  }
  return `${shortName}${dt ? ` · ${dt}` : ""}${modeTag}`;
}

const GATE_REASON_LABELS = {
  passed: "passed",
  below_threshold: "below τ",
  empty_query: "empty query",
  no_candidates: "no candidates",
  disabled: "search disabled",
  pending_passed: "pre-Sleep passed",
  pending_below_threshold: "below pre-Sleep τ",
};

function localizeGateReason(raw) {
  const key = String(raw || "").trim();
  if (!key) return "—";
  return GATE_REASON_LABELS[key] || key;
}

function formatRunFullTitle(run) {
  const rel = (run.release && run.release.release_key) || "—";
  const lbl = run.label ? ` · ${run.label}` : "";
  const dt = formatDateTime(run.created_at);
  return `${rel}${lbl} · ${dt}`;
}

function formatRunShortLabel(run, maxLen = 11) {
  if (run.label) return truncateText(run.label, maxLen);
  const rel = (run.release && run.release.release_key) || run.run_id || "";
  const clean = rel.replace(/^v\d+\.\d+\.\d+-dev\+/, "").replace(/-dirty$/, "*");
  return truncateText(clean, maxLen);
}

function formatCompactCommit(run) {
  const rel = run && run.release ? run.release : {};
  const sha = rel.git_short_commit || (rel.release_key ? String(rel.release_key).slice(0, 14) : "");
  const dt = formatShortDateTime(run && run.created_at);
  const parts = [];
  if (sha) parts.push(rel.git_dirty ? `${sha}*` : sha);
  if (dt) parts.push(dt);
  return parts.join(" · ");
}

function localizeCompareWarning(raw) {
  const s = String(raw || "").trim();
  if (!s) return "";
  if (s.includes("dirty Git working tree")) {
    return "One of the compared runs was captured with uncommitted workspace changes.";
  }
  if (s.includes("Dataset version or SHA-256 differs")) {
    return "Dataset version or contents differ between Base and Current runs — interpret deltas carefully.";
  }
  const cpMatch = s.match(/Checkpoint fingerprint differs between base \(([^)]+)\) and target \(([^)]+)\)/);
  if (cpMatch) {
    return `Comparing runs over different L1 graph checkpoints (${cpMatch[1]} vs ${cpMatch[2]}).`;
  }
  return s;
}

function formatCandidateMatches(triggers, terms) {
  const cleanTriggers = Array.isArray(triggers)
    ? [...new Set(triggers.map((t) => String(t).trim()).filter(Boolean))]
    : [];
  const coveredWords = new Set();
  for (const t of cleanTriggers) {
    for (const part of t.toLowerCase().split(/\s+/)) {
      if (part) coveredWords.add(part);
    }
  }
  const cleanTerms = [];
  const seenTerms = new Set();
  for (const raw of Array.isArray(terms) ? terms : []) {
    const val = String(raw).trim();
    const low = val.toLowerCase();
    if (!val || coveredWords.has(low) || seenTerms.has(low)) continue;
    seenTerms.add(low);
    cleanTerms.push(val);
    if (cleanTerms.length >= 4) break;
  }
  const parts = [];
  if (cleanTriggers.length === 1) {
    parts.push(`trigger: ${cleanTriggers[0]}`);
  } else if (cleanTriggers.length > 1) {
    parts.push(`triggers: ${cleanTriggers.join(", ")}`);
  }
  for (const term of cleanTerms) {
    parts.push(term);
  }
  return parts.join(" · ");
}

function formatSigned(val, { suffix = "", digits = 2, multiply = 1 } = {}) {
  if (typeof val !== "number" || !Number.isFinite(val)) return null;
  const scaled = val * multiply;
  const abs = Math.abs(scaled);
  if (abs < 1e-6) return suffix ? `±0 ${suffix}` : "±0.00";
  const sign = scaled > 0 ? "+" : "−";
  return `${sign}${abs.toFixed(digits)}${suffix ? ` ${suffix}` : ""}`;
}

function setFieldErr(inputEl, errId, msg) {
  const errEl = document.getElementById(errId);
  if (msg) {
    if (inputEl) inputEl.setAttribute("aria-invalid", "true");
    if (errEl) errEl.textContent = msg;
  } else {
    if (inputEl) inputEl.removeAttribute("aria-invalid");
    if (errEl) errEl.textContent = "";
  }
}

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) {
      el.setAttribute(k, String(v));
    }
  }
  return el;
}

function createOutcomePill(outcome, { compactBeacon = false } = {}) {
  const meta = OUTCOME_META[outcome] || { label: outcome || "—", sym: "•", tone: "muted" };
  const span = document.createElement("span");
  span.className = `eval-outcome-pill is-${meta.tone}`;
  span.title = outcome || "";

  const sym = document.createElement("span");
  sym.className = "eval-outcome-sym";
  sym.setAttribute("aria-hidden", "true");
  sym.textContent = meta.sym;

  const txt = document.createElement("span");
  txt.textContent =
    compactBeacon && outcome === "HIT_BEACON_EXPANDABLE" ? "Beacon" : meta.label;

  span.append(sym, txt);
  return span;
}

function extractProfileMetrics(summary, profile) {
  if (!summary) {
    return {
      composite: null,
      passPrompt: null,
      passExpand: null,
      factCov: null,
      snr: null,
      cleanTn: null,
      noiseTok: null,
      absentCount: 0,
      absentCleanCount: 0,
      solverSummary: null,
    };
  }
  const buckets = summary.buckets || {};
  const ab = buckets.absent || {};
  const posBucket =
    profile === "blind_spot_pending"
      ? buckets["recall-bs"] || {}
      : buckets["recall-long"] || {};

  const abCount = Number(ab.count || 0);
  const abZero = typeof ab.zero_inject_rate === "number" ? ab.zero_inject_rate : null;
  const abClean = abZero !== null && abCount > 0 ? Math.round(abZero * abCount) : 0;

  return {
    composite: typeof summary.composite_score === "number" ? summary.composite_score : null,
    passPrompt: typeof posBucket.pass_prompt_rate === "number" ? posBucket.pass_prompt_rate : null,
    passExpand:
      typeof posBucket.pass_expandable_rate === "number" ? posBucket.pass_expandable_rate : null,
    factCov:
      typeof posBucket.mean_fact_coverage_direct === "number"
        ? posBucket.mean_fact_coverage_direct
        : null,
    snr: typeof posBucket.mean_snr === "number" ? posBucket.mean_snr : null,
    cleanTn: abZero,
    noiseTok: typeof ab.mean_noise_tokens === "number" ? ab.mean_noise_tokens : null,
    absentCount: abCount,
    absentCleanCount: abClean,
    solverSummary:
      summary.solver_summary && typeof summary.solver_summary === "object"
        ? summary.solver_summary
        : null,
  };
}

function pickDefaultSweepId(sweeps) {
  if (!Array.isArray(sweeps) || sweeps.length === 0) return "";
  const preferOrder = ["tau_gate", "k_sat"];
  for (const pname of preferOrder) {
    const found = sweeps.find((s) => s && s.param_name === pname);
    if (found) return found.sweep_id;
  }
  return sweeps[0].sweep_id;
}

function pluralRu(n, singular, plural) {
  return Math.abs(Number(n) || 0) === 1 ? singular : plural;
}

export class EvalView {
  constructor({ onToast, onJobStarted, onOpenCheckpointNode }) {
    this.onToast = onToast;
    this.onJobStarted = onJobStarted;
    this.onOpenCheckpointNode = onOpenCheckpointNode;

    this.loaded = false;
    this.benchmarksDir = "";
    this.profileInitialized = false;
    this.llmStatus = null;
    this.maxHistoryTokens = null;

    this.suites = [];
    this.selectedSuiteId = "";
    this.selectedProfile = "realistic_post_sleep";

    this.runs = [];
    this.baseRunId = "";
    this.targetRunId = "";
    this._userClearedBase = false;
    this.targetRunData = null;
    this.retrievalThresholds = { tau_gate: 0.45, seed_min_score: 0.35, tau_pending: 0.48 };
    this.evidenceRefsByCase = {};
    this.compareData = null;

    this.sweeps = [];
    this.selectedSweepId = "";
    this.sweepData = null;

    this.trendViewMode = "chart";
    this.sweepViewMode = "chart";

    this.bucketFilter = "all";
    this.statusFilter = "all";
    this.searchQuery = "";

    this.activeJob = null;
    this.lastJobError = null;
    this._dismissedErrorJobId = "";
    this._errCopyTimer = null;
    this.submittingRun = false;
    this.submittingCp = false;
    this.cancellingJob = false;

    this._suitesSeq = 0;
    this._suiteDataSeq = 0;
    this._runCompareSeq = 0;
    this._sweepSeq = 0;
    this._casePreviewSeq = 0;
    this._nodePreviewCache = new Map();

    this._caseDialog = document.getElementById("eval-case-dialog");
    this._bindEvents();
  }

  _bindEvents() {
    const errCloseBtn = document.getElementById("eval-job-error-close");
    if (errCloseBtn) {
      errCloseBtn.addEventListener("click", () => {
        if (this.lastJobError && this.lastJobError.jobId) {
          this._dismissedErrorJobId = this.lastJobError.jobId;
        }
        this._clearJobError();
      });
    }
    const errCopyBtn = document.getElementById("eval-job-error-copy");
    if (errCopyBtn) {
      errCopyBtn.addEventListener("click", async () => {
        const text = (this.lastJobError && this.lastJobError.message) || "";
        if (!text) return;
        let ok = false;
        if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
          try {
            await navigator.clipboard.writeText(text);
            ok = true;
          } catch (_) {
            ok = false;
          }
        }
        if (!ok) {
          try {
            const ta = document.createElement("textarea");
            ta.value = text;
            ta.setAttribute("readonly", "");
            ta.className = "sr-only";
            document.body.append(ta);
            ta.select();
            ok = Boolean(document.execCommand("copy"));
            ta.remove();
          } catch (_) {
            ok = false;
          }
        }
        errCopyBtn.textContent = ok ? "Copied" : "Failed";
        if (this._errCopyTimer !== null) {
          window.clearTimeout(this._errCopyTimer);
        }
        this._errCopyTimer = window.setTimeout(() => {
          errCopyBtn.textContent = "Copy";
          this._errCopyTimer = null;
        }, 1500);
      });
    }

    document.getElementById("eval-suite-select").addEventListener("change", (e) => {
      this.selectedSuiteId = e.target.value;
      this.baseRunId = "";
      this.targetRunId = "";
      this._userClearedBase = false;
      this.selectedSweepId = "";
      this.sweepData = null;
      this.bucketFilter = "all";
      this._runCompareSeq += 1;
      this._sweepSeq += 1;
      this._loadSelectedSuiteData();
    });

    for (const btn of document.querySelectorAll("[data-eval-profile]")) {
      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        hideHelpPopover();
        const next = btn.getAttribute("data-eval-profile") || "realistic_post_sleep";
        if (next === this.selectedProfile) return;
        this.selectedProfile = next;
        this.bucketFilter = "all";
        this._renderProfileTabs();
        this._renderKpis();
        this._renderCasesTable();
        this._renderTrendChart();
        this._renderSweepChart();
      });
    }

    for (const btn of document.querySelectorAll("[data-eval-trend-view]")) {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-eval-trend-view") || "chart";
        if (mode === this.trendViewMode) return;
        this.trendViewMode = mode;
        this._syncChartViewPanels();
      });
    }

    for (const btn of document.querySelectorAll("[data-eval-sweep-view]")) {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-eval-sweep-view") || "chart";
        if (mode === this.sweepViewMode) return;
        this.sweepViewMode = mode;
        this._syncChartViewPanels();
      });
    }

    document.getElementById("eval-base-select").addEventListener("change", (e) => {
      this.baseRunId = e.target.value;
      this._userClearedBase = !this.baseRunId;
      if (!this.baseRunId && (this.statusFilter === "regressed" || this.statusFilter === "improved")) {
        this.statusFilter = "all";
        document.getElementById("eval-status-filter").value = "all";
      }
      this._loadRunAndCompare();
    });

    document.getElementById("eval-target-select").addEventListener("change", (e) => {
      this.targetRunId = e.target.value;
      if (this.baseRunId && this.baseRunId === this.targetRunId) {
        this.baseRunId = "";
        document.getElementById("eval-base-select").value = "";
      }
      this._loadRunAndCompare();
    });

    document.getElementById("eval-status-filter").addEventListener("change", (e) => {
      this.statusFilter = e.target.value;
      this._renderCasesTable();
    });

    document.getElementById("eval-case-search").addEventListener("input", (e) => {
      this.searchQuery = e.target.value || "";
      this._renderCasesTable();
    });

    document.getElementById("eval-sweep-select").addEventListener("change", (e) => {
      this.selectedSweepId = e.target.value;
      this._loadSelectedSweep();
    });

    document.getElementById("eval-trends-details").addEventListener("toggle", (e) => {
      if (e.target.open) {
        this._syncChartViewPanels();
        this._renderTrendChart();
        if (this.selectedSweepId && !this.sweepData) {
          this._loadSelectedSweep();
        } else {
          this._renderSweepChart();
        }
      }
    });

    // Launch popover tabs & controls
    const pop = document.getElementById("eval-run-popover");
    pop.addEventListener("beforetoggle", (event) => {
      if (event.newState === "open") {
        this._syncLaunchPopover();
      }
    });

    for (const btn of document.querySelectorAll("[data-eval-pop-tab]")) {
      btn.addEventListener("click", (event) => {
        const target = btn.getAttribute("data-eval-pop-tab") || "run";
        for (const tabBtn of document.querySelectorAll("[data-eval-pop-tab]")) {
          const active = tabBtn.getAttribute("data-eval-pop-tab") === target;
          tabBtn.classList.toggle("is-active", active);
          tabBtn.setAttribute("aria-selected", String(active));
        }
        for (const panel of document.querySelectorAll("[data-eval-pop-panel]")) {
          panel.hidden = panel.getAttribute("data-eval-pop-panel") !== target;
        }
        this._syncLaunchPopover();
        if (event.detail > 0) btn.blur();
      });
    }

    document.getElementById("eval-run-profile").addEventListener("change", () => {
      this._syncLaunchPopover();
    });
    document.getElementById("eval-run-mode").addEventListener("change", () => {
      this._syncLaunchPopover();
    });
    document.getElementById("eval-run-checkpoint").addEventListener("change", () => {
      this._syncLaunchPopover();
    });

    document.getElementById("eval-run-form").addEventListener("submit", (e) => {
      e.preventDefault();
      this._handleStartEvalRun();
    });

    for (const [id, errId] of [
      ["eval-cp-limit-batches", "eval-cp-limit-batches-err"],
      ["eval-cp-limit-cases", "eval-cp-limit-cases-err"],
      ["eval-cp-forgetting", "eval-cp-forgetting-err"],
    ]) {
      const inp = document.getElementById(id);
      inp.addEventListener("input", () => setFieldErr(inp, errId, ""));
    }

    document.getElementById("eval-cp-form").addEventListener("submit", (e) => {
      e.preventDefault();
      this._handleStartBuildCheckpoints();
    });

    document.getElementById("eval-cancel-btn").addEventListener("click", () => {
      this._handleCancelActiveJob();
    });

    // Case Inspector <dialog> close + stacked-safe light-dismiss fallback
    document.getElementById("eval-case-close").addEventListener("click", () => {
      if (this._caseDialog.open) this._caseDialog.close();
    });

    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (event) => {
        const rect = this._caseDialog.getBoundingClientRect();
        return (
          event.clientX < rect.left ||
          event.clientX > rect.right ||
          event.clientY < rect.top ||
          event.clientY > rect.bottom
        );
      };
      let pressedOutside = false;
      this._caseDialog.addEventListener("pointerdown", (event) => {
        const nodeDrawer = document.getElementById("node-drawer-dialog");
        if (nodeDrawer && nodeDrawer.open) {
          pressedOutside = false;
          return;
        }
        pressedOutside = outside(event);
      });
      this._caseDialog.addEventListener("pointerup", (event) => {
        const nodeDrawer = document.getElementById("node-drawer-dialog");
        if (nodeDrawer && nodeDrawer.open) {
          pressedOutside = false;
          return;
        }
        if (pressedOutside && outside(event)) {
          this._caseDialog.close();
        }
        pressedOutside = false;
      });
    }
  }

  _syncChartViewPanels() {
    for (const btn of document.querySelectorAll("[data-eval-trend-view]")) {
      const active = btn.getAttribute("data-eval-trend-view") === this.trendViewMode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    }
    const trChart = document.getElementById("eval-trend-chart-panel");
    const trTable = document.getElementById("eval-trend-table-panel");
    if (trChart) trChart.hidden = this.trendViewMode !== "chart";
    if (trTable) trTable.hidden = this.trendViewMode !== "table";

    for (const btn of document.querySelectorAll("[data-eval-sweep-view]")) {
      const active = btn.getAttribute("data-eval-sweep-view") === this.sweepViewMode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    }
    const swChart = document.getElementById("eval-sweep-chart-panel");
    const swTable = document.getElementById("eval-sweep-table-panel");
    if (swChart) swChart.hidden = this.sweepViewMode !== "chart";
    if (swTable) swTable.hidden = this.sweepViewMode !== "table";
  }

  syncStatus(statusPayload) {
    if (!statusPayload) return;
    this.profileInitialized = Boolean(statusPayload.initialized);
    this._syncLaunchPopover();
  }

  syncConfig(configPayload) {
    if (!configPayload) return;
    this.profileInitialized = Boolean(configPayload.initialized);
    const fc = configPayload.file_config || {};
    const rtVals =
      (configPayload.runtime_settings && configPayload.runtime_settings.values) || null;
    const rawMaxHist =
      rtVals && typeof rtVals.max_history_tokens === "number"
        ? rtVals.max_history_tokens
        : fc.projection && typeof fc.projection.max_history_tokens === "number"
          ? fc.projection.max_history_tokens
          : null;
    this.maxHistoryTokens = rawMaxHist;
    const solver = fc.solver_llm || {};
    const arch = fc.archivist_llm || {};
    this.llmStatus = {
      config_exists: Boolean(configPayload.config_exists),
      solver: {
        base_url: String(solver.base_url || ""),
        model: String(solver.model || ""),
        is_loopback: Boolean(solver.is_loopback),
        configured: Boolean(String(solver.base_url || "").trim() && String(solver.model || "").trim()),
      },
      archivist: {
        base_url: String(arch.base_url || ""),
        model: String(arch.model || ""),
        is_loopback: Boolean(arch.is_loopback),
        configured: Boolean(String(arch.base_url || "").trim() && String(arch.model || "").trim()),
      },
    };
    this._syncLaunchPopover();
    if (this.loaded) {
      this._refreshSuitesMetadataQuiet();
    }
  }

  async ensureLoaded() {
    if (this.loaded) return;
    await this.loadSuites();
  }

  async _refreshSuitesMetadataQuiet() {
    const seq = ++this._suitesSeq;
    try {
      const res = await listEvalSuites();
      if (seq !== this._suitesSeq) return;
      this.benchmarksDir = res.benchmarks_dir || this.benchmarksDir;
      this.profileInitialized = Boolean(res.profile_initialized);
      if (res.llm_status) this.llmStatus = res.llm_status;
      this.suites = Array.isArray(res.suites) ? res.suites : [];
      this._renderSuiteMeta();
      this._syncLaunchPopover();
    } catch (_) {
      // Best-effort refresh
    }
  }

  async loadSuites({ preferredSuiteId = null, preserveSelection = false } = {}) {
    const seq = ++this._suitesSeq;
    try {
      const res = await listEvalSuites();
      if (seq !== this._suitesSeq) return;
      this.loaded = true;
      this.benchmarksDir = res.benchmarks_dir || "";
      this.profileInitialized = Boolean(res.profile_initialized);
      if (res.llm_status) this.llmStatus = res.llm_status;
      this.suites = Array.isArray(res.suites) ? res.suites : [];

      const emptyEl = document.getElementById("eval-empty-state");
      const contentEl = document.getElementById("eval-content-wrap");
      const dirEl = document.getElementById("eval-empty-dir");
      dirEl.textContent = this.benchmarksDir || "%LOCALAPPDATA%\\ai-memory\\benchmarks";

      if (this.suites.length === 0) {
        emptyEl.hidden = false;
        contentEl.hidden = true;
        this.selectedSuiteId = "";
        this._renderSuiteMeta();
        return;
      }

      emptyEl.hidden = true;
      contentEl.hidden = false;

      const wanted = preferredSuiteId || this.selectedSuiteId;
      const found = this.suites.find((s) => s.suite_id === wanted);
      this.selectedSuiteId = found ? found.suite_id : this.suites[0].suite_id;

      const suiteSel = document.getElementById("eval-suite-select");
      suiteSel.replaceChildren();
      for (const s of this.suites) {
        const opt = document.createElement("option");
        opt.value = s.suite_id;
        opt.textContent = s.suite_id;
        suiteSel.append(opt);
      }
      suiteSel.value = this.selectedSuiteId;

      this._renderSuiteMeta();
      this._syncLaunchPopover();
      await this._loadSelectedSuiteData({ preserveSelection });
    } catch (err) {
      if (seq !== this._suitesSeq) return;
      this.onToast(`Failed to load benchmark suites: ${err.message}`, "error");
    }
  }

  _currentSuite() {
    return this.suites.find((s) => s.suite_id === this.selectedSuiteId) || null;
  }

  _renderSuiteMeta() {
    const metaEl = document.getElementById("eval-suite-meta");
    metaEl.replaceChildren();
    const s = this._currentSuite();
    if (!s) return;

    const addChip = (label, val, helpTopic = null) => {
      const chip = document.createElement("span");
      chip.className = "path-chip";
      const l = document.createElement("span");
      l.className = "path-chip-label";
      l.textContent = label;
      const v = document.createElement("span");
      v.className = "path-chip-value";
      v.textContent = String(val);
      chip.append(l, v);
      if (helpTopic) {
        chip.append(createHelpBtn(helpTopic, { subtle: true }));
      }
      metaEl.append(chip);
    };
    const addSep = () => {
      const sep = document.createElement("span");
      sep.className = "path-sep";
      sep.setAttribute("aria-hidden", "true");
      sep.textContent = "·";
      metaEl.append(sep);
    };

    const completeCps = (s.checkpoints || []).filter((c) => c.complete).length;
    addChip("Dataset:", s.dataset_version || "v1", "dataset_version");
    addSep();
    addChip("Cases:", s.cases_total);
    addSep();
    addChip("Runs:", s.runs_count);
    addSep();
    addChip("Checkpoints:", completeCps);
    metaEl.title = this.benchmarksDir;
  }

  async _loadSelectedSuiteData({ preserveSelection = false, forceTargetRunId = null, forceBaseRunId = undefined } = {}) {
    if (!this.selectedSuiteId) return;
    const seq = ++this._suiteDataSeq;
    try {
      const [runsRes, sweepsRes] = await Promise.all([
        listEvalRuns(this.selectedSuiteId),
        listEvalSweeps(this.selectedSuiteId),
      ]);
      if (seq !== this._suiteDataSeq) return;

      this.runs = Array.isArray(runsRes.runs) ? runsRes.runs : [];
      this.sweeps = Array.isArray(sweepsRes.sweeps) ? sweepsRes.sweeps : [];

      const runIds = new Set(this.runs.map((r) => r.run_id));
      if (forceTargetRunId && runIds.has(forceTargetRunId)) {
        this.targetRunId = forceTargetRunId;
      } else if (!preserveSelection || !runIds.has(this.targetRunId)) {
        this.targetRunId = this.runs.length > 0 ? this.runs[0].run_id : "";
      }

      if (forceBaseRunId !== undefined) {
        this.baseRunId =
          forceBaseRunId && runIds.has(forceBaseRunId) && forceBaseRunId !== this.targetRunId
            ? forceBaseRunId
            : "";
      } else if (!preserveSelection) {
        this.baseRunId =
          this.runs.length > 1 && this.runs[1].run_id !== this.targetRunId
            ? this.runs[1].run_id
            : "";
        this._userClearedBase = false;
      } else if (this.baseRunId && (!runIds.has(this.baseRunId) || this.baseRunId === this.targetRunId)) {
        this.baseRunId = "";
      }

      this._renderRunSelectors();
      this._renderSweepsSelector();
      this._renderTrendsSummaryHint();

      if (this.targetRunId) {
        await this._loadRunAndCompare();
      } else {
        this._runCompareSeq += 1;
        this.targetRunData = null;
        this.evidenceRefsByCase = {};
        this.compareData = null;
        this._renderProfileTabs();
        this._renderCompareWarnings();
        this._renderKpis();
        this._renderCasesTable();
        this._renderTrendChart();
      }

      const detailsOpen = document.getElementById("eval-trends-details").open;
      if (detailsOpen && this.selectedSweepId) {
        await this._loadSelectedSweep();
      } else {
        this._sweepSeq += 1;
      }
    } catch (err) {
      if (seq !== this._suiteDataSeq) return;
      this.onToast(`Failed to load suite data: ${err.message}`, "error");
    }
  }

  _renderRunSelectors() {
    const baseSel = document.getElementById("eval-base-select");
    const targetSel = document.getElementById("eval-target-select");
    baseSel.replaceChildren();
    targetSel.replaceChildren();

    const noneOpt = document.createElement("option");
    noneOpt.value = "";
    noneOpt.textContent = "— no comparison";
    baseSel.append(noneOpt);

    if (this.runs.length === 0) {
      const emptyOpt = document.createElement("option");
      emptyOpt.value = "";
      emptyOpt.textContent = "No runs";
      targetSel.append(emptyOpt);
      baseSel.disabled = true;
      targetSel.disabled = true;
      return;
    }

    baseSel.disabled = false;
    targetSel.disabled = false;

    for (const r of this.runs) {
      const lbl = formatRunOptionLabel(r);
      const fullTitle = formatRunFullTitle(r);
      const bOpt = document.createElement("option");
      bOpt.value = r.run_id;
      bOpt.textContent = lbl;
      bOpt.title = fullTitle;
      baseSel.append(bOpt);

      const tOpt = document.createElement("option");
      tOpt.value = r.run_id;
      tOpt.textContent = lbl;
      tOpt.title = fullTitle;
      targetSel.append(tOpt);
    }

    baseSel.value = this.baseRunId;
    targetSel.value = this.targetRunId;
    const baseObj = this.runs.find((r) => r.run_id === this.baseRunId);
    const targetObj = this.runs.find((r) => r.run_id === this.targetRunId);
    baseSel.title = baseObj ? formatRunFullTitle(baseObj) : "Baseline run for A/B comparison";
    targetSel.title = targetObj ? formatRunFullTitle(targetObj) : "Current run";
  }

  _renderSweepsSelector() {
    const sel = document.getElementById("eval-sweep-select");
    const emptyEl = document.getElementById("eval-sweep-empty");
    const contentEl = document.getElementById("eval-sweep-content");

    sel.replaceChildren();
    if (this.sweeps.length === 0) {
      this._sweepSeq += 1;
      sel.hidden = true;
      emptyEl.hidden = false;
      contentEl.hidden = true;
      this.selectedSweepId = "";
      this.sweepData = null;
      return;
    }

    sel.hidden = false;
    emptyEl.hidden = true;
    contentEl.hidden = false;
    for (const sw of this.sweeps) {
      const opt = document.createElement("option");
      opt.value = sw.sweep_id;
      const dt = formatShortDateTime(sw.created_at);
      opt.textContent = `${sw.param_name || sw.sweep_id}${dt ? ` · ${dt}` : ""}`;
      sel.append(opt);
    }
    const found = this.sweeps.find((s) => s.sweep_id === this.selectedSweepId);
    this.selectedSweepId = found ? found.sweep_id : pickDefaultSweepId(this.sweeps);
    sel.value = this.selectedSweepId;
    this.sweepData = null;
    this._renderSweepChart();
  }

  _renderTrendsSummaryHint() {
    const hint = document.getElementById("eval-trends-hint");
    const parts = [];
    const rCnt = this.runs.length;
    parts.push(`${rCnt} ${pluralRu(rCnt, "run", "runs")}`);
    if (this.sweeps.length > 0) {
      const sCnt = this.sweeps.length;
      parts.push(`${sCnt} ${pluralRu(sCnt, "sweep (1D)", "sweeps (1D)")}`);
    }
    hint.textContent = parts.join(" · ");
  }

  async _loadRunAndCompare() {
    if (!this.selectedSuiteId || !this.targetRunId) return;
    const seq = ++this._runCompareSeq;
    try {
      const promises = [getEvalRun(this.selectedSuiteId, this.targetRunId)];
      const doCompare = Boolean(this.baseRunId && this.baseRunId !== this.targetRunId);
      if (doCompare) {
        promises.push(
          compareEvalRuns(this.selectedSuiteId, {
            baseRunId: this.baseRunId,
            targetRunId: this.targetRunId,
          })
        );
      }
      const results = await Promise.all(promises);
      if (seq !== this._runCompareSeq) return;

      const runRes = results[0];
      this.targetRunData = runRes.run || null;
      this.retrievalThresholds =
        runRes.retrieval_thresholds && typeof runRes.retrieval_thresholds === "object"
          ? runRes.retrieval_thresholds
          : { tau_gate: 0.45, seed_min_score: 0.35, tau_pending: 0.48 };
      this.evidenceRefsByCase = runRes.evidence_refs_by_case || {};
      this.compareData = doCompare && results[1] ? results[1].compare : null;

      // Ensure selectedProfile exists in the explicitly selected targetRunData (NEVER switches targetRunId!)
      const availProfiles =
        this.targetRunData && Array.isArray(this.targetRunData.profiles)
          ? this.targetRunData.profiles
          : [];
      if (availProfiles.length > 0 && !availProfiles.includes(this.selectedProfile)) {
        this.selectedProfile = availProfiles[0];
        this.bucketFilter = "all";
      }

      this._renderProfileTabs();
      this._renderCompareWarnings();
      this._renderKpis();
      this._renderCasesTable();
      if (document.getElementById("eval-trends-details").open) {
        this._renderTrendChart();
        this._renderSweepChart();
      }
    } catch (err) {
      if (seq !== this._runCompareSeq) return;
      this.onToast(`Failed to load run: ${err.message}`, "error");
    }
  }

  async _loadSelectedSweep() {
    if (!this.selectedSuiteId || !this.selectedSweepId) return;
    const seq = ++this._sweepSeq;
    try {
      const res = await getEvalSweep(this.selectedSuiteId, this.selectedSweepId);
      if (seq !== this._sweepSeq) return;
      this.sweepData = res.sweep || null;
      this._renderSweepChart();
    } catch (err) {
      if (seq !== this._sweepSeq) return;
      this.sweepData = null;
      this._renderSweepChart();
      this.onToast(`Failed to load 1D sweep: ${err.message}`, "error");
    }
  }

  _renderProfileTabs() {
    const avail =
      this.targetRunData && Array.isArray(this.targetRunData.profiles)
        ? new Set(this.targetRunData.profiles)
        : null;
    for (const btn of document.querySelectorAll("[data-eval-profile]")) {
      const prof = btn.getAttribute("data-eval-profile") || "";
      const active = prof === this.selectedProfile;
      const isDisabled = avail !== null && avail.size > 0 && !avail.has(prof);
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
      btn.disabled = isDisabled;

      const wrap = btn.closest(".eval-profile-tab-wrap");
      if (wrap) {
        wrap.classList.toggle("is-disabled-tab", isDisabled);
        wrap.setAttribute(
          "data-help-topic",
          isDisabled ? "profile_disabled" : PROFILE_HELP_TOPICS[prof] || "profile_post_sleep"
        );
      }
    }
  }

  _renderCompareWarnings() {
    const box = document.getElementById("eval-compare-warn");
    const textEl = document.getElementById("eval-compare-warn-text");
    const helpBtn = document.getElementById("eval-compare-warn-help");
    const rawWarnings =
      this.compareData && Array.isArray(this.compareData.warnings)
        ? this.compareData.warnings
        : [];
    const warnings = rawWarnings.map(localizeCompareWarning).filter(Boolean);
    if (warnings.length === 0) {
      box.hidden = true;
      textEl.textContent = "";
      if (helpBtn) helpBtn.hidden = true;
      return;
    }
    box.hidden = false;
    textEl.textContent = warnings.join(" ");
    if (helpBtn) {
      const hasDirty = rawWarnings.some((w) => String(w).includes("dirty Git working tree"));
      helpBtn.hidden = !hasDirty;
    }
  }

  _renderKpis() {
    const grid = document.getElementById("eval-kpi-grid");
    const legendEl = document.getElementById("eval-kpi-legend");
    const noRuns = document.getElementById("eval-no-runs-notice");
    grid.replaceChildren();
    if (legendEl) {
      legendEl.replaceChildren();
      legendEl.hidden = true;
    }

    if (!this.targetRunData) {
      noRuns.hidden = false;
      grid.hidden = true;
      return;
    }
    noRuns.hidden = true;
    grid.hidden = false;

    const prof = this.selectedProfile;
    const summaries = this.targetRunData.profile_summaries || {};
    const curSummary = summaries[prof] || null;
    const cur = extractProfileMetrics(curSummary, prof);
    const ss = cur.solverSummary;
    const modDeltas = ss && Array.isArray(ss.module_deltas) ? ss.module_deltas : [];

    const cmpProf =
      this.compareData && this.compareData.profiles
        ? this.compareData.profiles[prof] || null
        : null;
    const baseSummary = cmpProf ? cmpProf.base_summary : null;
    const base = baseSummary ? extractProfileMetrics(baseSummary, prof) : null;

    const makeCard = ({
      label,
      helpTopic,
      value,
      deltaText,
      deltaTone = "neutral",
      supBadges = [],
      sub = "",
      primary = false,
    }) => {
      const card = document.createElement("div");
      card.className = primary ? "eval-kpi-card is-primary" : "eval-kpi-card";

      const headRow = document.createElement("div");
      headRow.className = "eval-kpi-head";
      if (helpTopic) {
        headRow.append(createHelpTerm(label, helpTopic, { className: "eval-kpi-label" }));
      } else {
        const lblEl = document.createElement("span");
        lblEl.className = "eval-kpi-label";
        lblEl.textContent = label;
        headRow.append(lblEl);
      }

      const valRow = document.createElement("div");
      valRow.className = "eval-kpi-value-row";

      const valEl = document.createElement("span");
      valEl.className = "eval-kpi-value";
      valEl.textContent = value;
      valRow.append(valEl);

      if (deltaText !== null) {
        const dEl = document.createElement("span");
        dEl.className = `eval-kpi-delta is-${deltaTone}`;
        dEl.textContent = deltaText;
        dEl.title = "Base L1 retriever comparison vs selected Base run";
        valRow.append(dEl);
      }

      card.append(headRow, valRow);

      if (supBadges.length > 0) {
        const supRow = document.createElement("div");
        supRow.className = "eval-kpi-sup-row";
        for (const sb of supBadges) {
          const item = document.createElement("span");
          item.className = `eval-kpi-sup is-${sb.tone || "accent"}`;
          item.title = sb.title || "";
          const idxSup = document.createElement("span");
          idxSup.className = "eval-kpi-sup-idx";
          idxSup.textContent = toSup(sb.index);
          const txt = document.createElement("span");
          txt.textContent = sb.text;
          item.append(idxSup, txt);
          supRow.append(item);
        }
        card.append(supRow);
      }

      if (sub) {
        const subEl = document.createElement("span");
        subEl.className = "eval-kpi-sub";
        subEl.textContent = sub;
        card.append(subEl);
      }
      grid.append(card);
    };

    const deltaFor = (curVal, baseVal, opts = {}, lowerIsBetter = false, showZero = false) => {
      if (curVal === null || baseVal === null) return { text: null, tone: "neutral" };
      const diff = curVal - baseVal;
      if (Math.abs(diff) < 1e-6) {
        return { text: showZero ? formatSigned(0, opts) : null, tone: "neutral" };
      }
      const text = formatSigned(diff, opts);
      const improved = lowerIsBetter ? diff < 0 : diff > 0;
      return { text, tone: improved ? "ok" : "danger" };
    };

    const toneForSigned = (val) => {
      if (typeof val !== "number" || !Number.isFinite(val) || Math.abs(val) < 1e-6) {
        return "neutral";
      }
      return val > 0 ? "ok" : "danger";
    };

    // Build superscript module badges dynamically from extensible `module_deltas`
    const compSups = [];
    const passSups = [];
    const factSups = [];
    const abSups = [];

    for (const mod of modDeltas) {
      const idx = mod.index;
      const modLabel = MODULE_LABELS[mod.id] || mod.label;
      if (typeof mod.composite_delta === "number") {
        const signStr = formatSigned(mod.composite_delta, { digits: 2 });
        compSups.push({
          index: idx,
          text: signStr,
          tone: toneForSigned(mod.composite_delta),
          title: `${modLabel}: total ${
            typeof mod.composite_value === "number" ? mod.composite_value.toFixed(2) : "—"
          } (${signStr} vs retriever)`,
        });
      }
      if (typeof mod.pass_value === "number") {
        const dStr =
          typeof mod.pass_delta === "number"
            ? formatSigned(mod.pass_delta, { digits: 1, multiply: 100, suffix: "pp" })
            : null;
        passSups.push({
          index: idx,
          text:
            mod.id === "solver_answer"
              ? formatPct(mod.pass_value)
              : dStr || formatPct(mod.pass_value),
          tone: toneForSigned(mod.pass_delta),
          title: `${modLabel}: ${formatPct(mod.pass_value)}${dStr ? ` (${dStr})` : ""}`,
        });
      }
      if (typeof mod.fact_cov_delta === "number") {
        const dStr = formatSigned(mod.fact_cov_delta, {
          digits: 1,
          multiply: 100,
          suffix: "pp",
        });
        factSups.push({
          index: idx,
          text: dStr,
          tone: toneForSigned(mod.fact_cov_delta),
          title: `${modLabel}: coverage ${formatPct(mod.fact_cov_value)} (${dStr})`,
        });
      }
      if (typeof mod.absent_clean_delta === "number") {
        const dStr = formatSigned(mod.absent_clean_delta, {
          digits: 1,
          multiply: 100,
          suffix: "pp",
        });
        abSups.push({
          index: idx,
          text: dStr,
          tone: toneForSigned(mod.absent_clean_delta),
          title: `${modLabel}: Clean TN ${formatPct(mod.absent_clean_value)} (${dStr})`,
        });
      }
    }

    const dComp = deltaFor(cur.composite, base ? base.composite : null, { digits: 2 }, false, true);
    const dPass = deltaFor(cur.passPrompt, base ? base.passPrompt : null, {
      digits: 1,
      multiply: 100,
      suffix: "pp",
    });
    const dFact = deltaFor(cur.factCov, base ? base.factCov : null, {
      digits: 1,
      multiply: 100,
      suffix: "pp",
    });
    const dSnr = deltaFor(cur.snr, base ? base.snr : null, {
      digits: 1,
      multiply: 100,
      suffix: "pp",
    });
    const dTn = deltaFor(cur.cleanTn, base ? base.cleanTn : null, {
      digits: 1,
      multiply: 100,
      suffix: "pp",
    });

    // 1. Composite (Primary)
    makeCard({
      label: "Composite (0–100)",
      helpTopic: "composite",
      value: cur.composite !== null ? cur.composite.toFixed(2) : "—",
      deltaText: dComp.text,
      deltaTone: dComp.tone,
      supBadges: compSups,
      primary: true,
    });

    // 2. Pass@Prompt (or recall-bs Pass)
    const passSub =
      prof !== "blind_spot_pending" &&
      passSups.length === 0 &&
      cur.passExpand !== null
        ? `Pass@Expand: ${formatPct(cur.passExpand)}`
        : "";
    makeCard({
      label: prof === "blind_spot_pending" ? "Pass (Pre-Sleep)" : "Pass@Prompt",
      helpTopic: "pass_prompt",
      value: formatPct(cur.passPrompt),
      deltaText: dPass.text,
      deltaTone: dPass.tone,
      supBadges: passSups,
      sub: passSub,
    });

    // 3. Fact Coverage
    makeCard({
      label: "Fact Coverage",
      helpTopic: "fact_coverage",
      value: formatPct(cur.factCov),
      deltaText: dFact.text,
      deltaTone: dFact.tone,
      supBadges: factSups,
    });

    // 4. Signal / Noise
    makeCard({
      label: "Signal / Noise",
      helpTopic: "signal_noise",
      value: formatPct(cur.snr),
      deltaText: dSnr.text,
      deltaTone: dSnr.tone,
      sub:
        cur.noiseTok !== null && cur.noiseTok > 0
          ? `Absent noise: ${Math.round(cur.noiseTok)} tok`
          : "",
    });

    // 5. Clean TN (Clean Refusals) — keep uniform single sub-line rhythm across all 5 KPIs
    const abSubParts = [];
    if (abSups.length === 0) {
      if (cur.cleanTn !== null && cur.absentCount > 0) {
        abSubParts.push(`${cur.absentCleanCount}/${cur.absentCount} clean`);
      }
    } else if (
      ss &&
      typeof ss.absent_non_smalltalk_count === "number" &&
      ss.absent_non_smalltalk_count > 0
    ) {
      const lastSup = abSups[abSups.length - 1];
      lastSup.text = `${lastSup.text} · ref. ${ss.absent_honest_refusal_count || 0}/${ss.absent_non_smalltalk_count}`;
    }
    makeCard({
      label: "Clean TN",
      helpTopic: "clean_refusals",
      value: formatPct(cur.cleanTn),
      deltaText: dTn.text,
      deltaTone: dTn.tone,
      supBadges: abSups,
      sub: abSubParts.join(" · "),
    });

    // Extensible 1-line module legend directly under KPI strip (visible only when modules exist)
    if (legendEl && modDeltas.length > 0) {
      legendEl.hidden = false;
      const baseItem = document.createElement("span");
      baseItem.className = "eval-kpi-legend-item is-base";
      baseItem.textContent = "Base: L1 retriever";
      legendEl.append(baseItem);

      for (const mod of modDeltas) {
        const modLabel = MODULE_LABELS[mod.id] || mod.label;
        const sep = document.createElement("span");
        sep.className = "eval-kpi-legend-sep";
        sep.setAttribute("aria-hidden", "true");
        sep.textContent = "·";

        const item = document.createElement("span");
        item.className = "eval-kpi-legend-item";
        const extraParts = [];
        if (mod.id === "expand_node") {
          if (typeof mod.calls_total === "number") {
            extraParts.push(`${mod.calls_total} ${pluralRu(mod.calls_total, "call", "calls")}`);
          }
          if (typeof mod.rescued_count === "number" && mod.rescued_count > 0) {
            extraParts.push(`rescued ${mod.rescued_count}`);
          }
        } else if (
          mod.id === "solver_answer" &&
          typeof mod.absent_non_smalltalk_count === "number" &&
          mod.absent_non_smalltalk_count > 0
        ) {
          extraParts.push(
            `honest refusals ${mod.absent_honest_refusal_count || 0}/${mod.absent_non_smalltalk_count}`
          );
        }
        const suffix = extraParts.length > 0 ? ` (${extraParts.join(", ")})` : "";
        item.textContent = `${toSup(mod.index)} ${modLabel}${suffix}`;
        legendEl.append(sep, item);
      }
    }
  }

  _renderCasesTable() {
    const bucketBar = document.getElementById("eval-bucket-filters");
    const tbody = document.getElementById("eval-cases-tbody");
    const emptyEl = document.getElementById("eval-cases-empty");
    const wrapEl = document.getElementById("eval-cases-table-wrap");
    const summaryEl = document.getElementById("eval-cases-summary");
    const depthTh = document.getElementById("eval-depth-col-th");
    const factsThBtn = document.getElementById("eval-facts-col-btn");
    const deltaTh = document.getElementById("eval-delta-col-th");
    const statusSel = document.getElementById("eval-status-filter");

    const prof = this.selectedProfile;
    const hideDepth = prof === "memory_only";
    if (depthTh) depthTh.hidden = hideDepth;

    const allRows =
      this.targetRunData &&
      this.targetRunData.profile_results &&
      Array.isArray(this.targetRunData.profile_results[prof])
        ? this.targetRunData.profile_results[prof]
        : [];

    const hasSolverRows = allRows.some((r) => Boolean(r && r.solver));
    if (factsThBtn) {
      factsThBtn.textContent = hasSolverRows ? "Facts / Ans" : "Facts, %";
    }

    const cmpProf =
      this.compareData && this.compareData.profiles
        ? this.compareData.profiles[prof] || null
        : null;
    const hasCompare = Boolean(
      cmpProf && this.baseRunId && this.baseRunId !== this.targetRunId
    );

    if (!hasCompare && (this.statusFilter === "regressed" || this.statusFilter === "improved")) {
      this.statusFilter = "all";
      statusSel.value = "all";
    }

    deltaTh.hidden = !hasCompare;
    for (const opt of statusSel.options) {
      if (opt.value === "regressed" || opt.value === "improved") {
        opt.disabled = !hasCompare;
      }
    }

    const transByCase = new Map();
    if (cmpProf && Array.isArray(cmpProf.transitions)) {
      for (const tr of cmpProf.transitions) {
        transByCase.set(tr.case_id, tr);
      }
    }

    const presentBuckets = [];
    const seenBuckets = new Set();
    for (const r of allRows) {
      const b = String(r.bucket || "");
      if (b && !seenBuckets.has(b)) {
        seenBuckets.add(b);
        presentBuckets.push(b);
      }
    }
    const bucketOrder = ["recall-long", "recall-short", "recall-bs", "absent", "external"];
    presentBuckets.sort((a, b) => {
      const ia = bucketOrder.indexOf(a);
      const ib = bucketOrder.indexOf(b);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });
    if (this.bucketFilter !== "all" && !seenBuckets.has(this.bucketFilter)) {
      this.bucketFilter = "all";
    }

    bucketBar.replaceChildren();
    const bucketChoices = ["all", ...presentBuckets];
    for (const bKey of bucketChoices) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "segmented-btn";
      btn.setAttribute("role", "tab");
      const active = this.bucketFilter === bKey;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
      btn.textContent = bKey === "all" ? "All" : bKey;
      btn.addEventListener("click", () => {
        this.bucketFilter = bKey;
        this._renderCasesTable();
      });
      bucketBar.append(btn);
    }

    const q = this.searchQuery.trim().toLowerCase();
    const filtered = allRows.filter((row) => {
      if (this.bucketFilter !== "all" && row.bucket !== this.bucketFilter) {
        return false;
      }
      const tr = transByCase.get(row.case_id);
      if (this.statusFilter === "failures" && !isFailureOutcome(row.outcome)) {
        return false;
      }
      if (this.statusFilter === "regressed" && (!tr || tr.direction !== "regressed")) {
        return false;
      }
      if (this.statusFilter === "improved" && (!tr || tr.direction !== "improved")) {
        return false;
      }
      if (q) {
        const hay = `${row.case_id} ${row.title || ""} ${row.outcome || ""} ${row.bucket || ""} ${row.absent_subtype || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const sumParts = [];
    if (filtered.length !== allRows.length) {
      sumParts.push(`${filtered.length} of ${allRows.length}`);
    }
    if (cmpProf) {
      const impStr =
        cmpProf.improved_count > 0 ? `+${cmpProf.improved_count} impr.` : "0 impr.";
      const regStr =
        cmpProf.regressed_count > 0 ? `−${cmpProf.regressed_count} regr.` : "0 regr.";
      sumParts.push(impStr, regStr);
    } else if (sumParts.length === 0) {
      sumParts.push(`${allRows.length} ${allRows.length === 1 ? "case" : "cases"}`);
    }
    summaryEl.textContent = sumParts.join(" · ");

    tbody.replaceChildren();
    if (filtered.length === 0) {
      emptyEl.hidden = false;
      wrapEl.hidden = true;
      return;
    }
    emptyEl.hidden = true;
    wrapEl.hidden = false;

    for (const row of filtered) {
      const trEl = document.createElement("tr");
      trEl.className = "eval-case-row";

      // Col 1: Case title + quiet case_id + structured hover preview popover
      const thCase = document.createElement("th");
      thCase.scope = "row";
      const openBtn = document.createElement("button");
      openBtn.type = "button";
      openBtn.className = "eval-case-open-btn";
      const titleSpan = document.createElement("span");
      titleSpan.className = "eval-case-name";
      titleSpan.textContent = row.title || row.case_id;
      const idSpan = document.createElement("span");
      idSpan.className = "eval-case-id";
      idSpan.textContent = row.case_id;
      openBtn.append(titleSpan, idSpan);
      openBtn.addEventListener("click", () => {
        hideHelpPopover();
        this._openCaseDialog(row);
      });

      bindPreviewPopover(openBtn, () => {
        const s = row.solver || null;
        const meta = OUTCOME_META[row.outcome] || { label: row.outcome || "—" };
        const sections = [
          {
            label: "Prompt (T₀)",
            text: truncateText(row.query_prompt || "—", 180),
          },
          {
            label: "L1 Retriever",
            text: `${meta.label} · Gate ${Number(row.gate_score || 0).toFixed(2)} · ${formatInt(row.injected_tokens ?? 0)} tok`,
          },
        ];
        if (s) {
          const expCnt = Array.isArray(s.expanded_node_ids) ? s.expanded_node_ids.length : 0;
          const solverBits = [];
          if (expCnt > 0) solverBits.push(`expand_node ×${expCnt}`);
          if (s.rescued_by_expand) solverBits.push("rescued via expand");
          if (typeof s.answer_fact_coverage === "number") {
            solverBits.push(`answer ${Math.round(s.answer_fact_coverage * 100)}%`);
          } else if (row.category === "absent" && s.refusal_detected) {
            solverBits.push("honest refusal");
          }
          sections.push({
            label: `Solver Answer${solverBits.length ? ` (${solverBits.join(" · ")})` : ""}`,
            text: truncateText(s.answer || "—", 180),
          });
        }
        return {
          title: row.title || row.case_id,
          badge: row.bucket || "",
          sections,
        };
      });

      thCase.append(openBtn);

      // Col 2: Bucket (+ quiet absent_subtype)
      const tdBucket = document.createElement("td");
      const bMain = document.createElement("span");
      bMain.className = "eval-bucket-main";
      bMain.textContent = row.bucket || "—";
      tdBucket.append(bMain);
      if (row.bucket === "absent" && row.absent_subtype) {
        const bSub = document.createElement("span");
        bSub.className = "eval-bucket-sub";
        bSub.textContent = SUBTYPE_LABELS[row.absent_subtype] || row.absent_subtype;
        bSub.title = row.absent_subtype;
        tdBucket.append(bSub);
      }

      // Col 3: Distance tokens (hidden on memory_only where history = 0)
      const tdDist = document.createElement("td");
      tdDist.className = "num-cell";
      if (hideDepth) {
        tdDist.hidden = true;
      } else {
        const distTok =
          row.distance && typeof row.distance.distance_tokens === "number"
            ? row.distance.distance_tokens
            : null;
        tdDist.textContent = distTok !== null ? formatInt(distTok) : "—";
      }

      // Col 4: Outcome / Failure reason + compact +Solver expand_node note
      const tdOutcome = document.createElement("td");
      const outStack = document.createElement("div");
      outStack.className = "eval-outcome-stack";
      const s = row.solver || null;
      const expCnt =
        s && Array.isArray(s.expanded_node_ids) ? s.expanded_node_ids.length : 0;
      const showExpandNote = Boolean(s && (expCnt > 0 || s.rescued_by_expand));
      outStack.append(createOutcomePill(row.outcome, { compactBeacon: showExpandNote }));

      if (showExpandNote) {
        const expBadge = document.createElement("span");
        expBadge.className = s.rescued_by_expand
          ? "eval-solver-chip is-rescued"
          : "eval-solver-chip";
        expBadge.textContent = s.rescued_by_expand
          ? `expand ×${expCnt} · rescued`
          : `expand ×${expCnt}`;
        outStack.append(expBadge);
      }
      tdOutcome.append(outStack);

      if (row.outcome === "HIT_HISTORY_ONLY" && row.l1_failure_reason) {
        const subReason = document.createElement("span");
        subReason.className = "eval-outcome-sub";
        subReason.textContent = `L1: ${row.l1_failure_reason}`;
        tdOutcome.append(subReason);
      }

      // Col 5: Fact % (+ Solver answer coverage / honest refusal beneath on +Solver runs)
      const tdFact = document.createElement("td");
      tdFact.className = "num-cell";
      const baseFactSpan = document.createElement("span");
      baseFactSpan.textContent =
        typeof row.fact_coverage_direct === "number"
          ? String(Math.round(row.fact_coverage_direct * 100))
          : "—";
      tdFact.append(baseFactSpan);
      if (s) {
        if (typeof s.answer_fact_coverage === "number") {
          const ansSub = document.createElement("span");
          ansSub.className =
            s.answer_passed ? "eval-fact-solver-sub is-ok" : "eval-fact-solver-sub";
          ansSub.textContent = `Ans: ${Math.round(s.answer_fact_coverage * 100)}`;
          tdFact.append(ansSub);
        } else if (row.category === "absent" && row.absent_subtype !== "small_talk") {
          const refSub = document.createElement("span");
          refSub.className = s.refusal_detected
            ? "eval-fact-solver-sub is-ok"
            : "eval-fact-solver-sub is-warn";
          refSub.textContent = s.refusal_detected ? "Refused ✓" : "No refusal";
          tdFact.append(refSub);
        } else if (row.category === "absent" && row.absent_subtype === "small_talk") {
          const stSub = document.createElement("span");
          stSub.className = "eval-fact-solver-sub";
          stSub.textContent = "Small talk";
          tdFact.append(stSub);
        }
      }

      // Col 6: Injected tokens
      const tdTok = document.createElement("td");
      tdTok.className = "num-cell";
      tdTok.textContent = formatInt(row.injected_tokens ?? 0);

      trEl.append(thCase, tdBucket, tdDist, tdOutcome, tdFact, tdTok);

      // Col 7: Delta vs base (right-aligned for consistent tabular rhythm)
      if (hasCompare) {
        const tdDelta = document.createElement("td");
        tdDelta.className = "num-cell";
        const tr = transByCase.get(row.case_id);
        if (!tr) {
          tdDelta.textContent = "—";
        } else if (tr.direction === "improved") {
          const pill = document.createElement("span");
          pill.className = "eval-delta-badge is-ok";
          pill.textContent = "↑ Impr.";
          pill.title = `${tr.base_outcome} → ${tr.target_outcome}`;
          tdDelta.append(pill);
        } else if (tr.direction === "regressed") {
          const pill = document.createElement("span");
          pill.className = "eval-delta-badge is-danger";
          pill.textContent = "↓ Regr.";
          pill.title = `${tr.base_outcome} → ${tr.target_outcome}`;
          tdDelta.append(pill);
        } else if (tr.status === "added") {
          const pill = document.createElement("span");
          pill.className = "eval-delta-badge is-neutral";
          pill.textContent = "New";
          tdDelta.append(pill);
        } else {
          const muted = document.createElement("span");
          muted.className = "eval-delta-flat";
          muted.textContent = "—";
          tdDelta.append(muted);
        }
        trEl.append(tdDelta);
      }

      trEl.addEventListener("click", (evt) => {
        if (evt.target.closest("button")) return;
        hideHelpPopover();
        this._openCaseDialog(row);
      });

      tbody.append(trEl);
    }
  }

  // ---------------------------------------------------------------------------
  // Interactive SVG charts: fixed 4 base lines + optional Solver line, collision-free X,
  // stable CSS Grid hover bar, and visible bottom legend
  // ---------------------------------------------------------------------------

  _renderInteractiveLineChart({
    wrapEl,
    hoverBarEl,
    legendEl,
    points,
    series,
    yLabel,
    xTitlePrefix = "",
    emptyMessage = "Not enough data to render chart.",
    initialIndex = null,
    onActiveIndexChange = null,
  }) {
    wrapEl.replaceChildren();
    hoverBarEl.replaceChildren();
    if (legendEl) legendEl.replaceChildren();

    if (!points || points.length === 0) {
      const p = document.createElement("p");
      p.className = "review-empty";
      p.textContent = emptyMessage;
      wrapEl.append(p);
      return;
    }

    const W = 540;
    const H = 216;
    const padL = 50;
    const padR = 24;
    const padT = 16;
    const padB = 30;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const yMax = 105;

    const svg = svgEl("svg", {
      class: "eval-chart-svg",
      viewBox: `0 0 ${W} ${H}`,
      role: "img",
      "aria-label": `${yLabel}: ${points.length} points`,
    });

    const yTicks = [0, 25, 50, 75, 100];
    const yAtRaw = (val) => {
      const clamped = Math.max(0, Math.min(yMax, val));
      return padT + plotH - (clamped / yMax) * plotH;
    };
    for (const yv of yTicks) {
      const y = yAtRaw(yv);
      svg.append(
        svgEl("line", {
          x1: padL,
          y1: y.toFixed(1),
          x2: W - padR,
          y2: y.toFixed(1),
          class: "eval-chart-grid",
        })
      );
      const t = svgEl("text", {
        x: padL - 8,
        y: (y + 3.5).toFixed(1),
        class: "eval-chart-tick eval-chart-tick-y",
      });
      t.textContent = String(yv);
      svg.append(t);
    }

    const yAxisText = svgEl("text", {
      x: 13,
      y: (padT + plotH / 2).toFixed(1),
      transform: `rotate(-90 13 ${(padT + plotH / 2).toFixed(1)})`,
      class: "eval-chart-axis-label",
    });
    yAxisText.textContent = yLabel;
    svg.append(yAxisText);

    const xAt = (idx) => {
      if (points.length === 1) return padL + plotW / 2;
      return padL + (idx / (points.length - 1)) * plotW;
    };

    const yAtSeries = (pt, s) => {
      const v = pt.values[s.key];
      const base = yAtRaw(v);
      if (s.overlapOffsetPx) {
        const otherKeys = series.filter((o) => o.key !== s.key && o.overlapOffsetPx !== undefined);
        const collides = otherKeys.some((o) => {
          const ov = pt.values[o.key];
          return typeof ov === "number" && Math.abs(ov - v) < 1.2;
        });
        if (collides) return base + s.overlapOffsetPx;
      }
      return base;
    };

    const crosshair = svgEl("line", {
      x1: xAt(points.length - 1).toFixed(1),
      y1: padT,
      x2: xAt(points.length - 1).toFixed(1),
      y2: padT + plotH,
      class: "eval-chart-crosshair",
    });
    svg.append(crosshair);

    const haloCircles = [];
    for (const s of series) {
      const coords = [];
      for (let i = 0; i < points.length; i++) {
        const v = points[i].values[s.key];
        if (typeof v === "number" && Number.isFinite(v)) {
          coords.push({ i, x: xAt(i), y: yAtSeries(points[i], s), v });
        }
      }
      const styleCls = s.dashdot
        ? " is-dashdot"
        : s.dotted
          ? " is-dotted"
          : s.dashed
            ? " is-dashed"
            : "";
      if (coords.length >= 2) {
        const d = coords
          .map((c, j) => `${j === 0 ? "M" : "L"}${c.x.toFixed(1)} ${c.y.toFixed(1)}`)
          .join(" ");
        svg.append(
          svgEl("path", {
            d,
            class: `eval-chart-line is-${s.tone}${styleCls}`,
          })
        );
      }
      for (const c of coords) {
        if (s.diamond) {
          const r = 4.2;
          const pts = `${c.x.toFixed(1)},${(c.y - r).toFixed(1)} ${(c.x + r).toFixed(1)},${c.y.toFixed(1)} ${c.x.toFixed(1)},${(c.y + r).toFixed(1)} ${(c.x - r).toFixed(1)},${c.y.toFixed(1)}`;
          svg.append(
            svgEl("polygon", {
              points: pts,
              class: `eval-chart-dot is-${s.tone}`,
            })
          );
        } else {
          svg.append(
            svgEl("circle", {
              cx: c.x.toFixed(1),
              cy: c.y.toFixed(1),
              r: s.ringDot ? 2.9 : s.dashed || s.dashdot ? 2.4 : 3.4,
              class: `eval-chart-dot is-${s.tone}${s.ringDot ? " is-ring" : ""}`,
            })
          );
        }
      }
      const halo = svgEl("circle", {
        cx: xAt(points.length - 1).toFixed(1),
        cy: padT,
        r: 5.2,
        class: `eval-chart-halo is-${s.tone}`,
      });
      halo.setAttribute("visibility", "hidden");
      svg.append(halo);
      haloCircles.push({ series: s, el: halo });
    }

    // Collision-free X tick labels based on generous pixel slot width (never crowds or clips)
    const minSlotPx = 104;
    const maxLabels = Math.max(2, Math.floor(plotW / minSlotPx) + 1);
    const labelStep =
      points.length > maxLabels ? Math.ceil((points.length - 1) / (maxLabels - 1)) : 1;
    let lastDrawnX = -Infinity;
    const lastIdx = points.length - 1;
    const lastX = xAt(lastIdx);

    for (let i = 0; i < points.length; i++) {
      const isFirst = i === 0;
      const isLast = i === lastIdx;
      if (!isFirst && !isLast && i % labelStep !== 0) continue;
      const cx = xAt(i);
      if (!isFirst && cx - lastDrawnX < minSlotPx * 0.82) continue;
      if (!isLast && !isFirst && lastX - cx < minSlotPx * 0.82) continue;

      let anchorCls = "eval-chart-tick-x";
      if (points.length >= 2 && isFirst) {
        anchorCls = "eval-chart-tick-x-start";
      } else if (points.length >= 2 && isLast) {
        anchorCls = "eval-chart-tick-x-end";
      }
      const t = svgEl("text", {
        x: cx.toFixed(1),
        y: H - 8,
        class: `eval-chart-tick ${anchorCls}`,
      });
      t.textContent = truncateText(points[i].xLabel, 14);
      svg.append(t);
      lastDrawnX = cx;
    }

    // Build single unified hover/legend bar once (0 layout shifts, 0 duplicate bottom legend!)
    const hoverTitle = document.createElement("span");
    hoverTitle.className = "eval-hover-title";
    const hoverHead = document.createElement("div");
    hoverHead.className = "eval-hover-head";
    hoverHead.append(hoverTitle);

    const hoverGrid = document.createElement("div");
    hoverGrid.className = "eval-hover-grid";
    const metricValEls = new Map();
    for (const s of series) {
      const cell = document.createElement("span");
      cell.className = "eval-hover-metric";
      const dot = document.createElement("span");
      const dCls = s.dashdot
        ? " is-dashdot"
        : s.dotted
          ? " is-dotted"
          : s.dashed
            ? " is-dashed"
            : s.diamond
              ? " is-diamond"
              : "";
      dot.className = `eval-legend-dot is-${s.tone}${dCls}`;
      dot.setAttribute("aria-hidden", "true");
      const lbl = document.createElement("span");
      lbl.className = "eval-hover-metric-lbl";
      lbl.textContent = `${s.label}:`;
      const valEl = document.createElement("span");
      valEl.className = "eval-hover-metric-val";
      valEl.textContent = "—";
      cell.append(dot, lbl, valEl);
      hoverGrid.append(cell);
      metricValEls.set(s.key, valEl);
    }
    hoverBarEl.append(hoverHead, hoverGrid);

    // Keep bottom legend hidden to eliminate redundant duplicate legend rows
    if (legendEl) {
      legendEl.hidden = true;
    }

    const renderReadout = (idx) => {
      const pt = points[idx];
      if (!pt) return;
      const x = xAt(idx);
      crosshair.setAttribute("x1", x.toFixed(1));
      crosshair.setAttribute("x2", x.toFixed(1));

      for (const h of haloCircles) {
        const v = pt.values[h.series.key];
        if (typeof v === "number" && Number.isFinite(v)) {
          h.el.setAttribute("cx", x.toFixed(1));
          h.el.setAttribute("cy", yAtSeries(pt, h.series).toFixed(1));
          h.el.setAttribute("visibility", "visible");
        } else {
          h.el.setAttribute("visibility", "hidden");
        }
      }

      const baseTitle = xTitlePrefix ? `${xTitlePrefix}${pt.fullLabel}` : pt.fullLabel;
      hoverTitle.textContent = pt.extraText ? `${baseTitle} · ${pt.extraText}` : baseTitle;

      for (const s of series) {
        const valEl = metricValEls.get(s.key);
        if (!valEl) continue;
        const v = pt.values[s.key];
        valEl.textContent =
          typeof v === "number" && Number.isFinite(v)
            ? `${v.toFixed(s.digits ?? 1)}${s.suffix || ""}`
            : "—";
      }

      if (typeof onActiveIndexChange === "function") {
        onActiveIndexChange(idx);
      }
    };

    const sliceW = points.length > 1 ? plotW / (points.length - 1) : plotW;
    for (let i = 0; i < points.length; i++) {
      const cx = xAt(i);
      const rx = Math.max(padL, cx - sliceW / 2);
      const rw = Math.min(W - padR - rx, sliceW);
      const hit = svgEl("rect", {
        x: rx.toFixed(1),
        y: padT,
        width: Math.max(12, rw).toFixed(1),
        height: plotH,
        class: "eval-chart-hit",
        tabindex: "0",
        "aria-label": points[i].fullLabel,
      });
      hit.addEventListener("pointerenter", () => renderReadout(i));
      hit.addEventListener("focus", () => renderReadout(i));
      svg.append(hit);
    }

    const defaultIdx =
      typeof initialIndex === "number" && initialIndex >= 0 && initialIndex < points.length
        ? initialIndex
        : points.length - 1;

    svg.addEventListener("pointerleave", () => renderReadout(defaultIdx));
    wrapEl.append(svg);
    renderReadout(defaultIdx);
  }

  _baseChartSeries() {
    // Fixed 4 base lines across ALL runs & 1D sweeps (never changes set of lines!)
    return [
      { key: "composite", label: "Composite", shortLabel: "Comp", tone: "accent", digits: 2 },
      {
        key: "pass",
        label: "Pass@Prompt",
        shortLabel: "Pass",
        tone: "ok",
        digits: 1,
        suffix: "%",
        dashed: true,
        overlapOffsetPx: -2.8,
      },
      {
        key: "tn",
        label: "Clean TN",
        shortLabel: "Clean",
        tone: "tn",
        digits: 1,
        suffix: "%",
        dotted: true,
        ringDot: true,
        overlapOffsetPx: 2.6,
      },
      {
        key: "snr",
        label: "Signal / Noise",
        shortLabel: "S/N",
        tone: "warn",
        digits: 1,
        suffix: "%",
        dashdot: true,
      },
    ];
  }

  _renderTrendChart() {
    const prof = this.selectedProfile;
    const periodEl = document.getElementById("eval-trend-period");
    const tbody = document.getElementById("eval-runs-history-tbody");

    const matching = this.runs.filter(
      (r) => r.profile_summaries && r.profile_summaries[prof]
    );
    const chrono = [...matching].reverse().slice(-15);

    periodEl.textContent = `· ${PROFILE_LABELS[prof] || prof}`;

    let anySolverPoint = false;
    const compactRunAxisLabel = (r) => {
      const raw = r.label || formatRunShortLabel(r, 14);
      const stripped = raw
        .replace(/^step\d+-/i, "")
        .replace(/^v\d+\.\d+\.\d+-/i, "")
        .replace(/-post-sleep$/i, "");
      return truncateText(stripped || raw, 13);
    };
    const points = chrono.map((r) => {
      const m = extractProfileMetrics(r.profile_summaries[prof], prof);
      const solverAns =
        m.solverSummary && typeof m.solverSummary.answer_pass_rate === "number"
          ? m.solverSummary.answer_pass_rate * 100
          : null;
      if (solverAns !== null) anySolverPoint = true;
      return {
        runId: r.run_id,
        xLabel: compactRunAxisLabel(r),
        fullLabel: formatRunFullTitle(r),
        values: {
          composite: m.composite,
          pass: m.passPrompt !== null ? m.passPrompt * 100 : null,
          tn: m.cleanTn !== null ? m.cleanTn * 100 : null,
          snr: m.snr !== null ? m.snr * 100 : null,
          solver: solverAns,
        },
        extraText: r.mode === "retrieval_and_solver" ? "+Solver" : "0 LLM",
      };
    });

    tbody.replaceChildren();
    const rowByRunId = new Map();
    for (const r of matching.slice(0, 15)) {
      const m = extractProfileMetrics(r.profile_summaries[prof], prof);
      const tr = document.createElement("tr");

      const th = document.createElement("th");
      th.scope = "row";
      th.title = formatRunFullTitle(r);
      const primaryName = document.createElement("span");
      primaryName.className = "eval-mini-name";
      primaryName.textContent = r.label || formatRunShortLabel(r, 18);
      const subMeta = document.createElement("span");
      subMeta.className = "eval-mini-sub";
      subMeta.textContent = formatCompactCommit(r);
      th.append(primaryName, subMeta);

      const tdMode = document.createElement("td");
      tdMode.textContent = MODE_LABELS[r.mode] || r.mode || "—";

      const tdComp = document.createElement("td");
      tdComp.className = "num-cell";
      tdComp.textContent = m.composite !== null ? m.composite.toFixed(2) : "—";

      const tdPass = document.createElement("td");
      tdPass.className = "num-cell";
      tdPass.textContent =
        m.passPrompt !== null ? (m.passPrompt * 100).toFixed(1) : "—";

      const tdSnr = document.createElement("td");
      tdSnr.className = "num-cell";
      tdSnr.textContent = m.snr !== null ? (m.snr * 100).toFixed(1) : "—";

      const tdTn = document.createElement("td");
      tdTn.className = "num-cell";
      tdTn.textContent =
        m.cleanTn !== null ? (m.cleanTn * 100).toFixed(1) : "—";

      tr.append(th, tdMode, tdComp, tdPass, tdSnr, tdTn);
      tbody.append(tr);
      rowByRunId.set(r.run_id, tr);
    }

    const series = this._baseChartSeries();
    if (anySolverPoint) {
      series.push({
        key: "solver",
        label: "Solver Answer",
        shortLabel: "Solver",
        tone: "solver",
        digits: 1,
        suffix: "%",
        diamond: true,
      });
    }

    const targetPointIdx = points.findIndex((p) => p.runId === this.targetRunId);

    this._renderInteractiveLineChart({
      wrapEl: document.getElementById("eval-trend-chart-wrap"),
      hoverBarEl: document.getElementById("eval-trend-hover-bar"),
      legendEl: document.getElementById("eval-trend-legend"),
      points,
      initialIndex: targetPointIdx >= 0 ? targetPointIdx : points.length - 1,
      series,
      yLabel: "Score / %",
      emptyMessage: "No saved runs for the selected profile yet.",
      onActiveIndexChange: (idx) => {
        const activeId = points[idx] ? points[idx].runId : null;
        for (const [rid, tr] of rowByRunId.entries()) {
          tr.classList.toggle("is-hovered", rid === activeId);
        }
      },
    });
  }

  _renderSweepChart() {
    const tbody = document.getElementById("eval-sweep-tbody");
    const sw = this.sweepData;

    if (!sw || !Array.isArray(sw.points)) {
      tbody.replaceChildren();
      document.getElementById("eval-sweep-chart-wrap").replaceChildren();
      document.getElementById("eval-sweep-hover-bar").replaceChildren();
      document.getElementById("eval-sweep-legend").replaceChildren();
      return;
    }

    const prof = this.selectedProfile;
    const sampleProfiles = sw.points[0] && sw.points[0].profiles ? Object.keys(sw.points[0].profiles) : [];
    const effProf = sampleProfiles.includes(prof) ? prof : sampleProfiles[0] || prof;

    // Uniform decimal precision for numeric 1D sweep X ticks (e.g. 0.30, 0.38, 0.45, 0.60)
    const numericDecimals = sw.points.reduce((maxD, pt) => {
      if (typeof pt.value === "number" && Number.isFinite(pt.value) && !Number.isInteger(pt.value)) {
        const dec = String(pt.value).split(".")[1] || "";
        return Math.max(maxD, Math.min(3, dec.length));
      }
      return maxD;
    }, 0);
    const fmtSweepVal = (v) =>
      typeof v === "number" && Number.isFinite(v) && numericDecimals > 0
        ? v.toFixed(numericDecimals)
        : String(v);

    const points = sw.points.map((pt) => {
      const pd = (pt.profiles && pt.profiles[effProf]) || {};
      const pos =
        effProf === "blind_spot_pending" ? pd.recall_bs || {} : pd.recall_long || {};
      const passRate = typeof pos.pass_prompt_rate === "number" ? pos.pass_prompt_rate * 100 : null;
      const snrRate = typeof pos.mean_snr === "number" ? pos.mean_snr * 100 : null;
      const tnRate = typeof pd.absent_zero_inject === "number" ? pd.absent_zero_inject * 100 : null;
      const margin = typeof pd.margin === "number" ? pd.margin : null;
      const valStr = fmtSweepVal(pt.value);
      return {
        xLabel: valStr,
        fullLabel: `${sw.param_name} = ${valStr}`,
        values: {
          composite: typeof pd.composite_score === "number" ? pd.composite_score : null,
          pass: passRate,
          tn: tnRate,
          snr: snrRate,
        },
        extraText: margin !== null ? `margin ${margin >= 0 ? "+" : "−"}${Math.abs(margin).toFixed(3)}` : "",
        _raw: { value: pt.value, pd, pos },
      };
    });

    tbody.replaceChildren();
    const sweepRows = [];
    for (const pt of points) {
      const { value, pd, pos } = pt._raw;
      const tr = document.createElement("tr");

      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = String(value);

      const tdComp = document.createElement("td");
      tdComp.className = "num-cell";
      tdComp.textContent =
        typeof pd.composite_score === "number" ? pd.composite_score.toFixed(2) : "—";

      const tdPass = document.createElement("td");
      tdPass.className = "num-cell";
      tdPass.textContent =
        typeof pos.pass_prompt_rate === "number"
          ? (pos.pass_prompt_rate * 100).toFixed(1)
          : "—";

      const tdSnr = document.createElement("td");
      tdSnr.className = "num-cell";
      tdSnr.textContent =
        typeof pos.mean_snr === "number" ? (pos.mean_snr * 100).toFixed(1) : "—";

      const tdTn = document.createElement("td");
      tdTn.className = "num-cell";
      tdTn.textContent =
        typeof pd.absent_zero_inject === "number"
          ? (pd.absent_zero_inject * 100).toFixed(1)
          : "—";

      const tdMargin = document.createElement("td");
      tdMargin.className = "num-cell";
      tdMargin.textContent =
        typeof pd.margin === "number"
          ? `${pd.margin >= 0 ? "+" : "−"}${Math.abs(pd.margin).toFixed(3)}`
          : "—";

      tr.append(th, tdComp, tdPass, tdSnr, tdTn, tdMargin);
      tbody.append(tr);
      sweepRows.push(tr);
    }

    this._renderInteractiveLineChart({
      wrapEl: document.getElementById("eval-sweep-chart-wrap"),
      hoverBarEl: document.getElementById("eval-sweep-hover-bar"),
      legendEl: document.getElementById("eval-sweep-legend"),
      points,
      series: this._baseChartSeries(),
      yLabel: "Score / %",
      emptyMessage: "No points available in the selected 1D sweep.",
      onActiveIndexChange: (idx) => {
        sweepRows.forEach((tr, rIdx) => {
          tr.classList.toggle("is-hovered", rIdx === idx);
        });
      },
    });
  }

  // ---------------------------------------------------------------------------
  // Launch popover sync & job submission
  // ---------------------------------------------------------------------------

  _syncLaunchPopover() {
    const suite = this._currentSuite();
    const jobRunning = Boolean(this.activeJob && this.activeJob.status === "running");

    const runProf = document.getElementById("eval-run-profile").value;
    const runMode = document.getElementById("eval-run-mode").value;
    const cpWrap = document.getElementById("eval-run-cp-wrap");
    const cpSel = document.getElementById("eval-run-checkpoint");
    const cpNote = document.getElementById("eval-run-cp-note");
    const solverLine = document.getElementById("eval-solver-llm-line");
    const profHint = document.getElementById("eval-run-profile-hint");
    const runHint = document.getElementById("eval-run-disabled-hint");
    const runSubmit = document.getElementById("eval-run-submit");

    if (profHint) {
      profHint.textContent = PROFILE_RUN_HINTS[runProf] || "";
    }

    const needCp = runProf !== "blind_spot_pending";
    const prevSelectedCp = cpSel.value;
    const completeCps = suite
      ? (suite.checkpoints || []).filter((c) => c.complete)
      : [];

    cpSel.replaceChildren();
    if (completeCps.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No ready checkpoints";
      cpSel.append(opt);
    } else {
      for (const cp of completeCps) {
        const opt = document.createElement("option");
        opt.value = cp.fingerprint;
        const dt = formatShortDateTime(cp.updated_at);
        const tag = cp.matches_current_config ? "current config" : "saved";
        opt.textContent = `${cp.fingerprint.slice(0, 12)} · ${cp.cases_done}/${cp.cases_total}${dt ? ` · ${dt}` : ""} (${tag})`;
        cpSel.append(opt);
      }
      if (prevSelectedCp && completeCps.some((c) => c.fingerprint === prevSelectedCp)) {
        cpSel.value = prevSelectedCp;
      } else {
        const best = completeCps.find((c) => c.matches_current_config) || completeCps[0];
        cpSel.value = best.fingerprint;
      }
    }

    cpSel.disabled = !needCp || completeCps.length === 0;
    cpWrap.classList.toggle("is-muted", !needCp);

    const chosenCpObj = completeCps.find((c) => c.fingerprint === cpSel.value) || null;
    if (!needCp) {
      cpNote.textContent = "Pre-Sleep profile does not require L1 graph checkpoints.";
    } else if (!chosenCpObj) {
      cpNote.textContent = "Build checkpoints on the L1 Checkpoints tab or choose Pre-Sleep.";
    } else if (!chosenCpObj.matches_current_config) {
      cpNote.textContent =
        "Using a ready checkpoint from an earlier Sleep config — no rebuild needed for 0-LLM evaluation.";
    } else {
      cpNote.textContent = "Checkpoint matches current Archivist settings.";
    }

    const extChk = document.getElementById("eval-run-include-external");
    const extHint = document.getElementById("eval-run-ext-hint");
    const extCount = Number(
      (suite && suite.category_counts && suite.category_counts.external) || 0
    );
    if (extChk) {
      if (extCount === 0) {
        extChk.checked = false;
        extChk.disabled = true;
        if (extHint) {
          extHint.textContent = "ⓘ This suite has no external cases.";
          extHint.hidden = false;
        }
      } else if (needCp && chosenCpObj && !chosenCpObj.include_external) {
        extChk.checked = false;
        extChk.disabled = true;
        if (extHint) {
          extHint.textContent =
            "ⓘ Unavailable: selected checkpoint was built without external cases (rebuild on the L1 Checkpoints tab).";
          extHint.hidden = false;
        }
      } else {
        extChk.disabled = false;
        if (extHint) {
          extHint.textContent = "";
          extHint.hidden = true;
        }
      }
    }

    const solverInfo = (this.llmStatus && this.llmStatus.solver) || null;
    const solverConfigured = Boolean(solverInfo && solverInfo.configured);
    let runBlockReason = "";

    if (runMode === "retrieval_and_solver") {
      solverLine.hidden = false;
      if (solverConfigured) {
        const ext = solverInfo.is_loopback ? "" : " · external HTTPS";
        const histInfo =
          runProf === "memory_only"
            ? " · history window: 0 tok"
            : typeof this.maxHistoryTokens === "number"
              ? ` · history window ≤ ${formatInt(this.maxHistoryTokens)} tok`
              : "";
        solverLine.textContent = `Solver: ${solverInfo.model} · ${solverInfo.base_url}${histInfo}${ext}`;
        solverLine.classList.toggle("is-warn", !solverInfo.is_loopback);
      } else {
        solverLine.textContent = "Solver is not configured (set Base URL and Model in Settings).";
        solverLine.classList.add("is-warn");
      }
      if (!this.profileInitialized || !solverConfigured) {
        runBlockReason =
          "For +Solver mode, initialize your profile and configure Solver in Settings (0-LLM mode is ready immediately).";
      }
    } else {
      solverLine.hidden = true;
      solverLine.textContent = "";
    }

    if (!runBlockReason && !suite) {
      runBlockReason = "Select a benchmark suite first.";
    } else if (!runBlockReason && needCp && !chosenCpObj) {
      runBlockReason =
        "No ready L1 checkpoints — build them on the L1 Checkpoints tab or choose Pre-Sleep.";
    } else if (!runBlockReason && jobRunning) {
      runBlockReason = "Wait for the current background job to finish.";
    }

    runHint.hidden = !runBlockReason;
    runHint.textContent = runBlockReason;
    runSubmit.disabled = Boolean(runBlockReason) || this.submittingRun;

    // 2. Build Checkpoints tab
    const archLine = document.getElementById("eval-archivist-llm-line");
    const cpStatusLine = document.getElementById("eval-cp-status-line");
    const cpHint = document.getElementById("eval-cp-disabled-hint");
    const cpSubmit = document.getElementById("eval-cp-submit");

    const archInfo = (this.llmStatus && this.llmStatus.archivist) || null;
    const archConfigured = Boolean(archInfo && archInfo.configured);
    if (archConfigured) {
      const ext = archInfo.is_loopback ? "" : " · external HTTPS";
      archLine.textContent = `Archivist: ${archInfo.model} · ${archInfo.base_url}${ext}`;
      archLine.classList.toggle("is-warn", !archInfo.is_loopback);
    } else {
      archLine.textContent = "Archivist is not configured (set Base URL and Model in Settings).";
      archLine.classList.add("is-warn");
    }

    if (suite) {
      const expFp = suite.expected_archivist_fingerprint;
      const curMatch = (suite.checkpoints || []).find(
        (c) => expFp && c.fingerprint === expFp
      );
      if (curMatch && curMatch.complete) {
        cpStatusLine.textContent = `Target fp ${expFp.slice(0, 12)}: already complete (${curMatch.cases_done}/${curMatch.cases_total} cases).`;
      } else if (curMatch) {
        cpStatusLine.textContent = `Target fp ${expFp.slice(0, 12)}: progress ${curMatch.cases_done}/${curMatch.cases_total} cases (${curMatch.batches_done}/${curMatch.batches_total} batches) — resumable.`;
      } else if (expFp) {
        cpStatusLine.textContent = `Target fp ${expFp.slice(0, 12)}: fresh build (uses local LM Studio from Settings).`;
      } else {
        cpStatusLine.textContent = "";
      }
    } else {
      cpStatusLine.textContent = "";
    }

    let cpBlockReason = "";
    if (!this.profileInitialized || !archConfigured) {
      cpBlockReason =
        "To build checkpoints, initialize your profile and verify Archivist in Settings.";
    } else if (!suite) {
      cpBlockReason = "Select a benchmark suite first.";
    } else if (jobRunning) {
      cpBlockReason = "Wait for the current background job to finish.";
    }
    cpHint.hidden = !cpBlockReason;
    cpHint.textContent = cpBlockReason;
    cpSubmit.disabled = Boolean(cpBlockReason) || this.submittingCp;

    const menuBtn = document.getElementById("eval-run-menu-btn");
    menuBtn.disabled = !suite || jobRunning;
  }

  _hidePopover() {
    const pop = document.getElementById("eval-run-popover");
    if (pop && typeof pop.hidePopover === "function") {
      try {
        pop.hidePopover();
      } catch (_) {
        // Already closed
      }
    }
  }

  async _handleStartEvalRun() {
    if (this.submittingRun || !this.selectedSuiteId) return;
    const profile = document.getElementById("eval-run-profile").value;
    const mode = document.getElementById("eval-run-mode").value;
    const cpFp = document.getElementById("eval-run-checkpoint").value;
    const label = document.getElementById("eval-run-label").value.trim();
    const note = document.getElementById("eval-run-note").value.trim();
    const includeExternal = document.getElementById("eval-run-include-external").checked;

    const payload = {
      profile,
      mode,
      include_external: includeExternal,
    };
    if (profile !== "blind_spot_pending" && cpFp) {
      payload.checkpoint_fp = cpFp;
    }
    if (label) payload.label = label;
    if (note) payload.note = note;

    this.submittingRun = true;
    this._syncLaunchPopover();
    try {
      const res = await startEvalRun(this.selectedSuiteId, payload);
      this._hidePopover();
      document.getElementById("eval-run-label").value = "";
      document.getElementById("eval-run-note").value = "";
      this.onJobStarted(res.job);
    } catch (err) {
      this.onToast(`Failed to start run: ${err.message}`, "error");
    } finally {
      this.submittingRun = false;
      this._syncLaunchPopover();
    }
  }

  async _handleStartBuildCheckpoints() {
    if (this.submittingCp || !this.selectedSuiteId) return;

    const parseOptPosInt = (id, errId, minVal, maxVal, required = false) => {
      const inp = document.getElementById(id);
      const raw = inp.value.trim();
      if (!raw) {
        if (required) {
          setFieldErr(inp, errId, `Enter an integer (${minVal}–${maxVal})`);
          return { ok: false, inp };
        }
        setFieldErr(inp, errId, "");
        return { ok: true, value: null };
      }
      if (!STRICT_INT_RE.test(raw)) {
        setFieldErr(inp, errId, "Must be an integer");
        return { ok: false, inp };
      }
      const n = Number.parseInt(raw, 10);
      if (n < minVal || n > maxVal) {
        setFieldErr(inp, errId, `Value from ${minVal} to ${maxVal}`);
        return { ok: false, inp };
      }
      setFieldErr(inp, errId, "");
      return { ok: true, value: n };
    };

    const lb = parseOptPosInt("eval-cp-limit-batches", "eval-cp-limit-batches-err", 1, 10000);
    const lc = parseOptPosInt("eval-cp-limit-cases", "eval-cp-limit-cases-err", 1, 1000);
    const fg = parseOptPosInt("eval-cp-forgetting", "eval-cp-forgetting-err", 1, 10000, true);
    const firstBad = [lb, lc, fg].find((r) => !r.ok);
    if (firstBad) {
      firstBad.inp.focus();
      return;
    }

    const payload = {
      resume: document.getElementById("eval-cp-resume").checked,
      seq_mode: document.getElementById("eval-cp-seq-mode").value,
      forgetting_interval_turns: fg.value,
      include_external: document.getElementById("eval-cp-include-external").checked,
    };
    if (lb.value !== null) payload.limit_batches = lb.value;
    if (lc.value !== null) payload.limit_cases = lc.value;

    this.submittingCp = true;
    this._syncLaunchPopover();
    try {
      const res = await startEvalCheckpointsBuild(this.selectedSuiteId, payload);
      this._hidePopover();
      this.onJobStarted(res.job);
    } catch (err) {
      this.onToast(`Failed to start checkpoint build: ${err.message}`, "error");
    } finally {
      this.submittingCp = false;
      this._syncLaunchPopover();
    }
  }

  async _handleCancelActiveJob() {
    if (!this.activeJob || this.cancellingJob) return;
    this.cancellingJob = true;
    this._renderProgressStrip();
    try {
      const res = await cancelJob(this.activeJob.job_id);
      this.activeJob = res.job;
      this._renderProgressStrip();
    } catch (err) {
      this.onToast(`Failed to stop job: ${err.message}`, "error");
    } finally {
      this.cancellingJob = false;
      this._renderProgressStrip();
    }
  }

  _renderProgressStrip() {
    const strip = document.getElementById("eval-progress-strip");
    const job = this.activeJob;
    const isEvalJob =
      job &&
      job.status === "running" &&
      (job.kind === "eval_run" || job.kind === "eval_build_checkpoints");

    if (!isEvalJob) {
      strip.hidden = true;
      return;
    }
    strip.hidden = false;
    const p = job.progress || {};
    const labelEl = document.getElementById("eval-progress-label");
    const detailEl = document.getElementById("eval-progress-detail");
    const bar = document.getElementById("eval-progress-bar");
    const pctEl = document.getElementById("eval-progress-pct");
    const cancelBtn = document.getElementById("eval-cancel-btn");

    if (job.kind === "eval_build_checkpoints") {
      const batchStr =
        p.batches_total > 0 ? `batch ${p.batches_done || 0}/${p.batches_total}` : "preflight";
      const phaseStr = p.phase ? ` · ${p.phase}` : "";
      labelEl.textContent = `Building L1 checkpoints · ${batchStr}${phaseStr}`;
    } else {
      const profLbl = PROFILE_LABELS[p.profile] || p.profile || "";
      const cStr = p.cases_total > 0 ? `${p.cases_done || 0}/${p.cases_total}` : "preflight";
      labelEl.textContent = `Benchmark run${profLbl ? ` · ${profLbl}` : ""} · ${cStr}`;
    }

    const parts = [];
    if (p.case_id) parts.push(`case: ${p.case_id}`);
    if (job.kind === "eval_build_checkpoints" && p.cases_total > 0) {
      parts.push(`checkpoints: ${p.cases_done || 0}/${p.cases_total}`);
    }
    if (typeof p.elapsed_sec === "number") parts.push(`elapsed: ${p.elapsed_sec.toFixed(0)}s`);
    if (typeof p.eta_sec === "number" && p.eta_sec > 0) {
      parts.push(`ETA ~${Math.ceil(p.eta_sec)}s`);
    }
    if (job.cancel_requested) parts.push("stopping after current step");
    detailEl.textContent = parts.join(" · ");

    if (typeof p.percent === "number") {
      const clamped = Math.max(0, Math.min(100, Math.round(p.percent)));
      bar.value = clamped;
      pctEl.textContent = `${clamped}%`;
    } else {
      bar.removeAttribute("value");
      pctEl.textContent = "…";
    }

    cancelBtn.disabled =
      this.cancellingJob || Boolean(job.cancel_requested) || !job.cancellable;
    cancelBtn.textContent = job.cancel_requested ? "Stopping…" : "Stop";
  }

  _renderJobError() {
    const box = document.getElementById("eval-job-error");
    const titleEl = document.getElementById("eval-job-error-title");
    const textEl = document.getElementById("eval-job-error-text");
    if (!box || !titleEl || !textEl) return;
    if (!this.lastJobError || !this.lastJobError.message) {
      box.hidden = true;
      textEl.textContent = "";
      return;
    }
    const kindLabel =
      this.lastJobError.kind === "eval_build_checkpoints"
        ? "Checkpoint build failed"
        : "Benchmark run failed";
    const dt = this.lastJobError.finishedAt ? ` · ${formatDateTime(this.lastJobError.finishedAt)}` : "";
    titleEl.textContent = `${kindLabel}${dt}`;
    textEl.textContent = this.lastJobError.message;
    box.hidden = false;
  }

  _setJobError(job, fallbackMessage) {
    const msg = (job && job.error && job.error.message) || fallbackMessage;
    const jobId = (job && job.job_id) || "";
    this.lastJobError = {
      jobId,
      kind: (job && job.kind) || "eval_run",
      finishedAt: (job && job.finished_at) || "",
      message: String(msg || fallbackMessage),
    };
    this._renderJobError();
  }

  _clearJobError() {
    if (this._errCopyTimer !== null) {
      window.clearTimeout(this._errCopyTimer);
      this._errCopyTimer = null;
    }
    const errCopyBtn = document.getElementById("eval-job-error-copy");
    if (errCopyBtn) errCopyBtn.textContent = "Copy";
    this.lastJobError = null;
    this._renderJobError();
  }

  syncRecentJobs(recentJobs) {
    if (!Array.isArray(recentJobs) || this.activeJob) return;
    const latestEval = recentJobs.find(
      (j) => j && (j.kind === "eval_run" || j.kind === "eval_build_checkpoints")
    );
    if (!latestEval) return;
    if (latestEval.status === "failed") {
      if (latestEval.job_id && latestEval.job_id === this._dismissedErrorJobId) {
        return;
      }
      this._setJobError(latestEval, "Background benchmark job failed");
    } else if (latestEval.status === "completed") {
      this._clearJobError();
    }
  }

  onJobUpdate(job) {
    this.activeJob = job && job.status === "running" ? job : null;
    if (this.activeJob && (this.activeJob.kind === "eval_run" || this.activeJob.kind === "eval_build_checkpoints")) {
      this._clearJobError();
    }
    this._renderProgressStrip();
    this._syncLaunchPopover();
  }

  async onJobFinished(job) {
    this.activeJob = null;
    this.cancellingJob = false;
    this._renderProgressStrip();
    this._syncLaunchPopover();

    if (!job) return;

    if (job.kind === "eval_run") {
      if (job.status === "completed" && job.result && job.result.run_id) {
        const res = job.result;
        this.onToast(
          `Run completed: ${res.run_id} (${Number(res.duration_sec || 0).toFixed(1)}s)`,
          "ok"
        );
        if (res.suite_id === this.selectedSuiteId || !this.selectedSuiteId) {
          const prevTarget = this.targetRunId;
          const prevBase = this.baseRunId;
          const nextBase =
            prevBase && prevBase !== res.run_id
              ? prevBase
              : !this._userClearedBase && prevTarget && prevTarget !== res.run_id
                ? prevTarget
                : "";
          if (
            Array.isArray(res.profiles) &&
            res.profiles.length > 0 &&
            !res.profiles.includes(this.selectedProfile)
          ) {
            this.selectedProfile = res.profiles[0];
          }
          await this._refreshSuitesMetadataQuiet();
          await this._loadSelectedSuiteData({
            preserveSelection: true,
            forceTargetRunId: res.run_id,
            forceBaseRunId: nextBase,
          });
        } else {
          await this._refreshSuitesMetadataQuiet();
        }
      } else if (job.status === "cancelled") {
        this.onToast("Run stopped — existing results were not modified", "warn");
      } else if (job.status === "failed") {
        const msg = (job.error && job.error.message) || "Benchmark run failed";
        this._setJobError(job, "Benchmark run failed");
        this.onToast(msg, "error");
      }
      return;
    }

    if (job.kind === "eval_build_checkpoints") {
      if (job.status === "completed" && job.result) {
        const res = job.result;
        const msg = res.complete
          ? `Checkpoints ready (${res.cases_done}/${res.cases_total})`
          : `Build paused: ${res.cases_done}/${res.cases_total} cases (${res.stopped_reason || "partial"})`;
        this.onToast(msg, res.complete ? "ok" : "warn");
      } else if (job.status === "cancelled") {
        this.onToast("Checkpoint build stopped — progress saved for resume", "warn");
      } else if (job.status === "failed") {
        const msg = (job.error && job.error.message) || "Checkpoint build failed";
        this._setJobError(job, "Checkpoint build failed");
        this.onToast(msg, "error");
      }
      if (this.loaded) {
        await this._refreshSuitesMetadataQuiet();
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Visual Gate Score gauge (0.00..1.00) & Candidate score bar SVG helpers
  // ---------------------------------------------------------------------------

  _buildGateGauge(score, threshold, passed) {
    const wrap = document.createElement("div");
    wrap.className = "eval-gate-gauge-wrap";

    const rawScore = Number(score ?? 0);
    const clamped = Number.isFinite(rawScore) ? Math.max(0, Math.min(1, rawScore)) : 0;
    const rawThresh = Number(threshold ?? 0.45);
    const thresh = Number.isFinite(rawThresh) ? Math.max(0, Math.min(1, rawThresh)) : 0.45;
    const margin = clamped - thresh;

    const head = document.createElement("div");
    head.className = "eval-gate-gauge-head";

    const scoreLbl = document.createElement("span");
    scoreLbl.className = "eval-gate-score-num";
    scoreLbl.textContent = `Gate score: ${clamped.toFixed(3)}`;

    const statusBadge = document.createElement("span");
    statusBadge.className = passed ? "eval-gate-status is-ok" : "eval-gate-status is-muted";
    const marginSign = margin >= 0 ? "+" : "−";
    statusBadge.textContent = passed
      ? `✓ Open · margin ${marginSign}${Math.abs(margin).toFixed(2)} vs τ=${thresh.toFixed(2)}`
      : `✕ Closed · ${marginSign}${Math.abs(margin).toFixed(2)} vs τ=${thresh.toFixed(2)}`;

    head.append(scoreLbl, statusBadge);

    const W = 420;
    const padX = 6;
    const trackW = W - padX * 2;
    const xVal = padX + clamped * trackW;
    const xTau = padX + thresh * trackW;

    const svg = svgEl("svg", {
      viewBox: `0 0 ${W} ${34}`,
      class: "eval-gate-svg",
      role: "img",
      "aria-label": `Gate score ${clamped.toFixed(3)} out of 1.00, threshold ${thresh.toFixed(2)}`,
    });

    svg.append(
      svgEl("rect", {
        x: padX,
        y: 8,
        width: trackW,
        height: 10,
        rx: 5,
        class: "gauge-track",
      })
    );
    if (clamped > 0.001) {
      svg.append(
        svgEl("rect", {
          x: padX,
          y: 8,
          width: Math.max(4, clamped * trackW).toFixed(1),
          height: 10,
          rx: 5,
          class: passed ? "gauge-fill is-ok" : "gauge-fill is-warn",
        })
      );
    }
    svg.append(
      svgEl("line", {
        x1: xTau.toFixed(1),
        y1: 3,
        x2: xTau.toFixed(1),
        y2: 22,
        class: "gauge-thresh",
      })
    );
    svg.append(
      svgEl("circle", {
        cx: xVal.toFixed(1),
        cy: 13,
        r: 4.5,
        class: passed ? "gauge-marker is-ok" : "gauge-marker is-warn",
      })
    );

    const t0 = svgEl("text", { x: padX, y: 32, class: "gauge-lbl", "text-anchor": "start" });
    t0.textContent = "0.00";
    const tTau = svgEl("text", { x: xTau.toFixed(1), y: 32, class: "gauge-lbl is-tau", "text-anchor": "middle" });
    tTau.textContent = `τ ${thresh.toFixed(2)}`;
    const t1 = svgEl("text", { x: W - padX, y: 32, class: "gauge-lbl", "text-anchor": "end" });
    t1.textContent = "1.00";
    svg.append(t0, tTau, t1);

    wrap.append(head, svg);
    return wrap;
  }

  _buildCandidateBar(score, seedMin) {
    const rawScore = Number(score ?? 0);
    const clamped = Number.isFinite(rawScore) ? Math.max(0, Math.min(1, rawScore)) : 0;
    const rawSeed = Number(seedMin ?? 0.35);
    const seed = Number.isFinite(rawSeed) ? Math.max(0, Math.min(1, rawSeed)) : 0.35;
    const W = 76;
    const svg = svgEl("svg", {
      viewBox: `0 0 ${W} 10`,
      class: "eval-cand-bar-svg",
      "aria-hidden": "true",
    });
    svg.append(svgEl("rect", { x: 0, y: 2, width: W, height: 6, rx: 3, class: "gauge-track" }));
    if (clamped > 0.001) {
      svg.append(
        svgEl("rect", {
          x: 0,
          y: 2,
          width: Math.max(2, clamped * W).toFixed(1),
          height: 6,
          rx: 3,
          class: clamped >= seed ? "gauge-fill is-accent" : "gauge-fill is-muted",
        })
      );
    }
    svg.append(
      svgEl("line", {
        x1: (seed * W).toFixed(1),
        y1: 0,
        x2: (seed * W).toFixed(1),
        y2: 10,
        class: "gauge-thresh",
      })
    );
    return svg;
  }

  // ---------------------------------------------------------------------------
  // Case Inspector <dialog> (lazy node previews + visual gate + NodeDrawer stack)
  // ---------------------------------------------------------------------------

  _openCaseDialog(row) {
    const titleEl = document.getElementById("eval-case-title");
    const metaEl = document.getElementById("eval-case-meta");
    const badgeWrap = document.getElementById("eval-case-outcome-badge");
    const bodyEl = document.getElementById("eval-case-body");

    titleEl.textContent = row.title || row.case_id;

    const pill = createOutcomePill(row.outcome);
    badgeWrap.className = pill.className;
    badgeWrap.title = pill.title;
    badgeWrap.replaceChildren(...pill.childNodes);

    const metaParts = [row.case_id, row.bucket];
    if (row.absent_subtype) {
      metaParts.push(SUBTYPE_LABELS[row.absent_subtype] || row.absent_subtype);
    }
    if (
      this.selectedProfile !== "memory_only" &&
      row.distance &&
      typeof row.distance.distance_tokens === "number"
    ) {
      metaParts.push(`depth: ${formatInt(row.distance.distance_tokens)} tok`);
    }
    if (row.distance && typeof row.distance.distance_turns === "number") {
      const dt = row.distance.distance_turns;
      metaParts.push(`${dt} ${dt === 1 ? "turn" : "turns"}`);
    }
    metaEl.textContent = metaParts.join(" · ");

    const checkpointFp =
      this.targetRunData && this.targetRunData.checkpoint_fingerprint
        ? String(this.targetRunData.checkpoint_fingerprint)
        : "";
    const canOpenCheckpointNode =
      Boolean(checkpointFp) && this.selectedProfile !== "blind_spot_pending";

    const cacheKey = `${this.selectedSuiteId}:${checkpointFp}:${row.case_id}`;
    const previewMap = this._nodePreviewCache.get(cacheKey) || {};
    const nodeChipsById = new Map();

    const applyPreviewToChip = (chipEl, nodeId, info) => {
      if (!info) return;
      if (info.title) {
        chipEl.textContent = truncateText(info.title, 64);
        chipEl.classList.add("has-title");
      }
      bindPreviewPopover(chipEl, () => {
        const sections = [];
        if (info.n2_summary) {
          sections.push({ label: "Summary (N2)", text: info.n2_summary });
        }
        if (info.n1_preview) {
          sections.push({ label: "Card (N1)", text: info.n1_preview });
        }
        if (info.beacon) {
          sections.push({ label: "Beacon", text: info.beacon });
        }
        const spec = {
          title: info.title || nodeId,
          badge: TIER_LABELS[info.trust_tier] || info.trust_tier || nodeId,
          sections,
        };
        if (canOpenCheckpointNode && typeof this.onOpenCheckpointNode === "function") {
          spec.actionBtn = {
            label: "Open in side panel",
            onClick: () => {
              this.onOpenCheckpointNode({
                suiteId: this.selectedSuiteId,
                fingerprint: checkpointFp,
                caseId: row.case_id,
                nodeId,
              });
            },
          };
        }
        return spec;
      });
    };

    const makeNodeChip = (nodeId) => {
      let el;
      if (canOpenCheckpointNode && typeof this.onOpenCheckpointNode === "function") {
        el = document.createElement("button");
        el.type = "button";
        el.className = "eval-node-chip";
        el.textContent = nodeId;
        el.title = `Open node ${nodeId} in side panel`;
        el.addEventListener("click", () => {
          hideHelpPopover();
          this.onOpenCheckpointNode({
            suiteId: this.selectedSuiteId,
            fingerprint: checkpointFp,
            caseId: row.case_id,
            nodeId,
          });
        });
      } else {
        el = document.createElement("span");
        el.className = "eval-node-chip is-static";
        el.textContent = nodeId;
      }
      if (!nodeChipsById.has(nodeId)) {
        nodeChipsById.set(nodeId, []);
      }
      nodeChipsById.get(nodeId).push(el);
      if (previewMap[nodeId]) {
        applyPreviewToChip(el, nodeId, previewMap[nodeId]);
      }
      return el;
    };

    bodyEl.replaceChildren();

    const addSection = (heading, helpTopic = null) => {
      const sec = document.createElement("section");
      sec.className = "drawer-section";
      const hRow = document.createElement("div");
      hRow.className = "drawer-section-head";
      const h = document.createElement("h2");
      h.className = "drawer-section-title";
      h.textContent = heading;
      hRow.append(h);
      if (helpTopic) {
        hRow.append(createHelpBtn(helpTopic, { subtle: true }));
      }
      sec.append(hRow);
      bodyEl.append(sec);
      return sec;
    };

    // 1. User query prompt
    const secQuery = addSection("User Prompt");
    const qBlock = document.createElement("blockquote");
    qBlock.className = "eval-prompt-quote";
    qBlock.textContent = row.query_prompt || "—";
    secQuery.append(qBlock);

    // 2. Recalled memory layers (L0, N1, N2, Beacons, Pending)
    const tr = row.trace || {};
    const secMem = addSection("Injected Memory Context", "projection_mode");
    const layerSpecs = [
      { label: "L0", topic: "l0", ids: tr.l0_ids || [] },
      { label: "N1", topic: "n1", ids: tr.n1_ids || [] },
      { label: "N2", topic: "n2", ids: tr.n2_ids || [] },
      { label: "Beacons", topic: "beacons", ids: tr.beacon_ids || [] },
    ];
    let anyMem = false;
    const layersWrap = document.createElement("div");
    layersWrap.className = "eval-layers-stack";
    for (const ls of layerSpecs) {
      if (!Array.isArray(ls.ids) || ls.ids.length === 0) continue;
      anyMem = true;
      const line = document.createElement("div");
      line.className = "eval-layer-row";
      const lbl = document.createElement("span");
      lbl.className = "eval-layer-label";
      lbl.append(createHelpTerm(ls.label, ls.topic));
      const chips = document.createElement("div");
      chips.className = "drawer-tag-row";
      for (const nid of ls.ids) {
        const chip = makeNodeChip(nid);
        chip.classList.add("is-layer-chip");
        chips.append(chip);
      }
      line.append(lbl, chips);
      layersWrap.append(line);
    }

    const pfIds = Array.isArray(tr.pending_fallback_event_ids)
      ? tr.pending_fallback_event_ids
      : [];
    if (pfIds.length > 0) {
      anyMem = true;
      const line = document.createElement("div");
      line.className = "eval-layer-row";
      const lbl = document.createElement("span");
      lbl.className = "eval-layer-label";
      lbl.textContent = "Pre-Sleep (L2):";
      const chips = document.createElement("div");
      chips.className = "drawer-tag-row";
      for (const eid of pfIds) {
        const sp = document.createElement("span");
        sp.className = "eval-node-chip is-static";
        sp.textContent = `L2 #${eid}`;
        chips.append(sp);
      }
      line.append(lbl, chips);
      layersWrap.append(line);
    }

    if (anyMem) {
      secMem.append(layersWrap);
    } else {
      const p = document.createElement("p");
      p.className = "drawer-empty";
      p.textContent = "No memory nodes were injected into the context (0 tokens).";
      secMem.append(p);
    }

    if (tr.recalled_memory_xml || tr.pending_fallback_xml) {
      const det = document.createElement("details");
      det.className = "inline-details inline-details-quiet";
      const sum = document.createElement("summary");
      sum.className = "inline-details-summary";
      const sumT = document.createElement("span");
      sumT.className = "inline-details-title";
      sumT.textContent = `Raw Context XML (${formatInt(row.injected_tokens ?? 0)} tok)`;
      sum.append(sumT);
      const dBody = document.createElement("div");
      dBody.className = "inline-details-body";
      const pre = document.createElement("pre");
      pre.className = "eval-code-block";
      pre.textContent = [tr.recalled_memory_xml, tr.pending_fallback_xml]
        .filter(Boolean)
        .join("\n\n");
      dBody.append(pre);
      det.append(sum, dBody);
      secMem.append(det);
    }

    // 3. Visual Zero-Inject Gate & Candidates diagnostics
    const secGate = addSection("Zero-Inject Gate & Candidates", "gate_score");
    const effTau =
      this.selectedProfile === "blind_spot_pending"
        ? this.retrievalThresholds.tau_pending
        : this.retrievalThresholds.tau_gate;
    secGate.append(this._buildGateGauge(row.gate_score, effTau, Boolean(row.gate_passed)));

    const gateMeta = document.createElement("div");
    gateMeta.className = "eval-gate-meta-strip";
    const metaItems = [
      `Reason: ${localizeGateReason(tr.gate_reason)}`,
      `Injected memory: ${formatInt(row.injected_tokens ?? 0)} tok`,
      `Seed threshold: ${Number(this.retrievalThresholds.seed_min_score ?? 0.35).toFixed(2)}`,
    ];
    gateMeta.textContent = metaItems.join(" · ");
    secGate.append(gateMeta);

    const topCands = Array.isArray(tr.top_candidates) ? tr.top_candidates : [];
    const seedMin = Number(this.retrievalThresholds.seed_min_score ?? 0.35);
    if (topCands.length > 0) {
      const ul = document.createElement("ul");
      ul.className = "drawer-list eval-cands-list";
      for (const c of topCands) {
        const li = document.createElement("li");
        li.className = "eval-cand-row";
        const left = document.createElement("div");
        left.className = "eval-cand-left";
        left.append(makeNodeChip(c.node_id));
        const matched = formatCandidateMatches(c.matched_triggers, c.matched_terms);
        if (matched) {
          const mEl = document.createElement("span");
          mEl.className = "eval-cand-terms";
          mEl.textContent = matched;
          left.append(mEl);
        }
        const right = document.createElement("div");
        right.className = "eval-cand-right";
        right.append(this._buildCandidateBar(c.score, seedMin));
        const scoreEl = document.createElement("span");
        scoreEl.className = "drawer-act-seq";
        scoreEl.textContent = Number(c.score || 0).toFixed(3);
        right.append(scoreEl);
        li.append(left, right);
        ul.append(li);
      }
      secGate.append(ul);
    }

    if (tr.fts_query) {
      const detFts = document.createElement("details");
      detFts.className = "inline-details inline-details-quiet";
      const sumFts = document.createElement("summary");
      sumFts.className = "inline-details-summary";
      const sumT = document.createElement("span");
      sumT.className = "inline-details-title";
      sumT.textContent = "FTS5 Query";
      sumFts.append(sumT);
      const bodyFts = document.createElement("div");
      bodyFts.className = "inline-details-body";
      const preFts = document.createElement("pre");
      preFts.className = "eval-code-block";
      preFts.textContent = tr.fts_query;
      bodyFts.append(preFts);
      detFts.append(sumFts, bodyFts);
      secGate.append(detFts);
    }

    // 4. Required facts & Reference evidence quotes (clearly split into 2 labeled sub-blocks)
    const reqFacts = Array.isArray(row.required_facts) ? row.required_facts : [];
    const evRefs = this.evidenceRefsByCase[row.case_id] || [];
    if (reqFacts.length > 0 || evRefs.length > 0) {
      const secFacts = addSection("Facts & Evidence");
      if (reqFacts.length > 0) {
        const subHead1 = document.createElement("div");
        subHead1.className = "eval-subblock-head";
        const subLbl1 = document.createElement("span");
        subLbl1.className = "eval-subblock-title";
        subLbl1.textContent = 'Required facts (synonyms separated by "/")';
        subHead1.append(subLbl1, createHelpBtn("required_facts_block", { subtle: true }));
        secFacts.append(subHead1);

        const directFlags = Array.isArray(row.fact_matches_direct) ? row.fact_matches_direct : [];
        const expPotFlags = Array.isArray(row.fact_matches_expandable)
          ? row.fact_matches_expandable
          : [];
        const afterExpFlags =
          row.solver && Array.isArray(row.solver.fact_matches_after_expand)
            ? row.solver.fact_matches_after_expand
            : [];
        const ansFlags =
          row.solver && Array.isArray(row.solver.answer_fact_matches)
            ? row.solver.answer_fact_matches
            : [];

        const ul = document.createElement("ul");
        ul.className = "drawer-list";
        reqFacts.forEach((aliases, idx) => {
          const li = document.createElement("li");
          li.className = "eval-fact-row";
          const inDirect = Boolean(directFlags[idx]);
          const inAfterExp = Boolean(afterExpFlags[idx]);
          const inAns = Boolean(ansFlags[idx]);
          const inPotExp = Boolean(expPotFlags[idx]);

          let statusCls = "is-danger";
          let statusTxt = "✕ missed";
          if (inDirect) {
            statusCls = "is-ok";
            statusTxt = "✓ direct";
          } else if (inAfterExp) {
            statusCls = "is-ok";
            statusTxt = "✓ via expand";
          } else if (inAns) {
            statusCls = "is-warn";
            statusTxt = "◎ in answer";
          } else if (inPotExp) {
            statusCls = "is-warn";
            statusTxt = "◎ in Beacon";
          }

          const statusSpan = document.createElement("span");
          statusSpan.className = `eval-fact-status ${statusCls}`;
          statusSpan.textContent = statusTxt;
          const txt = document.createElement("span");
          txt.className = "eval-fact-aliases";
          txt.textContent = Array.isArray(aliases) ? aliases.join(" / ") : String(aliases);
          li.append(statusSpan, txt);
          ul.append(li);
        });
        secFacts.append(ul);
      }

      if (evRefs.length > 0) {
        const subHead2 = document.createElement("div");
        subHead2.className = "eval-subblock-head eval-subblock-head-sep";
        const subLbl2 = document.createElement("span");
        subLbl2.className = "eval-subblock-title";
        subLbl2.textContent = "Reference quotes from original dialogue (L2)";
        subHead2.append(subLbl2, createHelpBtn("evidence_quotes_block", { subtle: true }));
        secFacts.append(subHead2);

        const ul = document.createElement("ul");
        ul.className = "drawer-list";
        for (const ev of evRefs) {
          const li = document.createElement("li");
          li.className = "drawer-list-item";
          const meta = document.createElement("div");
          meta.className = "drawer-item-meta";
          const roleRu = EVENT_ROLE_LABELS[ev.role] || ev.role;
          meta.textContent = `${ev.source_id}[${ev.msg_index}] · ${roleRu}`;
          const quote = document.createElement("blockquote");
          quote.className = "drawer-quote";
          quote.textContent = `"${ev.quote}"`;
          li.append(meta, quote);
          ul.append(li);
        }
        secFacts.append(ul);
      }
    }

    // 5. Solver answer (only for retrieval_and_solver)
    if (row.solver) {
      const secSolver = addSection("Solver Answer (+LLM)", "expand_node");
      const s = row.solver;
      const solverStatParts = [];
      if (typeof s.fact_coverage_after_expand === "number") {
        solverStatParts.push(`After expand_node: ${Math.round(s.fact_coverage_after_expand * 100)}% facts`);
      }
      if (typeof s.answer_fact_coverage === "number") {
        solverStatParts.push(`In answer: ${Math.round(s.answer_fact_coverage * 100)}% facts`);
      }
      if (s.rescued_by_expand) {
        solverStatParts.push("✓ Rescued via expand_node");
      }
      if (row.category === "absent" && row.absent_subtype !== "small_talk") {
        solverStatParts.push(s.refusal_detected ? "✓ Honest model refusal" : "⚠ Refusal not detected");
      }
      if (solverStatParts.length > 0) {
        const statBar = document.createElement("div");
        statBar.className = "eval-gate-meta-strip";
        statBar.textContent = solverStatParts.join(" · ");
        secSolver.append(statBar);
      }

      const ans = document.createElement("p");
      ans.className = "drawer-field-value drawer-field-primary";
      ans.textContent = s.answer || "—";
      secSolver.append(ans);

      if (Array.isArray(s.expanded_node_ids) && s.expanded_node_ids.length > 0) {
        const rowExp = document.createElement("div");
        rowExp.className = "eval-layer-row";
        const lbl = document.createElement("span");
        lbl.className = "eval-layer-label";
        lbl.textContent = "expand_node:";
        const chips = document.createElement("div");
        chips.className = "drawer-tag-row";
        for (const nid of s.expanded_node_ids) {
          chips.append(makeNodeChip(nid));
        }
        rowExp.append(lbl, chips);
        secSolver.append(rowExp);
      }

      if (s.deterministic_outcome) {
        const detOut = document.createElement("p");
        detOut.className = "verify-msg verify-msg-error";
        detOut.textContent = `Deterministic outcome: ${s.deterministic_outcome}`;
        secSolver.append(detOut);
      }

      const hFlags = Array.isArray(s.heuristic_flags) ? s.heuristic_flags : [];
      if (hFlags.length > 0) {
        const warn = document.createElement("div");
        warn.className = "inline-notice notice-warn";
        const txt = document.createElement("span");
        txt.textContent = `Heuristic flag: ${hFlags.join(", ")} — inspect the answer manually.`;
        warn.append(txt);
        secSolver.append(warn);
      }
    }

    // 6. Reference aftermath (collapsed <details>)
    if (row.reference_aftermath) {
      const ra = row.reference_aftermath;
      const det = document.createElement("details");
      det.className = "inline-details inline-details-quiet";
      const sum = document.createElement("summary");
      sum.className = "inline-details-summary";
      const sumT = document.createElement("span");
      sumT.className = "inline-details-title";
      sumT.textContent = "Reference from original dialogue (reference_aftermath)";
      sum.append(sumT);
      const dBody = document.createElement("div");
      dBody.className = "inline-details-body drawer-compressed-stack";
      const addRefBlock = (lbl, val) => {
        if (!val) return;
        const wrap = document.createElement("div");
        wrap.className = "drawer-field";
        const lEl = document.createElement("span");
        lEl.className = "drawer-field-label";
        lEl.textContent = lbl;
        const p = document.createElement("p");
        p.className = "drawer-field-value";
        p.textContent = val;
        wrap.append(lEl, p);
        dBody.append(wrap);
      };
      addRefBlock("Original miss", ra.original_miss);
      addRefBlock("User follow-up", ra.user_followup);
      addRefBlock("Recovered answer", ra.recovered_answer);
      det.append(sum, dBody);
      bodyEl.append(det);
    }

    if (!this._caseDialog.open) {
      this._caseDialog.showModal();
      titleEl.focus({ preventScroll: true });
    }

    // Lazy read-only fetch of readable node titles & summaries for chips in this inspector
    const allIds = [...nodeChipsById.keys()];
    const missingIds = allIds.filter((nid) => !previewMap[nid]);
    if (canOpenCheckpointNode && missingIds.length > 0) {
      const pSeq = ++this._casePreviewSeq;
      getEvalCheckpointPreviews(
        this.selectedSuiteId,
        checkpointFp,
        row.case_id,
        missingIds
      )
        .then((res) => {
          if (pSeq !== this._casePreviewSeq || !this._caseDialog.open) return;
          const fetched = (res && res.previews) || {};
          const merged = { ...(this._nodePreviewCache.get(cacheKey) || {}), ...fetched };
          this._nodePreviewCache.set(cacheKey, merged);
          for (const [nid, info] of Object.entries(fetched)) {
            const els = nodeChipsById.get(nid) || [];
            for (const chipEl of els) {
              applyPreviewToChip(chipEl, nid, info);
            }
          }
        })
        .catch(() => {
          // Graceful fallback: chips keep their node_id and stay clickable
        });
    }
  }
}
