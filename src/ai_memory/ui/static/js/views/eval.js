/**
 * Step 3 Personal Replay Benchmark view:
 * - Zone 1: Suite/Profile/Base-vs-Target selector, KPI delta cards, inline job progress,
 *   launch popover (0-LLM retrieval_only / +Solver / Build Checkpoints), and collapsed
 *   <details> with interactive SVG version trend (runs/) & 1D sensitivity curves (sweeps/).
 * - Zone 2: Filterable cases table opening #eval-case-dialog with read-only NodeDrawer stack.
 */

import {
  cancelJob,
  compareEvalRuns,
  getEvalRun,
  getEvalSweep,
  listEvalRuns,
  listEvalSuites,
  listEvalSweeps,
  startEvalCheckpointsBuild,
  startEvalRun,
} from "../api.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const STRICT_INT_RE = /^\d+$/;

const PROFILE_LABELS = {
  realistic_post_sleep: "Пост-сонный",
  memory_only: "Только память",
  blind_spot_pending: "До сна",
};

const MODE_LABELS = {
  retrieval_only: "0 LLM",
  retrieval_and_solver: "+Solver",
};

const SUBTYPE_LABELS = {
  natural_absent: "нет в базе",
  hard_negative: "ложное совп.",
  small_talk: "болтовня",
};

const OUTCOME_META = {
  HIT_L0: { label: "HIT L0", sym: "✓", tone: "ok" },
  HIT_N1: { label: "HIT N1", sym: "✓", tone: "ok" },
  HIT_N2: { label: "HIT N2", sym: "✓", tone: "ok" },
  HIT_PENDING_FALLBACK: { label: "HIT До сна", sym: "✓", tone: "ok" },
  HIT_BEACON_EXPANDABLE: { label: "Маяк (expand)", sym: "◎", tone: "warn" },
  HIT_BEACON_BLIND: { label: "Слепой маяк", sym: "△", tone: "warn" },
  HIT_HISTORY_ONLY: { label: "Только история", sym: "○", tone: "muted" },
  TN_CLEAN_ZERO_INJECT: { label: "Чистый пропуск", sym: "✓", tone: "ok" },
  TN_SOFT_NOISE: { label: "Мягкий шум", sym: "△", tone: "warn" },
  FP_FALSE_INJECT: { label: "Ложный вброс", sym: "✕", tone: "danger" },
  MISS_COMPRESSION_LOSS: { label: "Потеря сжатия", sym: "✕", tone: "danger" },
  MISS_BUDGET_DROPPED: { label: "Срезано бюджетом", sym: "✕", tone: "danger" },
  MISS_WAVE_TOO_WEAK: { label: "Слабая волна", sym: "✕", tone: "danger" },
  MISS_SEED_CUTOFF: { label: "Отсечён seed", sym: "✕", tone: "danger" },
  MISS_GATE_REJECTED: { label: "Отклонён гейтом", sym: "✕", tone: "danger" },
  MISS_RETRIEVAL_FTS: { label: "Промах FTS", sym: "✕", tone: "danger" },
  MISS_PENDING_FTS: { label: "Промах FTS до сна", sym: "✕", tone: "danger" },
  MISS_CONSOLIDATION_SUPERSEDED: { label: "Вытеснен версией", sym: "✕", tone: "danger" },
  MISS_CONSOLIDATION_EVICTED: { label: "Забыт (ACT-R)", sym: "✕", tone: "danger" },
  MISS_CONSOLIDATION_NOT_EXTRACTED: { label: "Не извлечён во сне", sym: "✕", tone: "danger" },
};

function isFailureOutcome(outcome) {
  const s = String(outcome || "");
  return s.startsWith("MISS_") || s.startsWith("FP_") || s === "HIT_BEACON_BLIND";
}

function formatInt(val) {
  const num = Number(val);
  if (!Number.isFinite(num)) return "—";
  return Math.round(num).toLocaleString("ru-RU");
}

function formatPct(rate, digits = 1) {
  if (typeof rate !== "number" || !Number.isFinite(rate)) return "—";
  return `${(rate * 100).toFixed(digits)}%`;
}

function formatShortDate(isoStr) {
  if (!isoStr) return "";
  const dt = new Date(isoStr);
  if (Number.isNaN(dt.getTime())) return "";
  return dt.toLocaleDateString("ru-RU", { day: "2-digit", month: "2-digit" });
}

function formatDateTime(isoStr) {
  if (!isoStr) return "—";
  const dt = new Date(isoStr);
  if (Number.isNaN(dt.getTime())) return String(isoStr);
  return dt.toLocaleString("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatRunOptionLabel(run) {
  const dt = formatShortDate(run.created_at);
  const modeTag = run.mode === "retrieval_and_solver" ? " +Solver" : "";
  if (run.label) {
    return `${run.label}${dt ? ` (${dt})` : ""}${modeTag}`;
  }
  const rel = (run.release && run.release.release_key) || run.run_id || "—";
  const compactRel = rel.replace(/^v\d+\.\d+\.\d+-dev\+/, "").replace(/-dirty$/, "*");
  return `${compactRel}${dt ? ` (${dt})` : ""}${modeTag}`;
}

function formatRunFullTitle(run) {
  const rel = (run.release && run.release.release_key) || "—";
  const lbl = run.label ? ` · ${run.label}` : "";
  const dt = formatDateTime(run.created_at);
  return `${rel}${lbl} · ${dt}`;
}

function formatRunShortLabel(run) {
  if (run.label) return run.label.slice(0, 15);
  const rel = (run.release && run.release.release_key) || run.run_id || "";
  return rel.replace(/^v\d+\.\d+\.\d+-dev\+/, "").replace(/-dirty$/, "*").slice(0, 13);
}

function formatCompactCommit(run) {
  const rel = run && run.release ? run.release : {};
  const sha = rel.git_short_commit || (rel.release_key ? String(rel.release_key).slice(0, 14) : "");
  const dt = formatShortDate(run && run.created_at);
  const parts = [];
  if (sha) parts.push(rel.git_dirty ? `${sha}*` : sha);
  if (dt) parts.push(dt);
  return parts.join(" · ");
}

function localizeCompareWarning(raw) {
  const s = String(raw || "").trim();
  if (!s) return "";
  if (s.includes("dirty Git working tree")) {
    return "Один из сравниваемых прогонов снят при несохранённых изменениях в репозитории.";
  }
  if (s.includes("Dataset version or SHA-256 differs")) {
    return "Версия или состав датасета отличаются между базой и текущим прогоном — оценивайте дельты с осторожностью.";
  }
  const cpMatch = s.match(/Checkpoint fingerprint differs between base \(([^)]+)\) and target \(([^)]+)\)/);
  if (cpMatch) {
    return `Сравниваются прогоны на разных чекпоинтах L1 (${cpMatch[1]} и ${cpMatch[2]}).`;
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
    parts.push(`триггер: ${cleanTriggers[0]}`);
  } else if (cleanTriggers.length > 1) {
    parts.push(`триггеры: ${cleanTriggers.join(", ")}`);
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

function createOutcomePill(outcome) {
  const meta = OUTCOME_META[outcome] || { label: outcome || "—", sym: "•", tone: "muted" };
  const span = document.createElement("span");
  span.className = `eval-outcome-pill is-${meta.tone}`;
  span.title = outcome || "";

  const sym = document.createElement("span");
  sym.className = "eval-outcome-sym";
  sym.setAttribute("aria-hidden", "true");
  sym.textContent = meta.sym;

  const txt = document.createElement("span");
  txt.textContent = meta.label;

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
  };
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
    this.evidenceRefsByCase = {};
    this.compareData = null;

    this.sweeps = [];
    this.selectedSweepId = "";
    this.sweepData = null;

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
        errCopyBtn.textContent = ok ? "Скопировано" : "Не удалось";
        if (this._errCopyTimer !== null) {
          window.clearTimeout(this._errCopyTimer);
        }
        this._errCopyTimer = window.setTimeout(() => {
          errCopyBtn.textContent = "Копировать";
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
    // Refresh expected_archivist_fingerprint on next view visit if config changed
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
        opt.textContent = `${s.suite_id} (${s.dataset_version})`;
        suiteSel.append(opt);
      }
      suiteSel.value = this.selectedSuiteId;

      this._renderSuiteMeta();
      this._syncLaunchPopover();
      await this._loadSelectedSuiteData({ preserveSelection });
    } catch (err) {
      if (seq !== this._suitesSeq) return;
      this.onToast(`Не удалось загрузить наборы бенчмарка: ${err.message}`, "error");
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

    const addChip = (label, val) => {
      const chip = document.createElement("span");
      chip.className = "path-chip";
      const l = document.createElement("span");
      l.className = "path-chip-label";
      l.textContent = label;
      const v = document.createElement("span");
      v.className = "path-chip-value";
      v.textContent = String(val);
      chip.append(l, v);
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
    addChip("Кейсов:", s.cases_total);
    addSep();
    addChip("Прогонов:", s.runs_count);
    addSep();
    addChip("Чекпоинтов:", completeCps);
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
      this.onToast(`Ошибка загрузки данных сьюта: ${err.message}`, "error");
    }
  }

  _renderRunSelectors() {
    const baseSel = document.getElementById("eval-base-select");
    const targetSel = document.getElementById("eval-target-select");
    baseSel.replaceChildren();
    targetSel.replaceChildren();

    const noneOpt = document.createElement("option");
    noneOpt.value = "";
    noneOpt.textContent = "— без сравнения";
    baseSel.append(noneOpt);

    if (this.runs.length === 0) {
      const emptyOpt = document.createElement("option");
      emptyOpt.value = "";
      emptyOpt.textContent = "Нет прогонов";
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
    baseSel.title = baseObj ? formatRunFullTitle(baseObj) : "Базовый прогон для A/B сравнения";
    targetSel.title = targetObj ? formatRunFullTitle(targetObj) : "Текущий прогон";
  }

  _renderSweepsSelector() {
    const sel = document.getElementById("eval-sweep-select");
    const emptyEl = document.getElementById("eval-sweep-empty");
    const contentEl = document.getElementById("eval-sweep-content");
    const metaEl = document.getElementById("eval-sweep-meta");

    sel.replaceChildren();
    if (this.sweeps.length === 0) {
      this._sweepSeq += 1;
      sel.hidden = true;
      emptyEl.hidden = false;
      contentEl.hidden = true;
      metaEl.textContent = "";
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
      const dt = formatShortDate(sw.created_at);
      const lbl = sw.label ? ` · ${sw.label}` : "";
      opt.textContent = `${sw.param_name || sw.sweep_id}${lbl}${dt ? ` (${dt})` : ""}`;
      sel.append(opt);
    }
    const found = this.sweeps.find((s) => s.sweep_id === this.selectedSweepId);
    this.selectedSweepId = found ? found.sweep_id : this.sweeps[0].sweep_id;
    sel.value = this.selectedSweepId;
    this.sweepData = null;
    this._renderSweepChart();
  }

  _renderTrendsSummaryHint() {
    const hint = document.getElementById("eval-trends-hint");
    const parts = [];
    parts.push(`${this.runs.length} прог.`);
    if (this.sweeps.length > 0) {
      parts.push(`${this.sweeps.length} 1D-свип.`);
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
      this.evidenceRefsByCase = runRes.evidence_refs_by_case || {};
      this.compareData = doCompare && results[1] ? results[1].compare : null;

      // Ensure selectedProfile exists in targetRunData (e.g. if user ran only blind_spot_pending)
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
      }
    } catch (err) {
      if (seq !== this._runCompareSeq) return;
      this.onToast(`Ошибка загрузки прогона: ${err.message}`, "error");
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
      this.onToast(`Не удалось загрузить 1D-свип: ${err.message}`, "error");
    }
  }

  _renderProfileTabs() {
    const avail =
      this.targetRunData && Array.isArray(this.targetRunData.profiles)
        ? new Set(this.targetRunData.profiles)
        : null;
    for (const btn of document.querySelectorAll("[data-eval-profile]")) {
      const prof = btn.getAttribute("data-eval-profile");
      const active = prof === this.selectedProfile;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
      btn.disabled = avail !== null && avail.size > 0 && !avail.has(prof);
    }
  }

  _renderCompareWarnings() {
    const box = document.getElementById("eval-compare-warn");
    const textEl = document.getElementById("eval-compare-warn-text");
    const warnings =
      this.compareData && Array.isArray(this.compareData.warnings)
        ? this.compareData.warnings.map(localizeCompareWarning).filter(Boolean)
        : [];
    if (warnings.length === 0) {
      box.hidden = true;
      textEl.textContent = "";
      return;
    }
    box.hidden = false;
    textEl.textContent = warnings.join(" ");
  }

  _renderKpis() {
    const grid = document.getElementById("eval-kpi-grid");
    const noRuns = document.getElementById("eval-no-runs-notice");
    grid.replaceChildren();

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

    const cmpProf =
      this.compareData && this.compareData.profiles
        ? this.compareData.profiles[prof] || null
        : null;
    const baseSummary = cmpProf ? cmpProf.base_summary : null;
    const base = baseSummary ? extractProfileMetrics(baseSummary, prof) : null;

    const makeCard = ({ label, value, deltaText, deltaTone = "neutral", sub = "", primary = false }) => {
      const card = document.createElement("div");
      card.className = primary ? "eval-kpi-card is-primary" : "eval-kpi-card";

      const lblEl = document.createElement("span");
      lblEl.className = "eval-kpi-label";
      lblEl.textContent = label;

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
        valRow.append(dEl);
      }

      card.append(lblEl, valRow);
      if (sub) {
        const subEl = document.createElement("span");
        subEl.className = "eval-kpi-sub";
        subEl.textContent = sub;
        card.append(subEl);
      }
      grid.append(card);
    };

    const deltaFor = (curVal, baseVal, opts = {}, lowerIsBetter = false) => {
      if (curVal === null || baseVal === null) return { text: null, tone: "neutral" };
      const diff = curVal - baseVal;
      const text = formatSigned(diff, opts);
      let tone = "neutral";
      if (Math.abs(diff) >= 1e-6) {
        const improved = lowerIsBetter ? diff < 0 : diff > 0;
        tone = improved ? "ok" : "danger";
      }
      return { text, tone };
    };

    const dComp = deltaFor(cur.composite, base ? base.composite : null, { digits: 2 });
    const dPass = deltaFor(cur.passPrompt, base ? base.passPrompt : null, {
      digits: 1,
      multiply: 100,
      suffix: "п.п.",
    });
    const dFact = deltaFor(cur.factCov, base ? base.factCov : null, {
      digits: 1,
      multiply: 100,
      suffix: "п.п.",
    });
    const dTn = deltaFor(cur.cleanTn, base ? base.cleanTn : null, {
      digits: 1,
      multiply: 100,
      suffix: "п.п.",
    });

    makeCard({
      label: "Composite (0–100)",
      value: cur.composite !== null ? cur.composite.toFixed(2) : "—",
      deltaText: dComp.text,
      deltaTone: dComp.tone,
      primary: true,
    });

    if (prof === "blind_spot_pending") {
      const dNoise = deltaFor(
        cur.noiseTok,
        base ? base.noiseTok : null,
        { digits: 0, suffix: "ток." },
        true
      );
      makeCard({
        label: "recall-bs Pass",
        value: formatPct(cur.passPrompt),
        deltaText: dPass.text,
        deltaTone: dPass.tone,
      });
      makeCard({
        label: "Fact Coverage",
        value: formatPct(cur.factCov),
        deltaText: dFact.text,
        deltaTone: dFact.tone,
      });
      makeCard({
        label: "Clean TN (absent)",
        value: formatPct(cur.cleanTn),
        deltaText: dTn.text,
        deltaTone: dTn.tone,
        sub:
          cur.cleanTn !== null && cur.absentCount > 0
            ? `${cur.absentCleanCount}/${cur.absentCount} чисто`
            : "",
      });
      makeCard({
        label: "Шум на absent",
        value: cur.noiseTok !== null ? `${Math.round(cur.noiseTok)} ток.` : "—",
        deltaText: dNoise.text,
        deltaTone: dNoise.tone,
      });
    } else {
      const dExp = deltaFor(cur.passExpand, base ? base.passExpand : null, {
        digits: 1,
        multiply: 100,
        suffix: "п.п.",
      });
      makeCard({
        label: "Pass@Prompt",
        value: formatPct(cur.passPrompt),
        deltaText: dPass.text,
        deltaTone: dPass.tone,
      });
      makeCard({
        label: "Pass@Expand",
        value: formatPct(cur.passExpand),
        deltaText: dExp.text,
        deltaTone: dExp.tone,
      });
      makeCard({
        label: "Fact Coverage",
        value: formatPct(cur.factCov),
        deltaText: dFact.text,
        deltaTone: dFact.tone,
        sub: cur.snr !== null ? `SNR ${formatPct(cur.snr, 0)}` : "",
      });
      makeCard({
        label: "Clean TN (absent)",
        value: formatPct(cur.cleanTn),
        deltaText: dTn.text,
        deltaTone: dTn.tone,
        sub:
          cur.cleanTn !== null && cur.absentCount > 0
            ? `${cur.absentCleanCount}/${cur.absentCount} чисто`
            : "",
      });
    }
  }

  _renderCasesTable() {
    const bucketBar = document.getElementById("eval-bucket-filters");
    const tbody = document.getElementById("eval-cases-tbody");
    const emptyEl = document.getElementById("eval-cases-empty");
    const wrapEl = document.getElementById("eval-cases-table-wrap");
    const summaryEl = document.getElementById("eval-cases-summary");
    const deltaTh = document.getElementById("eval-delta-col-th");
    const statusSel = document.getElementById("eval-status-filter");

    const prof = this.selectedProfile;
    const allRows =
      this.targetRunData &&
      this.targetRunData.profile_results &&
      Array.isArray(this.targetRunData.profile_results[prof])
        ? this.targetRunData.profile_results[prof]
        : [];

    const cmpProf =
      this.compareData && this.compareData.profiles
        ? this.compareData.profiles[prof] || null
        : null;
    const hasCompare = Boolean(cmpProf);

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

    // Build bucket tabs strictly for buckets present in this profile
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
      btn.textContent = bKey === "all" ? "Все" : bKey;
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
      sumParts.push(`${filtered.length} из ${allRows.length}`);
    }
    if (cmpProf) {
      const impStr =
        cmpProf.improved_count > 0 ? `+${cmpProf.improved_count} улучш.` : "0 улучш.";
      const regStr =
        cmpProf.regressed_count > 0 ? `−${cmpProf.regressed_count} регр.` : "0 регр.";
      sumParts.push(impStr, regStr);
    } else if (sumParts.length === 0) {
      sumParts.push(`${allRows.length} шт.`);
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

      // Col 1: Case title + quiet case_id (button for full keyboard accessibility)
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
        this._openCaseDialog(row);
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

      // Col 3: Distance tokens
      const tdDist = document.createElement("td");
      tdDist.className = "num-cell";
      const distTok =
        row.distance && typeof row.distance.distance_tokens === "number"
          ? row.distance.distance_tokens
          : null;
      tdDist.textContent = distTok !== null ? formatInt(distTok) : "—";

      // Col 4: Outcome / Failure reason
      const tdOutcome = document.createElement("td");
      tdOutcome.append(createOutcomePill(row.outcome));
      if (row.outcome === "HIT_HISTORY_ONLY" && row.l1_failure_reason) {
        const subReason = document.createElement("span");
        subReason.className = "eval-outcome-sub";
        subReason.textContent = `L1: ${row.l1_failure_reason}`;
        tdOutcome.append(subReason);
      }

      // Col 5: Fact % (unit % already in column header "Факты, %")
      const tdFact = document.createElement("td");
      tdFact.className = "num-cell";
      tdFact.textContent =
        typeof row.fact_coverage_direct === "number"
          ? String(Math.round(row.fact_coverage_direct * 100))
          : "—";

      // Col 6: Injected tokens
      const tdTok = document.createElement("td");
      tdTok.className = "num-cell";
      tdTok.textContent = formatInt(row.injected_tokens ?? 0);

      trEl.append(thCase, tdBucket, tdDist, tdOutcome, tdFact, tdTok);

      // Col 7: Delta vs base
      if (hasCompare) {
        const tdDelta = document.createElement("td");
        const tr = transByCase.get(row.case_id);
        if (!tr) {
          tdDelta.textContent = "—";
        } else if (tr.direction === "improved") {
          const pill = document.createElement("span");
          pill.className = "eval-delta-badge is-ok";
          pill.textContent = "↑ Улучш.";
          pill.title = `${tr.base_outcome} → ${tr.target_outcome}`;
          tdDelta.append(pill);
        } else if (tr.direction === "regressed") {
          const pill = document.createElement("span");
          pill.className = "eval-delta-badge is-danger";
          pill.textContent = "↓ Регр.";
          pill.title = `${tr.base_outcome} → ${tr.target_outcome}`;
          tdDelta.append(pill);
        } else if (tr.status === "added") {
          const pill = document.createElement("span");
          pill.className = "eval-delta-badge is-neutral";
          pill.textContent = "Новый";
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
        this._openCaseDialog(row);
      });

      tbody.append(trEl);
    }
  }

  // ---------------------------------------------------------------------------
  // Interactive SVG charts (strictly createElementNS, vertical Y label, bottom legend)
  // ---------------------------------------------------------------------------

  _renderInteractiveLineChart({
    wrapEl,
    hoverBarEl,
    legendEl,
    points,
    series,
    yLabel,
    xTitlePrefix = "",
    emptyMessage = "Недостаточно данных для графика.",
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
    const H = 212;
    const padL = 54;
    const padR = 46;
    const padT = 16;
    const padB = 30;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const yMax = 105;

    const svg = svgEl("svg", {
      class: "eval-chart-svg",
      viewBox: `0 0 ${W} ${H}`,
      role: "img",
      "aria-label": `${yLabel}: ${points.length} точек`,
    });

    // Horizontal gridlines & Y ticks (0..100 inside 0..108 headroom so 100% never clips top)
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

    // Rotated vertical Y-axis label on left (minimalist-ui-design §6)
    const yAxisText = svgEl("text", {
      x: 13,
      y: (padT + plotH / 2).toFixed(1),
      transform: `rotate(-90 13 ${(padT + plotH / 2).toFixed(1)})`,
      class: "eval-chart-axis-label",
    });
    yAxisText.textContent = yLabel;
    svg.append(yAxisText);

    // X coordinates
    const xAt = (idx) => {
      if (points.length === 1) return padL + plotW / 2;
      return padL + (idx / (points.length - 1)) * plotW;
    };

    // Slight deterministic vertical disambiguation when two secondary series share identical Y
    const yAtSeries = (pt, s) => {
      const v = pt.values[s.key];
      const base = yAtRaw(v);
      if (s.overlapOffsetPx) {
        const otherKeys = series.filter((o) => o.key !== s.key && o.overlapOffsetPx !== undefined);
        const collides = otherKeys.some((o) => {
          const ov = pt.values[o.key];
          return typeof ov === "number" && Math.abs(ov - v) < 1.0;
        });
        if (collides) return base + s.overlapOffsetPx;
      }
      return base;
    };

    // Vertical interactive crosshair
    const crosshair = svgEl("line", {
      x1: xAt(points.length - 1).toFixed(1),
      y1: padT,
      x2: xAt(points.length - 1).toFixed(1),
      y2: padT + plotH,
      class: "eval-chart-crosshair",
    });
    svg.append(crosshair);

    // Series paths & point nodes
    const haloCircles = [];
    for (const s of series) {
      const coords = [];
      for (let i = 0; i < points.length; i++) {
        const v = points[i].values[s.key];
        if (typeof v === "number" && Number.isFinite(v)) {
          coords.push({ i, x: xAt(i), y: yAtSeries(points[i], s), v });
        }
      }
      const dashCls = s.dotted ? " is-dotted" : s.dashed ? " is-dashed" : "";
      if (coords.length >= 2) {
        const d = coords
          .map((c, j) => `${j === 0 ? "M" : "L"}${c.x.toFixed(1)} ${c.y.toFixed(1)}`)
          .join(" ");
        svg.append(
          svgEl("path", {
            d,
            class: `eval-chart-line is-${s.tone}${dashCls}`,
          })
        );
      }
      for (const c of coords) {
        svg.append(
          svgEl("circle", {
            cx: c.x.toFixed(1),
            cy: c.y.toFixed(1),
            r: s.ringDot ? 2.8 : s.dashed ? 2.5 : 3.4,
            class: `eval-chart-dot is-${s.tone}${s.ringDot ? " is-ring" : ""}`,
          })
        );
      }
      const halo = svgEl("circle", {
        cx: xAt(points.length - 1).toFixed(1),
        cy: padT,
        r: 4.8,
        class: `eval-chart-halo is-${s.tone}`,
      });
      halo.setAttribute("visibility", "hidden");
      svg.append(halo);
      haloCircles.push({ series: s, el: halo });
    }

    // X tick labels (avoid crowding & edge clipping)
    const labelStep = points.length > 7 ? Math.ceil(points.length / 6) : 1;
    for (let i = 0; i < points.length; i++) {
      if (i !== 0 && i !== points.length - 1 && i % labelStep !== 0) continue;
      let anchorCls = "eval-chart-tick-x";
      if (points.length >= 2 && i === 0 && points[i].xLabel.length > 6) {
        anchorCls = "eval-chart-tick-x-start";
      } else if (points.length >= 2 && i === points.length - 1 && points[i].xLabel.length > 6) {
        anchorCls = "eval-chart-tick-x-end";
      }
      const t = svgEl("text", {
        x: xAt(i).toFixed(1),
        y: H - 8,
        class: `eval-chart-tick ${anchorCls}`,
      });
      t.textContent = points[i].xLabel;
      svg.append(t);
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

      hoverBarEl.replaceChildren();
      const head = document.createElement("span");
      head.className = "eval-hover-title";
      head.textContent = xTitlePrefix ? `${xTitlePrefix}${pt.fullLabel}` : pt.fullLabel;
      hoverBarEl.append(head);

      for (const s of series) {
        const v = pt.values[s.key];
        const item = document.createElement("span");
        item.className = "eval-hover-metric";
        const dot = document.createElement("span");
        const dCls = s.dotted ? " is-dotted" : s.dashed ? " is-dashed" : "";
        dot.className = `eval-legend-dot is-${s.tone}${dCls}`;
        dot.setAttribute("aria-hidden", "true");
        const txt = document.createElement("span");
        txt.textContent =
          typeof v === "number" && Number.isFinite(v)
            ? `${s.label}: ${v.toFixed(s.digits ?? 1)}${s.suffix || ""}`
            : `${s.label}: —`;
        item.append(dot, txt);
        hoverBarEl.append(item);
      }

      if (pt.extraText) {
        const extra = document.createElement("span");
        extra.className = "eval-hover-extra";
        extra.textContent = pt.extraText;
        hoverBarEl.append(extra);
      }

      if (typeof onActiveIndexChange === "function") {
        onActiveIndexChange(idx);
      }
    };

    // Interactive vertical hit columns (mouse + keyboard focusable)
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

    // Initialize readout to target/latest point
    renderReadout(defaultIdx);
  }

  _renderTrendChart() {
    const prof = this.selectedProfile;
    const periodEl = document.getElementById("eval-trend-period");
    const tbody = document.getElementById("eval-runs-history-tbody");

    // Chronological order (oldest -> newest) for chart, newest-first for table
    const matching = this.runs.filter(
      (r) => r.profile_summaries && r.profile_summaries[prof]
    );
    const chrono = [...matching].reverse().slice(-15);

    periodEl.textContent =
      chrono.length > 0
        ? `${chrono.length} прог. · ${PROFILE_LABELS[prof] || prof}`
        : PROFILE_LABELS[prof] || prof;

    const points = chrono.map((r) => {
      const m = extractProfileMetrics(r.profile_summaries[prof], prof);
      return {
        runId: r.run_id,
        xLabel: formatRunShortLabel(r),
        fullLabel: formatRunOptionLabel(r),
        values: {
          composite: m.composite,
          pass: m.passPrompt !== null ? m.passPrompt * 100 : null,
          tn: m.cleanTn !== null ? m.cleanTn * 100 : null,
        },
        extraText: "",
      };
    });

    tbody.replaceChildren();
    const rowByRunId = new Map();
    for (const r of matching.slice(0, 12)) {
      const m = extractProfileMetrics(r.profile_summaries[prof], prof);
      const tr = document.createElement("tr");

      const th = document.createElement("th");
      th.scope = "row";
      th.title = formatRunFullTitle(r);
      const primaryName = document.createElement("span");
      primaryName.className = "eval-mini-name";
      primaryName.textContent = r.label || formatRunShortLabel(r);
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

      const tdTn = document.createElement("td");
      tdTn.className = "num-cell";
      tdTn.textContent =
        m.cleanTn !== null ? (m.cleanTn * 100).toFixed(1) : "—";

      tr.append(th, tdMode, tdComp, tdPass, tdTn);
      tbody.append(tr);
      rowByRunId.set(r.run_id, tr);
    }

    const targetPointIdx = points.findIndex((p) => p.runId === this.targetRunId);

    this._renderInteractiveLineChart({
      wrapEl: document.getElementById("eval-trend-chart-wrap"),
      hoverBarEl: document.getElementById("eval-trend-hover-bar"),
      legendEl: document.getElementById("eval-trend-legend"),
      points,
      initialIndex: targetPointIdx >= 0 ? targetPointIdx : points.length - 1,
      series: [
        { key: "composite", label: "Composite", tone: "accent", digits: 2 },
        {
          key: "pass",
          label: "Pass",
          tone: "ok",
          digits: 1,
          suffix: "%",
          dashed: true,
          overlapOffsetPx: -3.2,
        },
        {
          key: "tn",
          label: "Clean TN",
          tone: "tn",
          digits: 1,
          suffix: "%",
          dotted: true,
          ringDot: true,
          overlapOffsetPx: 2.6,
        },
      ],
      yLabel: "Балл / %",
      emptyMessage: "Для выбранного профиля пока нет сохранённых прогонов.",
      onActiveIndexChange: (idx) => {
        const activeId = points[idx] ? points[idx].runId : null;
        for (const [rid, tr] of rowByRunId.entries()) {
          tr.classList.toggle("is-hovered", rid === activeId);
        }
      },
    });
  }

  _renderSweepChart() {
    const metaEl = document.getElementById("eval-sweep-meta");
    const tbody = document.getElementById("eval-sweep-tbody");
    const sw = this.sweepData;

    if (!sw || !Array.isArray(sw.points)) {
      metaEl.textContent = "";
      tbody.replaceChildren();
      document.getElementById("eval-sweep-chart-wrap").replaceChildren();
      document.getElementById("eval-sweep-hover-bar").replaceChildren();
      return;
    }

    const prof = this.selectedProfile;
    const sampleProfiles = sw.points[0] && sw.points[0].profiles ? Object.keys(sw.points[0].profiles) : [];
    const effProf = sampleProfiles.includes(prof) ? prof : sampleProfiles[0] || prof;

    const dt = formatShortDate(sw.created_at);
    metaEl.textContent = `${sw.points.length} т.${dt ? ` · ${dt}` : ""}`;

    const points = sw.points.map((pt) => {
      const pd = (pt.profiles && pt.profiles[effProf]) || {};
      const pos =
        effProf === "blind_spot_pending" ? pd.recall_bs || {} : pd.recall_long || {};
      const passRate = typeof pos.pass_prompt_rate === "number" ? pos.pass_prompt_rate * 100 : null;
      const tnRate = typeof pd.absent_zero_inject === "number" ? pd.absent_zero_inject * 100 : null;
      const margin = typeof pd.margin === "number" ? pd.margin : null;
      return {
        xLabel: String(pt.value),
        fullLabel: `${sw.param_name} = ${pt.value}`,
        values: {
          composite: typeof pd.composite_score === "number" ? pd.composite_score : null,
          pass: passRate,
          tn: tnRate,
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

      tr.append(th, tdComp, tdPass, tdTn, tdMargin);
      tbody.append(tr);
      sweepRows.push(tr);
    }

    this._renderInteractiveLineChart({
      wrapEl: document.getElementById("eval-sweep-chart-wrap"),
      hoverBarEl: document.getElementById("eval-sweep-hover-bar"),
      legendEl: document.getElementById("eval-sweep-legend"),
      points,
      series: [
        { key: "composite", label: "Composite", tone: "accent", digits: 2 },
        {
          key: "pass",
          label: "Pass",
          tone: "ok",
          digits: 1,
          suffix: "%",
          dashed: true,
          overlapOffsetPx: -3.2,
        },
        {
          key: "tn",
          label: "Clean TN",
          tone: "tn",
          digits: 1,
          suffix: "%",
          dotted: true,
          ringDot: true,
          overlapOffsetPx: 2.6,
        },
      ],
      yLabel: "Балл / %",
      emptyMessage: "В выбранном 1D-свипе нет точек для отображения.",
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

    // 1. Run tab
    const runProf = document.getElementById("eval-run-profile").value;
    const runMode = document.getElementById("eval-run-mode").value;
    const cpWrap = document.getElementById("eval-run-cp-wrap");
    const cpSel = document.getElementById("eval-run-checkpoint");
    const cpNote = document.getElementById("eval-run-cp-note");
    const solverLine = document.getElementById("eval-solver-llm-line");
    const runHint = document.getElementById("eval-run-disabled-hint");
    const runSubmit = document.getElementById("eval-run-submit");

    const needCp = runProf !== "blind_spot_pending";
    const prevSelectedCp = cpSel.value;
    const completeCps = suite
      ? (suite.checkpoints || []).filter((c) => c.complete)
      : [];

    cpSel.replaceChildren();
    if (completeCps.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Нет готовых чекпоинтов";
      cpSel.append(opt);
    } else {
      for (const cp of completeCps) {
        const opt = document.createElement("option");
        opt.value = cp.fingerprint;
        const dt = formatShortDate(cp.updated_at);
        const tag = cp.matches_current_config ? "текущий конфиг" : "сохранённый";
        opt.textContent = `${cp.fingerprint.slice(0, 12)} · ${cp.cases_done}/${cp.cases_total}${dt ? ` · ${dt}` : ""} (${tag})`;
        cpSel.append(opt);
      }
      if (prevSelectedCp && completeCps.some((c) => c.fingerprint === prevSelectedCp)) {
        cpSel.value = prevSelectedCp;
      } else {
        // Auto-select matching current config first, else newest complete checkpoint
        const best = completeCps.find((c) => c.matches_current_config) || completeCps[0];
        cpSel.value = best.fingerprint;
      }
    }

    cpSel.disabled = !needCp || completeCps.length === 0;
    cpWrap.classList.toggle("is-muted", !needCp);

    const chosenCpObj = completeCps.find((c) => c.fingerprint === cpSel.value) || null;
    if (!needCp) {
      cpNote.textContent = "Для профиля «До сна» (blind_spot_pending) чекпоинты L1 не требуются.";
    } else if (!chosenCpObj) {
      cpNote.textContent = "Соберите чекпоинты на вкладке «Чекпоинты» или выберите «До сна».";
    } else if (!chosenCpObj.matches_current_config) {
      cpNote.textContent =
        "Используется готовый чекпоинт от предыдущей версии сна — пересборка для 0-LLM оценки не требуется.";
    } else {
      cpNote.textContent = "Чекпоинт совпадает с текущими настройками Archivist.";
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
          extHint.textContent = "В этом наборе нет external-кейсов.";
          extHint.hidden = false;
        }
      } else if (needCp && chosenCpObj && !chosenCpObj.include_external) {
        extChk.checked = false;
        extChk.disabled = true;
        if (extHint) {
          extHint.textContent =
            "Выбранный чекпоинт собран без external-кейсов — пересоберите на вкладке «Чекпоинты» с этой опцией.";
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
        const ext = solverInfo.is_loopback ? "" : " · внешний HTTPS";
        const histInfo =
          runProf === "memory_only"
            ? " · без истории (0 ток.)"
            : typeof this.maxHistoryTokens === "number"
              ? ` · история ≤ ${formatInt(this.maxHistoryTokens)} ток.`
              : "";
        solverLine.textContent = `Solver: ${solverInfo.model} · ${solverInfo.base_url}${histInfo}${ext}`;
        solverLine.classList.toggle("is-warn", !solverInfo.is_loopback);
      } else {
        solverLine.textContent = "Solver не настроен (укажите Base URL и модель в «Настройках»).";
        solverLine.classList.add("is-warn");
      }
      if (!this.profileInitialized || !solverConfigured) {
        runBlockReason =
          "Для режима +Solver инициализируйте профиль и настройте Solver в «Настройках» (0-LLM режим доступен сразу).";
      }
    } else {
      solverLine.hidden = true;
      solverLine.textContent = "";
    }

    if (!runBlockReason && !suite) {
      runBlockReason = "Сначала выберите набор бенчмарка.";
    } else if (!runBlockReason && needCp && !chosenCpObj) {
      runBlockReason =
        "Нет готовых чекпоинтов L1 — соберите их на вкладке «Чекпоинты» или выберите «До сна».";
    } else if (!runBlockReason && jobRunning) {
      runBlockReason = "Дождитесь завершения текущей фоновой задачи.";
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
      const ext = archInfo.is_loopback ? "" : " · внешний HTTPS";
      archLine.textContent = `Archivist: ${archInfo.model} · ${archInfo.base_url}${ext}`;
      archLine.classList.toggle("is-warn", !archInfo.is_loopback);
    } else {
      archLine.textContent = "Archivist не настроен (укажите Base URL и модель в «Настройках»).";
      archLine.classList.add("is-warn");
    }

    if (suite) {
      const expFp = suite.expected_archivist_fingerprint;
      const curMatch = (suite.checkpoints || []).find(
        (c) => expFp && c.fingerprint === expFp
      );
      if (curMatch && curMatch.complete) {
        cpStatusLine.textContent = `Целевой fp ${expFp.slice(0, 12)}: уже собран (${curMatch.cases_done}/${curMatch.cases_total} кейсов).`;
      } else if (curMatch) {
        cpStatusLine.textContent = `Целевой fp ${expFp.slice(0, 12)}: прогресс ${curMatch.cases_done}/${curMatch.cases_total} кейсов (${curMatch.batches_done}/${curMatch.batches_total} батчей) — можно продолжить.`;
      } else if (expFp) {
        cpStatusLine.textContent = `Целевой fp ${expFp.slice(0, 12)}: новая сборка (используется локальный LM Studio из Настроек).`;
      } else {
        cpStatusLine.textContent = "";
      }
    } else {
      cpStatusLine.textContent = "";
    }

    let cpBlockReason = "";
    if (!this.profileInitialized || !archConfigured) {
      cpBlockReason =
        "Для сборки чекпоинтов инициализируйте профиль и проверьте Archivist в «Настройках».";
    } else if (!suite) {
      cpBlockReason = "Сначала выберите набор бенчмарка.";
    } else if (jobRunning) {
      cpBlockReason = "Дождитесь завершения текущей фоновой задачи.";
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
      this.onToast(`Не удалось запустить оценку: ${err.message}`, "error");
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
          setFieldErr(inp, errId, `Укажите целое число (${minVal}–${maxVal})`);
          return { ok: false, inp };
        }
        setFieldErr(inp, errId, "");
        return { ok: true, value: null };
      }
      if (!STRICT_INT_RE.test(raw)) {
        setFieldErr(inp, errId, "Допустимо только целое число");
        return { ok: false, inp };
      }
      const n = Number.parseInt(raw, 10);
      if (n < minVal || n > maxVal) {
        setFieldErr(inp, errId, `Значение от ${minVal} до ${maxVal}`);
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
      this.onToast(`Не удалось запустить сборку чекпоинтов: ${err.message}`, "error");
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
      this.onToast(`Не удалось остановить задачу: ${err.message}`, "error");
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
        p.batches_total > 0 ? `батч ${p.batches_done || 0}/${p.batches_total}` : "подготовка";
      const phaseStr = p.phase ? ` · ${p.phase}` : "";
      labelEl.textContent = `Сборка чекпоинтов · ${batchStr}${phaseStr}`;
    } else {
      const profLbl = PROFILE_LABELS[p.profile] || p.profile || "";
      const cStr = p.cases_total > 0 ? `${p.cases_done || 0}/${p.cases_total}` : "подготовка";
      labelEl.textContent = `Оценка бенчмарка${profLbl ? ` · ${profLbl}` : ""} · ${cStr}`;
    }

    const parts = [];
    if (p.case_id) parts.push(`кейс: ${p.case_id}`);
    if (job.kind === "eval_build_checkpoints" && p.cases_total > 0) {
      parts.push(`чекпоинты: ${p.cases_done || 0}/${p.cases_total}`);
    }
    if (typeof p.elapsed_sec === "number") parts.push(`прошло: ${p.elapsed_sec.toFixed(0)} с`);
    if (typeof p.eta_sec === "number" && p.eta_sec > 0) {
      parts.push(`осталось ~${Math.ceil(p.eta_sec)} с`);
    }
    if (job.cancel_requested) parts.push("останавливаем после текущего шага");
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
    cancelBtn.textContent = job.cancel_requested ? "Останавливаем…" : "Остановить";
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
        ? "Ошибка сборки чекпоинтов"
        : "Ошибка оценки бенчмарка";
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
    if (errCopyBtn) errCopyBtn.textContent = "Копировать";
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
      this._setJobError(latestEval, "Сбой фоновой задачи бенчмарка");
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
          `Оценка завершена: ${res.run_id} (${Number(res.duration_sec || 0).toFixed(1)} с)`,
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
        this.onToast("Оценка остановлена — существующие прогоны не затронуты", "warn");
      } else if (job.status === "failed") {
        const msg = (job.error && job.error.message) || "Сбой оценки бенчмарка";
        this._setJobError(job, "Сбой оценки бенчмарка");
        this.onToast(msg, "error");
      }
      return;
    }

    if (job.kind === "eval_build_checkpoints") {
      if (job.status === "completed" && job.result) {
        const res = job.result;
        const msg = res.complete
          ? `Чекпоинты готовы (${res.cases_done}/${res.cases_total})`
          : `Сборка приостановлена: ${res.cases_done}/${res.cases_total} кейсов (${res.stopped_reason || "partial"})`;
        this.onToast(msg, res.complete ? "ok" : "warn");
      } else if (job.status === "cancelled") {
        this.onToast("Сборка чекпоинтов остановлена — прогресс сохранён для resume", "warn");
      } else if (job.status === "failed") {
        const msg = (job.error && job.error.message) || "Сбой сборки чекпоинтов";
        this._setJobError(job, "Сбой сборки чекпоинтов");
        this.onToast(msg, "error");
      }
      if (this.loaded) {
        await this._refreshSuitesMetadataQuiet();
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Case Inspector <dialog> (stacks cleanly beneath read-only NodeDrawer)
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
    if (row.distance && typeof row.distance.distance_tokens === "number") {
      metaParts.push(`глубина: ${formatInt(row.distance.distance_tokens)} ток.`);
    }
    if (row.distance && typeof row.distance.distance_turns === "number") {
      metaParts.push(`${row.distance.distance_turns} ходов`);
    }
    metaEl.textContent = metaParts.join(" · ");

    const checkpointFp =
      this.targetRunData && this.targetRunData.checkpoint_fingerprint
        ? String(this.targetRunData.checkpoint_fingerprint)
        : "";
    // Strictly block NodeDrawer links on blind_spot_pending or when checkpoint_fingerprint is absent
    const canOpenCheckpointNode =
      Boolean(checkpointFp) && this.selectedProfile !== "blind_spot_pending";

    const makeNodeChip = (nodeId, labelPrefix = "") => {
      if (canOpenCheckpointNode && typeof this.onOpenCheckpointNode === "function") {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "eval-node-chip";
        btn.textContent = labelPrefix ? `${labelPrefix} ${nodeId}` : nodeId;
        btn.title = `Открыть узел ${nodeId} из чекпоинта (только чтение)`;
        btn.addEventListener("click", () => {
          this.onOpenCheckpointNode({
            suiteId: this.selectedSuiteId,
            fingerprint: checkpointFp,
            caseId: row.case_id,
            nodeId,
          });
        });
        return btn;
      }
      const span = document.createElement("span");
      span.className = "eval-node-chip is-static";
      span.textContent = labelPrefix ? `${labelPrefix} ${nodeId}` : nodeId;
      return span;
    };

    bodyEl.replaceChildren();

    const addSection = (heading) => {
      const sec = document.createElement("section");
      sec.className = "drawer-section";
      const h = document.createElement("h2");
      h.className = "drawer-section-title";
      h.textContent = heading;
      sec.append(h);
      bodyEl.append(sec);
      return sec;
    };

    // 1. User query prompt (T_0)
    const secQuery = addSection("Запрос пользователя (T₀)");
    const qBlock = document.createElement("blockquote");
    qBlock.className = "eval-prompt-quote";
    qBlock.textContent = row.query_prompt || "—";
    secQuery.append(qBlock);

    // 2. Recalled memory layers (L0, N1, N2, Beacons, Pending)
    const tr = row.trace || {};
    const secMem = addSection("Попало в контекст памяти");
    const layerSpecs = [
      { label: "L0", ids: tr.l0_ids || [] },
      { label: "N1", ids: tr.n1_ids || [] },
      { label: "N2", ids: tr.n2_ids || [] },
      { label: "Маяки", ids: tr.beacon_ids || [] },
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
      lbl.textContent = `${ls.label}:`;
      const chips = document.createElement("div");
      chips.className = "drawer-tag-row";
      for (const nid of ls.ids) {
        chips.append(makeNodeChip(nid));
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
      lbl.textContent = "До сна (L2):";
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
      p.textContent = "В контекст не подано ни одного узла памяти (0 токенов).";
      secMem.append(p);
    }

    if (tr.recalled_memory_xml || tr.pending_fallback_xml) {
      const det = document.createElement("details");
      det.className = "inline-details inline-details-quiet";
      const sum = document.createElement("summary");
      sum.className = "inline-details-summary";
      const sumT = document.createElement("span");
      sumT.className = "inline-details-title";
      sumT.textContent = `Сырой XML контекста (${formatInt(row.injected_tokens ?? 0)} ток.)`;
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

    // 3. Gate & Candidates diagnostics
    const secGate = addSection("Диагностика гейта и кандидатов");
    const dl = document.createElement("dl");
    dl.className = "drawer-metrics-grid";
    const addMetric = (k, v) => {
      const item = document.createElement("div");
      item.className = "drawer-metric-item";
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = String(v);
      item.append(dt, dd);
      dl.append(item);
    };
    addMetric("Gate score", Number(row.gate_score || 0).toFixed(4));
    addMetric("Gate passed", row.gate_passed ? "да" : "нет");
    addMetric("Причина гейта", tr.gate_reason || "—");
    addMetric("Токенов памяти", formatInt(row.injected_tokens ?? 0));
    secGate.append(dl);

    const topCands = Array.isArray(tr.top_candidates) ? tr.top_candidates : [];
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
        const scoreEl = document.createElement("span");
        scoreEl.className = "drawer-act-seq";
        scoreEl.textContent = Number(c.score || 0).toFixed(3);
        li.append(left, scoreEl);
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
      sumT.textContent = "Запрос FTS";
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

    // 4. Required facts & evidence refs
    const reqFacts = Array.isArray(row.required_facts) ? row.required_facts : [];
    const evRefs = this.evidenceRefsByCase[row.case_id] || [];
    if (reqFacts.length > 0 || evRefs.length > 0) {
      const secFacts = addSection("Факты и доказательства");
      if (reqFacts.length > 0) {
        const directFlags = Array.isArray(row.fact_matches_direct) ? row.fact_matches_direct : [];
        const expFlags = Array.isArray(row.fact_matches_expandable)
          ? row.fact_matches_expandable
          : [];
        const ul = document.createElement("ul");
        ul.className = "drawer-list";
        reqFacts.forEach((aliases, idx) => {
          const li = document.createElement("li");
          li.className = "eval-fact-row";
          const inDirect = Boolean(directFlags[idx]);
          const inExp = Boolean(expFlags[idx]);
          const statusSpan = document.createElement("span");
          statusSpan.className = `eval-fact-status ${
            inDirect ? "is-ok" : inExp ? "is-warn" : "is-danger"
          }`;
          statusSpan.textContent = inDirect
            ? "✓ напрямую"
            : inExp
              ? "◎ через expand"
              : "✕ пропущено";
          const txt = document.createElement("span");
          txt.className = "eval-fact-aliases";
          txt.textContent = Array.isArray(aliases) ? aliases.join(" / ") : String(aliases);
          li.append(statusSpan, txt);
          ul.append(li);
        });
        secFacts.append(ul);
      }

      if (evRefs.length > 0) {
        const ul = document.createElement("ul");
        ul.className = "drawer-list eval-ev-list";
        for (const ev of evRefs) {
          const li = document.createElement("li");
          li.className = "drawer-list-item";
          const meta = document.createElement("div");
          meta.className = "drawer-item-meta";
          meta.textContent = `${ev.source_id}[${ev.msg_index}] · ${ev.role}`;
          const quote = document.createElement("blockquote");
          quote.className = "drawer-quote";
          quote.textContent = `«${ev.quote}»`;
          li.append(meta, quote);
          ul.append(li);
        }
        secFacts.append(ul);
      }
    }

    // 5. Solver answer (only for retrieval_and_solver)
    if (row.solver) {
      const secSolver = addSection("Ответ Solver (+LLM)");
      const ans = document.createElement("p");
      ans.className = "drawer-field-value drawer-field-primary";
      ans.textContent = row.solver.answer || "—";
      secSolver.append(ans);

      if (Array.isArray(row.solver.expanded_node_ids) && row.solver.expanded_node_ids.length > 0) {
        const rowExp = document.createElement("div");
        rowExp.className = "eval-layer-row";
        const lbl = document.createElement("span");
        lbl.className = "eval-layer-label";
        lbl.textContent = "expand_node:";
        const chips = document.createElement("div");
        chips.className = "drawer-tag-row";
        for (const nid of row.solver.expanded_node_ids) {
          chips.append(makeNodeChip(nid));
        }
        rowExp.append(lbl, chips);
        secSolver.append(rowExp);
      }

      if (row.solver.deterministic_outcome) {
        const detOut = document.createElement("p");
        detOut.className = "verify-msg verify-msg-error";
        detOut.textContent = `Детерминированный исход: ${row.solver.deterministic_outcome}`;
        secSolver.append(detOut);
      }

      const hFlags = Array.isArray(row.solver.heuristic_flags) ? row.solver.heuristic_flags : [];
      if (hFlags.length > 0) {
        const warn = document.createElement("div");
        warn.className = "inline-notice notice-warn";
        const txt = document.createElement("span");
        txt.textContent = `Эвристический флаг: ${hFlags.join(", ")} — проверяйте ответ вручную.`;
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
      sumT.textContent = "Эталон из реального диалога (reference_aftermath)";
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
      addRefBlock("Исходный промах", ra.original_miss);
      addRefBlock("Уточнение пользователя", ra.user_followup);
      addRefBlock("Восстановленный ответ", ra.recovered_answer);
      det.append(sum, dBody);
      bodyEl.append(det);
    }

    if (!this._caseDialog.open) {
      this._caseDialog.showModal();
      titleEl.focus({ preventScroll: true });
    }
  }
}
