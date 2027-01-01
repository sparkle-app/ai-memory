/**
 * Phase 4.3 Unified Settings view:
 * - 4 logical sections, 0 duplicates (LLM connection, Chat & Memory budgets with live SVG visual,
 *   Search & Noise Filter, Sleep/Compression/Forgetting ACT-R).
 * - Fixed LLM probe status (green only when reachable AND configured model found; amber .is-warn when model missing;
 *   clicking a model chip transitions probe box immediately to .is-ok).
 * - Single unified "Сохранить настройки" action calling PUT /api/v1/config/file with sync_runtime: true.
 */

import { probeLlm, saveConfigFile } from "../api.js";
import { confirmAction } from "../components/dialogs.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1"]);
const STRICT_INT_RE = /^-?\d+$/;
const STRICT_FLOAT_RE = /^-?\d+(?:\.\d+)?$/;

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) {
      el.setAttribute(k, String(v));
    }
  }
  return el;
}

function formatInt(val) {
  const num = Number(val);
  if (!Number.isFinite(num)) return "0";
  return Math.round(num).toLocaleString("en-US");
}

function shortPathTail(fullPath, segments = 2) {
  const parts = String(fullPath || "")
    .split(/[\\/]+/)
    .filter(Boolean);
  if (parts.length <= segments) return fullPath;
  return `…/${parts.slice(-segments).join("/")}`;
}

function urlOriginKey(rawUrl) {
  try {
    const parsed = new URL(rawUrl.trim());
    const scheme = parsed.protocol.toLowerCase();
    const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, "");
    const port =
      parsed.port || (scheme === "http:" ? "80" : scheme === "https:" ? "443" : "");
    return `${scheme}//${host}:${port}`;
  } catch (_) {
    return "";
  }
}

function isExternalHttpsUrl(rawUrl) {
  try {
    const parsed = new URL(rawUrl.trim());
    const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, "");
    return parsed.protocol === "https:" && !LOOPBACK_HOSTS.has(host);
  } catch (_) {
    return false;
  }
}

function validateUrlField(rawUrl) {
  const val = rawUrl.trim();
  if (!val) {
    return "Enter a server URL, e.g. http://127.0.0.1:1235/v1";
  }
  let parsed;
  try {
    parsed = new URL(val);
  } catch (_) {
    return "Invalid URL (expected http:// or https://)";
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return "Only http:// and https:// schemes are supported";
  }
  if (parsed.username || parsed.password) {
    return "Do not include credentials inside the URL";
  }
  if (parsed.search || parsed.hash) {
    return "Remove query parameters and #fragment from Base URL";
  }
  const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, "");
  if (parsed.protocol === "http:" && !LOOPBACK_HOSTS.has(host)) {
    return "Plain http:// is only allowed for localhost / 127.0.0.1; use https:// for remote hosts";
  }
  return "";
}

function parseStrictInt(raw) {
  const s = String(raw ?? "").trim();
  if (!STRICT_INT_RE.test(s)) return null;
  const n = Number(s);
  return Number.isSafeInteger(n) ? n : null;
}

function parseStrictFloat(raw) {
  const s = String(raw ?? "").trim().replace(",", ".");
  if (!STRICT_FLOAT_RE.test(s)) return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function setFieldError(inputEl, errorElId, message) {
  const errEl = document.getElementById(errorElId);
  if (message) {
    if (inputEl) inputEl.setAttribute("aria-invalid", "true");
    if (errEl) errEl.textContent = message;
  } else {
    if (inputEl) inputEl.removeAttribute("aria-invalid");
    if (errEl) errEl.textContent = "";
  }
}

export class SettingsView {
  constructor({
    onToast,
    onRefreshStatus,
    onReloadFileConfig,
    onRuntimeSettingsChanged = () => {},
  }) {
    this.onToast = onToast;
    this.onRefreshStatus = onRefreshStatus;
    this.onReloadFileConfig = onReloadFileConfig;
    this.onRuntimeSettingsChanged = onRuntimeSettingsChanged;

    this.activeTarget = "solver";
    this.configData = null;
    this.llmDrafts = {
      solver: null,
      archivist: null,
    };
    this._probeSeq = 0;
    this._probeAbort = null;
    this._lastProbe = null;
    this._isDirty = false;
    this._saving = false;

    this._bindEvents();
  }

  _markDirty() {
    if (!this._isDirty) {
      this._isDirty = true;
      this._renderDirtyIndicator();
    }
  }

  _clearDirty() {
    this._isDirty = false;
    this._renderDirtyIndicator();
  }

  _renderDirtyIndicator() {
    const el = document.getElementById("settings-dirty-indicator");
    if (!el) return;
    if (this._isDirty) {
      el.textContent = "● Unsaved changes";
      el.classList.add("is-dirty");
    } else {
      el.textContent = "All changes saved";
      el.classList.remove("is-dirty");
    }
  }

  _bindEvents() {
    const unifiedForm = document.getElementById("settings-unified-form");
    if (unifiedForm) {
      unifiedForm.addEventListener("input", () => this._markDirty());
      unifiedForm.addEventListener("change", () => this._markDirty());
      unifiedForm.addEventListener("submit", (e) => {
        e.preventDefault();
        this._handleSaveAllSettings();
      });
    }

    // Solver / Archivist segmented tab switcher
    for (const btn of document.querySelectorAll("[data-llm-target]")) {
      btn.addEventListener("click", () => {
        const nextTarget = btn.getAttribute("data-llm-target");
        if (!nextTarget || nextTarget === this.activeTarget) return;
        this._cancelPendingProbe();
        this._captureCurrentLlmDraft();
        this.activeTarget = nextTarget;
        this._syncTargetTabs();
        this._renderLlmDraft();
        this._hideProbeResult();
      });
    }

    // API key visibility toggle
    const toggleKeyBtn = document.getElementById("toggle-api-key-btn");
    const apiKeyInput = document.getElementById("llm-api-key");
    toggleKeyBtn.addEventListener("click", () => {
      const showing = toggleKeyBtn.getAttribute("aria-pressed") === "true";
      const next = !showing;
      toggleKeyBtn.setAttribute("aria-pressed", String(next));
      toggleKeyBtn.setAttribute(
        "aria-label",
        next ? "Hide API key" : "Show API key"
      );
      apiKeyInput.type = next ? "text" : "password";
    });

    // Blur validation & input clear for LLM fields
    const baseUrlInput = document.getElementById("llm-base-url");
    baseUrlInput.addEventListener("input", () => {
      setFieldError(baseUrlInput, "llm-base-url-err", "");
      this._updateExternalWarning(baseUrlInput.value);
      const curUrl = baseUrlInput.value.trim();
      if (this._probeAbort) {
        this._cancelPendingProbe();
      }
      if (this._lastProbe && curUrl !== this._lastProbe.base_url) {
        this._hideProbeResult();
      }
    });
    baseUrlInput.addEventListener("blur", () => {
      setFieldError(baseUrlInput, "llm-base-url-err", validateUrlField(baseUrlInput.value));
    });

    const modelInput = document.getElementById("llm-model");
    modelInput.addEventListener("input", () => {
      setFieldError(modelInput, "llm-model-err", "");
      if (
        this._lastProbe &&
        this._lastProbe.target === this.activeTarget &&
        baseUrlInput.value.trim() === this._lastProbe.base_url
      ) {
        this._renderProbeBox(this._lastProbe, modelInput.value.trim());
      }
    });
    modelInput.addEventListener("blur", () => {
      setFieldError(
        modelInput,
        "llm-model-err",
        modelInput.value.trim() ? "" : "Enter a model ID"
      );
    });

    // Clear validation errors on input across all numeric fields
    const clearOnInputIds = [
      ["llm-temperature", "llm-temperature-err"],
      ["llm-max-tokens", "llm-max-tokens-err"],
      ["llm-read-timeout", "llm-read-timeout-err"],
      ["rt-max-history", "rt-max-history-err"],
      ["rt-max-l0", "rt-max-l0-err"],
      ["rt-dynamic-budget", "rt-dynamic-budget-err"],
      ["rt-pending-budget", "rt-pending-budget-err"],
      ["ret-tau-gate", "ret-tau-gate-err"],
      ["ret-k-sat", "ret-k-sat-err"],
      ["ret-tail-cutoff", "ret-tail-cutoff-err"],
      ["ret-tau-pending", "ret-tau-pending-err"],
      ["ret-max-seeds", "ret-max-seeds-err"],
      ["ret-filler-zipf", "ret-filler-zipf-err"],
      ["ret-trigger-floor", "ret-trigger-floor-err"],
      ["adv-batch-events", "adv-batch-events-err"],
      ["adv-batch-tokens", "adv-batch-tokens-err"],
      ["adv-max-batches", "adv-max-batches-err"],
      ["adv-phase-retries", "adv-phase-retries-err"],
      ["adv-pre-ret-tokens", "adv-pre-ret-tokens-err"],
      ["adv-pre-ret-n1", "adv-pre-ret-n1-err"],
      ["adv-retry-ctx-tokens", "adv-retry-ctx-tokens-err"],
      ["adv-escalation-retries", "adv-escalation-retries-err"],
      ["adv-n1-tokens", "adv-n1-tokens-err"],
      ["adv-n2-tokens", "adv-n2-tokens-err"],
      ["adv-connect-timeout-solver", "adv-connect-timeout-solver-err"],
      ["adv-connect-timeout-archivist", "adv-connect-timeout-archivist-err"],
      ["adv-b-evict", "adv-b-evict-err"],
      ["adv-cluster-floor", "adv-cluster-floor-err"],
      ["adv-du", "adv-du-err"],
      ["adv-da", "adv-da-err"],
    ];
    for (const [id, errId] of clearOnInputIds) {
      const el = document.getElementById(id);
      if (!el) continue;
      el.addEventListener("input", () => setFieldError(el, errId, ""));
    }

    // Live SVG context budget recalculation & blur validation
    const maxTokEl = document.getElementById("llm-max-tokens");
    if (maxTokEl) {
      maxTokEl.addEventListener("input", () => {
        if (this.activeTarget === "solver") {
          this._renderBudgetVisual();
        }
      });
    }

    for (const [id, errId, minVal] of [
      ["rt-max-history", "rt-max-history-err", 1024],
      ["rt-max-l0", "rt-max-l0-err", 100],
      ["rt-dynamic-budget", "rt-dynamic-budget-err", 0],
      ["rt-pending-budget", "rt-pending-budget-err", 0],
    ]) {
      const el = document.getElementById(id);
      if (!el) continue;
      el.addEventListener("input", () => this._renderBudgetVisual());
      el.addEventListener("blur", () => {
        const parsed = parseStrictInt(el.value);
        setFieldError(
          el,
          errId,
          parsed === null || parsed < minVal ? `Integer >= ${minVal}` : ""
        );
      });
    }

    // Sync N1/N2 defaults when compression preset changes
    document.getElementById("adv-comp-preset").addEventListener("change", (e) => {
      const defaultsMap =
        this.configData &&
        this.configData.allowed_options &&
        this.configData.allowed_options.compression_preset_defaults;
      const spec = defaultsMap && defaultsMap[e.target.value];
      if (spec) {
        document.getElementById("adv-n1-tokens").value = String(spec.n1_max_tokens);
        document.getElementById("adv-n2-tokens").value = String(spec.n2_max_tokens);
      }
    });

    // Probe LLM button
    document.getElementById("probe-llm-btn").addEventListener("click", () => {
      this._handleProbe();
    });
  }

  renderAll(configPayload) {
    this.renderFileConfig(configPayload);
    this.renderRuntimeConfig(configPayload.initialized, configPayload.runtime_settings);
    this._clearDirty();
  }

  renderFileConfig(configPayload) {
    this.configData = configPayload;

    // Compact readable paths with full path in tooltip
    const pathsBox = document.getElementById("settings-paths-meta");
    pathsBox.replaceChildren();
    const addPathChip = (label, shortText, fullText) => {
      const wrap = document.createElement("span");
      wrap.className = "path-chip";
      const lbl = document.createElement("span");
      lbl.className = "path-chip-label";
      lbl.textContent = label;
      const val = document.createElement("span");
      val.className = "path-chip-value";
      val.textContent = shortText;
      val.title = fullText;
      wrap.append(lbl, val);
      pathsBox.append(wrap);
    };
    const sep = document.createElement("span");
    sep.className = "path-sep";
    sep.textContent = "·";
    sep.setAttribute("aria-hidden", "true");

    addPathChip("Profile:", shortPathTail(configPayload.data_dir, 1), configPayload.data_dir);
    pathsBox.append(sep);
    addPathChip("Config:", shortPathTail(configPayload.config_path, 2), configPayload.config_path);

    const fc = configPayload.file_config;
    this.llmDrafts.solver = this._profileToDraft(fc.solver_llm);
    this.llmDrafts.archivist = this._profileToDraft(fc.archivist_llm);
    this._syncTargetTabs();
    this._renderLlmDraft();
    this._renderBudgetFieldsFromConfig(fc, configPayload.runtime_settings);
    this._renderRetrievalFields(fc);
    this._renderSleepCompForgettingFields(fc, configPayload.runtime_settings);

    this._syncSaveButtonState(
      Boolean(configPayload.initialized),
      Boolean(configPayload.config_writable)
    );
  }

  renderRuntimeConfig(initialized, runtimeSettings) {
    const uninitNote = document.getElementById("settings-runtime-uninit-note");
    const form = document.getElementById("settings-unified-form");

    if (this.configData) {
      this.configData.initialized = Boolean(initialized);
      this.configData.runtime_settings = runtimeSettings;
      this._syncSaveButtonState(Boolean(initialized), Boolean(this.configData.config_writable));
    }

    if (uninitNote) {
      uninitNote.hidden = Boolean(initialized && runtimeSettings);
    }

    const fc = this.configData ? this.configData.file_config : null;
    if (fc) {
      this._renderBudgetFieldsFromConfig(fc, runtimeSettings);
      this._syncCompressionFields(fc, runtimeSettings);
    }

    const overridden = new Set(
      runtimeSettings && Array.isArray(runtimeSettings.overridden_keys)
        ? runtimeSettings.overridden_keys
        : []
    );
    const rtVals = (runtimeSettings && runtimeSettings.values) || {};
    const fileDefs = (runtimeSettings && runtimeSettings.defaults_from_file) || {};
    if (form) {
      for (const badge of form.querySelectorAll("[data-override-for]")) {
        const key = badge.getAttribute("data-override-for");
        const differsFromFile =
          key in rtVals && key in fileDefs && rtVals[key] !== fileDefs[key];
        badge.hidden = !(initialized && overridden.has(key) && differsFromFile);
      }
    }
  }

  _syncCompressionFields(fc, runtimeSettings) {
    const rtPreset =
      runtimeSettings && runtimeSettings.values && runtimeSettings.values.compression_profile
        ? runtimeSettings.values.compression_profile
        : null;
    const effPreset = rtPreset || fc.compression.preset;
    document.getElementById("adv-comp-preset").value = effPreset;

    const defaultsMap =
      this.configData &&
      this.configData.allowed_options &&
      this.configData.allowed_options.compression_preset_defaults;
    if (rtPreset && rtPreset !== fc.compression.preset && defaultsMap && defaultsMap[rtPreset]) {
      // Avoid creating a hybrid TOML when kv_state compression_profile differs from TOML preset
      document.getElementById("adv-n1-tokens").value = String(defaultsMap[rtPreset].n1_max_tokens);
      document.getElementById("adv-n2-tokens").value = String(defaultsMap[rtPreset].n2_max_tokens);
    } else {
      document.getElementById("adv-n1-tokens").value = String(fc.compression.n1_max_tokens);
      document.getElementById("adv-n2-tokens").value = String(fc.compression.n2_max_tokens);
    }
  }

  _renderBudgetFieldsFromConfig(fc, runtimeSettings) {
    const vals =
      runtimeSettings && runtimeSettings.values
        ? runtimeSettings.values
        : {
            max_history_tokens: fc.projection.max_history_tokens,
            max_l0_tokens: fc.projection.max_l0_tokens,
            total_dynamic_token_budget: fc.projection.total_dynamic_token_budget,
            max_pending_fallback_tokens: fc.projection.max_pending_fallback_tokens,
            projection_mode: fc.projection.projection_mode,
          };

    document.getElementById("rt-max-history").value = String(vals.max_history_tokens);
    document.getElementById("rt-max-l0").value = String(vals.max_l0_tokens);
    document.getElementById("rt-dynamic-budget").value = String(
      vals.total_dynamic_token_budget
    );
    document.getElementById("rt-pending-budget").value = String(
      vals.max_pending_fallback_tokens
    );
    document.getElementById("rt-projection-mode").value = vals.projection_mode || "gradient";
    this._renderBudgetVisual();
  }

  _renderBudgetVisual() {
    const host = document.getElementById("settings-budget-viz");
    if (!host) return;

    const l0 = Math.max(0, parseStrictInt(document.getElementById("rt-max-l0").value) ?? 0);
    const hist = Math.max(
      0,
      parseStrictInt(document.getElementById("rt-max-history").value) ?? 0
    );
    const l1 = Math.max(
      0,
      parseStrictInt(document.getElementById("rt-dynamic-budget").value) ?? 0
    );
    const pend = Math.max(
      0,
      parseStrictInt(document.getElementById("rt-pending-budget").value) ?? 0
    );
    const dataBudget = l0 + hist + l1 + pend;

    // Real request components outside the 4 editable data limits (nothing is cut silently):
    // - System prompt + expand_node tool schema (~600 tok)
    // - Current user message + expand_node tool outputs during a turn (~1 800 tok)
    // - ChatML role framing per history message + len/3 vs BPE tokenizer delta (~6% of data)
    const sysAndTools = 600;
    const turnAndExpand = 1800;
    const chatmlAndBpe = Math.ceil((dataBudget * 0.06) / 100) * 100;
    const serviceReserve = sysAndTools + turnAndExpand + chatmlAndBpe;

    const rawSolverMax =
      this.activeTarget === "solver"
        ? document.getElementById("llm-max-tokens").value.trim()
        : (this.llmDrafts.solver && this.llmDrafts.solver.max_tokens) || "";
    const parsedSolverMax = parseStrictInt(rawSolverMax);
    const hasExplicitReply = parsedSolverMax !== null && parsedSolverMax >= 1;
    const replyReserve = hasExplicitReply ? parsedSolverMax : 4000;

    const totalExact = dataBudget + serviceReserve + replyReserve;
    const recommendedCtx = Math.ceil(totalExact / 100) * 100;

    // Build header + `?` trigger once so an open/pinned help popover never detaches during live edits
    let tot = host.querySelector(".settings-budget-total");
    let body = host.querySelector(".settings-budget-body");
    if (!tot || !body) {
      host.replaceChildren();
      const head = document.createElement("div");
      head.className = "settings-budget-head";
      const titleGroup = document.createElement("span");
      titleGroup.className = "settings-budget-title-group";
      const lbl = document.createElement("span");
      lbl.className = "settings-budget-title";
      lbl.textContent = "Request Window & n_ctx Reserve";
      const helpBtn = document.createElement("button");
      helpBtn.type = "button";
      helpBtn.className = "help-trigger is-subtle";
      helpBtn.setAttribute("data-help-topic", "context_window_total");
      helpBtn.setAttribute("aria-expanded", "false");
      helpBtn.setAttribute("aria-label", "Help: n_ctx window estimate");
      helpBtn.textContent = "?";
      titleGroup.append(lbl, helpBtn);

      tot = document.createElement("span");
      tot.className = "settings-budget-total";
      head.append(titleGroup, tot);

      body = document.createElement("div");
      body.className = "settings-budget-body";
      host.append(head, body);
    }

    tot.textContent = `LM Studio n_ctx: ≥ ~${formatInt(recommendedCtx)} tok`;

    const W = 400;
    const H = 12;
    const replyLabel = hasExplicitReply ? "Reply (max_tokens)" : "Reply (+think)";
    const svg = svgEl("svg", {
      viewBox: `0 0 ${W} ${H}`,
      class: "settings-budget-svg",
      role: "img",
      "aria-label":
        `Context breakdown: L0 ${l0}, History ${hist}, L1 ${l1}, Pre-Sleep ${pend}, ` +
        `Overhead + reserve ~${serviceReserve}, ${replyLabel} ${hasExplicitReply ? "" : "~"}${replyReserve}; ` +
        `recommended n_ctx at least ${recommendedCtx} tokens`,
    });

    svg.append(
      svgEl("rect", {
        x: 0,
        y: 1,
        width: W,
        height: 10,
        rx: 5,
        class: "gauge-track",
      })
    );

    const rawSegs = [
      { key: "l0", label: "L0", val: l0, approx: false, cls: "is-accent" },
      { key: "hist", label: "History", val: hist, approx: false, cls: "is-muted" },
      { key: "l1", label: "L1", val: l1, approx: false, cls: "is-ok" },
      { key: "pend", label: "Pre-Sleep", val: pend, approx: false, cls: "is-warn" },
      {
        key: "overhead",
        label: "Overhead + reserve",
        val: serviceReserve,
        approx: true,
        cls: "is-overhead",
        title:
          `System prompt & expand_node schema (~${formatInt(sysAndTools)}), ` +
          `current turn & expand_node calls (~${formatInt(turnAndExpand)}), ` +
          `ChatML framing & BPE variance (~${formatInt(chatmlAndBpe)})`,
      },
      {
        key: "reply",
        label: replyLabel,
        val: replyReserve,
        approx: !hasExplicitReply,
        cls: "is-reply",
        title: hasExplicitReply
          ? "Taken from Solver Max Tokens"
          : rawSolverMax === ""
            ? "Solver Max Tokens is unset — reserving ~4,000 tok estimate for reply and <think>"
            : "Solver Max Tokens is invalid — showing ~4,000 tok estimate for reply and <think>",
      },
    ];
    const activeSegs = rawSegs.filter((s) => s.val > 0);
    if (activeSegs.length > 0 && totalExact > 0) {
      // Ensure smaller segments remain visually legible alongside large History
      const minPx = 14;
      const gapPx = 2;
      const avail = Math.max(40, W - gapPx * (activeSegs.length - 1));
      const baseWidths = activeSegs.map((s) => Math.max(minPx, (s.val / totalExact) * avail));
      const sumW = baseWidths.reduce((a, b) => a + b, 0);
      const scale = sumW > avail ? avail / sumW : 1;

      let x = 0;
      activeSegs.forEach((s, idx) => {
        const w = Math.max(4, baseWidths[idx] * scale);
        svg.append(
          svgEl("rect", {
            x: x.toFixed(1),
            y: 1,
            width: w.toFixed(1),
            height: 10,
            rx: 3,
            class: `settings-budget-seg ${s.cls}`,
          })
        );
        x += w + gapPx;
      });
    }

    const legend = document.createElement("div");
    legend.className = "settings-budget-legend";
    for (const s of rawSegs) {
      const item = document.createElement("span");
      item.className = "settings-budget-leg-item";
      if (s.title) item.title = s.title;
      const dot = document.createElement("span");
      dot.className = `settings-budget-dot ${s.cls}`;
      dot.setAttribute("aria-hidden", "true");
      const txt = document.createElement("span");
      const prefix = s.approx ? "~" : "";
      txt.textContent = `${s.label}: ${prefix}${formatInt(s.val)}`;
      item.append(dot, txt);
      legend.append(item);
    }

    const subnote = document.createElement("div");
    subnote.className = "settings-budget-subnote";
    subnote.textContent =
      `Data limits: ${formatInt(dataBudget)} tok · ` +
      `overhead + generation: ~${formatInt(serviceReserve + replyReserve)} tok ` +
      "(system, ChatML, expand_node, BPE variance, reply)";

    body.replaceChildren(svg, legend, subnote);
  }

  _syncSaveButtonState(initialized, writable) {
    const saveBtn = document.getElementById("save-all-settings-btn");
    const scopeEl = document.getElementById("settings-save-scope");
    if (saveBtn) {
      saveBtn.disabled = !writable || this._saving;
      saveBtn.title = writable
        ? ""
        : "Saving from UI is only supported for .toml files";
      // Keep ONE dominant primary button per screen: when uninitialized, init banner CTA leads.
      saveBtn.classList.toggle("btn-primary", initialized);
      saveBtn.classList.toggle("btn-tonal", !initialized);
    }
    if (scopeEl) {
      scopeEl.textContent = initialized
        ? "Saved to ai-memory.toml and synced to memory.db"
        : "Saved to ai-memory.toml (syncs to DB after initialization)";
    }
  }

  _profileToDraft(profile) {
    return {
      orig_base_url: profile.base_url || "",
      base_url: profile.base_url || "",
      model: profile.model || "",
      api_key_input: "",
      api_key_set: Boolean(profile.api_key_set),
      api_key_is_default: Boolean(profile.api_key_is_default),
      api_key_masked: profile.api_key_masked || "",
      temperature: String(profile.temperature ?? 0.2),
      max_tokens:
        profile.max_tokens === null || profile.max_tokens === undefined
          ? ""
          : String(profile.max_tokens),
      connect_timeout_sec: String(profile.connect_timeout_sec ?? 10.0),
      read_timeout_sec: String(profile.read_timeout_sec ?? 180.0),
      structured_mode: profile.structured_mode || "json_schema",
      reasoning_effort: profile.reasoning_effort || "",
    };
  }

  _syncTargetTabs() {
    for (const btn of document.querySelectorAll("[data-llm-target]")) {
      const isActive = btn.getAttribute("data-llm-target") === this.activeTarget;
      btn.classList.toggle("is-active", isActive);
      btn.setAttribute("aria-selected", String(isActive));
    }
    const helpBtn = document.getElementById("llm-target-help-btn");
    if (helpBtn) {
      helpBtn.setAttribute(
        "data-help-topic",
        this.activeTarget === "archivist" ? "llm_archivist" : "llm_solver"
      );
    }
  }

  _captureCurrentLlmDraft() {
    const draft = this.llmDrafts[this.activeTarget];
    if (!draft) return;
    draft.base_url = document.getElementById("llm-base-url").value.trim();
    draft.model = document.getElementById("llm-model").value.trim();
    draft.api_key_input = document.getElementById("llm-api-key").value;
    draft.temperature = document.getElementById("llm-temperature").value.trim();
    draft.max_tokens = document.getElementById("llm-max-tokens").value.trim();
    draft.read_timeout_sec = document.getElementById("llm-read-timeout").value.trim();
    draft.structured_mode = document.getElementById("llm-structured-mode").value;
    draft.reasoning_effort = document.getElementById("llm-reasoning-effort").value;
  }

  _clearLlmFieldErrors() {
    for (const [id, errId] of [
      ["llm-base-url", "llm-base-url-err"],
      ["llm-model", "llm-model-err"],
      ["llm-temperature", "llm-temperature-err"],
      ["llm-max-tokens", "llm-max-tokens-err"],
      ["llm-read-timeout", "llm-read-timeout-err"],
    ]) {
      const el = document.getElementById(id);
      if (el) setFieldError(el, errId, "");
    }
  }

  _cancelPendingProbe() {
    this._probeSeq += 1;
    if (this._probeAbort) {
      this._probeAbort.abort();
      this._probeAbort = null;
    }
    const btn = document.getElementById("probe-llm-btn");
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Test Connection";
    }
  }

  _renderLlmDraft() {
    const draft = this.llmDrafts[this.activeTarget];
    if (!draft) return;

    this._clearLlmFieldErrors();

    document.getElementById("llm-base-url").value = draft.base_url;
    document.getElementById("llm-model").value = draft.model;
    document.getElementById("llm-temperature").value = draft.temperature;
    document.getElementById("llm-max-tokens").value = draft.max_tokens;
    document.getElementById("llm-read-timeout").value = draft.read_timeout_sec;
    document.getElementById("llm-structured-mode").value = draft.structured_mode;
    document.getElementById("llm-reasoning-effort").value = draft.reasoning_effort;

    const keyInput = document.getElementById("llm-api-key");
    keyInput.value = draft.api_key_input;
    if (draft.api_key_is_default) {
      keyInput.placeholder = "Default local key";
    } else if (draft.api_key_set) {
      keyInput.placeholder = `Saved (${draft.api_key_masked}) — leave blank to keep`;
    } else {
      keyInput.placeholder = "Not set";
    }

    this._updateExternalWarning(draft.base_url);
  }

  _updateExternalWarning(rawUrl) {
    const warnEl = document.getElementById("external-url-warning");
    warnEl.hidden = !isExternalHttpsUrl(rawUrl);
  }

  _renderRetrievalFields(fc) {
    const ret = fc.retrieval || {};
    const proj = fc.projection || {};
    document.getElementById("ret-tau-gate").value = String(ret.tau_gate ?? 0.45);
    document.getElementById("ret-k-sat").value = String(ret.k_sat ?? 6.0);
    document.getElementById("ret-tail-cutoff").value = String(proj.tail_cutoff_ratio ?? 0.6);
    document.getElementById("ret-tau-pending").value = String(ret.tau_pending ?? 0.48);
    document.getElementById("ret-max-seeds").value = String(ret.max_seeds ?? 5);
    document.getElementById("ret-filler-zipf").value = String(
      ret.fts_filler_zipf_threshold ?? 5.8
    );
    document.getElementById("ret-trigger-floor").value = String(ret.trigger_floor ?? 0.75);
  }

  _renderSleepCompForgettingFields(fc, runtimeSettings) {
    const sl = fc.sleep || {};
    document.getElementById("adv-batch-events").value = String(sl.batch_max_events ?? 40);
    document.getElementById("adv-batch-tokens").value = String(sl.batch_max_tokens ?? 6000);
    document.getElementById("adv-max-batches").value = String(sl.max_batches_per_call ?? 10);
    document.getElementById("adv-phase-retries").value = String(sl.max_phase_retries ?? 3);
    document.getElementById("adv-pre-ret-tokens").value = String(
      sl.pre_retrieval_max_tokens ?? 3500
    );
    document.getElementById("adv-pre-ret-n1").value = String(sl.pre_retrieval_n1_limit ?? 8);
    document.getElementById("adv-retry-ctx-tokens").value = String(
      sl.max_retry_context_tokens ?? 18000
    );
    document.getElementById("adv-escalation-retries").value = String(
      sl.escalation_retries ?? 2
    );
    document.getElementById("adv-strict-atomicity").checked = Boolean(
      sl.strict_batch_atomicity
    );
    document.getElementById("adv-drop-invalid").checked = Boolean(
      sl.drop_invalid_ops_after_max_retries
    );

    this._syncCompressionFields(fc, runtimeSettings);
    document.getElementById("adv-connect-timeout-solver").value = String(
      fc.solver_llm.connect_timeout_sec
    );
    document.getElementById("adv-connect-timeout-archivist").value = String(
      fc.archivist_llm.connect_timeout_sec
    );

    document.getElementById("adv-b-evict").value = String(fc.forgetting.b_evict);
    document.getElementById("adv-cluster-floor").value = String(
      fc.forgetting.cluster_retention_floor
    );
    document.getElementById("adv-du").value = String(fc.forgetting.d_u);
    document.getElementById("adv-da").value = String(fc.forgetting.d_a);
  }

  _hideProbeResult() {
    this._lastProbe = null;
    const box = document.getElementById("probe-result-box");
    box.hidden = true;
    box.classList.remove("is-ok", "is-warn", "is-error");
    const chipsEl = document.getElementById("probe-models-chips");
    if (chipsEl) {
      chipsEl.replaceChildren();
      chipsEl.hidden = true;
    }
    const datalist = document.getElementById("probe-models-datalist");
    if (datalist) {
      datalist.replaceChildren();
    }
  }

  _renderProbeBox(probeState, currentModel) {
    const box = document.getElementById("probe-result-box");
    const textEl = document.getElementById("probe-result-text");
    const chipsEl = document.getElementById("probe-models-chips");
    if (!box || !textEl || !chipsEl) return;

    box.hidden = false;
    box.classList.remove("is-ok", "is-warn", "is-error");

    if (!probeState.reachable) {
      box.classList.add("is-error");
      chipsEl.hidden = true;
      chipsEl.replaceChildren();
      textEl.textContent = `✕ Connection failed (${probeState.latency_ms} ms): ${probeState.error || "server unreachable"}`;
      return;
    }

    const models = Array.isArray(probeState.models) ? probeState.models : [];
    const count = models.length;
    const modelFound = Boolean(currentModel && models.includes(currentModel));

    if (modelFound) {
      box.classList.add("is-ok");
      textEl.textContent = `✓ Server reachable · ${probeState.latency_ms} ms · models: ${count} · model found`;
    } else {
      box.classList.add("is-warn");
      const namePart = currentModel ? ` "${currentModel}"` : "";
      textEl.textContent =
        count > 0
          ? `⚠ Server reachable · ${probeState.latency_ms} ms · model${namePart} not found — pick one below`
          : `⚠ Server reachable · ${probeState.latency_ms} ms · no models loaded (load a model in LM Studio)`;
    }

    const datalist = document.getElementById("probe-models-datalist");
    datalist.replaceChildren();
    for (const modelId of models) {
      const opt = document.createElement("option");
      opt.value = modelId;
      datalist.append(opt);
    }

    chipsEl.replaceChildren();
    if (count > 0) {
      chipsEl.hidden = false;
      for (const modelId of models.slice(0, 8)) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = modelId === currentModel ? "model-chip is-selected" : "model-chip";
        chip.textContent = modelId;
        chip.addEventListener("click", () => {
          if (this.activeTarget !== probeState.target) return;
          const curUrl = document.getElementById("llm-base-url").value.trim();
          if (curUrl !== probeState.base_url) return;
          const mInp = document.getElementById("llm-model");
          const prevModel = mInp.value.trim();
          mInp.value = modelId;
          setFieldError(mInp, "llm-model-err", "");
          this._captureCurrentLlmDraft();
          if (prevModel !== modelId) {
            this._markDirty();
          }
          // Immediately transition probe box to green .is-ok on selecting a listed model!
          this._renderProbeBox(probeState, modelId);
        });
        chipsEl.append(chip);
      }
    } else {
      chipsEl.hidden = true;
    }
  }

  _validateLlmDraft(draft, isCurrentlyVisible) {
    let firstInvalid = null;
    const urlErr = validateUrlField(draft.base_url);
    if (isCurrentlyVisible) {
      setFieldError(document.getElementById("llm-base-url"), "llm-base-url-err", urlErr);
    }
    if (urlErr && !firstInvalid) firstInvalid = document.getElementById("llm-base-url");

    const modelErr = draft.model ? "" : "Enter a model ID";
    if (isCurrentlyVisible) {
      setFieldError(document.getElementById("llm-model"), "llm-model-err", modelErr);
    }
    if (modelErr && !firstInvalid) firstInvalid = document.getElementById("llm-model");

    const tempNum = parseStrictFloat(draft.temperature);
    const tempErr =
      tempNum === null || tempNum < 0 || tempNum > 2 ? "Range 0.0 – 2.0" : "";
    if (isCurrentlyVisible) {
      setFieldError(
        document.getElementById("llm-temperature"),
        "llm-temperature-err",
        tempErr
      );
    }
    if (tempErr && !firstInvalid) firstInvalid = document.getElementById("llm-temperature");

    let maxTokErr = "";
    if (draft.max_tokens !== "") {
      const mt = parseStrictInt(draft.max_tokens);
      if (mt === null || mt < 1) {
        maxTokErr = "Integer >= 1 or empty";
      }
    }
    if (isCurrentlyVisible) {
      setFieldError(
        document.getElementById("llm-max-tokens"),
        "llm-max-tokens-err",
        maxTokErr
      );
    }
    if (maxTokErr && !firstInvalid) firstInvalid = document.getElementById("llm-max-tokens");

    const readNum = parseStrictFloat(draft.read_timeout_sec);
    const readErr = readNum === null || readNum <= 0 ? "Number > 0" : "";
    if (isCurrentlyVisible) {
      setFieldError(
        document.getElementById("llm-read-timeout"),
        "llm-read-timeout-err",
        readErr
      );
    }
    if (readErr && !firstInvalid) firstInvalid = document.getElementById("llm-read-timeout");

    return { ok: !urlErr && !modelErr && !tempErr && !maxTokErr && !readErr, firstInvalid };
  }

  _validateBudgetFields() {
    let firstInvalid = null;
    const parsed = {};
    for (const [id, errId, key, minVal] of [
      ["rt-max-history", "rt-max-history-err", "max_history_tokens", 1024],
      ["rt-max-l0", "rt-max-l0-err", "max_l0_tokens", 100],
      ["rt-dynamic-budget", "rt-dynamic-budget-err", "total_dynamic_token_budget", 0],
      ["rt-pending-budget", "rt-pending-budget-err", "max_pending_fallback_tokens", 0],
    ]) {
      const el = document.getElementById(id);
      const val = parseStrictInt(el.value);
      const err = val === null || val < minVal ? `Integer >= ${minVal}` : "";
      setFieldError(el, errId, err);
      if (err && !firstInvalid) firstInvalid = el;
      parsed[key] = val;
    }
    parsed.projection_mode = document.getElementById("rt-projection-mode").value;
    return { ok: firstInvalid === null, firstInvalid, parsed };
  }

  _validateRetrievalFields() {
    let firstInvalid = null;
    const parsed = {};

    const floatSpecs = [
      ["ret-tau-gate", "ret-tau-gate-err", "tau_gate", 0, false, 1],
      ["ret-k-sat", "ret-k-sat-err", "k_sat", 0, true, null],
      ["ret-tail-cutoff", "ret-tail-cutoff-err", "tail_cutoff_ratio", 0, false, 0.99],
      ["ret-tau-pending", "ret-tau-pending-err", "tau_pending", 0, false, 1],
      ["ret-filler-zipf", "ret-filler-zipf-err", "fts_filler_zipf_threshold", 0, false, 10],
      ["ret-trigger-floor", "ret-trigger-floor-err", "trigger_floor", 0, false, 1],
    ];
    for (const [id, errId, key, minVal, minExclusive, maxVal] of floatSpecs) {
      const el = document.getElementById(id);
      const val = parseStrictFloat(el.value);
      let err = "";
      if (val === null) {
        err = "Enter a number";
      } else if (minExclusive && val <= minVal) {
        err = `Number > ${minVal}`;
      } else if (!minExclusive && val < minVal) {
        err = `Number >= ${minVal}`;
      } else if (maxVal !== null && val > maxVal) {
        err = `Number <= ${maxVal}`;
      }
      setFieldError(el, errId, err);
      if (err && !firstInvalid) firstInvalid = el;
      parsed[key] = val;
    }

    const seedsEl = document.getElementById("ret-max-seeds");
    const seedsVal = parseStrictInt(seedsEl.value);
    const seedsErr = seedsVal === null || seedsVal < 1 ? "Integer >= 1" : "";
    setFieldError(seedsEl, "ret-max-seeds-err", seedsErr);
    if (seedsErr && !firstInvalid) firstInvalid = seedsEl;
    parsed.max_seeds = seedsVal;

    return { ok: firstInvalid === null, firstInvalid, parsed };
  }

  _validateAdvancedFields() {
    let firstInvalid = null;
    const parsed = {};

    const intSpecs = [
      ["adv-batch-events", "adv-batch-events-err", "batch_max_events", 1, null],
      ["adv-batch-tokens", "adv-batch-tokens-err", "batch_max_tokens", 128, null],
      ["adv-max-batches", "adv-max-batches-err", "max_batches_per_call", 1, null],
      ["adv-phase-retries", "adv-phase-retries-err", "max_phase_retries", 1, null],
      ["adv-pre-ret-tokens", "adv-pre-ret-tokens-err", "pre_retrieval_max_tokens", 256, null],
      ["adv-pre-ret-n1", "adv-pre-ret-n1-err", "pre_retrieval_n1_limit", 0, null],
      ["adv-retry-ctx-tokens", "adv-retry-ctx-tokens-err", "max_retry_context_tokens", 2048, null],
      ["adv-escalation-retries", "adv-escalation-retries-err", "escalation_retries", 0, 4],
      ["adv-n1-tokens", "adv-n1-tokens-err", "n1_max_tokens", 32, null],
      ["adv-n2-tokens", "adv-n2-tokens-err", "n2_max_tokens", 10, null],
      ["adv-cluster-floor", "adv-cluster-floor-err", "cluster_retention_floor", 1, null],
    ];
    for (const [id, errId, key, minVal, maxVal] of intSpecs) {
      const el = document.getElementById(id);
      const val = parseStrictInt(el.value);
      let err = "";
      if (val === null || val < minVal) {
        err = `Integer >= ${minVal}`;
      } else if (maxVal !== null && val > maxVal) {
        err = `Integer from ${minVal} to ${maxVal}`;
      }
      setFieldError(el, errId, err);
      if (err && !firstInvalid) firstInvalid = el;
      parsed[key] = val;
    }

    const floatSpecs = [
      ["adv-connect-timeout-solver", "adv-connect-timeout-solver-err", "connect_solver", 0, true, null],
      ["adv-connect-timeout-archivist", "adv-connect-timeout-archivist-err", "connect_archivist", 0, true, null],
      ["adv-b-evict", "adv-b-evict-err", "b_evict", null, false, null],
      ["adv-du", "adv-du-err", "d_u", 0, true, 0.99],
      ["adv-da", "adv-da-err", "d_a", 0, true, 0.99],
    ];
    for (const [id, errId, key, minVal, minExclusive, maxVal] of floatSpecs) {
      const el = document.getElementById(id);
      const val = parseStrictFloat(el.value);
      let err = "";
      if (val === null) {
        err = "Enter a number";
      } else if (minVal !== null && minExclusive && val <= minVal) {
        err = `Number > ${minVal}`;
      } else if (minVal !== null && !minExclusive && val < minVal) {
        err = `Number >= ${minVal}`;
      } else if (maxVal !== null && val > maxVal) {
        err = `Number <= ${maxVal}`;
      }
      setFieldError(el, errId, err);
      if (err && !firstInvalid) firstInvalid = el;
      parsed[key] = val;
    }

    return { ok: firstInvalid === null, firstInvalid, parsed };
  }

  _draftToPayload(draft, connectTimeoutSec, clearApiKey) {
    const payload = {
      base_url: draft.base_url,
      model: draft.model,
      temperature: parseStrictFloat(draft.temperature),
      max_tokens: draft.max_tokens === "" ? null : parseStrictInt(draft.max_tokens),
      connect_timeout_sec: connectTimeoutSec,
      read_timeout_sec: parseStrictFloat(draft.read_timeout_sec),
      structured_mode: draft.structured_mode,
      reasoning_effort: draft.reasoning_effort === "" ? null : draft.reasoning_effort,
    };
    if (clearApiKey) {
      payload.clear_api_key = true;
    } else if (draft.api_key_input !== "") {
      payload.api_key = draft.api_key_input;
    }
    return payload;
  }

  async _handleProbe() {
    this._captureCurrentLlmDraft();
    const reqTarget = this.activeTarget;
    const draft = this.llmDrafts[reqTarget];
    const urlErr = validateUrlField(draft.base_url);
    setFieldError(document.getElementById("llm-base-url"), "llm-base-url-err", urlErr);
    if (urlErr) {
      document.getElementById("llm-base-url").focus();
      return;
    }

    this._cancelPendingProbe();
    const seq = ++this._probeSeq;
    const controller = new AbortController();
    this._probeAbort = controller;

    const btn = document.getElementById("probe-llm-btn");
    btn.disabled = true;
    btn.textContent = "Testing…";
    try {
      const req = {
        target: reqTarget,
        base_url: draft.base_url,
        model: draft.model || undefined,
      };
      if (draft.api_key_input !== "") {
        req.api_key = draft.api_key_input;
      }
      const res = await probeLlm(req, { signal: controller.signal });
      const liveUrl = document.getElementById("llm-base-url").value.trim();
      if (
        seq !== this._probeSeq ||
        this.activeTarget !== reqTarget ||
        liveUrl !== draft.base_url
      ) {
        return;
      }

      const liveModel = document.getElementById("llm-model").value.trim();
      this._lastProbe = {
        target: reqTarget,
        base_url: draft.base_url,
        reachable: Boolean(res.reachable),
        latency_ms: res.latency_ms,
        models: Array.isArray(res.models) ? res.models : [],
        error: res.error || "",
      };
      this._renderProbeBox(this._lastProbe, liveModel);
    } catch (err) {
      const liveUrl = document.getElementById("llm-base-url").value.trim();
      if (
        seq !== this._probeSeq ||
        this.activeTarget !== reqTarget ||
        liveUrl !== draft.base_url ||
        (err && err.name === "AbortError")
      ) {
        return;
      }
      const liveModel = document.getElementById("llm-model").value.trim();
      this._lastProbe = {
        target: reqTarget,
        base_url: draft.base_url,
        reachable: false,
        latency_ms: 0,
        models: [],
        error: err.message,
      };
      this._renderProbeBox(this._lastProbe, liveModel);
    } finally {
      if (seq === this._probeSeq) {
        if (this._probeAbort === controller) {
          this._probeAbort = null;
        }
        btn.disabled = false;
        btn.textContent = "Test Connection";
      }
    }
  }

  async _handleSaveAllSettings() {
    if (this._saving) return;
    if (!this.configData || !this.configData.config_writable) {
      this.onToast("Saving from UI is only supported for .toml files", "warn");
      return;
    }

    this._captureCurrentLlmDraft();
    const curCheck = this._validateLlmDraft(this.llmDrafts[this.activeTarget], true);
    if (!curCheck.ok) {
      if (curCheck.firstInvalid) curCheck.firstInvalid.focus();
      return;
    }
    const otherTarget = this.activeTarget === "solver" ? "archivist" : "solver";
    const otherCheck = this._validateLlmDraft(this.llmDrafts[otherTarget], false);
    if (!otherCheck.ok) {
      this._cancelPendingProbe();
      this._hideProbeResult();
      this.activeTarget = otherTarget;
      this._syncTargetTabs();
      this._renderLlmDraft();
      const recheck = this._validateLlmDraft(this.llmDrafts[otherTarget], true);
      if (recheck.firstInvalid) recheck.firstInvalid.focus();
      return;
    }

    const budgetCheck = this._validateBudgetFields();
    if (!budgetCheck.ok) {
      if (budgetCheck.firstInvalid) budgetCheck.firstInvalid.focus();
      return;
    }

    const retCheck = this._validateRetrievalFields();
    if (!retCheck.ok) {
      const retDet = document.getElementById("settings-retrieval-details");
      if (retDet) retDet.open = true;
      if (retCheck.firstInvalid) retCheck.firstInvalid.focus();
      return;
    }

    const advCheck = this._validateAdvancedFields();
    if (!advCheck.ok) {
      const advDet = document.getElementById("advanced-config-details");
      if (advDet) advDet.open = true;
      if (advCheck.firstInvalid) advCheck.firstInvalid.focus();
      return;
    }

    // Security check: changing endpoint origin with non-default stored API key requires explicit reset/new key
    const clearFlags = { solver: false, archivist: false };
    for (const target of ["solver", "archivist"]) {
      const draft = this.llmDrafts[target];
      const originChanged =
        urlOriginKey(draft.base_url) !== urlOriginKey(draft.orig_base_url);
      if (
        originChanged &&
        draft.api_key_set &&
        !draft.api_key_is_default &&
        draft.api_key_input === ""
      ) {
        const label = target === "solver" ? "Solver" : "Archivist";
        const okClear = await confirmAction({
          title: `Reset old API key (${label})?`,
          message:
            `You changed the ${label} server URL. To prevent sending the previous API key to a new host, reset it or enter a new key.`,
          confirmLabel: "Reset & Save",
          cancelLabel: "Enter New Key",
        });
        if (!okClear) {
          if (this.activeTarget !== target) {
            this._cancelPendingProbe();
            this._hideProbeResult();
            this.activeTarget = target;
            this._syncTargetTabs();
            this._renderLlmDraft();
          }
          document.getElementById("llm-api-key").focus();
          return;
        }
        clearFlags[target] = true;
      }
    }

    const usesExternal =
      isExternalHttpsUrl(this.llmDrafts.solver.base_url) ||
      isExternalHttpsUrl(this.llmDrafts.archivist.base_url);

    if (usesExternal) {
      const ok = await confirmAction({
        title: "Save external HTTPS server?",
        message:
          "You specified an external HTTPS LLM endpoint. Dialogue text and memory snippets will be sent outside this device.",
        confirmLabel: "Save",
        cancelLabel: "Cancel",
      });
      if (!ok) return;
    }

    const b = budgetCheck.parsed;
    const r = retCheck.parsed;
    const adv = advCheck.parsed;

    const payload = {
      sync_runtime: true,
      solver_llm: this._draftToPayload(
        this.llmDrafts.solver,
        adv.connect_solver,
        clearFlags.solver
      ),
      archivist_llm: this._draftToPayload(
        this.llmDrafts.archivist,
        adv.connect_archivist,
        clearFlags.archivist
      ),
      projection: {
        max_history_tokens: b.max_history_tokens,
        max_l0_tokens: b.max_l0_tokens,
        total_dynamic_token_budget: b.total_dynamic_token_budget,
        max_pending_fallback_tokens: b.max_pending_fallback_tokens,
        projection_mode: b.projection_mode,
        tail_cutoff_ratio: r.tail_cutoff_ratio,
      },
      retrieval: {
        tau_gate: r.tau_gate,
        k_sat: r.k_sat,
        tau_pending: r.tau_pending,
        max_seeds: r.max_seeds,
        fts_filler_zipf_threshold: r.fts_filler_zipf_threshold,
        trigger_floor: r.trigger_floor,
      },
      sleep: {
        batch_max_events: adv.batch_max_events,
        batch_max_tokens: adv.batch_max_tokens,
        max_batches_per_call: adv.max_batches_per_call,
        max_phase_retries: adv.max_phase_retries,
        pre_retrieval_max_tokens: adv.pre_retrieval_max_tokens,
        pre_retrieval_n1_limit: adv.pre_retrieval_n1_limit,
        max_retry_context_tokens: adv.max_retry_context_tokens,
        escalation_retries: adv.escalation_retries,
        strict_batch_atomicity: document.getElementById("adv-strict-atomicity").checked,
        drop_invalid_ops_after_max_retries:
          document.getElementById("adv-drop-invalid").checked,
      },
      compression: {
        preset: document.getElementById("adv-comp-preset").value,
        n1_max_tokens: adv.n1_max_tokens,
        n2_max_tokens: adv.n2_max_tokens,
      },
      forgetting: {
        b_evict: adv.b_evict,
        cluster_retention_floor: adv.cluster_retention_floor,
        d_u: adv.d_u,
        d_a: adv.d_a,
      },
    };

    this._saving = true;
    this._syncSaveButtonState(
      Boolean(this.configData && this.configData.initialized),
      Boolean(this.configData && this.configData.config_writable)
    );
    try {
      const res = await saveConfigFile(payload);
      const synced = Boolean(res.runtime_settings);
      const bakNote = res.backup_path ? " (.bak backup created)" : "";
      this.onToast(
        synced
          ? `Settings saved to ai-memory.toml and applied to DB${bakNote}`
          : `Settings saved to ai-memory.toml${bakNote}`,
        "ok"
      );
      this._clearDirty();
      await this.onReloadFileConfig();
      this.onRuntimeSettingsChanged();
    } catch (err) {
      this.onToast(err.message, "error");
    } finally {
      this._saving = false;
      this._syncSaveButtonState(
        Boolean(this.configData && this.configData.initialized),
        Boolean(this.configData && this.configData.config_writable)
      );
    }
  }
}
