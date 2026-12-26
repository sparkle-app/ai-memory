/**
 * U1 Settings view: ai-memory.toml (Solver / Archivist + advanced) and kv_state runtime limits.
 */

import {
  patchRuntimeSettings,
  probeLlm,
  saveConfigFile,
} from "../api.js";
import { confirmAction } from "../components/dialogs.js";

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1"]);
const STRICT_INT_RE = /^-?\d+$/;
const STRICT_FLOAT_RE = /^-?\d+(?:\.\d+)?$/;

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
    return "Укажите адрес сервера, например http://127.0.0.1:1235/v1";
  }
  let parsed;
  try {
    parsed = new URL(val);
  } catch (_) {
    return "Некорректный URL (ожидается http:// или https://)";
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return "Поддерживаются только схемы http:// и https://";
  }
  if (parsed.username || parsed.password) {
    return "Не указывайте логин и пароль внутри URL";
  }
  if (parsed.search || parsed.hash) {
    return "Уберите query-параметры и #фрагмент из Base URL";
  }
  const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, "");
  if (parsed.protocol === "http:" && !LOOPBACK_HOSTS.has(host)) {
    return "Обычный http:// разрешён только для localhost / 127.0.0.1; для внешних адресов используйте https://";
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
    inputEl.setAttribute("aria-invalid", "true");
    if (errEl) errEl.textContent = message;
  } else {
    inputEl.removeAttribute("aria-invalid");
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

    this._bindEvents();
  }

  _bindEvents() {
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
        next ? "Скрыть API-ключ" : "Показать API-ключ"
      );
      apiKeyInput.type = next ? "text" : "password";
    });

    // Blur validation & input clear for LLM fields
    const baseUrlInput = document.getElementById("llm-base-url");
    baseUrlInput.addEventListener("input", () => {
      setFieldError(baseUrlInput, "llm-base-url-err", "");
      this._updateExternalWarning(baseUrlInput.value);
    });
    baseUrlInput.addEventListener("blur", () => {
      setFieldError(baseUrlInput, "llm-base-url-err", validateUrlField(baseUrlInput.value));
    });

    const modelInput = document.getElementById("llm-model");
    modelInput.addEventListener("input", () => {
      setFieldError(modelInput, "llm-model-err", "");
    });
    modelInput.addEventListener("blur", () => {
      setFieldError(
        modelInput,
        "llm-model-err",
        modelInput.value.trim() ? "" : "Укажите идентификатор модели"
      );
    });

    for (const [id, errId] of [
      ["llm-temperature", "llm-temperature-err"],
      ["llm-max-tokens", "llm-max-tokens-err"],
      ["llm-read-timeout", "llm-read-timeout-err"],
      ["rt-max-history", "rt-max-history-err"],
      ["rt-max-l0", "rt-max-l0-err"],
      ["rt-dynamic-budget", "rt-dynamic-budget-err"],
      ["rt-pending-budget", "rt-pending-budget-err"],
      ["adv-batch-events", "adv-batch-events-err"],
      ["adv-batch-tokens", "adv-batch-tokens-err"],
      ["adv-max-batches", "adv-max-batches-err"],
      ["adv-phase-retries", "adv-phase-retries-err"],
      ["adv-n1-tokens", "adv-n1-tokens-err"],
      ["adv-n2-tokens", "adv-n2-tokens-err"],
      ["adv-connect-timeout-solver", "adv-connect-timeout-solver-err"],
      ["adv-connect-timeout-archivist", "adv-connect-timeout-archivist-err"],
      ["adv-b-evict", "adv-b-evict-err"],
      ["adv-cluster-floor", "adv-cluster-floor-err"],
      ["adv-du", "adv-du-err"],
      ["adv-da", "adv-da-err"],
    ]) {
      const el = document.getElementById(id);
      if (!el) continue;
      el.addEventListener("input", () => setFieldError(el, errId, ""));
    }

    // Blur validation for runtime integer fields
    for (const [id, errId, minVal] of [
      ["rt-max-history", "rt-max-history-err", 1024],
      ["rt-max-l0", "rt-max-l0-err", 100],
      ["rt-dynamic-budget", "rt-dynamic-budget-err", 0],
      ["rt-pending-budget", "rt-pending-budget-err", 0],
    ]) {
      const el = document.getElementById(id);
      if (!el) continue;
      el.addEventListener("blur", () => {
        const parsed = parseStrictInt(el.value);
        setFieldError(
          el,
          errId,
          parsed === null || parsed < minVal ? `Целое число >= ${minVal}` : ""
        );
      });
    }

    // Sync compression preset defaults when preset selector changes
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

    // Save ai-memory.toml form submit + secondary button in advanced <details>
    document.getElementById("llm-file-form").addEventListener("submit", (e) => {
      e.preventDefault();
      this._handleSaveFileConfig();
    });
    document.getElementById("save-advanced-btn").addEventListener("click", () => {
      this._handleSaveFileConfig();
    });

    // Save kv_state runtime settings
    document.getElementById("runtime-settings-form").addEventListener("submit", (e) => {
      e.preventDefault();
      this._handleSaveRuntime();
    });
  }

  renderAll(configPayload) {
    this.renderFileConfig(configPayload);
    this.renderRuntimeConfig(configPayload.initialized, configPayload.runtime_settings);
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

    addPathChip("Профиль:", shortPathTail(configPayload.data_dir, 1), configPayload.data_dir);
    pathsBox.append(sep);
    addPathChip("Конфиг:", shortPathTail(configPayload.config_path, 2), configPayload.config_path);

    // Seed drafts for both solver & archivist
    const fc = configPayload.file_config;
    this.llmDrafts.solver = this._profileToDraft(fc.solver_llm);
    this.llmDrafts.archivist = this._profileToDraft(fc.archivist_llm);
    this._syncTargetTabs();
    this._renderLlmDraft();
    this._renderAdvancedFields(fc);

    this._syncSaveButtonEmphasis(Boolean(configPayload.initialized), Boolean(configPayload.config_writable));
  }

  renderRuntimeConfig(initialized, runtimeSettings) {
    const emptyBox = document.getElementById("runtime-uninitialized");
    const form = document.getElementById("runtime-settings-form");

    if (this.configData) {
      this.configData.initialized = Boolean(initialized);
      this.configData.runtime_settings = runtimeSettings;
      this._syncSaveButtonEmphasis(Boolean(initialized), Boolean(this.configData.config_writable));
    }

    if (!initialized || !runtimeSettings) {
      emptyBox.hidden = false;
      form.hidden = true;
      return;
    }

    emptyBox.hidden = true;
    form.hidden = false;

    const vals = runtimeSettings.values;
    const overridden = new Set(runtimeSettings.overridden_keys || []);

    document.getElementById("rt-max-history").value = String(vals.max_history_tokens);
    document.getElementById("rt-max-l0").value = String(vals.max_l0_tokens);
    document.getElementById("rt-dynamic-budget").value = String(
      vals.total_dynamic_token_budget
    );
    document.getElementById("rt-pending-budget").value = String(
      vals.max_pending_fallback_tokens
    );
    document.getElementById("rt-projection-mode").value = vals.projection_mode;
    document.getElementById("rt-compression-profile").value = vals.compression_profile;

    for (const badge of form.querySelectorAll("[data-override-for]")) {
      const key = badge.getAttribute("data-override-for");
      badge.hidden = !overridden.has(key);
    }
  }

  _syncSaveButtonEmphasis(initialized, writable) {
    const saveFileBtn = document.getElementById("save-file-config-btn");
    const saveAdvBtn = document.getElementById("save-advanced-btn");
    saveFileBtn.disabled = !writable;
    saveAdvBtn.disabled = !writable;
    saveFileBtn.title = writable
      ? ""
      : "Запись из UI поддерживается только для файлов .toml";

    // Keep ONE dominant primary button per screen:
    // - When uninitialized, the top init banner CTA is primary; save becomes tonal.
    // - When initialized, saving ai-memory.toml is primary; runtime button stays tonal.
    saveFileBtn.classList.toggle("btn-primary", initialized);
    saveFileBtn.classList.toggle("btn-tonal", !initialized);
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
      btn.textContent = "Проверить подключение";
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
      keyInput.placeholder = "Локальный ключ по умолчанию";
    } else if (draft.api_key_set) {
      keyInput.placeholder = `Сохранён (${draft.api_key_masked}) — оставьте пустым`;
    } else {
      keyInput.placeholder = "Не задан";
    }

    this._updateExternalWarning(draft.base_url);
  }

  _updateExternalWarning(rawUrl) {
    const warnEl = document.getElementById("external-url-warning");
    warnEl.hidden = !isExternalHttpsUrl(rawUrl);
  }

  _renderAdvancedFields(fc) {
    document.getElementById("adv-batch-events").value = String(fc.sleep.batch_max_events);
    document.getElementById("adv-batch-tokens").value = String(fc.sleep.batch_max_tokens);
    document.getElementById("adv-max-batches").value = String(fc.sleep.max_batches_per_call);
    document.getElementById("adv-phase-retries").value = String(fc.sleep.max_phase_retries);
    document.getElementById("adv-strict-atomicity").checked = Boolean(
      fc.sleep.strict_batch_atomicity
    );
    document.getElementById("adv-drop-invalid").checked = Boolean(
      fc.sleep.drop_invalid_ops_after_max_retries
    );

    document.getElementById("adv-comp-preset").value = fc.compression.preset;
    document.getElementById("adv-n1-tokens").value = String(fc.compression.n1_max_tokens);
    document.getElementById("adv-n2-tokens").value = String(fc.compression.n2_max_tokens);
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
    const box = document.getElementById("probe-result-box");
    box.hidden = true;
    box.classList.remove("is-ok", "is-error");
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

  _validateLlmDraft(draft, isCurrentlyVisible) {
    let firstInvalid = null;
    const urlErr = validateUrlField(draft.base_url);
    if (isCurrentlyVisible) {
      setFieldError(document.getElementById("llm-base-url"), "llm-base-url-err", urlErr);
    }
    if (urlErr && !firstInvalid) firstInvalid = document.getElementById("llm-base-url");

    const modelErr = draft.model ? "" : "Укажите идентификатор модели";
    if (isCurrentlyVisible) {
      setFieldError(document.getElementById("llm-model"), "llm-model-err", modelErr);
    }
    if (modelErr && !firstInvalid) firstInvalid = document.getElementById("llm-model");

    const tempNum = parseStrictFloat(draft.temperature);
    const tempErr =
      tempNum === null || tempNum < 0 || tempNum > 2 ? "Диапазон 0.0 – 2.0" : "";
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
        maxTokErr = "Целое >= 1 или пусто";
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
    const readErr = readNum === null || readNum <= 0 ? "Число > 0" : "";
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

  _validateAdvancedFields() {
    let firstInvalid = null;
    const parsed = {};

    const intSpecs = [
      ["adv-batch-events", "adv-batch-events-err", "batch_max_events", 1],
      ["adv-batch-tokens", "adv-batch-tokens-err", "batch_max_tokens", 128],
      ["adv-max-batches", "adv-max-batches-err", "max_batches_per_call", 1],
      ["adv-phase-retries", "adv-phase-retries-err", "max_phase_retries", 1],
      ["adv-n1-tokens", "adv-n1-tokens-err", "n1_max_tokens", 32],
      ["adv-n2-tokens", "adv-n2-tokens-err", "n2_max_tokens", 10],
      ["adv-cluster-floor", "adv-cluster-floor-err", "cluster_retention_floor", 1],
    ];
    for (const [id, errId, key, minVal] of intSpecs) {
      const el = document.getElementById(id);
      const val = parseStrictInt(el.value);
      const err = val === null || val < minVal ? `Целое >= ${minVal}` : "";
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
        err = "Укажите число";
      } else if (minVal !== null && minExclusive && val <= minVal) {
        err = `Число > ${minVal}`;
      } else if (minVal !== null && !minExclusive && val < minVal) {
        err = `Число >= ${minVal}`;
      } else if (maxVal !== null && val > maxVal) {
        err = `Число <= ${maxVal}`;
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
    const box = document.getElementById("probe-result-box");
    const textEl = document.getElementById("probe-result-text");
    const chipsEl = document.getElementById("probe-models-chips");

    btn.disabled = true;
    btn.textContent = "Проверка…";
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
      if (seq !== this._probeSeq || this.activeTarget !== reqTarget) {
        return;
      }

      box.hidden = false;
      box.classList.toggle("is-ok", Boolean(res.reachable));
      box.classList.toggle("is-error", !res.reachable);
      chipsEl.replaceChildren();

      if (res.reachable) {
        const count = res.models.length;
        const matchText = res.configured_model_present
          ? "выбранная модель найдена"
          : "выбранная модель не найдена в списке";
        textEl.textContent = `Сервер доступен · ${res.latency_ms} мс · моделей: ${count} · ${matchText}`;

        const datalist = document.getElementById("probe-models-datalist");
        datalist.replaceChildren();
        for (const modelId of res.models) {
          const opt = document.createElement("option");
          opt.value = modelId;
          datalist.append(opt);
        }

        if (count > 0) {
          chipsEl.hidden = false;
          for (const modelId of res.models.slice(0, 8)) {
            const chip = document.createElement("button");
            chip.type = "button";
            chip.className = "model-chip";
            chip.textContent = modelId;
            chip.addEventListener("click", () => {
              if (this.activeTarget !== reqTarget) return;
              document.getElementById("llm-model").value = modelId;
              setFieldError(document.getElementById("llm-model"), "llm-model-err", "");
              this._captureCurrentLlmDraft();
            });
            chipsEl.append(chip);
          }
        } else {
          chipsEl.hidden = true;
        }
      } else {
        chipsEl.hidden = true;
        textEl.textContent = `Не удалось подключиться (${res.latency_ms} мс): ${res.error || "сервер недоступен"}`;
      }
    } catch (err) {
      if (
        seq !== this._probeSeq ||
        this.activeTarget !== reqTarget ||
        (err && err.name === "AbortError")
      ) {
        return;
      }
      box.hidden = false;
      box.classList.remove("is-ok");
      box.classList.add("is-error");
      chipsEl.hidden = true;
      textEl.textContent = err.message;
    } finally {
      if (seq === this._probeSeq) {
        if (this._probeAbort === controller) {
          this._probeAbort = null;
        }
        btn.disabled = false;
        btn.textContent = "Проверить подключение";
      }
    }
  }

  async _handleSaveFileConfig() {
    this._captureCurrentLlmDraft();
    const curCheck = this._validateLlmDraft(this.llmDrafts[this.activeTarget], true);
    if (!curCheck.ok) {
      if (curCheck.firstInvalid) curCheck.firstInvalid.focus();
      return;
    }
    const otherTarget = this.activeTarget === "solver" ? "archivist" : "solver";
    const otherCheck = this._validateLlmDraft(this.llmDrafts[otherTarget], false);
    if (!otherCheck.ok) {
      this.activeTarget = otherTarget;
      this._syncTargetTabs();
      this._renderLlmDraft();
      const recheck = this._validateLlmDraft(this.llmDrafts[otherTarget], true);
      if (recheck.firstInvalid) recheck.firstInvalid.focus();
      return;
    }

    const advCheck = this._validateAdvancedFields();
    if (!advCheck.ok) {
      const details = document.getElementById("advanced-config-details");
      details.open = true;
      if (advCheck.firstInvalid) advCheck.firstInvalid.focus();
      return;
    }

    // Security check: if origin changed on a profile with a non-default key and key input is empty,
    // require explicit confirmation to clear the old provider's key rather than leaking it.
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
          title: `Сбросить старый API-ключ (${label})?`,
          message:
            `Вы изменили адрес сервера ${label}. Чтобы прежний API-ключ не отправился на новый хост, его нужно сбросить или ввести новый ключ.`,
          confirmLabel: "Сбросить и сохранить",
          cancelLabel: "Ввести новый ключ",
        });
        if (!okClear) {
          this.activeTarget = target;
          this._syncTargetTabs();
          this._renderLlmDraft();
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
        title: "Сохранить внешний HTTPS-сервер?",
        message:
          "Вы указали внешний HTTPS-адрес LLM. Тексты диалогов и фрагменты памяти будут отправляться за пределы этого устройства.",
        confirmLabel: "Сохранить",
        cancelLabel: "Отмена",
      });
      if (!ok) return;
    }

    const adv = advCheck.parsed;
    const payload = {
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
      sleep: {
        batch_max_events: adv.batch_max_events,
        batch_max_tokens: adv.batch_max_tokens,
        max_batches_per_call: adv.max_batches_per_call,
        max_phase_retries: adv.max_phase_retries,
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

    const saveBtn = document.getElementById("save-file-config-btn");
    const saveAdvBtn = document.getElementById("save-advanced-btn");
    saveBtn.disabled = true;
    saveAdvBtn.disabled = true;
    try {
      const res = await saveConfigFile(payload);
      const bakNote = res.backup_path ? " (создана копия .bak)" : "";
      this.onToast(`Конфигурация сохранена в ai-memory.toml${bakNote}`, "ok");
      await this.onReloadFileConfig();
    } catch (err) {
      this.onToast(err.message, "error");
    } finally {
      saveBtn.disabled = false;
      saveAdvBtn.disabled = false;
    }
  }

  async _handleSaveRuntime() {
    const intSpecs = [
      ["rt-max-history", "rt-max-history-err", "max_history_tokens", 1024],
      ["rt-max-l0", "rt-max-l0-err", "max_l0_tokens", 100],
      ["rt-dynamic-budget", "rt-dynamic-budget-err", "total_dynamic_token_budget", 0],
      ["rt-pending-budget", "rt-pending-budget-err", "max_pending_fallback_tokens", 0],
    ];

    const updates = {};
    let firstInvalid = null;
    for (const [id, errId, key, minVal] of intSpecs) {
      const el = document.getElementById(id);
      const parsed = parseStrictInt(el.value);
      if (parsed === null || parsed < minVal) {
        setFieldError(el, errId, `Целое число >= ${minVal}`);
        if (!firstInvalid) firstInvalid = el;
      } else {
        setFieldError(el, errId, "");
        updates[key] = parsed;
      }
    }

    if (firstInvalid) {
      firstInvalid.focus();
      return;
    }

    updates.projection_mode = document.getElementById("rt-projection-mode").value;
    updates.compression_profile = document.getElementById("rt-compression-profile").value;

    const btn = document.getElementById("save-runtime-btn");
    btn.disabled = true;
    try {
      const res = await patchRuntimeSettings(updates);
      this.renderRuntimeConfig(true, res.runtime_settings);
      this.onToast("Живые лимиты памяти обновлены", "ok");
      this.onRuntimeSettingsChanged();
      await this.onRefreshStatus();
    } catch (err) {
      this.onToast(err.message, "error");
    } finally {
      btn.disabled = false;
    }
  }
}
