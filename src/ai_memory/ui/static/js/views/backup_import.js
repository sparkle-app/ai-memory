/**
 * U2 Import & Backups view: .md/.json dry-run + apply import and profile verify/export/attach.
 */

import {
  attachProfileFile,
  downloadProfileExport,
  encodeAsciiJsonHeader,
  importApplyFile,
  importPreviewFile,
  verifyProfile,
} from "../api.js";
import { confirmAction } from "../components/dialogs.js";

const MAX_IMPORT_BYTES = 16 * 1024 * 1024;
const MAX_ATTACH_BYTES = 512 * 1024 * 1024;
const MAX_SPEAKER_MAP_HEADER_BYTES = 8192;
const ALLOWED_IMPORT_EXTS = new Set([".md", ".markdown", ".txt", ".json"]);
const ALLOWED_ATTACH_EXTS = new Set([".db", ".sqlite", ".sqlite3", ".zip"]);
const ALLOWED_ROLES = new Set(["user", "assistant", "tool", "system"]);

function shortPathTail(fullPath, segments = 1) {
  const parts = String(fullPath || "")
    .split(/[\\/]+/)
    .filter(Boolean);
  if (parts.length <= segments) return fullPath;
  return `…/${parts.slice(-segments).join("/")}`;
}

function fileExtension(name) {
  const clean = String(name || "").trim();
  const idx = clean.lastIndexOf(".");
  return idx >= 0 ? clean.slice(idx).toLowerCase() : "";
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "0 Б";
  if (bytes < 1024) return `${bytes} Б`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} КБ`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} МБ`;
}

function formatInt(val) {
  const num = Number(val);
  if (!Number.isFinite(num)) return "0";
  return num.toLocaleString("ru-RU");
}

function setInlineError(inputEl, errorElId, message) {
  const errEl = document.getElementById(errorElId);
  if (message) {
    if (inputEl) inputEl.setAttribute("aria-invalid", "true");
    if (errEl) errEl.textContent = message;
  } else {
    if (inputEl) inputEl.removeAttribute("aria-invalid");
    if (errEl) errEl.textContent = "";
  }
}

/**
 * Tolerant parser for speaker_map: accepts JSON object or lines `Имя: role` / `Имя = role`.
 */
function parseSpeakerMapInput(rawText) {
  const trimmed = String(rawText || "").trim();
  if (!trimmed) {
    return { ok: true, value: null, error: "" };
  }

  let entries = [];
  if (trimmed.startsWith("{")) {
    let parsed;
    try {
      parsed = JSON.parse(trimmed);
    } catch (_) {
      return {
        ok: false,
        value: null,
        error: "Некорректный JSON в speaker_map (пример: {\"Алексей\": \"user\"})",
      };
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return {
        ok: false,
        value: null,
        error: "JSON speaker_map должен быть объектом {имя: роль}",
      };
    }
    entries = Object.entries(parsed);
  } else {
    const lines = trimmed.split(/\r?\n/);
    for (let i = 0; i < lines.length; i += 1) {
      const line = lines[i].trim();
      if (!line) continue;
      const sepMatch = line.match(/^([^:=]+?)\s*[:=]\s*(.+)$/);
      if (!sepMatch) {
        return {
          ok: false,
          value: null,
          error: `Строка ${i + 1}: используйте формат «Имя: user|assistant|tool|system»`,
        };
      }
      entries.push([sepMatch[1].trim(), sepMatch[2].trim()]);
    }
  }

  if (entries.length > 64) {
    return { ok: false, value: null, error: "Слишком много записей (максимум 64)" };
  }

  const out = {};
  for (const [rawKey, rawRole] of entries) {
    const key = String(rawKey || "").trim();
    const role = String(rawRole || "").trim().toLowerCase();
    if (!key) {
      return { ok: false, value: null, error: "Имя спикера не может быть пустым" };
    }
    if (key.length > 64) {
      return { ok: false, value: null, error: `Слишком длинное имя спикера: «${key.slice(0, 24)}…»` };
    }
    if (!ALLOWED_ROLES.has(role)) {
      return {
        ok: false,
        value: null,
        error: `Недопустимая роль «${rawRole}» для «${key}» (разрешены: user, assistant, tool, system)`,
      };
    }
    out[key] = role;
  }
  if (Object.keys(out).length === 0) {
    return { ok: true, value: null, error: "" };
  }
  const encodedHeader = encodeAsciiJsonHeader(out);
  if (encodedHeader.length > MAX_SPEAKER_MAP_HEADER_BYTES) {
    return {
      ok: false,
      value: null,
      error: `Карта спикеров слишком большая для заголовка HTTP (${encodedHeader.length} > ${MAX_SPEAKER_MAP_HEADER_BYTES} байт); сократите число или длину имён`,
    };
  }
  return { ok: true, value: out, error: "" };
}

export class BackupImportView {
  constructor({
    onToast,
    onRefreshStatus,
    onProfileReplaced,
    onJobStarted = null,
    onSessionsMutated = null,
  }) {
    this.onToast = onToast;
    this.onRefreshStatus = onRefreshStatus;
    this.onProfileReplaced = onProfileReplaced;
    this.onJobStarted = onJobStarted;
    this.onSessionsMutated = onSessionsMutated;

    this.profileInitialized = false;
    this.profileDataDir = "";
    this.runningSleepRuns = 0;

    this.selectedImportFile = null;
    this.lastPreview = null;
    this.lastPreviewParams = null;
    this.importBusy = false;
    this._importSeq = 0;

    this.selectedAttachFile = null;
    this.backupBusy = false;
    this.verifyLoaded = false;
    this._verifyPromise = null;
    this._verifySeq = 0;

    this._bindEvents();
  }

  _bindEvents() {
    const importInput = document.getElementById("import-file-input");
    const dropzone = document.getElementById("import-dropzone");
    const importClearBtn = document.getElementById("import-file-clear");
    const formatSelect = document.getElementById("import-format");
    const seqSelect = document.getElementById("import-seq-mode");
    const speakerArea = document.getElementById("import-speaker-map");

    importInput.addEventListener("change", () => {
      const file = importInput.files && importInput.files[0];
      if (file) {
        this._setImportFile(file);
      }
    });

    importClearBtn.addEventListener("click", () => {
      this._clearImportFile();
    });

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    });
    dropzone.addEventListener("dragleave", (e) => {
      if (!dropzone.contains(e.relatedTarget)) {
        dropzone.classList.remove("is-dragover");
      }
    });
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) {
        this._setImportFile(file);
      }
    });

    for (const ctrl of [formatSelect, seqSelect]) {
      ctrl.addEventListener("change", () => {
        this.invalidatePreview();
      });
    }

    speakerArea.addEventListener("input", () => {
      setInlineError(speakerArea, "import-speaker-map-err", "");
      this.invalidatePreview();
    });
    speakerArea.addEventListener("blur", () => {
      const check = parseSpeakerMapInput(speakerArea.value);
      setInlineError(speakerArea, "import-speaker-map-err", check.ok ? "" : check.error);
    });

    document.getElementById("import-form").addEventListener("submit", (e) => {
      e.preventDefault();
      this._handleImportPreview();
    });

    document.getElementById("import-apply-btn").addEventListener("click", () => {
      this._handleImportApply();
    });

    // Profile verify / export / attach
    document.getElementById("verify-profile-btn").addEventListener("click", () => {
      this.refreshVerify({ notify: true });
    });

    document.getElementById("export-db-btn").addEventListener("click", () => {
      this._handleExport(false);
    });
    document.getElementById("export-zip-btn").addEventListener("click", () => {
      this._handleExport(true);
    });

    const attachInput = document.getElementById("attach-file-input");
    const attachDropzone = document.getElementById("attach-dropzone");
    const attachClearBtn = document.getElementById("attach-file-clear");

    attachInput.addEventListener("change", () => {
      const file = attachInput.files && attachInput.files[0];
      if (file) {
        this._setAttachFile(file);
      }
    });

    attachClearBtn.addEventListener("click", () => {
      this._clearAttachFile();
    });

    attachDropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      if (!this.backupBusy) attachDropzone.classList.add("is-dragover");
    });
    attachDropzone.addEventListener("dragleave", (e) => {
      if (!attachDropzone.contains(e.relatedTarget)) {
        attachDropzone.classList.remove("is-dragover");
      }
    });
    attachDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      attachDropzone.classList.remove("is-dragover");
      if (this.backupBusy) return;
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) {
        this._setAttachFile(file);
      }
    });

    document.getElementById("attach-profile-btn").addEventListener("click", () => {
      this._handleAttach();
    });
  }

  syncStatus(statusPayload) {
    if (!statusPayload) return;
    this.profileInitialized = Boolean(statusPayload.initialized);
    this.profileDataDir = statusPayload.data_dir || "";
    this.runningSleepRuns = Number(
      (statusPayload.counts && statusPayload.counts.running_sleep_runs) || 0
    );

    const pathsBox = document.getElementById("backup-paths-meta");
    if (pathsBox) {
      pathsBox.replaceChildren();
      const wrap = document.createElement("span");
      wrap.className = "path-chip";
      const lbl = document.createElement("span");
      lbl.className = "path-chip-label";
      lbl.textContent = "Профиль:";
      const val = document.createElement("span");
      val.className = "path-chip-value";
      val.textContent = shortPathTail(this.profileDataDir, 1);
      val.title = this.profileDataDir;
      wrap.append(lbl, val);
      pathsBox.append(wrap);
    }

    this._syncImportButtons();
    this._syncBackupButtons();
  }

  async ensureVerifyLoaded() {
    if (this.verifyLoaded) return;
    if (this._verifyPromise) {
      await this._verifyPromise;
      return;
    }
    await this.refreshVerify({ notify: false });
  }

  async refreshVerify({ notify = false } = {}) {
    const seq = ++this._verifySeq;
    const btn = document.getElementById("verify-profile-btn");
    btn.disabled = true;
    const runPromise = (async () => {
      try {
        const payload = await verifyProfile();
        if (seq !== this._verifySeq) return;
        this.verifyLoaded = true;
        this._renderVerify(payload);
        if (notify) {
          this.onToast(
            payload.healthy
              ? "Проверка профиля пройдена: SQLite и Git-снимки исправны"
              : "Проверка выявила проблемы или профиль не инициализирован",
            payload.healthy ? "ok" : "warn"
          );
        }
      } catch (err) {
        if (seq !== this._verifySeq) return;
        const row = document.getElementById("verify-status-row");
        const textEl = document.getElementById("verify-status-text");
        row.classList.remove("is-ok", "is-warn");
        row.classList.add("is-error");
        textEl.textContent = "Не удалось выполнить проверку";
        this.onToast(`Ошибка проверки профиля: ${err.message}`, "error");
      } finally {
        if (seq === this._verifySeq) {
          btn.disabled = false;
          if (this._verifyPromise === runPromise) {
            this._verifyPromise = null;
          }
        }
      }
    })();
    this._verifyPromise = runPromise;
    await runPromise;
  }

  _renderVerify(payload) {
    const v = payload.verify || {};
    const initialized = Boolean(payload.initialized);
    const healthy = Boolean(payload.healthy);
    this.runningSleepRuns = Number(v.running_sleep_runs || 0);

    const row = document.getElementById("verify-status-row");
    const textEl = document.getElementById("verify-status-text");
    row.classList.remove("is-ok", "is-warn", "is-error");

    if (!initialized && !v.db_integrity_ok) {
      row.classList.add("is-warn");
      textEl.textContent = "Профиль не инициализирован";
    } else if (healthy && this.runningSleepRuns === 0 && (v.warnings || []).length === 0) {
      row.classList.add("is-ok");
      textEl.textContent = "Профиль исправен";
    } else if (healthy) {
      row.classList.add("is-warn");
      textEl.textContent = "Исправен, есть предупреждения";
    } else {
      row.classList.add("is-error");
      textEl.textContent = "Обнаружены проблемы целостности";
    }

    const sqliteEl = document.getElementById("verify-sqlite-val");
    sqliteEl.textContent = v.db_integrity_ok
      ? `OK (v${v.schema_version ?? "?"})`
      : initialized
        ? "Ошибка"
        : "Нет базы";

    const gitEl = document.getElementById("verify-git-val");
    const shortRef = v.head_ref ? String(v.head_ref).slice(0, 7) : "";
    gitEl.textContent = v.snapshots_ok
      ? `OK (${shortRef})`
      : initialized
        ? "Ошибка"
        : "Нет снимков";

    const pjsonEl = document.getElementById("verify-pjson-val");
    pjsonEl.textContent = v.profile_json_matches
      ? "Совпадает"
      : initialized
        ? "Не совпадает"
        : "—";

    const runEl = document.getElementById("verify-running-val");
    runEl.textContent = String(this.runningSleepRuns);

    const msgBox = document.getElementById("verify-messages");
    msgBox.replaceChildren();
    const errors = Array.isArray(v.errors) ? v.errors : [];
    const warnings = Array.isArray(v.warnings) ? v.warnings : [];
    const isFreshUninitialized = !initialized && !v.db_integrity_ok && !v.snapshots_ok;
    const relevantErrors = isFreshUninitialized ? [] : errors;
    const relevantWarnings = isFreshUninitialized ? [] : warnings;

    if (relevantErrors.length === 0 && relevantWarnings.length === 0) {
      msgBox.hidden = true;
    } else {
      msgBox.hidden = false;
      for (const errText of relevantErrors) {
        const line = document.createElement("p");
        line.className = "verify-msg verify-msg-error";
        line.textContent = errText;
        msgBox.append(line);
      }
      for (const warnText of relevantWarnings) {
        const line = document.createElement("p");
        line.className = "verify-msg verify-msg-warn";
        line.textContent = warnText;
        msgBox.append(line);
      }
    }

    this._syncBackupButtons();
  }

  _setImportFile(file) {
    if (this.importBusy) return;
    const input = document.getElementById("import-file-input");
    const ext = fileExtension(file.name);
    if (!ALLOWED_IMPORT_EXTS.has(ext)) {
      input.value = "";
      setInlineError(
        input,
        "import-file-err",
        "Поддерживаются файлы .md, .markdown, .txt и .json"
      );
      return;
    }
    if (file.size === 0) {
      input.value = "";
      setInlineError(input, "import-file-err", "Выбранный файл пуст (0 байт)");
      return;
    }
    if (file.size > MAX_IMPORT_BYTES) {
      input.value = "";
      setInlineError(
        input,
        "import-file-err",
        `Файл превышает лимит 16 МБ (${formatBytes(file.size)})`
      );
      return;
    }

    setInlineError(input, "import-file-err", "");
    this.selectedImportFile = file;
    this.invalidatePreview();

    const dz = document.getElementById("import-dropzone");
    dz.classList.add("has-file");
    document.getElementById("import-file-primary").textContent = file.name;
    document.getElementById("import-file-secondary").textContent = formatBytes(file.size);
    document.getElementById("import-file-clear").hidden = false;
    this._syncImportButtons();
  }

  _clearImportFile() {
    if (this.importBusy) return;
    this.selectedImportFile = null;
    const input = document.getElementById("import-file-input");
    input.value = "";
    setInlineError(input, "import-file-err", "");
    const dz = document.getElementById("import-dropzone");
    dz.classList.remove("has-file");
    document.getElementById("import-file-primary").textContent =
      "Выберите файл .md, Google Docs или .json";
    document.getElementById("import-file-secondary").textContent =
      "Нажмите или перетащите файл сюда";
    document.getElementById("import-file-clear").hidden = true;
    this.invalidatePreview();
    this._syncImportButtons();
  }

  invalidatePreview() {
    this._importSeq += 1;
    this.lastPreview = null;
    this.lastPreviewParams = null;
    const box = document.getElementById("import-preview-box");
    box.hidden = true;
    box.classList.remove("is-applied");
    this._syncImportButtons();
  }

  _syncImportButtons() {
    const previewBtn = document.getElementById("import-preview-btn");
    const applyBtn = document.getElementById("import-apply-btn");
    const hintEl = document.getElementById("import-apply-hint");

    for (const id of [
      "import-format",
      "import-seq-mode",
      "import-speaker-map",
      "import-file-input",
      "import-file-clear",
      "import-start-sleep",
    ]) {
      const el = document.getElementById(id);
      if (el) el.disabled = this.importBusy;
    }

    const hasPreview = this.lastPreview !== null && this.lastPreviewParams !== null;
    const canApply =
      !this.importBusy &&
      this.profileInitialized &&
      this.selectedImportFile !== null &&
      hasPreview &&
      this.lastPreview.dry_run === true &&
      Number(this.lastPreview.inserted_count) > 0;

    previewBtn.disabled = this.importBusy || this.selectedImportFile === null;
    applyBtn.disabled = !canApply;
    previewBtn.textContent = hasPreview
      ? "Обновить предпросмотр"
      : "Предпросмотр (dry-run)";

    // Strict single-primary CTA discipline across the entire viewport:
    // - Uninitialized: top init banner is primary -> both import buttons stay tonal/secondary.
    // - Initialized before preview (or 0 new items): Preview is primary, Apply is secondary.
    // - Initialized with ready preview (>0 new items): Apply is primary, Preview is secondary.
    if (!this.profileInitialized) {
      previewBtn.classList.remove("btn-primary");
      previewBtn.classList.add("btn-tonal");
      previewBtn.classList.remove("btn-secondary");
      applyBtn.classList.remove("btn-primary", "btn-tonal");
      applyBtn.classList.add("btn-secondary");
    } else if (canApply) {
      previewBtn.classList.remove("btn-primary", "btn-tonal");
      previewBtn.classList.add("btn-secondary");
      applyBtn.classList.remove("btn-secondary", "btn-tonal");
      applyBtn.classList.add("btn-primary");
    } else {
      previewBtn.classList.remove("btn-secondary", "btn-tonal");
      previewBtn.classList.add("btn-primary");
      applyBtn.classList.remove("btn-primary", "btn-tonal");
      applyBtn.classList.add("btn-secondary");
    }

    if (!this.profileInitialized) {
      hintEl.textContent = "Инициализируйте профиль для записи";
    } else if (!this.selectedImportFile) {
      hintEl.textContent = "Выберите файл для импорта";
    } else if (!hasPreview) {
      hintEl.textContent = "Сначала выполните предпросмотр";
    } else if (!this.lastPreview.dry_run) {
      hintEl.textContent = "Файл уже импортирован в L2";
    } else if (Number(this.lastPreview.inserted_count) === 0) {
      hintEl.textContent = "Новых сообщений нет";
    } else {
      hintEl.textContent = `Будет добавлено: ${formatInt(this.lastPreview.inserted_count)}`;
    }
  }

  _setProgress(prefix, { visible, label = "", percent = null }) {
    const wrap = document.getElementById(`${prefix}-progress-wrap`);
    const labelEl = document.getElementById(`${prefix}-progress-label`);
    const pctEl = document.getElementById(`${prefix}-progress-pct`);
    const bar = document.getElementById(`${prefix}-progress`);

    wrap.hidden = !visible;
    if (!visible) return;
    if (label) labelEl.textContent = label;
    if (percent === null) {
      bar.removeAttribute("value");
      pctEl.textContent = "…";
    } else {
      const clamped = Math.max(0, Math.min(100, Math.round(percent)));
      bar.value = clamped;
      pctEl.textContent = `${clamped}%`;
    }
  }

  _renderImportReport(report, { applied = false } = {}) {
    const box = document.getElementById("import-preview-box");
    box.hidden = false;
    box.classList.toggle("is-applied", applied);

    document.getElementById("preview-panel-title").textContent = applied
      ? "Импорт выполнен (L2)"
      : "Результат предпросмотра";

    document.getElementById("preview-inserted").textContent = formatInt(
      report.inserted_count
    );
    document.getElementById("preview-duplicates").textContent = formatInt(
      report.duplicate_count
    );
    document.getElementById("preview-turns").textContent = formatInt(
      report.logical_turns_parsed
    );
    document.getElementById("preview-batches").textContent = formatInt(
      report.estimated_sleep_batches
    );

    const rolesObj = report.roles_breakdown || {};
    const roleParts = Object.entries(rolesObj).map(([k, v]) => `${k}: ${v}`);
    const metaParts = [report.detected_format || "auto"];
    if (roleParts.length) metaParts.push(roleParts.join(", "));
    metaParts.push(`~${formatInt(report.estimated_tokens)} ток.`);
    if (applied) {
      metaParts.push(`+${formatInt(report.event_seq_ticks_added)} event_seq`);
    }
    document.getElementById("preview-meta-line").textContent = metaParts.join(" · ");

    const warnWrap = document.getElementById("preview-warnings");
    warnWrap.replaceChildren();
    const warnings = Array.isArray(report.warnings) ? [...report.warnings] : [];
    if (!applied && Number(report.inserted_count) === 0) {
      warnings.push("Все сообщения из файла уже есть в памяти (идемпотентный повтор).");
    }

    if (warnings.length === 0) {
      warnWrap.hidden = true;
    } else {
      warnWrap.hidden = false;
      for (const msg of warnings) {
        const notice = document.createElement("div");
        notice.className = "inline-notice notice-warn";
        const span = document.createElement("span");
        span.textContent = msg;
        notice.append(span);
        warnWrap.append(notice);
      }
    }
  }

  async _handleImportPreview() {
    if (this.importBusy) return;
    const input = document.getElementById("import-file-input");
    if (!this.selectedImportFile) {
      setInlineError(input, "import-file-err", "Сначала выберите файл .md или .json");
      input.focus();
      return;
    }

    const speakerArea = document.getElementById("import-speaker-map");
    const speakerCheck = parseSpeakerMapInput(speakerArea.value);
    setInlineError(
      speakerArea,
      "import-speaker-map-err",
      speakerCheck.ok ? "" : speakerCheck.error
    );
    if (!speakerCheck.ok) {
      document.getElementById("import-speaker-details").open = true;
      speakerArea.focus();
      return;
    }

    const reqParams = {
      file: this.selectedImportFile,
      format: document.getElementById("import-format").value,
      seqMode: document.getElementById("import-seq-mode").value,
      speakerMap: speakerCheck.value ? { ...speakerCheck.value } : null,
    };

    const seq = ++this._importSeq;
    this.importBusy = true;
    this._syncImportButtons();
    this._setProgress("import", { visible: true, label: "Анализ файла (dry-run)…", percent: 0 });

    try {
      const report = await importPreviewFile(reqParams.file, {
        format: reqParams.format,
        seqMode: reqParams.seqMode,
        speakerMap: reqParams.speakerMap,
        onProgress: (loaded, total) => {
          if (seq !== this._importSeq) return;
          const pct = (loaded / total) * 100;
          this._setProgress("import", {
            visible: true,
            label: pct >= 100 ? "Проверка дубликатов…" : "Передача файла…",
            percent: pct >= 100 ? null : pct,
          });
        },
      });
      if (seq !== this._importSeq) return;
      this.lastPreview = report;
      this.lastPreviewParams = reqParams;
      this._renderImportReport(report, { applied: false });
      this.onToast(
        `Предпросмотр готов: новых ${formatInt(report.inserted_count)}, дубликатов ${formatInt(report.duplicate_count)}`,
        "ok"
      );
    } catch (err) {
      if (seq !== this._importSeq) return;
      this.invalidatePreview();
      this.onToast(err.message, "error");
    } finally {
      this.importBusy = false;
      this._setProgress("import", { visible: false });
      this._syncImportButtons();
    }
  }

  async _handleImportApply() {
    if (
      this.importBusy ||
      !this.lastPreview ||
      !this.lastPreview.dry_run ||
      !this.lastPreviewParams
    ) {
      return;
    }

    // Use the exact parameters frozen during the approved dry-run preview!
    const reqParams = this.lastPreviewParams;
    const startSleep = Boolean(document.getElementById("import-start-sleep").checked);
    const seq = ++this._importSeq;

    this.importBusy = true;
    this._syncImportButtons();
    this._setProgress("import", { visible: true, label: "Импорт в L2…", percent: 0 });

    try {
      const report = await importApplyFile(reqParams.file, {
        format: reqParams.format,
        seqMode: reqParams.seqMode,
        speakerMap: reqParams.speakerMap,
        startSleep,
        onProgress: (loaded, total) => {
          if (seq !== this._importSeq) return;
          const pct = (loaded / total) * 100;
          this._setProgress("import", {
            visible: true,
            label: pct >= 100 ? "Запись в memory.db…" : "Передача файла…",
            percent: pct >= 100 ? null : pct,
          });
        },
      });
      if (seq !== this._importSeq) return;
      this.lastPreview = report;
      this.lastPreviewParams = reqParams;
      this._renderImportReport(report, { applied: true });
      const sleepNote = report.sleep_job_id ? " · запущен фоновый сон" : "";
      this.onToast(
        `Импортировано в L2: ${formatInt(report.inserted_count)} сообщений (+${formatInt(report.event_seq_ticks_added)} event_seq)${sleepNote}`,
        "ok"
      );
      if (typeof this.onSessionsMutated === "function") {
        this.onSessionsMutated();
      }
      if (report.sleep_job && typeof this.onJobStarted === "function") {
        this.onJobStarted(report.sleep_job);
      }
      try {
        await this.onRefreshStatus();
      } catch (refreshErr) {
        this.onToast(
          `Импорт выполнен, но не удалось обновить статус: ${refreshErr.message}`,
          "warn"
        );
      }
    } catch (err) {
      if (seq !== this._importSeq) return;
      this.onToast(err.message, "error");
    } finally {
      this.importBusy = false;
      this._setProgress("import", { visible: false });
      this._syncImportButtons();
    }
  }

  _syncBackupButtons() {
    const dbBtn = document.getElementById("export-db-btn");
    const zipBtn = document.getElementById("export-zip-btn");
    const hintEl = document.getElementById("export-disabled-hint");
    const attachBtn = document.getElementById("attach-profile-btn");

    for (const id of ["attach-file-input", "attach-file-clear"]) {
      const el = document.getElementById(id);
      if (el) el.disabled = this.backupBusy;
    }

    const blockedByInit = !this.profileInitialized;
    const blockedByRunning = this.runningSleepRuns > 0;
    const exportDisabled = this.backupBusy || blockedByInit || blockedByRunning;

    dbBtn.disabled = exportDisabled;
    zipBtn.disabled = exportDisabled;

    if (blockedByInit) {
      hintEl.hidden = false;
      hintEl.textContent = "Экспорт станет доступен после инициализации профиля.";
    } else if (blockedByRunning) {
      hintEl.hidden = false;
      hintEl.textContent =
        "Экспорт заблокирован: есть незавершённый сон (running). Сначала завершите восстановление.";
    } else {
      hintEl.hidden = true;
      hintEl.textContent = "";
    }

    attachBtn.disabled = this.backupBusy || this.selectedAttachFile === null;
    const attachNote = document.getElementById("attach-footer-note");
    if (attachNote) {
      attachNote.textContent = "ai-memory.toml сохраняется";
    }
  }

  async _handleExport(bundle) {
    if (this.backupBusy) return;
    this.backupBusy = true;
    this._syncBackupButtons();
    try {
      const { filename, sizeBytes } = await downloadProfileExport({ bundle });
      this.onToast(`Бэкап скачан: ${filename} (${formatBytes(sizeBytes)})`, "ok");
    } catch (err) {
      this.onToast(err.message, "error");
    } finally {
      this.backupBusy = false;
      this._syncBackupButtons();
    }
  }

  _setAttachFile(file) {
    if (this.backupBusy) return;
    const input = document.getElementById("attach-file-input");
    const ext = fileExtension(file.name);
    if (!ALLOWED_ATTACH_EXTS.has(ext)) {
      input.value = "";
      setInlineError(
        input,
        "attach-file-err",
        "Выберите файл .db, .sqlite, .sqlite3 или полный архив .zip"
      );
      return;
    }
    if (file.size === 0) {
      input.value = "";
      setInlineError(input, "attach-file-err", "Выбранный файл пуст (0 байт)");
      return;
    }
    if (file.size > MAX_ATTACH_BYTES) {
      input.value = "";
      setInlineError(
        input,
        "attach-file-err",
        `Файл превышает лимит 512 МБ (${formatBytes(file.size)})`
      );
      return;
    }

    setInlineError(input, "attach-file-err", "");
    this.selectedAttachFile = file;
    const dz = document.getElementById("attach-dropzone");
    dz.classList.add("has-file");
    const primaryEl = document.getElementById("attach-file-primary");
    primaryEl.textContent = file.name;
    primaryEl.title = file.name;
    document.getElementById("attach-file-secondary").textContent = formatBytes(file.size);
    document.getElementById("attach-file-clear").hidden = false;
    this._syncBackupButtons();
  }

  _clearAttachFile() {
    if (this.backupBusy) return;
    this.selectedAttachFile = null;
    const input = document.getElementById("attach-file-input");
    input.value = "";
    setInlineError(input, "attach-file-err", "");
    const dz = document.getElementById("attach-dropzone");
    dz.classList.remove("has-file");
    const primaryEl = document.getElementById("attach-file-primary");
    primaryEl.textContent = "Выберите файл .db или .zip";
    primaryEl.title = "";
    document.getElementById("attach-file-secondary").textContent =
      "Нажмите или перетащите файл сюда";
    document.getElementById("attach-file-clear").hidden = true;
    this._syncBackupButtons();
  }

  async _confirmForceAttach(filename) {
    return confirmAction({
      title: "Заменить текущий профиль?",
      message:
        `Текущие memory.db и история снимков snapshots/ будут полностью заменены файлом «${filename}». ` +
        "Файл настроек ai-memory.toml сохранится без изменений. Перед заменой рекомендуется скачать резервную копию.",
      confirmLabel: "Заменить профиль",
      cancelLabel: "Отмена",
      destructive: true,
    });
  }

  async _executeAttach(file, force) {
    this._setProgress("attach", { visible: true, label: "Передача файла бэкапа…", percent: 0 });
    return attachProfileFile(file, {
      force,
      onProgress: (loaded, total) => {
        const pct = (loaded / total) * 100;
        this._setProgress("attach", {
          visible: true,
          label: pct >= 100 ? "Проверка целостности и подключение…" : "Передача файла бэкапа…",
          percent: pct >= 100 ? null : pct,
        });
      },
    });
  }

  async _handleAttach() {
    if (this.backupBusy || !this.selectedAttachFile) return;
    const file = this.selectedAttachFile;

    let force = false;
    if (this.profileInitialized) {
      const confirmed = await this._confirmForceAttach(file.name);
      if (!confirmed) return;
      force = true;
    }

    this.backupBusy = true;
    this._syncBackupButtons();
    try {
      let res;
      try {
        res = await this._executeAttach(file, force);
      } catch (err) {
        if (
          !force &&
          err &&
          err.status === 409 &&
          (err.code === "profile_already_exists" ||
            (err.details && err.details.requires_force))
        ) {
          this._setProgress("attach", { visible: false });
          const confirmed = await this._confirmForceAttach(file.name);
          if (!confirmed) return;
          res = await this._executeAttach(file, true);
        } else {
          throw err;
        }
      }

      this._clearAttachFile();
      this.invalidatePreview();
      const modeLabel = res.bundle ? "полный .zip" : "снимок .db";
      this.onToast(`Профиль восстановлен (${modeLabel})`, "ok");
      try {
        await this.onProfileReplaced();
        await this.refreshVerify({ notify: false });
      } catch (refreshErr) {
        this.onToast(
          `Профиль восстановлен, но не удалось обновить статус: ${refreshErr.message}`,
          "warn"
        );
      }
    } catch (err) {
      this.onToast(err.message, "error");
    } finally {
      this.backupBusy = false;
      this._setProgress("attach", { visible: false });
      this._syncBackupButtons();
    }
  }
}
