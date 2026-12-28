/**
 * Application shell for ai-memory local Web UI (Stages U1-U4: navigation, theme, status, job polling, NodeDrawer).
 */

import {
  getActiveJobs,
  getConfig,
  getEvalCheckpointNodeDetail,
  getJob,
  getStatus,
  initProfile,
} from "./api.js";
import { initHelpPopovers } from "./components/help_popover.js";
import { NodeDrawer } from "./components/node_drawer.js";
import { BackupImportView } from "./views/backup_import.js";
import { ChatView } from "./views/chat.js";
import { EvalView } from "./views/eval.js";
import { ReviewView } from "./views/review.js";
import { SettingsView } from "./views/settings.js";

const THEME_STORAGE_KEY = "ai-memory-color-scheme";
const THEME_LABELS = {
  system: "Системная",
  light: "Светлая",
  dark: "Тёмная",
};

const VIEW_TITLES = {
  chat: "ai-memory — Чат",
  review: "ai-memory — Ревизия памяти",
  "backup-import": "ai-memory — Импорт и бэкапы",
  eval: "ai-memory — Бенчмарк памяти",
  settings: "ai-memory — Настройки",
};

const POLL_INTERVAL_MS = 1000;

let toastTimer = null;
let toastCopyTimer = null;
let toastCurrentMessage = "";
let toastControlsBound = false;
const openModalStack = [];

function getTopOpenModalDialog() {
  for (let i = openModalStack.length - 1; i >= 0; i -= 1) {
    const dlg = openModalStack[i];
    if (dlg && dlg.isConnected && dlg.open && dlg.matches(":modal")) {
      return dlg;
    }
    openModalStack.splice(i, 1);
  }
  const openDialogs = Array.from(document.querySelectorAll("dialog[open]")).filter((d) =>
    d.matches(":modal")
  );
  return openDialogs.length ? openDialogs[openDialogs.length - 1] : null;
}

function isToastVisible(toast) {
  if (!toast) return false;
  try {
    if (toast.matches(":popover-open")) return true;
  } catch (_) {
    // Fallback below
  }
  return toast.classList.contains("is-fallback-open");
}

function openToastElement(toast) {
  if (typeof toast.showPopover === "function") {
    try {
      toast.hidePopover();
    } catch (_) {
      // Not open yet
    }
    try {
      toast.showPopover();
    } catch (_) {
      toast.classList.add("is-fallback-open");
    }
  } else {
    toast.classList.add("is-fallback-open");
  }
}

function syncToastHost({ reopenIfVisible = false } = {}) {
  const toast = document.getElementById("status-toast");
  if (!toast) return;
  const host = getTopOpenModalDialog() || document.body;
  if (toast.parentElement === host) return;
  const wasVisible = isToastVisible(toast);
  if (wasVisible) {
    hideToast();
  }
  host.append(toast);
  if (reopenIfVisible && wasVisible) {
    openToastElement(toast);
  }
}

async function copyTextToClipboard(text) {
  const value = String(text || "");
  if (!value) return false;
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    try {
      await navigator.clipboard.writeText(value);
      return true;
    } catch (_) {
      // Fallback below
    }
  }
  try {
    const host = getTopOpenModalDialog() || document.body;
    const ta = document.createElement("textarea");
    ta.value = value;
    ta.setAttribute("readonly", "");
    ta.className = "sr-only";
    host.append(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return Boolean(ok);
  } catch (_) {
    return false;
  }
}

function bindToastControls() {
  if (toastControlsBound) return;
  toastControlsBound = true;
  const toastEl = document.getElementById("status-toast");
  const okBtn = document.getElementById("status-toast-ok");
  const copyBtn = document.getElementById("status-toast-copy");
  if (toastEl) {
    toastEl.addEventListener("pointerdown", (e) => e.stopPropagation());
    toastEl.addEventListener("pointerup", (e) => e.stopPropagation());
  }
  if (okBtn) {
    okBtn.addEventListener("click", () => {
      if (toastTimer !== null) {
        window.clearTimeout(toastTimer);
        toastTimer = null;
      }
      hideToast();
    });
  }
  if (copyBtn) {
    copyBtn.addEventListener("click", async () => {
      const ok = await copyTextToClipboard(toastCurrentMessage);
      copyBtn.textContent = ok ? "Скопировано" : "Не удалось";
      if (toastCopyTimer !== null) {
        window.clearTimeout(toastCopyTimer);
      }
      toastCopyTimer = window.setTimeout(() => {
        copyBtn.textContent = "Копировать";
        toastCopyTimer = null;
      }, 1500);
    });
  }

  // Keep #status-toast inside the topmost open modal <dialog> so showModal() never makes it inert
  const onDialogAttrChange = (dlg) => {
    const idx = openModalStack.indexOf(dlg);
    if (dlg.open && dlg.matches(":modal")) {
      if (idx >= 0) openModalStack.splice(idx, 1);
      openModalStack.push(dlg);
    } else if (idx >= 0) {
      openModalStack.splice(idx, 1);
    }
    syncToastHost({ reopenIfVisible: true });
  };

  if (typeof MutationObserver === "function") {
    const obs = new MutationObserver((records) => {
      for (const rec of records) {
        if (rec.target instanceof HTMLDialogElement) {
          onDialogAttrChange(rec.target);
        }
      }
    });
    for (const dlg of document.querySelectorAll("dialog")) {
      obs.observe(dlg, { attributes: true, attributeFilter: ["open"] });
      dlg.addEventListener("close", () => onDialogAttrChange(dlg));
    }
  }
}

function pathBasename(fullPath) {
  const parts = String(fullPath || "")
    .split(/[\\/]+/)
    .filter(Boolean);
  return parts.length ? parts[parts.length - 1] : fullPath;
}

function hideToast() {
  const toast = document.getElementById("status-toast");
  if (!toast) return;
  if (toastCopyTimer !== null) {
    window.clearTimeout(toastCopyTimer);
    toastCopyTimer = null;
  }
  const copyBtn = document.getElementById("status-toast-copy");
  if (copyBtn) copyBtn.textContent = "Копировать";
  toast.classList.remove("is-fallback-open");
  if (typeof toast.hidePopover === "function") {
    try {
      toast.hidePopover();
    } catch (_) {
      // Already closed
    }
  }
}

function showToast(message, kind = "ok") {
  bindToastControls();
  const toast = document.getElementById("status-toast");
  const textEl = document.getElementById("status-toast-text");
  const actionsEl = document.getElementById("status-toast-actions");
  const copyBtn = document.getElementById("status-toast-copy");
  toastCurrentMessage = String(message || "");

  if (toastCopyTimer !== null) {
    window.clearTimeout(toastCopyTimer);
    toastCopyTimer = null;
  }

  toast.classList.remove("is-error", "is-warn");
  if (kind === "error") toast.classList.add("is-error");
  if (kind === "warn") toast.classList.add("is-warn");
  toast.setAttribute("role", kind === "error" ? "alert" : "status");
  toast.setAttribute("aria-live", kind === "error" ? "assertive" : "polite");
  textEl.textContent = toastCurrentMessage;

  if (actionsEl) {
    const showActions = kind === "error" || kind === "warn";
    actionsEl.hidden = !showActions;
  }
  if (copyBtn) {
    copyBtn.hidden = kind !== "error";
    copyBtn.textContent = "Копировать";
  }

  syncToastHost({ reopenIfVisible: false });
  openToastElement(toast);

  if (toastTimer !== null) {
    window.clearTimeout(toastTimer);
    toastTimer = null;
  }
  // Errors remain on screen until the user explicitly dismisses them ("ОК")
  if (kind !== "error") {
    const delayMs = kind === "warn" ? 9000 : 4500;
    toastTimer = window.setTimeout(() => {
      hideToast();
      toastTimer = null;
    }, delayMs);
  }
}

function readStoredTheme() {
  try {
    const val = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (val === "light" || val === "dark") return val;
  } catch (_) {
    // Ignore storage block
  }
  return "system";
}

function applyThemeChoice(choice, { persist = true } = {}) {
  const normalized = choice === "light" || choice === "dark" ? choice : "system";
  document.documentElement.classList.add("is-theme-switching");
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) {
    meta.setAttribute("content", normalized === "system" ? "light dark" : normalized);
  }
  if (normalized === "system") {
    document.documentElement.removeAttribute("data-theme");
  } else {
    document.documentElement.setAttribute("data-theme", normalized);
  }
  window.requestAnimationFrame(() => {
    window.requestAnimationFrame(() => {
      document.documentElement.classList.remove("is-theme-switching");
    });
  });
  if (persist) {
    try {
      if (normalized === "system") {
        window.localStorage.removeItem(THEME_STORAGE_KEY);
      } else {
        window.localStorage.setItem(THEME_STORAGE_KEY, normalized);
      }
    } catch (_) {
      // Ignore storage block
    }
  }
  const labelEl = document.getElementById("theme-current-label");
  if (labelEl) {
    labelEl.textContent = THEME_LABELS[normalized];
  }
  for (const btn of document.querySelectorAll("[data-theme-choice]")) {
    const active = btn.getAttribute("data-theme-choice") === normalized;
    btn.setAttribute("aria-pressed", String(active));
  }
}

function initThemeControls() {
  applyThemeChoice(readStoredTheme(), { persist: false });

  for (const btn of document.querySelectorAll("[data-theme-choice]")) {
    btn.addEventListener("click", (event) => {
      const choice = btn.getAttribute("data-theme-choice") || "system";
      applyThemeChoice(choice, { persist: true });
      const popover = document.getElementById("theme-popover");
      if (popover && typeof popover.hidePopover === "function") {
        try {
          popover.hidePopover();
        } catch (_) {
          // Already closed
        }
      }
      if (event.detail > 0) {
        const trigger = document.getElementById("theme-menu-btn");
        if (trigger) trigger.blur();
      }
    });
  }

  window.addEventListener("storage", (e) => {
    if (e.key === THEME_STORAGE_KEY) {
      applyThemeChoice(readStoredTheme(), { persist: false });
    }
  });
}

function initPopoverFallback() {
  if (CSS.supports("position-area: block-end")) return;
  for (const pop of document.querySelectorAll("[popover]")) {
    pop.addEventListener("beforetoggle", (event) => {
      if (event.newState !== "open") return;
      const trigger = document.querySelector(`[popovertarget="${pop.id}"]`);
      if (!trigger) return;
      const rect = trigger.getBoundingClientRect();
      pop.style.position = "fixed";
      pop.style.margin = "0";
      pop.style.top = `${Math.min(window.innerHeight - 240, rect.bottom + 6)}px`;
      pop.style.left = `${Math.max(12, Math.min(window.innerWidth - 320, rect.right - 280))}px`;
    });
  }
}

function resolveViewFromHash() {
  const hash = String(window.location.hash || "").replace(/^#/, "").trim();
  return Object.hasOwn(VIEW_TITLES, hash) ? hash : "chat";
}

function renderHeaderStatus(statusPayload, activeView = "chat") {
  if (!statusPayload) return;
  const pill = document.getElementById("header-profile-status");
  const textEl = document.getElementById("header-profile-text");
  const initBanner = document.getElementById("init-banner");
  const initDesc = document.getElementById("init-banner-desc");

  pill.classList.remove("is-ok", "is-warn");

  if (!statusPayload.initialized) {
    pill.classList.add("is-warn");
    textEl.textContent = "Не инициализирован";
    initBanner.hidden = false;
    const folder = pathBasename(statusPayload.data_dir);
    initDesc.textContent = `В папке «${folder}» нет memory.db. Создайте базу и локальный Git-репозиторий снимков.`;
    initDesc.title = statusPayload.data_dir;
    return;
  }

  initBanner.hidden = true;
  const c = statusPayload.counts || {};
  const openConfs = Number(c.open_conflicts ?? 0);
  if (openConfs > 0) {
    pill.classList.add("is-warn");
    pill.title = `Открытых конфликтов: ${openConfs}`;
  } else {
    pill.classList.add("is-ok");
    pill.title = "";
  }
  const parts = [`Узлов: ${c.nodes_active ?? 0}`];
  // Pending sleep queue is already shown on Chat, and Eval keeps header compact at 1280px.
  if (activeView !== "chat" && activeView !== "eval") {
    parts.push(`Ожидают сна: ${c.pending_events ?? 0}`);
  }
  textEl.textContent = parts.join(" · ");
}

function isEvalJobKind(kind) {
  return kind === "eval_run" || kind === "eval_build_checkpoints";
}

function renderHeaderJobBadge(job, activeView = "chat") {
  const btn = document.getElementById("header-job-pill");
  const textEl = document.getElementById("header-job-text");
  if (!job || job.status !== "running") {
    btn.hidden = true;
    return;
  }
  const evalJob = isEvalJobKind(job.kind);
  // Hide header pill when the user is already viewing the tab with inline progress.
  if ((evalJob && activeView === "eval") || (!evalJob && activeView === "chat")) {
    btn.hidden = true;
    return;
  }
  btn.hidden = false;
  const p = job.progress || {};
  if (job.kind === "sleep") {
    const pct = typeof p.percent === "number" ? ` · ${Math.round(p.percent)}%` : "";
    const batch = p.batches_total > 0 ? ` ${p.batch_index || 1}/${p.batches_total}` : "";
    textEl.textContent = `Сон${batch}${pct}`;
  } else if (job.kind === "chat_turn") {
    const sec = typeof p.elapsed_sec === "number" ? ` · ${p.elapsed_sec.toFixed(0)} с` : "";
    textEl.textContent = `Ответ модели${sec}`;
  } else if (job.kind === "eval_run") {
    const pct = typeof p.percent === "number" ? ` · ${Math.round(p.percent)}%` : "";
    textEl.textContent = `Бенчмарк${pct}`;
  } else if (job.kind === "eval_build_checkpoints") {
    const pct = typeof p.percent === "number" ? ` · ${Math.round(p.percent)}%` : "";
    textEl.textContent = `Чекпоинты${pct}`;
  } else {
    textEl.textContent = `Выполняется: ${job.kind}`;
  }
}

async function bootstrap() {
  initThemeControls();
  initPopoverFallback();
  initHelpPopovers();

  let settingsView = null;
  let backupImportView = null;
  let chatView = null;
  let reviewView = null;
  let evalView = null;
  let nodeDrawer = null;
  let activeView = resolveViewFromHash();
  let lastStatusPayload = null;
  let lastActiveJob = null;

  let polledJobId = null;
  let pollTimer = null;
  let pollToken = 0;

  const stopPolling = () => {
    pollToken += 1;
    polledJobId = null;
    lastActiveJob = null;
    if (pollTimer !== null) {
      window.clearTimeout(pollTimer);
      pollTimer = null;
    }
    renderHeaderJobBadge(null, activeView);
  };

  const applyView = (viewName, { updateHash = false } = {}) => {
    const next = Object.hasOwn(VIEW_TITLES, viewName) ? viewName : "chat";
    activeView = next;
    document.title = VIEW_TITLES[next];

    for (const tab of document.querySelectorAll(".nav-tab[data-view]")) {
      const isMatch = tab.getAttribute("data-view") === next;
      tab.classList.toggle("is-active", isMatch);
      if (isMatch) {
        tab.setAttribute("aria-current", "page");
      } else {
        tab.removeAttribute("aria-current");
      }
    }

    for (const sec of document.querySelectorAll(".view-section")) {
      sec.hidden = sec.id !== `view-${next}`;
    }

    if (updateHash && window.location.hash !== `#${next}`) {
      window.history.replaceState(null, "", `#${next}`);
    }

    renderHeaderStatus(lastStatusPayload, activeView);
    renderHeaderJobBadge(lastActiveJob, activeView);

    if (next === "backup-import" && backupImportView) {
      backupImportView.ensureVerifyLoaded();
    } else if (next === "chat" && chatView) {
      chatView.ensureLoaded();
    } else if (next === "review" && reviewView) {
      reviewView.ensureLoaded();
    } else if (next === "eval" && evalView) {
      evalView.ensureLoaded();
    }
  };

  const syncAllViewsStatus = (statusPayload) => {
    lastStatusPayload = statusPayload;
    renderHeaderStatus(statusPayload, activeView);
    backupImportView.syncStatus(statusPayload);
    chatView.syncStatus(statusPayload);
    reviewView.syncStatus(statusPayload);
    evalView.syncStatus(statusPayload);
  };

  const refreshStatus = async () => {
    const statusPayload = await getStatus();
    syncAllViewsStatus(statusPayload);
  };

  const startPollingJob = (job) => {
    if (!job || job.status !== "running") {
      stopPolling();
      return;
    }
    if (polledJobId === job.job_id) {
      lastActiveJob = job;
      renderHeaderJobBadge(job, activeView);
      chatView.onJobUpdate(job);
      evalView.onJobUpdate(job);
      return;
    }
    stopPolling();
    polledJobId = job.job_id;
    lastActiveJob = job;
    const myToken = ++pollToken;

    renderHeaderJobBadge(job, activeView);
    chatView.onJobUpdate(job);
    evalView.onJobUpdate(job);

    const tick = async () => {
      if (myToken !== pollToken || !polledJobId) return;
      let curJob = null;
      try {
        const res = await getJob(polledJobId);
        if (myToken !== pollToken) return;
        curJob = res.job;
      } catch (err) {
        if (myToken !== pollToken) return;
        if (err && err.status === 404) {
          stopPolling();
          showToast(
            "Фоновая задача не найдена на сервере (возможно, сервер был перезапущен)",
            "warn"
          );
          try {
            await chatView.onJobFinished(null);
            await evalView.onJobFinished(null);
          } catch (_) {
            // Keep UI unlocked
          }
          try {
            await refreshStatus();
          } catch (_) {
            // Best-effort status sync
          }
          return;
        }
        // Brief backoff on transient network/5xx poll hiccup
        pollTimer = window.setTimeout(tick, POLL_INTERVAL_MS * 2);
        return;
      }

      if (curJob && curJob.status === "running") {
        lastActiveJob = curJob;
        renderHeaderJobBadge(curJob, activeView);
        chatView.onJobUpdate(curJob);
        evalView.onJobUpdate(curJob);
        pollTimer = window.setTimeout(tick, POLL_INTERVAL_MS);
        return;
      }

      stopPolling();
      const finishedEvalJob = curJob && isEvalJobKind(curJob.kind);
      try {
        await chatView.onJobFinished(curJob);
      } catch (finishErr) {
        showToast(`Ошибка обновления чата: ${finishErr.message}`, "warn");
      }
      try {
        await evalView.onJobFinished(curJob);
      } catch (evalErr) {
        showToast(`Ошибка обновления бенчмарка: ${evalErr.message}`, "warn");
      }
      if (!finishedEvalJob) {
        try {
          await refreshStatus();
        } catch (statusErr) {
          showToast(
            `Задача завершена, но не удалось обновить статус: ${statusErr.message}`,
            "warn"
          );
        }
      }
      if (curJob && curJob.kind === "sleep") {
        reviewView.invalidateAll();
        if (activeView === "review") {
          try {
            await reviewView.ensureLoaded();
          } catch (_) {
            // Best-effort review refresh
          }
        }
        if (backupImportView.verifyLoaded) {
          try {
            await backupImportView.refreshVerify({ notify: false });
          } catch (_) {
            // Best-effort verify sync
          }
        }
      }
    };

    pollTimer = window.setTimeout(tick, POLL_INTERVAL_MS);
  };

  const reloadFileConfig = async () => {
    const [statusPayload, configPayload] = await Promise.all([
      getStatus(),
      getConfig(),
    ]);
    chatView.invalidateContext();
    syncAllViewsStatus(statusPayload);
    settingsView.renderFileConfig(configPayload);
    evalView.syncConfig(configPayload);
  };

  const handleProfileReplaced = async () => {
    nodeDrawer.close();
    const [statusPayload, configPayload] = await Promise.all([
      getStatus(),
      getConfig(),
    ]);
    syncAllViewsStatus(statusPayload);
    settingsView.renderRuntimeConfig(
      configPayload.initialized,
      configPayload.runtime_settings
    );
    evalView.syncConfig(configPayload);
    reviewView.resetForProfileChange();
    if (activeView === "review") {
      await reviewView.ensureLoaded();
    }
    await chatView.resetForProfileChange();
  };

  const refreshInitial = async () => {
    const [statusPayload, configPayload, jobsPayload] = await Promise.all([
      getStatus(),
      getConfig(),
      getActiveJobs(),
    ]);
    syncAllViewsStatus(statusPayload);
    settingsView.renderAll(configPayload);
    evalView.syncConfig(configPayload);

    if (jobsPayload && jobsPayload.active_job && jobsPayload.active_job.status === "running") {
      startPollingJob(jobsPayload.active_job);
    } else {
      lastActiveJob = null;
      renderHeaderJobBadge(null, activeView);
    }
    if (jobsPayload && Array.isArray(jobsPayload.recent_jobs)) {
      evalView.syncRecentJobs(jobsPayload.recent_jobs);
    }

    if (activeView === "backup-import") {
      await backupImportView.ensureVerifyLoaded();
    } else if (activeView === "chat") {
      await chatView.ensureLoaded();
    } else if (activeView === "review") {
      await reviewView.ensureLoaded();
    } else if (activeView === "eval") {
      await evalView.ensureLoaded();
    }
  };

  const handleInitProfile = async () => {
    const btnTop = document.getElementById("init-profile-btn");
    btnTop.disabled = true;
    try {
      await initProfile();
      showToast("Профиль инициализирован", "ok");
      backupImportView.invalidatePreview();
      await handleProfileReplaced();
      if (activeView === "backup-import" || backupImportView.verifyLoaded) {
        await backupImportView.refreshVerify({ notify: false });
      }
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btnTop.disabled = false;
    }
  };

  nodeDrawer = new NodeDrawer({
    onToast: showToast,
    onNodeMutated: async () => {
      reviewView.invalidateAll();
      chatView.invalidateContext();
      await refreshStatus();
      if (activeView === "review") {
        await reviewView.ensureLoaded();
      }
    },
  });

  const openNodeInspector = (nodeId) => {
    nodeDrawer.open(nodeId, null);
  };

  const openCheckpointNodeInspector = ({ suiteId, fingerprint, caseId, nodeId }) => {
    nodeDrawer.open(nodeId, {
      readOnly: true,
      sourceLabel: `Чекпоинт ${String(fingerprint).slice(0, 8)} · ${caseId}`,
      loader: (targetNodeId) =>
        getEvalCheckpointNodeDetail(suiteId, fingerprint, caseId, targetNodeId),
    });
  };

  settingsView = new SettingsView({
    onToast: showToast,
    onRefreshStatus: refreshStatus,
    onReloadFileConfig: reloadFileConfig,
    onRuntimeSettingsChanged: () => {
      chatView.invalidateContext();
      reviewView.invalidateAll();
      getConfig()
        .then((cfgPayload) => evalView.syncConfig(cfgPayload))
        .catch(() => {
          // Best-effort sync
        });
    },
  });

  backupImportView = new BackupImportView({
    onToast: showToast,
    onRefreshStatus: refreshStatus,
    onProfileReplaced: handleProfileReplaced,
    onJobStarted: startPollingJob,
    onSessionsMutated: () => {
      chatView.invalidateSessions();
    },
  });

  chatView = new ChatView({
    onToast: showToast,
    onJobStarted: startPollingJob,
    onRefreshStatus: refreshStatus,
    onOpenNode: openNodeInspector,
  });

  reviewView = new ReviewView({
    onToast: showToast,
    onRefreshStatus: refreshStatus,
    onOpenNode: openNodeInspector,
    onMemoryMutated: () => {
      chatView.invalidateContext();
    },
  });

  evalView = new EvalView({
    onToast: showToast,
    onJobStarted: startPollingJob,
    onOpenCheckpointNode: openCheckpointNodeInspector,
  });

  for (const tab of document.querySelectorAll(".nav-tab[data-view]")) {
    tab.addEventListener("click", () => {
      const target = tab.getAttribute("data-view") || "chat";
      applyView(target, { updateHash: true });
    });
  }

  document.getElementById("header-job-pill").addEventListener("click", () => {
    const targetView =
      lastActiveJob && isEvalJobKind(lastActiveJob.kind) ? "eval" : "chat";
    applyView(targetView, { updateHash: true });
  });

  window.addEventListener("hashchange", () => {
    applyView(resolveViewFromHash(), { updateHash: false });
  });

  document.getElementById("init-profile-btn").addEventListener("click", handleInitProfile);

  applyView(activeView, { updateHash: false });
  bindToastControls();

  try {
    await refreshInitial();
  } catch (err) {
    showToast(`Не удалось загрузить состояние: ${err.message}`, "error");
  }
}

bootstrap();
