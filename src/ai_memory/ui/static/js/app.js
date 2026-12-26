/**
 * Application shell for ai-memory local Web UI (Stages U1-U2: navigation, theme, status, views).
 */

import { getConfig, getStatus, initProfile } from "./api.js";
import { BackupImportView } from "./views/backup_import.js";
import { SettingsView } from "./views/settings.js";

const THEME_STORAGE_KEY = "ai-memory-color-scheme";
const THEME_LABELS = {
  system: "Системная",
  light: "Светлая",
  dark: "Тёмная",
};

const VIEW_TITLES = {
  settings: "ai-memory — Настройки",
  "backup-import": "ai-memory — Импорт и бэкапы",
};

let toastTimer = null;

function pathBasename(fullPath) {
  const parts = String(fullPath || "")
    .split(/[\\/]+/)
    .filter(Boolean);
  return parts.length ? parts[parts.length - 1] : fullPath;
}

function showToast(message, kind = "ok") {
  const toast = document.getElementById("status-toast");
  const textEl = document.getElementById("status-toast-text");
  toast.classList.remove("is-error", "is-warn");
  if (kind === "error") toast.classList.add("is-error");
  if (kind === "warn") toast.classList.add("is-warn");
  textEl.textContent = message;
  toast.hidden = false;

  if (toastTimer !== null) {
    window.clearTimeout(toastTimer);
  }
  toastTimer = window.setTimeout(() => {
    toast.hidden = true;
    toastTimer = null;
  }, 4500);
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
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) {
    meta.setAttribute("content", normalized === "system" ? "light dark" : normalized);
  }
  if (normalized === "system") {
    document.documentElement.removeAttribute("data-theme");
  } else {
    document.documentElement.setAttribute("data-theme", normalized);
  }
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
    btn.addEventListener("click", () => {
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
      pop.style.top = `${Math.min(window.innerHeight - 160, rect.bottom + 6)}px`;
      pop.style.left = `${Math.max(12, Math.min(window.innerWidth - 260, rect.right - 220))}px`;
    });
  }
}

function resolveViewFromHash() {
  const hash = String(window.location.hash || "").replace(/^#/, "").trim();
  return Object.hasOwn(VIEW_TITLES, hash) ? hash : "settings";
}

function renderHeaderStatus(statusPayload) {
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
  pill.classList.add("is-ok");
  const c = statusPayload.counts || {};
  const parts = [`Узлов: ${c.nodes_active ?? 0}`, `Ожидают сна: ${c.pending_events ?? 0}`];
  if ((c.open_conflicts ?? 0) > 0) {
    parts.push(`Конфликтов: ${c.open_conflicts}`);
  }
  textEl.textContent = parts.join(" · ");
}

async function bootstrap() {
  initThemeControls();
  initPopoverFallback();

  let settingsView = null;
  let backupImportView = null;
  let activeView = resolveViewFromHash();

  const applyView = (viewName, { updateHash = false } = {}) => {
    const next = Object.hasOwn(VIEW_TITLES, viewName) ? viewName : "settings";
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

    if (next === "backup-import" && backupImportView) {
      backupImportView.ensureVerifyLoaded();
    }
  };

  const refreshStatus = async () => {
    const statusPayload = await getStatus();
    renderHeaderStatus(statusPayload);
    backupImportView.syncStatus(statusPayload);
  };

  const reloadFileConfig = async () => {
    const [statusPayload, configPayload] = await Promise.all([
      getStatus(),
      getConfig(),
    ]);
    renderHeaderStatus(statusPayload);
    backupImportView.syncStatus(statusPayload);
    settingsView.renderFileConfig(configPayload);
  };

  const handleProfileReplaced = async () => {
    const [statusPayload, configPayload] = await Promise.all([
      getStatus(),
      getConfig(),
    ]);
    renderHeaderStatus(statusPayload);
    backupImportView.syncStatus(statusPayload);
    settingsView.renderRuntimeConfig(
      configPayload.initialized,
      configPayload.runtime_settings
    );
  };

  const refreshInitial = async () => {
    const [statusPayload, configPayload] = await Promise.all([
      getStatus(),
      getConfig(),
    ]);
    renderHeaderStatus(statusPayload);
    backupImportView.syncStatus(statusPayload);
    settingsView.renderAll(configPayload);
    if (activeView === "backup-import") {
      await backupImportView.ensureVerifyLoaded();
    }
  };

  const handleInitProfile = async () => {
    const btnTop = document.getElementById("init-profile-btn");
    btnTop.disabled = true;
    try {
      await initProfile();
      showToast("Профиль инициализирован", "ok");
      // Preserve unsaved edits in LLM/TOML drafts while updating status, runtime & verify state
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

  settingsView = new SettingsView({
    onToast: showToast,
    onRefreshStatus: refreshStatus,
    onReloadFileConfig: reloadFileConfig,
  });

  backupImportView = new BackupImportView({
    onToast: showToast,
    onRefreshStatus: refreshStatus,
    onProfileReplaced: handleProfileReplaced,
  });

  for (const tab of document.querySelectorAll(".nav-tab[data-view]")) {
    tab.addEventListener("click", () => {
      const target = tab.getAttribute("data-view") || "settings";
      applyView(target, { updateHash: true });
    });
  }

  window.addEventListener("hashchange", () => {
    applyView(resolveViewFromHash(), { updateHash: false });
  });

  document.getElementById("init-profile-btn").addEventListener("click", handleInitProfile);

  applyView(activeView, { updateHash: false });

  try {
    await refreshInitial();
  } catch (err) {
    showToast(`Не удалось загрузить состояние: ${err.message}`, "error");
  }
}

bootstrap();
