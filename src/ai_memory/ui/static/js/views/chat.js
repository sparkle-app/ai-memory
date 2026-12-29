/**
 * U3 Chat view: sessions sidebar, clean dialogue stream, ContextStatus strip,
 * background sleep popover + native <progress>, and TurnTrace inspector drawer.
 */

import {
  cancelJob,
  getSessionMessages,
  getSleepPlan,
  getTurnTrace,
  listSessions,
  startChatTurn,
  startSleep,
} from "../api.js";

const STRICT_INT_RE = /^\d+$/;

function generateDraftSessionId() {
  const now = new Date();
  const stamp = [
    now.getFullYear(),
    String(now.getMonth() + 1).padStart(2, "0"),
    String(now.getDate()).padStart(2, "0"),
    String(now.getHours()).padStart(2, "0"),
    String(now.getMinutes()).padStart(2, "0"),
  ].join("");
  const rand = Math.random().toString(36).slice(2, 6);
  return `ui_chat_${stamp}_${rand}`;
}

function formatInt(val) {
  const num = Number(val);
  if (!Number.isFinite(num)) return "0";
  return num.toLocaleString("ru-RU");
}

function formatShortTime(isoStr) {
  if (!isoStr) return "";
  const dt = new Date(isoStr);
  if (Number.isNaN(dt.getTime())) return "";
  return dt.toLocaleTimeString("ru-RU", { hour: "2-digit", minute: "2-digit" });
}

function formatPlural(count, one, few, many) {
  const n = Math.abs(Number(count) || 0);
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return `${n} ${one}`;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return `${n} ${few}`;
  return `${n} ${many}`;
}

function formatTurnsLabel(count) {
  return formatPlural(count, "ход", "хода", "ходов");
}

function formatPhaseLabel(phase) {
  const map = {
    preflight: "Подготовка",
    P0: "Активации",
    P1: "Извлечение",
    P2: "Дедупликация",
    P3: "Сжатие",
    P4: "Сохранение",
    done: "Завершение",
  };
  return map[phase] || phase || "Сон памяти";
}

function formatTimingLabel(key) {
  const map = {
    pre_flight_recovery: "Проверка версий L1",
    l2_write_user: "Запись реплики",
    retrieval_and_projection: "Поиск и сборка памяти",
    retrieval_fts: "Поиск FTS",
    wave_propagation: "Волна графа",
    projection: "Сборка памяти",
    pending_fallback: "Подхват до сна",
    llm_and_tools: "Ответ модели",
    llm_total: "Ответ модели",
    expand_node: "Раскрытие узлов",
    l2_write_assistant: "Запись ответа",
    total: "Всего",
  };
  return map[key] || key;
}

function formatGateReason(reason) {
  const map = {
    no_candidates: "нет кандидатов в L1",
    below_tau: "ниже порога релевантности",
    no_memory_flag: "память отключена на ходе",
    zero_budget: "нулевой бюджет L1",
    empty_query: "пустой запрос",
  };
  return map[reason] || reason;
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
    parts.push(`триггеры: ${cleanTriggers.join(" · ")}`);
  }
  for (const term of cleanTerms) {
    parts.push(term);
  }
  return parts.join(" · ");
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

export class ChatView {
  constructor({ onToast, onJobStarted, onRefreshStatus, onOpenNode = null }) {
    this.onToast = onToast;
    this.onJobStarted = onJobStarted;
    this.onRefreshStatus = onRefreshStatus;
    this.onOpenNode = onOpenNode;

    this.profileInitialized = false;
    this.pendingEventsCount = 0;
    this.l0TokensUsed = 0;
    this.maxL0Tokens = 800;
    this.l0BudgetExceeded = false;

    this.sessions = [];
    this.sessionsLoaded = false;
    this.messagesDirty = false;
    this.contextDirty = false;
    this._messagesEpoch = 0;
    this._contextEpoch = 0;
    this.activeSessionId = null;
    this.draftSessionId = null;
    this.messages = [];
    this.contextStatus = null;

    this.activeJob = null;
    this.submittingTurn = false;
    this.startingSleep = false;
    this.cancellingSleep = false;
    this.openTraceEventId = null;

    this._sessionsSeq = 0;
    this._messagesSeq = 0;
    this._traceSeq = 0;
    this._planSeq = 0;

    this._bindEvents();
  }

  _bindEvents() {
    document.getElementById("chat-new-session-btn").addEventListener("click", () => {
      this._startDraftSession();
    });

    const chatForm = document.getElementById("chat-form");
    const chatInput = document.getElementById("chat-input");

    chatInput.addEventListener("input", () => {
      setFieldErr(chatInput, "chat-input-err", "");
    });

    // Strictly IME-safe Enter-to-submit per Modern Web Guidance
    chatInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        if (event.isComposing || event.keyCode === 229) {
          return;
        }
        chatForm.requestSubmit();
      }
    });

    chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      this._handleSendMessage();
    });

    const projSel = document.getElementById("chat-projection-mode");
    const noMemChk = document.getElementById("chat-no-memory");
    if (projSel) {
      projSel.addEventListener("change", () => this._syncOptionsSummary());
    }
    if (noMemChk) {
      noMemChk.addEventListener("change", () => this._syncOptionsSummary());
    }

    // Sleep popover live plan refresh on open
    const sleepPopover = document.getElementById("sleep-popover");
    sleepPopover.addEventListener("beforetoggle", (event) => {
      if (event.newState === "open") {
        this._refreshSleepPlan();
      }
    });

    const maxBatchesInput = document.getElementById("sleep-max-batches");
    maxBatchesInput.addEventListener("input", () => {
      setFieldErr(maxBatchesInput, "sleep-max-batches-err", "");
    });

    document.getElementById("sleep-start-form").addEventListener("submit", (e) => {
      e.preventDefault();
      this._handleStartSleep();
    });

    document.getElementById("sleep-cancel-btn").addEventListener("click", () => {
      this._handleCancelSleep();
    });

    document.getElementById("trace-close-btn").addEventListener("click", () => {
      this.closeTrace();
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && this.openTraceEventId !== null) {
        // Only close non-modal trace drawer if no native <dialog> is open
        const modalOpen = document.querySelector("dialog[open]");
        if (!modalOpen) {
          this.closeTrace();
        }
      }
    });
  }

  syncStatus(statusPayload) {
    if (!statusPayload) return;
    this.profileInitialized = Boolean(statusPayload.initialized);
    const counts = statusPayload.counts || {};
    const prevMaxL0 = this.maxL0Tokens;
    this.pendingEventsCount = Number(counts.pending_events || 0);
    this.l0TokensUsed = Number(statusPayload.l0_tokens_used || 0);
    this.maxL0Tokens = Number(statusPayload.max_l0_tokens || 800);
    this.l0BudgetExceeded = Boolean(statusPayload.l0_budget_exceeded);

    if (this.contextStatus) {
      this.contextStatus = {
        ...this.contextStatus,
        l0_tokens_used: this.l0TokensUsed,
        max_l0_tokens: this.maxL0Tokens,
        l0_budget_exceeded: this.l0BudgetExceeded,
      };
    }
    if (prevMaxL0 !== this.maxL0Tokens) {
      this._contextEpoch += 1;
      this.contextDirty = true;
    }

    this._renderContextStrip();
    this._syncControls();
  }

  async ensureLoaded() {
    if (!this.profileInitialized) {
      this.sessions = [];
      this.activeSessionId = null;
      this.messages = [];
      this.contextStatus = null;
      this.messagesDirty = false;
      this.contextDirty = false;
      this._renderSessionsList();
      this._renderMessages();
      this._renderContextStrip();
      this._syncControls();
      return;
    }
    if (!this.sessionsLoaded) {
      await this.refreshSessions({
        selectFirstIfNone: true,
        reloadActive: this.messagesDirty || this.contextDirty,
      });
      return;
    }
    if (
      (this.messagesDirty || this.contextDirty) &&
      this.activeSessionId &&
      this.activeSessionId !== this.draftSessionId
    ) {
      await this.loadSessionMessages(this.activeSessionId);
    }
  }

  invalidateSessions() {
    this.sessionsLoaded = false;
    this._messagesEpoch += 1;
    this.messagesDirty = true;
  }

  invalidateContext() {
    this._contextEpoch += 1;
    this.contextDirty = true;
  }

  async resetForProfileChange() {
    this._sessionsSeq += 1;
    this._messagesSeq += 1;
    this._traceSeq += 1;
    this._planSeq += 1;
    this._messagesEpoch += 1;
    this._contextEpoch += 1;
    this.sessionsLoaded = false;
    this.messagesDirty = false;
    this.contextDirty = false;
    this.sessions = [];
    this.activeSessionId = null;
    this.draftSessionId = null;
    this.messages = [];
    this.contextStatus = null;
    this.closeTrace();
    if (this.profileInitialized) {
      await this.refreshSessions({ selectFirstIfNone: true });
    } else {
      this._renderSessionsList();
      this._renderMessages();
      this._renderContextStrip();
      this._syncControls();
    }
  }

  async refreshSessions({ selectFirstIfNone = false, reloadActive = false } = {}) {
    if (!this.profileInitialized) return;
    const seq = ++this._sessionsSeq;
    try {
      const payload = await listSessions({ limit: 50 });
      if (seq !== this._sessionsSeq) return;
      this.sessionsLoaded = true;
      this.sessions = Array.isArray(payload.sessions) ? payload.sessions : [];

      if (
        this.activeSessionId &&
        this.activeSessionId === this.draftSessionId &&
        this.sessions.some((s) => s.session_id === this.draftSessionId)
      ) {
        this.draftSessionId = null;
      }

      const existsActive =
        this.activeSessionId &&
        (this.activeSessionId === this.draftSessionId ||
          this.sessions.some((s) => s.session_id === this.activeSessionId));

      if (!existsActive) {
        if (selectFirstIfNone && this.sessions.length > 0) {
          this.activeSessionId = this.sessions[0].session_id;
          this.draftSessionId = null;
          this._renderSessionsList();
          await this.loadSessionMessages(this.activeSessionId);
          return;
        }
        this._startDraftSession({ focusInput: false });
        return;
      }

      this._renderSessionsList();
      if (
        (reloadActive || this.messagesDirty || this.contextDirty) &&
        this.activeSessionId &&
        this.activeSessionId !== this.draftSessionId
      ) {
        await this.loadSessionMessages(this.activeSessionId);
      }
    } catch (err) {
      if (seq !== this._sessionsSeq) return;
      this.onToast(`Не удалось загрузить сессии: ${err.message}`, "error");
    }
  }

  _startDraftSession({ focusInput = true } = {}) {
    this.draftSessionId = generateDraftSessionId();
    this.activeSessionId = this.draftSessionId;
    this.messages = [];
    this.contextStatus = null;
    this.closeTrace();
    this._renderSessionsList();
    this._renderMessages();
    this._renderContextStrip();
    this._syncControls();
    if (focusInput && this.profileInitialized) {
      document.getElementById("chat-input").focus();
    }
  }

  async selectSession(sessionId) {
    if (!sessionId || sessionId === this.activeSessionId) return;
    this.activeSessionId = sessionId;
    if (sessionId !== this.draftSessionId) {
      this.draftSessionId = null;
    }
    this.closeTrace();
    this._renderSessionsList();
    if (sessionId === this.draftSessionId) {
      this.messages = [];
      this.contextStatus = null;
      this._renderMessages();
      this._renderContextStrip();
      return;
    }
    await this.loadSessionMessages(sessionId);
  }

  async loadSessionMessages(sessionId) {
    if (!this.profileInitialized || !sessionId) return;
    const seq = ++this._messagesSeq;
    const startMsgEpoch = this._messagesEpoch;
    const startCtxEpoch = this._contextEpoch;
    try {
      const payload = await getSessionMessages(sessionId, { limit: 200 });
      if (seq !== this._messagesSeq || this.activeSessionId !== sessionId) return;
      this.messages = Array.isArray(payload.messages) ? payload.messages : [];
      this.contextStatus = payload.context_status || null;
      if (startMsgEpoch === this._messagesEpoch) {
        this.messagesDirty = false;
      }
      if (startCtxEpoch === this._contextEpoch) {
        this.contextDirty = false;
      }
      this._renderMessages();
      this._renderContextStrip();
      this._scrollMessagesToBottom();
    } catch (err) {
      if (seq !== this._messagesSeq) return;
      this.onToast(`Не удалось загрузить историю сессии: ${err.message}`, "error");
    }
  }

  _renderSessionsList() {
    const list = document.getElementById("chat-sessions-list");
    list.replaceChildren();

    if (!this.profileInitialized) {
      const p = document.createElement("p");
      p.className = "sidebar-empty";
      p.textContent = "Инициализируйте профиль, чтобы начать диалог.";
      list.append(p);
      return;
    }

    const items = [];
    if (
      this.draftSessionId &&
      !this.sessions.some((s) => s.session_id === this.draftSessionId)
    ) {
      items.push({
        session_id: this.draftSessionId,
        title: "Новая сессия",
        turn_count: 0,
        last_event_at: null,
        isDraft: true,
      });
    }
    for (const s of this.sessions) {
      items.push(s);
    }

    if (items.length === 0) {
      const p = document.createElement("p");
      p.className = "sidebar-empty";
      p.textContent = "Пока нет сохранённых сессий.";
      list.append(p);
      return;
    }

    for (const sess of items) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "session-item";
      const isCurrent = sess.session_id === this.activeSessionId;
      btn.classList.toggle("is-active", isCurrent);
      btn.setAttribute("role", "listitem");
      if (isCurrent) btn.setAttribute("aria-current", "true");

      const titleSpan = document.createElement("span");
      titleSpan.className = "session-title";
      titleSpan.textContent = sess.title || sess.session_id;
      titleSpan.title = sess.title || sess.session_id;

      const metaSpan = document.createElement("span");
      metaSpan.className = "session-meta";
      const parts = [sess.isDraft ? "черновик" : formatTurnsLabel(sess.turn_count)];
      const tm = formatShortTime(sess.last_event_at);
      if (tm) parts.push(tm);
      metaSpan.textContent = parts.join(" · ");

      btn.append(titleSpan, metaSpan);
      btn.addEventListener("click", () => {
        this.selectSession(sess.session_id);
      });
      list.append(btn);
    }
  }

  _renderMessages() {
    const emptyEl = document.getElementById("chat-empty-state");
    const emptyTitle = document.getElementById("chat-empty-title");
    const emptyDesc = document.getElementById("chat-empty-desc");
    const listEl = document.getElementById("chat-messages-list");
    listEl.replaceChildren();

    if (!this.profileInitialized) {
      emptyEl.hidden = false;
      emptyTitle.textContent = "Профиль ещё не инициализирован";
      emptyDesc.textContent =
        "Создайте базу памяти кнопкой выше, затем отправляйте сообщения или запускайте сон.";
      return;
    }

    if (this.messages.length === 0) {
      emptyEl.hidden = false;
      emptyTitle.textContent = "Начните диалог с активной памятью";
      emptyDesc.textContent =
        "Реплики сохраняются в L2, а факты и связи переносятся в граф L1 после запуска сна памяти.";
      return;
    }

    emptyEl.hidden = true;
    for (const msg of this.messages) {
      const row = document.createElement("article");
      row.className = `msg-row ${msg.role === "user" ? "is-user" : "is-assistant"}`;

      const body = document.createElement("div");
      body.className = "msg-content";
      body.textContent = msg.content || "";
      row.append(body);

      if (msg.role === "assistant") {
        const footer = document.createElement("div");
        footer.className = "msg-footer";

        const metaLeft = document.createElement("span");
        metaLeft.className = "msg-meta";
        const metaParts = [];
        const tm = formatShortTime(msg.created_at);
        if (tm) metaParts.push(tm);
        const n12Count = Array.isArray(msg.shown_n1_n2_ids) ? msg.shown_n1_n2_ids.length : 0;
        const bCount = Array.isArray(msg.shown_beacon_ids) ? msg.shown_beacon_ids.length : 0;
        if (n12Count > 0 || bCount > 0) {
          const memParts = [];
          if (n12Count > 0) {
            memParts.push(formatPlural(n12Count, "узел", "узла", "узлов"));
          }
          if (bCount > 0) {
            memParts.push(formatPlural(bCount, "маяк", "маяка", "маяков"));
          }
          metaParts.push(`Память: ${memParts.join(", ")}`);
        }
        metaLeft.textContent = metaParts.join(" · ");

        const traceBtn = document.createElement("button");
        traceBtn.type = "button";
        traceBtn.className = "trace-trigger-btn";
        const isOpen = this.openTraceEventId === msg.event_id;
        traceBtn.setAttribute("aria-expanded", String(isOpen));
        traceBtn.classList.toggle("is-active", isOpen);
        traceBtn.textContent = "Трасса ›";
        traceBtn.addEventListener("click", () => {
          if (this.openTraceEventId === msg.event_id) {
            this.closeTrace();
          } else {
            this.openTrace(msg.event_id);
          }
        });

        footer.append(metaLeft, traceBtn);
        row.append(footer);
      }

      listEl.append(row);
    }
  }

  _scrollMessagesToBottom() {
    const scroller = document.getElementById("chat-messages-scroll");
    if (scroller) {
      scroller.scrollTop = scroller.scrollHeight;
    }
  }

  _renderContextStrip() {
    const histEl = document.getElementById("ctx-history-val");
    const l0Wrap = document.getElementById("ctx-l0-wrap");
    const l0El = document.getElementById("ctx-l0-val");
    const pendingEl = document.getElementById("ctx-pending-val");
    const overflowBanner = document.getElementById("chat-overflow-banner");
    const overflowText = document.getElementById("chat-overflow-text");

    const cs = this.contextStatus;
    if (cs) {
      histEl.textContent = `${cs.fill_percent}% (${formatInt(cs.history_tokens_used)} / ${formatInt(cs.history_token_budget)} ток.)`;
      histEl.title = `Использовано ${formatInt(cs.history_tokens_used)} из ${formatInt(cs.history_token_budget)} токенов окна истории`;
      const l0Used = cs.l0_tokens_used ?? this.l0TokensUsed;
      const l0Max = cs.max_l0_tokens ?? this.maxL0Tokens;
      l0El.textContent = `${formatInt(l0Used)} / ${formatInt(l0Max)} ток.`;
      l0El.title = `Закреплённые факты L0 (мягкий порог ${formatInt(l0Max)} токенов)`;
      l0Wrap.classList.toggle("is-warn", Boolean(cs.l0_budget_exceeded));

      pendingEl.textContent = formatInt(this.pendingEventsCount);
      pendingEl.title =
        cs.estimated_sleep_minutes > 0
          ? `Оценка длительности сна памяти: ~${cs.estimated_sleep_minutes} мин`
          : "Очередь сообщений на сон памяти";

      if (cs.is_overflow && cs.overflow_warning) {
        overflowBanner.hidden = false;
        overflowText.textContent = cs.overflow_warning;
      } else {
        overflowBanner.hidden = true;
        overflowText.textContent = "";
      }
    } else {
      histEl.textContent = "0%";
      histEl.removeAttribute("title");
      l0El.textContent = `${formatInt(this.l0TokensUsed)} / ${formatInt(this.maxL0Tokens)} ток.`;
      l0Wrap.classList.toggle("is-warn", this.l0BudgetExceeded);
      pendingEl.textContent = formatInt(this.pendingEventsCount);
      pendingEl.removeAttribute("title");
      overflowBanner.hidden = true;
      overflowText.textContent = "";
    }
  }

  _syncOptionsSummary() {
    const pill = document.getElementById("chat-options-active-pill");
    const projSel = document.getElementById("chat-projection-mode");
    const noMemChk = document.getElementById("chat-no-memory");
    if (!pill || !projSel || !noMemChk) return;
    if (noMemChk.checked) {
      pill.textContent = "Без памяти";
      pill.hidden = false;
    } else if (projSel.value) {
      pill.textContent = projSel.value;
      pill.hidden = false;
    } else {
      pill.textContent = "";
      pill.hidden = true;
    }
  }

  _syncControls() {
    const jobRunning = Boolean(this.activeJob && this.activeJob.status === "running");
    const sendBtn = document.getElementById("chat-send-btn");
    const chatInput = document.getElementById("chat-input");
    const optsBtn = document.getElementById("chat-options-btn");
    const projSel = document.getElementById("chat-projection-mode");
    const noMemChk = document.getElementById("chat-no-memory");
    const sleepMenuBtn = document.getElementById("sleep-menu-btn");
    const sleepSubmitBtn = document.getElementById("sleep-start-submit");
    const newSessBtn = document.getElementById("chat-new-session-btn");

    const disableChat = !this.profileInitialized || jobRunning || this.submittingTurn;
    sendBtn.disabled = disableChat;
    chatInput.disabled = !this.profileInitialized;
    if (optsBtn) optsBtn.disabled = disableChat;
    projSel.disabled = disableChat;
    noMemChk.disabled = disableChat;
    newSessBtn.disabled = !this.profileInitialized;
    this._syncOptionsSummary();

    sendBtn.classList.toggle("btn-primary", this.profileInitialized);
    sendBtn.classList.toggle("btn-tonal", !this.profileInitialized);

    sleepMenuBtn.disabled = !this.profileInitialized || jobRunning || this.startingSleep;
    sleepSubmitBtn.disabled = !this.profileInitialized || jobRunning || this.startingSleep;

    // Pending assistant bubble in current session
    const pendingBubble = document.getElementById("chat-pending-bubble");
    const pendingText = document.getElementById("chat-pending-text");
    const isChatRunningHere =
      jobRunning &&
      this.activeJob.kind === "chat_turn" &&
      (!this.activeJob.progress ||
        !this.activeJob.progress.session_id ||
        this.activeJob.progress.session_id === this.activeSessionId);

    if (isChatRunningHere) {
      pendingBubble.hidden = false;
      const elapsed = this.activeJob.progress && this.activeJob.progress.elapsed_sec;
      pendingText.textContent =
        typeof elapsed === "number"
          ? `Модель формирует ответ… ${elapsed.toFixed(0)} с`
          : "Модель формирует ответ…";
    } else {
      pendingBubble.hidden = true;
    }

    // Background sleep progress strip replaces chat topbar during active sleep (single bar, zero duplication)
    const chatTopbar = document.getElementById("chat-topbar");
    const sleepStrip = document.getElementById("sleep-progress-strip");
    const pendingSep = document.getElementById("ctx-pending-sep");
    const pendingWrap = document.getElementById("ctx-pending-wrap");
    const isSleepRunning = jobRunning && this.activeJob.kind === "sleep";

    if (chatTopbar) chatTopbar.hidden = isSleepRunning;
    sleepMenuBtn.hidden = isSleepRunning;
    if (pendingSep) pendingSep.hidden = isSleepRunning;
    if (pendingWrap) pendingWrap.hidden = isSleepRunning;

    if (isSleepRunning) {
      sleepStrip.hidden = false;
      const p = this.activeJob.progress || {};
      const labelEl = document.getElementById("sleep-progress-label");
      const detailEl = document.getElementById("sleep-progress-detail");
      const pctEl = document.getElementById("sleep-progress-pct");
      const bar = document.getElementById("sleep-progress-bar");
      const cancelBtn = document.getElementById("sleep-cancel-btn");

      const phaseLabel = formatPhaseLabel(p.phase);
      const batchStr =
        p.batches_total > 0 ? `батч ${p.batch_index || 1}/${p.batches_total}` : "подготовка";
      labelEl.textContent = `Сон памяти · ${batchStr} · ${phaseLabel}`;

      const detailParts = [];
      if (typeof p.events_processed === "number" && p.batches_total > 0) {
        detailParts.push(`обработано: ${formatInt(p.events_processed)}`);
      }
      if (typeof p.elapsed_sec === "number") {
        detailParts.push(`прошло: ${p.elapsed_sec.toFixed(0)} с`);
      }
      if (typeof p.eta_sec === "number" && p.eta_sec > 0) {
        detailParts.push(`осталось ~${Math.ceil(p.eta_sec)} с`);
      }
      if (this.activeJob.cancel_requested) {
        detailParts.push("остановка после текущего батча");
      }
      detailEl.textContent = detailParts.join(" · ");

      if (typeof p.percent === "number") {
        const clamped = Math.max(0, Math.min(100, Math.round(p.percent)));
        bar.value = clamped;
        pctEl.textContent = `${clamped}%`;
      } else {
        bar.removeAttribute("value");
        pctEl.textContent = "…";
      }

      cancelBtn.disabled =
        this.cancellingSleep ||
        Boolean(this.activeJob.cancel_requested) ||
        !this.activeJob.cancellable;
      cancelBtn.textContent = this.activeJob.cancel_requested
        ? "Останавливаем…"
        : "Остановить после батча";
    } else {
      sleepStrip.hidden = true;
    }
  }

  onJobUpdate(job) {
    this.activeJob = job && job.status === "running" ? job : null;
    this._syncControls();
  }

  async onJobFinished(job) {
    this.activeJob = null;
    this.cancellingSleep = false;
    this._syncControls();

    if (!job) return;

    if (job.kind === "chat_turn") {
      if (job.status === "completed" && job.result) {
        const res = job.result;
        const stayedOnSession = this.activeSessionId === res.session_id;
        if (res.session_id === this.draftSessionId) {
          this.draftSessionId = null;
        }
        await this.refreshSessions({ selectFirstIfNone: false });
        if (stayedOnSession) {
          this.contextStatus = res.context_status || this.contextStatus;
          await this.loadSessionMessages(res.session_id);
          this._renderContextStrip();
          if (res.assistant_event_id && this.openTraceEventId !== null) {
            await this.openTrace(res.assistant_event_id);
          }
        } else {
          const match = this.sessions.find((s) => s.session_id === res.session_id);
          const label = (match && match.title) || res.session_id;
          this.onToast(`Ответ модели готов в сессии «${label}»`, "ok");
        }
      } else if (job.status === "failed") {
        const errMsg =
          (job.error && job.error.message) || "Не удалось получить ответ от модели";
        this.onToast(errMsg, "error");
        const failedSid =
          (job.progress && job.progress.session_id) || this.activeSessionId;
        await this.refreshSessions({ selectFirstIfNone: false });
        if (failedSid && failedSid === this.activeSessionId) {
          const persisted = this.sessions.some((s) => s.session_id === failedSid);
          if (persisted) {
            if (this.draftSessionId === failedSid) {
              this.draftSessionId = null;
              this._renderSessionsList();
            }
            await this.loadSessionMessages(failedSid);
          } else {
            this.messages = this.messages.filter((m) => Number(m.event_id) > 0);
            this._renderMessages();
          }
        }
      }
      return;
    }

    if (job.kind === "sleep") {
      if (job.status === "completed" || job.status === "cancelled") {
        const rep = job.result || {};
        const batches = rep.batches_executed ?? 0;
        const evts = rep.total_events_processed ?? 0;
        const rem = rep.pending_remaining ?? 0;
        const batchFailed =
          Array.isArray(rep.warnings) &&
          rep.warnings.some((w) =>
            /^batch_\d+_failed_stopping_remaining_batches$/.test(String(w))
          );
        let msg;
        let toastKind = "ok";
        if (job.status === "cancelled") {
          msg = `Сон остановлен после батча (${batches} батч., обработано ${evts}, осталось ${rem})`;
          toastKind = "warn";
        } else if (batchFailed) {
          msg = `Сон остановлен из-за ошибки батча (выполнено ${batches}, обработано ${evts}, осталось ${rem})`;
          toastKind = "warn";
        } else {
          msg = `Сон завершён: батчей ${batches}, обработано ${evts}, осталось ${rem}`;
        }
        this.onToast(msg, toastKind);
        await this.refreshSessions({ selectFirstIfNone: false });
        if (this.activeSessionId && this.activeSessionId !== this.draftSessionId) {
          await this.loadSessionMessages(this.activeSessionId);
        }
      } else if (job.status === "failed") {
        const errMsg = (job.error && job.error.message) || "Сон завершился с ошибкой";
        this.onToast(errMsg, "error");
      }
    }
  }

  async _handleSendMessage() {
    if (!this.profileInitialized || this.submittingTurn) return;
    if (this.activeJob && this.activeJob.status === "running") {
      this.onToast("Дождитесь завершения текущей фоновой задачи", "warn");
      return;
    }

    const input = document.getElementById("chat-input");
    const text = input.value.trim();
    if (!text) {
      setFieldErr(input, "chat-input-err", "Введите текст сообщения");
      input.focus();
      return;
    }

    if (!this.activeSessionId) {
      this._startDraftSession({ focusInput: false });
    }
    const sessionId = this.activeSessionId;
    const projectionMode = document.getElementById("chat-projection-mode").value || null;
    const noMemory = document.getElementById("chat-no-memory").checked;

    this.submittingTurn = true;
    this._syncControls();
    try {
      const res = await startChatTurn({
        sessionId,
        message: text,
        noMemory,
        projectionMode,
      });
      input.value = "";
      setFieldErr(input, "chat-input-err", "");

      // Optimistic user turn preview while solver LLM runs in background
      this.messages = [
        ...this.messages,
        {
          event_id: -Date.now(),
          role: "user",
          content: text,
          created_at: new Date().toISOString(),
        },
      ];
      this._renderMessages();
      this._scrollMessagesToBottom();

      this.activeJob = res.job;
      this._syncControls();
      this.onJobStarted(res.job);
    } catch (err) {
      this.onToast(err.message, "error");
    } finally {
      this.submittingTurn = false;
      this._syncControls();
    }
  }

  async _refreshSleepPlan() {
    const summaryEl = document.getElementById("sleep-plan-summary");
    if (!this.profileInitialized) {
      summaryEl.textContent = "Профиль ещё не инициализирован.";
      return;
    }
    const seq = ++this._planSeq;
    summaryEl.textContent = "Оценка очереди…";
    try {
      const rawMb = document.getElementById("sleep-max-batches").value.trim();
      const parsedMb = STRICT_INT_RE.test(rawMb) ? Number(rawMb) : null;
      const maxBatches =
        parsedMb !== null && parsedMb >= 1 && parsedMb <= 500 ? parsedMb : null;
      const plan = await getSleepPlan({ maxBatches });
      if (seq !== this._planSeq) return;
      if (plan.pending_events === 0) {
        summaryEl.textContent =
          "Очередь пуста (0 событий). Можно выполнить maintenance или recompress.";
      } else {
        summaryEl.textContent =
          `Ожидает ${formatInt(plan.pending_events)} событий (~${formatInt(plan.estimated_tokens)} ток.) · ` +
          `батчей: ${plan.planned_batches}/${plan.total_batches} · ~${plan.estimated_sleep_minutes} мин`;
      }
    } catch (err) {
      if (seq !== this._planSeq) return;
      summaryEl.textContent = `Ошибка оценки: ${err.message}`;
    }
  }

  async _handleStartSleep() {
    if (!this.profileInitialized || this.startingSleep) return;
    const mbInput = document.getElementById("sleep-max-batches");
    const rawMb = mbInput.value.trim();
    let maxBatches = null;
    if (rawMb !== "") {
      if (!STRICT_INT_RE.test(rawMb) || Number(rawMb) < 1 || Number(rawMb) > 500) {
        setFieldErr(mbInput, "sleep-max-batches-err", "Целое от 1 до 500");
        mbInput.focus();
        return;
      }
      maxBatches = Number(rawMb);
    }
    setFieldErr(mbInput, "sleep-max-batches-err", "");

    const forceForgetting = document.getElementById("sleep-force-forgetting").checked;
    const recompressPreset =
      document.getElementById("sleep-recompress-preset").value || null;

    this.startingSleep = true;
    this._syncControls();
    try {
      const res = await startSleep({
        maxBatches,
        forceForgetting,
        recompressPreset,
      });
      const popover = document.getElementById("sleep-popover");
      if (popover && typeof popover.hidePopover === "function") {
        try {
          popover.hidePopover();
        } catch (_) {
          // Already closed
        }
      }
      this.activeJob = res.job;
      this._syncControls();
      this.onJobStarted(res.job);
    } catch (err) {
      this.onToast(err.message, "error");
    } finally {
      this.startingSleep = false;
      this._syncControls();
    }
  }

  async _handleCancelSleep() {
    if (!this.activeJob || this.activeJob.kind !== "sleep" || this.cancellingSleep) {
      return;
    }
    const targetJobId = this.activeJob.job_id;
    this.cancellingSleep = true;
    this._syncControls();
    try {
      const res = await cancelJob(targetJobId);
      if (
        this.activeJob &&
        this.activeJob.job_id === targetJobId &&
        this.activeJob.status === "running" &&
        res.job &&
        res.job.status === "running"
      ) {
        this.activeJob = res.job;
      }
      this.onToast("Запрошена остановка сна после завершения текущего батча", "warn");
    } catch (err) {
      this.onToast(err.message, "error");
    } finally {
      this.cancellingSleep = false;
      this._syncControls();
    }
  }

  closeTrace() {
    this.openTraceEventId = null;
    const drawer = document.getElementById("trace-drawer");
    if (drawer) drawer.hidden = true;
    this._renderMessages();
  }

  async openTrace(assistantEventId) {
    const seq = ++this._traceSeq;
    this.openTraceEventId = assistantEventId;
    const drawer = document.getElementById("trace-drawer");
    const badge = document.getElementById("trace-mode-badge");
    const body = document.getElementById("trace-body");

    drawer.hidden = false;
    badge.textContent = "загрузка…";
    body.replaceChildren();
    this._renderMessages();

    try {
      const payload = await getTurnTrace(assistantEventId);
      if (seq !== this._traceSeq || this.openTraceEventId !== assistantEventId) return;
      this._renderTraceContent(payload);
    } catch (err) {
      if (seq !== this._traceSeq) return;
      badge.textContent = "ошибка";
      const p = document.createElement("p");
      p.className = "trace-empty";
      p.textContent = err.message;
      body.replaceChildren(p);
    }
  }

  _renderTraceContent(payload) {
    const badge = document.getElementById("trace-mode-badge");
    const body = document.getElementById("trace-body");
    body.replaceChildren();

    const full = Boolean(payload.full_trace_available);
    const tr = payload.trace || {};
    const summaries = tr.node_summaries || {};

    badge.textContent = full ? "полная" : "из L2";

    const addSection = (title) => {
      const sec = document.createElement("section");
      sec.className = "trace-section";
      const h = document.createElement("h3");
      h.className = "trace-section-title";
      h.textContent = title;
      sec.append(h);
      body.append(sec);
      return sec;
    };

    const nodeDisplayLabel = (nid) => {
      const info = summaries[nid];
      if (!info) return nid;
      return `[${info.trust_tier}] ${info.title}`;
    };

    // 1. Gate & FTS Query
    const secGate = addSection("Фильтр Zero-Inject Gate");
    const kv = document.createElement("dl");
    kv.className = "trace-kv";

    const addKv = (k, v, { isNum = false } = {}) => {
      const row = document.createElement("div");
      row.className = "trace-kv-row";
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      if (isNum) dd.className = "is-num";
      dd.textContent = v;
      row.append(dt, dd);
      kv.append(row);
    };

    if (full) {
      addKv(
        "Статус",
        tr.gate_passed
          ? `Пройден (${Number(tr.gate_score || 0).toFixed(2)})`
          : `Отклонён (${Number(tr.gate_score || 0).toFixed(2)})`
      );
      if (tr.gate_reason && !(tr.gate_passed && tr.gate_reason === "passed")) {
        addKv("Причина", formatGateReason(tr.gate_reason));
      }
      secGate.append(kv);

      if (tr.fts_query) {
        const ftsDetails = document.createElement("details");
        ftsDetails.className = "trace-fts-details";
        const ftsSum = document.createElement("summary");
        ftsSum.className = "trace-fts-summary";
        ftsSum.textContent = "Запрос FTS";
        const ftsCode = document.createElement("code");
        ftsCode.className = "trace-fts-code";
        ftsCode.textContent = tr.fts_query;
        ftsDetails.append(ftsSum, ftsCode);
        secGate.append(ftsDetails);
      }
    } else {
      addKv("Источник", "Метаданные L2 (после перезапуска)");
      addKv("Счётчик хода", String(tr.event_seq ?? "—"), { isNum: true });
      secGate.append(kv);
    }

    // 2. Unified memory nodes section (merges candidates + shown N1/N2 + beacons + expanded without 3x repetition)
    const shownN12 = Array.isArray(tr.shown_n1_n2_ids) ? tr.shown_n1_n2_ids : [];
    const shownBeacons = Array.isArray(tr.shown_beacon_ids) ? tr.shown_beacon_ids : [];
    const expandedIds = Array.isArray(tr.expanded_node_ids) ? tr.expanded_node_ids : [];
    const shownN12Set = new Set(shownN12);
    const shownBeaconSet = new Set(shownBeacons);
    const expandedSet = new Set(expandedIds);

    const hits = full && Array.isArray(tr.candidate_hits) ? tr.candidate_hits : [];
    const listedIds = new Set();
    const rowsToRender = [];

    for (const h of hits.slice(0, 10)) {
      listedIds.add(h.node_id);
      const flags = [];
      if (shownN12Set.has(h.node_id)) flags.push("передан (N1/N2)");
      if (shownBeaconSet.has(h.node_id)) flags.push("маяк");
      if (expandedSet.has(h.node_id)) flags.push("раскрыт");
      rowsToRender.push({
        node_id: h.node_id,
        score: Number(h.norm_score || 0).toFixed(2),
        flags,
        sub: formatCandidateMatches(h.matched_triggers, h.matched_terms),
      });
    }

    for (const nid of [...shownN12, ...shownBeacons, ...expandedIds]) {
      if (listedIds.has(nid)) continue;
      listedIds.add(nid);
      const flags = [];
      if (shownN12Set.has(nid)) flags.push("передан (N1/N2)");
      if (shownBeaconSet.has(nid)) flags.push("маяк");
      if (expandedSet.has(nid)) flags.push("раскрыт");
      rowsToRender.push({
        node_id: nid,
        score: null,
        flags,
        sub: "",
      });
    }

    const secNodes = addSection(`Узлы памяти · ${rowsToRender.length}`);
    if (rowsToRender.length === 0) {
      const empty = document.createElement("p");
      empty.className = "trace-empty";
      empty.textContent = "Узлы L1 на этом ходе не подключались.";
      secNodes.append(empty);
    } else {
      const ul = document.createElement("ul");
      ul.className = "trace-list";
      for (const item of rowsToRender) {
        const li = document.createElement("li");
        li.className = "trace-hit-item";

        const top = document.createElement("div");
        top.className = "trace-hit-top";
        if (typeof this.onOpenNode === "function") {
          const nameBtn = document.createElement("button");
          nameBtn.type = "button";
          nameBtn.className = "trace-node-name node-link-btn";
          nameBtn.textContent = nodeDisplayLabel(item.node_id);
          nameBtn.title = `Открыть карточку узла (${item.node_id})`;
          nameBtn.addEventListener("click", () => {
            this.onOpenNode(item.node_id);
          });
          top.append(nameBtn);
        } else {
          const nameSpan = document.createElement("span");
          nameSpan.className = "trace-node-name";
          nameSpan.textContent = nodeDisplayLabel(item.node_id);
          nameSpan.title = item.node_id;
          top.append(nameSpan);
        }

        if (item.score !== null) {
          const scoreSpan = document.createElement("span");
          scoreSpan.className = "trace-score";
          scoreSpan.textContent = item.score;
          top.append(scoreSpan);
        }
        li.append(top);

        if (item.flags.length > 0) {
          const flagEl = document.createElement("div");
          flagEl.className = "trace-hit-flags";
          flagEl.textContent = item.flags.join(" · ");
          if (expandedSet.has(item.node_id)) {
            flagEl.title = "Узел раскрыт моделью через инструмент expand_node";
          }
          li.append(flagEl);
        }

        if (item.sub) {
          const sub = document.createElement("div");
          sub.className = "trace-hit-sub";
          sub.textContent = item.sub;
          li.append(sub);
        }
        ul.append(li);
      }
      secNodes.append(ul);
    }

    const summaryLine = document.createElement("div");
    summaryLine.className = "trace-summary-line";
    const summaryParts = [
      `Передано: ${shownN12.length}`,
      `Маяков: ${shownBeacons.length}`,
      `Раскрыто: ${expandedIds.length}`,
    ];
    if (full) {
      const pfCount = Array.isArray(tr.pending_fallback_event_ids)
        ? tr.pending_fallback_event_ids.length
        : 0;
      summaryParts.push(`Подхват до сна: ${pfCount}`);
    }
    for (const part of summaryParts) {
      const span = document.createElement("span");
      span.className = "trace-summary-item";
      span.textContent = part;
      summaryLine.append(span);
    }
    secNodes.append(summaryLine);

    // 3. Timings & warnings
    const timings = tr.timings_ms || {};
    const timingEntries = Object.entries(timings);
    if (timingEntries.length > 0) {
      const secTimings = addSection("Тайминги (мс)");
      const dl = document.createElement("dl");
      dl.className = "trace-kv";
      for (const [k, v] of timingEntries) {
        const row = document.createElement("div");
        row.className = "trace-kv-row";
        const dt = document.createElement("dt");
        dt.textContent = formatTimingLabel(k);
        const dd = document.createElement("dd");
        dd.className = "is-num";
        dd.textContent = Number(v).toFixed(1);
        row.append(dt, dd);
        dl.append(row);
      }
      secTimings.append(dl);
    }

    const warnings = Array.isArray(tr.warnings) ? tr.warnings : [];
    if (warnings.length > 0) {
      const secWarn = addSection("Предупреждения");
      for (const w of warnings) {
        const p = document.createElement("p");
        p.className = "verify-msg verify-msg-warn";
        p.textContent = w;
        secWarn.append(p);
      }
    }
  }
}
