/**
 * Universal Node Inspector drawer (<dialog closedby="any"> with light-dismiss fallback).
 * Opens on click of any node_id from TurnTrace, L0, Nodes registry, Conflicts, or Diff.
 */

import {
  getNodeDetail,
  pinNodeL0,
  restoreNode,
  setNodeProtected,
  unpinNodeL0,
} from "../api.js";
import { confirmAction } from "./dialogs.js";

const TIER_LABELS = {
  U: "Пользователь",
  T: "Инструмент",
  A: "Гипотеза",
};

const TIER_TITLES = {
  U: "Ранг доверия U — подтверждено пользователем",
  T: "Ранг доверия T — проверенный источник или инструмент",
  A: "Ранг доверия A — вывод ассистента",
};

const REL_TYPE_LABELS = {
  depends_on: "зависит от",
  part_of: "часть",
  caused_by: "причина",
  supersedes: "замещает",
  contradicts: "противоречит",
  rejected_alternative: "альтернатива",
  relates_to: "связан с",
};

const NODE_TYPE_LABELS = {
  entity: "Сущность",
  fact: "Факт",
  decision: "Решение",
  preference: "Предпочтение",
  rejected_option: "Отклонённый вариант",
  procedure: "Процедура",
};

const STATUS_LABELS = {
  active: "активен",
  archived: "в архиве",
  merged: "слит",
  reconsidered: "пересмотрен",
};

const L0_LABELS = {
  none: "обычный",
  candidate: "кандидат L0",
  pinned: "закреплён в L0",
  dismissed: "L0 отклонён",
};

const ACT_KIND_LABELS = {
  expand_node: "Раскрыт моделью (expand_node)",
  used_in_answer: "Использован в ответе",
  sleep_created: "Создан при консолидации (сон)",
  user_pinned: "Закреплён пользователем",
  manual_restore: "Восстановлен вручную",
};

const EVENT_ROLE_LABELS = {
  user: "пользователь",
  assistant: "ассистент",
  tool: "инструмент",
  system: "система",
};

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

export class NodeDrawer {
  constructor({ onToast, onNodeMutated }) {
    this.onToast = onToast;
    this.onNodeMutated = onNodeMutated;

    this.dialog = document.getElementById("node-drawer-dialog");
    this.titleEl = document.getElementById("node-drawer-title");
    this.metaEl = document.getElementById("node-drawer-meta");
    this.actionsEl = document.getElementById("node-drawer-actions");
    this.bodyEl = document.getElementById("node-drawer-body");
    this.closeBtn = document.getElementById("node-drawer-close");

    this.currentNodeId = null;
    this._sessionOpts = null;
    this._loadSeq = 0;
    this._busy = false;

    this._bindEvents();
  }

  _bindEvents() {
    this.closeBtn.addEventListener("click", () => {
      this.close();
    });

    this.dialog.addEventListener("close", () => {
      this.currentNodeId = null;
      this._sessionOpts = null;
      this.actionsEl.hidden = false;
    });

    // Mandatory light-dismiss fallback for browsers without <dialog closedby="any">
    // Uses pointerdown + pointerup coordinate check (Modern Web Guidance) and stops
    // propagation so stacked underlying dialogs remain open.
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (event) => {
        const rect = this.dialog.getBoundingClientRect();
        return (
          event.clientX < rect.left ||
          event.clientX > rect.right ||
          event.clientY < rect.top ||
          event.clientY > rect.bottom
        );
      };
      let pressedOutside = false;
      this.dialog.addEventListener("pointerdown", (event) => {
        pressedOutside = outside(event);
      });
      this.dialog.addEventListener("pointerup", (event) => {
        if (pressedOutside && outside(event)) {
          event.stopPropagation();
          this.dialog.close();
        }
        pressedOutside = false;
      });
    }
  }

  close() {
    if (this.dialog.open) {
      this.dialog.close();
    }
  }

  async open(nodeId, opts = undefined) {
    if (!nodeId) return;
    if (opts !== undefined) {
      this._sessionOpts = opts
        ? {
            readOnly: Boolean(opts.readOnly),
            loader: typeof opts.loader === "function" ? opts.loader : null,
            sourceLabel: opts.sourceLabel ? String(opts.sourceLabel) : null,
          }
        : null;
    } else if (!this.dialog.open) {
      this._sessionOpts = null;
    }

    const sessionOpts = this._sessionOpts;
    const isReadOnly = Boolean(sessionOpts && sessionOpts.readOnly);
    const loader =
      sessionOpts && typeof sessionOpts.loader === "function"
        ? sessionOpts.loader
        : null;

    const seq = ++this._loadSeq;
    this.currentNodeId = nodeId;

    this.titleEl.textContent = "Загрузка узла…";
    this.metaEl.textContent = sessionOpts && sessionOpts.sourceLabel
      ? `${nodeId} · ${sessionOpts.sourceLabel}`
      : nodeId;
    this.actionsEl.replaceChildren();
    this.actionsEl.hidden = isReadOnly;
    const loading = document.createElement("p");
    loading.className = "drawer-empty";
    loading.textContent = isReadOnly
      ? "Чтение карточки узла из чекпоинта (только чтение)…"
      : "Чтение карточки узла из memory.db…";
    this.bodyEl.replaceChildren(loading);

    if (!this.dialog.open) {
      this.dialog.showModal();
      this.titleEl.focus({ preventScroll: true });
    }

    try {
      const data = loader ? await loader(nodeId) : await getNodeDetail(nodeId);
      if (seq !== this._loadSeq || !this.dialog.open) return;
      this._renderDetail(data, isReadOnly);
    } catch (err) {
      if (seq !== this._loadSeq || !this.dialog.open) return;
      this.titleEl.textContent = "Узел недоступен";
      this.metaEl.textContent = nodeId;
      const errEl = document.createElement("p");
      errEl.className = "verify-msg verify-msg-error";
      errEl.textContent = err.message;
      this.bodyEl.replaceChildren(errEl);
    }
  }

  async _runMutation(fn, successMsg) {
    if (this._sessionOpts && this._sessionOpts.readOnly) return;
    if (this._busy || !this.currentNodeId) return;
    this._busy = true;
    const nid = this.currentNodeId;
    for (const btn of this.actionsEl.querySelectorAll("button")) {
      btn.disabled = true;
    }
    try {
      const res = await fn(nid);
      if (res && Array.isArray(res.warnings) && res.warnings.length > 0) {
        this.onToast(res.warnings[0], "warn");
      } else {
        this.onToast(successMsg, "ok");
      }
      await this.onNodeMutated();
      if (this.dialog.open && this.currentNodeId === nid) {
        await this.open(nid);
      }
    } catch (err) {
      this.onToast(err.message, "error");
    } finally {
      this._busy = false;
      for (const btn of this.actionsEl.querySelectorAll("button")) {
        btn.disabled = false;
      }
    }
  }

  _renderDetail(data, readOnlyMode = false) {
    const n = data.node;
    const neighbors = data.neighbor_nodes || {};
    const isReadOnly = Boolean(readOnlyMode || data.read_only || (this._sessionOpts && this._sessionOpts.readOnly));
    this.titleEl.textContent = n.title || n.node_id;

    const metaParts = [
      TIER_LABELS[n.trust_tier] || n.trust_tier,
      NODE_TYPE_LABELS[n.node_type] || n.node_type,
      STATUS_LABELS[n.status] || n.status,
    ];
    if (n.l0_status && n.l0_status !== "none") {
      metaParts.push(L0_LABELS[n.l0_status] || n.l0_status);
    }
    if (n.is_eviction_protected) {
      metaParts.push("защищён от вытеснения");
    }
    if (isReadOnly) {
      metaParts.push("только для чтения");
    }
    this.metaEl.textContent = metaParts.join(" · ");
    const sourceInfo =
      this._sessionOpts && this._sessionOpts.sourceLabel
        ? ` · ${this._sessionOpts.sourceLabel}`
        : "";
    this.metaEl.title = `${n.node_id} · ${TIER_TITLES[n.trust_tier] || n.trust_tier}${sourceInfo}`;

    // Contextual action bar (hidden completely in readOnly mode)
    this.actionsEl.replaceChildren();
    this.actionsEl.hidden = isReadOnly;
    if (!isReadOnly && n.status === "active") {
      if (n.l0_status === "pinned") {
        const unpinBtn = document.createElement("button");
        unpinBtn.type = "button";
        unpinBtn.className = "btn btn-ghost btn-sm";
        unpinBtn.textContent = "Снять с L0";
        unpinBtn.addEventListener("click", async () => {
          const ok = await confirmAction({
            title: "Снять узел с L0?",
            message: `Узел «${n.title}» перестанет подаваться в системный префикс на каждом ходе, но останется активным в графе L1.`,
            confirmLabel: "Снять с L0",
            destructive: false,
          });
          if (!ok) return;
          await this._runMutation(
            (id) => unpinNodeL0(id, { dismiss: false }),
            "Узел снят с L0"
          );
        });
        this.actionsEl.append(unpinBtn);
      } else {
        const pinBtn = document.createElement("button");
        pinBtn.type = "button";
        pinBtn.className = "btn btn-primary btn-sm";
        pinBtn.textContent = "Закрепить в L0";
        pinBtn.addEventListener("click", () => {
          this._runMutation(
            (id) => pinNodeL0(id),
            "Узел закреплён в L0"
          );
        });
        this.actionsEl.append(pinBtn);
      }

      const protBtn = document.createElement("button");
      protBtn.type = "button";
      protBtn.className = n.is_eviction_protected
        ? "btn btn-ghost btn-sm"
        : "btn btn-secondary btn-sm";
      protBtn.textContent = n.is_eviction_protected
        ? "Снять защиту"
        : "Защитить от забывания";
      protBtn.addEventListener("click", () => {
        const nextProtected = !n.is_eviction_protected;
        this._runMutation(
          (id) => setNodeProtected(id, nextProtected),
          nextProtected ? "Защита от вытеснения включена" : "Защита от вытеснения снята"
        );
      });
      this.actionsEl.append(protBtn);
    } else if (!isReadOnly && n.status === "archived") {
      const restoreBtn = document.createElement("button");
      restoreBtn.type = "button";
      restoreBtn.className = "btn btn-primary btn-sm";
      restoreBtn.textContent = "Восстановить из архива";
      restoreBtn.addEventListener("click", () => {
        this._runMutation(
          (id) => restoreNode(id),
          "Узел восстановлен в активный L1"
        );
      });
      this.actionsEl.append(restoreBtn);
    }

    this.bodyEl.replaceChildren();

    const addSection = (heading) => {
      const sec = document.createElement("section");
      sec.className = "drawer-section";
      const h = document.createElement("h3");
      h.className = "drawer-section-title";
      h.textContent = heading;
      sec.append(h);
      this.bodyEl.append(sec);
      return sec;
    };

    // Merged redirect notice
    if (n.status === "merged" && n.merged_into_node_id) {
      const notice = document.createElement("div");
      notice.className = "inline-notice notice-warn";
      const txt = document.createElement("span");
      txt.textContent = "Узел поглощён при слиянии: ";
      const targetBtn = this._makeNodeLink(
        n.merged_into_node_id,
        neighbors[n.merged_into_node_id]
      );
      notice.append(txt, targetBtn);
      this.bodyEl.append(notice);
    }

    // 1. Core text layers (N1 primary, compressed N2/Beacon tucked cleanly into disclosure)
    const secText = addSection("Содержание");
    const addTextBlock = (container, label, value, primary = false) => {
      if (!value) return;
      const wrap = document.createElement("div");
      wrap.className = "drawer-field";
      if (label) {
        const lbl = document.createElement("span");
        lbl.className = "drawer-field-label";
        lbl.textContent = label;
        wrap.append(lbl);
      }
      const p = document.createElement("p");
      p.className = primary ? "drawer-field-value drawer-field-primary" : "drawer-field-value";
      p.textContent = value;
      wrap.append(p);
      container.append(wrap);
    };
    addTextBlock(secText, "Полный текст (N1)", n.n1_full, true);
    if (n.rationale) {
      addTextBlock(secText, "Причина отказа", n.rationale);
    }
    if (n.l0_candidate_reason) {
      addTextBlock(secText, "Обоснование кандидата L0", n.l0_candidate_reason);
    }

    if (n.n2_summary || n.beacon) {
      const compDet = document.createElement("details");
      compDet.className = "inline-details inline-details-quiet";
      const compSum = document.createElement("summary");
      compSum.className = "inline-details-summary";
      const compTitle = document.createElement("span");
      compTitle.className = "inline-details-title";
      compTitle.textContent = "Сжатые представления (N2 и маяк)";
      compSum.append(compTitle);
      const compBody = document.createElement("div");
      compBody.className = "inline-details-body drawer-compressed-stack";
      addTextBlock(compBody, "Сводка (N2)", n.n2_summary);
      addTextBlock(compBody, "Маяк (Beacon)", n.beacon);
      compDet.append(compSum, compBody);
      secText.append(compDet);
    }

    // 2. Triggers
    const triggers = Array.isArray(data.triggers) ? data.triggers : [];
    const secTrig = addSection(`Триггеры · ${triggers.length}`);
    if (triggers.length === 0) {
      const p = document.createElement("p");
      p.className = "drawer-empty";
      p.textContent = "Триггеров нет.";
      secTrig.append(p);
    } else {
      const list = document.createElement("div");
      list.className = "drawer-tag-row";
      for (const t of triggers) {
        const span = document.createElement("span");
        span.className = "drawer-tag";
        span.textContent = t.raw_phrase;
        span.title = `Лемма: ${t.lemmatized_phrase} · вес ${t.weight}`;
        list.append(span);
      }
      secTrig.append(list);
    }

    // 3. Sources (L2 evidence quotes)
    const sources = Array.isArray(data.sources) ? data.sources : [];
    const secSrc = addSection(`Источники L2 · ${sources.length}`);
    if (sources.length === 0) {
      const p = document.createElement("p");
      p.className = "drawer-empty";
      p.textContent = "Связанных записей L2 нет.";
      secSrc.append(p);
    } else {
      const ul = document.createElement("ul");
      ul.className = "drawer-list";
      for (const s of sources) {
        const li = document.createElement("li");
        li.className = "drawer-list-item";
        const meta = document.createElement("div");
        meta.className = "drawer-item-meta";
        const parts = [`Событие #${s.event_id}`];
        if (s.event_role) {
          parts.push(EVENT_ROLE_LABELS[s.event_role] || s.event_role);
        }
        if (s.event_created_at) parts.push(formatDateTime(s.event_created_at));
        meta.textContent = parts.join(" · ");
        li.append(meta);
        if (s.evidence_quote) {
          const q = document.createElement("blockquote");
          q.className = "drawer-quote";
          q.textContent = `«${s.evidence_quote}»`;
          li.append(q);
        } else if (s.event_content_preview) {
          const prev = document.createElement("p");
          prev.className = "drawer-item-copy";
          prev.textContent = s.event_content_preview;
          li.append(prev);
        }
        ul.append(li);
      }
      secSrc.append(ul);
    }

    // 4. Graph edges (outgoing + incoming)
    const outEdges = Array.isArray(data.outgoing_edges) ? data.outgoing_edges : [];
    const inEdges = Array.isArray(data.incoming_edges) ? data.incoming_edges : [];
    const secEdges = addSection(`Связи графа · ${outEdges.length + inEdges.length}`);
    if (outEdges.length === 0 && inEdges.length === 0) {
      const p = document.createElement("p");
      p.className = "drawer-empty";
      p.textContent = "Связей с другими узлами нет.";
      secEdges.append(p);
    } else {
      const ul = document.createElement("ul");
      ul.className = "drawer-list";
      for (const e of outEdges) {
        ul.append(this._makeEdgeRow("→", e.relation_type, e.dst_id, neighbors[e.dst_id], e));
      }
      for (const e of inEdges) {
        ul.append(this._makeEdgeRow("←", e.relation_type, e.src_id, neighbors[e.src_id], e));
      }
      secEdges.append(ul);
    }

    // 5. Collapsible technical metadata & activations log (keeps card focused on content & fits without scroll)
    const acts = Array.isArray(data.activations) ? data.activations : [];
    const techDet = document.createElement("details");
    techDet.className = "inline-details inline-details-quiet";
    const techSum = document.createElement("summary");
    techSum.className = "inline-details-summary";
    const techTitle = document.createElement("span");
    techTitle.className = "inline-details-title";
    techTitle.textContent =
      acts.length > 0
        ? `Технические сведения и активации (${acts.length})`
        : "Технические сведения";
    techSum.append(techTitle);

    const techBody = document.createElement("div");
    techBody.className = "inline-details-body drawer-compressed-stack";

    const dl = document.createElement("dl");
    dl.className = "drawer-kv-list";
    const addMetric = (k, v, mono = false) => {
      const item = document.createElement("div");
      item.className = "drawer-metric-item";
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      if (mono) dd.className = "mono-val";
      dd.textContent = String(v);
      item.append(dt, dd);
      dl.append(item);
    };
    addMetric("Идентификатор", n.node_id, true);
    if (isReadOnly && this._sessionOpts && this._sessionOpts.sourceLabel) {
      addMetric("Источник снимка", this._sessionOpts.sourceLabel, false);
    }
    addMetric("Активаций", n.activation_count);
    addMetric("Свежесть (ACT-R)", Number(n.decay_score || 0).toFixed(2));
    addMetric("Циклов сна", n.sleep_cycles_survived);
    addMetric("Кластер", n.cluster_id || "—");
    addMetric("Профиль сжатия", n.compression_profile || "—", Boolean(n.compression_profile));
    addMetric("Создан (ход)", n.created_event_seq);
    addMetric("Последнее обращение", n.last_activated_event_seq);
    techBody.append(dl);

    if (acts.length > 0) {
      const ul = document.createElement("ul");
      ul.className = "drawer-list";
      for (const a of acts.slice(0, 20)) {
        const li = document.createElement("li");
        li.className = "drawer-act-row";
        const kind = document.createElement("span");
        kind.textContent = ACT_KIND_LABELS[a.activation_kind] || a.activation_kind;
        const seqEl = document.createElement("span");
        seqEl.className = "drawer-act-seq";
        seqEl.textContent = `seq ${a.event_seq}`;
        li.append(kind, seqEl);
        ul.append(li);
      }
      techBody.append(ul);
    }

    techDet.append(techSum, techBody);
    this.bodyEl.append(techDet);
  }

  _makeNodeLink(nodeId, summary) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "node-link-btn";
    btn.textContent = summary ? summary.title : nodeId;
    btn.title = nodeId;
    btn.addEventListener("click", () => {
      this.open(nodeId, this._sessionOpts || undefined);
    });
    return btn;
  }

  _makeEdgeRow(arrow, relType, targetId, targetSummary, edge) {
    const li = document.createElement("li");
    li.className = "drawer-edge-row";
    const rel = document.createElement("span");
    rel.className = "drawer-edge-rel";
    rel.textContent = `${arrow} ${REL_TYPE_LABELS[relType] || relType}`;
    rel.title = relType;
    const link = this._makeNodeLink(targetId, targetSummary);
    const meta = document.createElement("span");
    meta.className = "drawer-edge-meta";
    const metaParts = [TIER_LABELS[edge.trust_tier] || edge.trust_tier];
    if (edge.status !== "active") metaParts.push(edge.status);
    if (edge.co_activation_count > 0) metaParts.push(`совм.: ${edge.co_activation_count}`);
    meta.textContent = metaParts.join(" · ");
    meta.title = TIER_TITLES[edge.trust_tier] || edge.trust_tier;
    li.append(rel, link, meta);
    return li;
  }
}
