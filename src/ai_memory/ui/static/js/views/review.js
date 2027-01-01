/**
 * U4 Review view: unified segmented subtabs for
 * (1) L0 & Nodes registry, (2) Conflicts, (3) History, Diff & 2-step Rollback.
 */

import {
  dismissConflict,
  dismissL0Candidate,
  executeRollback,
  getDiff,
  getHistory,
  getL0State,
  listConflicts,
  listNodes,
  pinNodeL0,
  planRollback,
  resolveConflict,
  restoreNode,
  setNodeProtected,
  unpinNodeL0,
} from "../api.js";
import { confirmAction } from "../components/dialogs.js";

const TIER_LABELS = {
  U: "User",
  T: "Tool",
  A: "Hypothesis",
};

const TIER_TITLES = {
  U: "Trust tier U — confirmed by user",
  T: "Trust tier T — verified source or tool",
  A: "Trust tier A — assistant inference",
};

const NODE_TYPE_LABELS = {
  entity: "Entity",
  fact: "Fact",
  decision: "Decision",
  preference: "Preference",
  rejected_option: "Rejected option",
  procedure: "Procedure",
};

const L0_STATUS_LABELS = {
  none: "regular",
  candidate: "L0 candidate",
  pinned: "pinned to L0",
  dismissed: "L0 dismissed",
};

const DIFF_FIELD_LABELS = {
  title: "Title",
  n1_full: "Full text (N1)",
  n2_summary: "Summary (N2)",
  beacon: "Beacon",
  rationale: "Rationale",
  trust_tier: "Trust tier",
  epistemic_status: "Epistemic status",
  status: "Node status",
  l0_status: "L0 status",
  l0_candidate_reason: "L0 candidate reason",
  is_eviction_protected: "Eviction protection",
  cluster_id: "Cluster",
  node_type: "Node type",
  compression_profile: "Compression profile",
  activation_count: "Activations",
  last_activated_event_seq: "Last activated",
  sleep_cycles_survived: "Sleep cycles",
  merged_into_node_id: "Merged into",
};

function formatDiffFieldValue(field, val) {
  if (val === null || val === undefined || val === "") return "—";
  if (field === "is_eviction_protected") return val ? "enabled" : "disabled";
  if (field === "trust_tier") return TIER_LABELS[val] || String(val);
  if (field === "l0_status") return L0_STATUS_LABELS[val] || String(val);
  if (field === "status") return NODE_STATUS_LABELS[val] || String(val);
  if (field === "node_type") return NODE_TYPE_LABELS[val] || String(val);
  const s = String(val);
  return s.length > 64 ? `${s.slice(0, 61)}…` : s;
}

const NODE_STATUS_LABELS = {
  active: "active",
  archived: "archived",
  merged: "merged",
  reconsidered: "reconsidered",
};

const CONFLICT_TYPE_LABELS = {
  blocked_by_trust: "Trust Ring block",
  ambiguous_merge: "Ambiguous merge",
  contradiction: "Contradiction",
};

const CONFLICT_STATUS_LABELS = {
  open: "open",
  resolved: "resolved",
  dismissed: "dismissed",
};

const RUN_STATUS_LABELS = {
  committed: "Committed",
  no_op: "No changes",
  rolled_back: "Rolled back",
  failed: "Failed",
  running: "Running",
};

const ROLLBACK_RULE_LABELS = {
  1: "Rule 1 · roll back to post-Sleep L1 graph version",
  2: "Rule 2 · roll back to pre-Sleep L1 graph version",
  3: "Rule 3 · roll back to initial L1 graph version",
  4: "Rule 4 · roll back to selected L1 graph version",
};

const OP_TYPE_LABELS = {
  update_node: "Update node",
  merge_nodes: "Merge nodes",
  supersede_node: "Supersede node",
  reconsider_rejected: "Reconsider rejected option",
  archive_node: "Archive node",
  add_edge: "Add edge",
  deprecate_edge: "Remove edge",
};

function formatInt(val) {
  const n = Number(val);
  return Number.isFinite(n) ? n.toLocaleString("en-US") : "0";
}

function formatShortDate(isoStr) {
  if (!isoStr) return "—";
  const dt = new Date(isoStr);
  if (Number.isNaN(dt.getTime())) return String(isoStr);
  return dt.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  });
}

function shortSha(ref) {
  if (!ref) return "—";
  if (ref === "WORKING" || ref === "HEAD") return ref;
  return String(ref).slice(0, 10);
}

function summarizeProposedOp(payload, conflict = null) {
  if (!payload || typeof payload !== "object") return "";
  const opType = payload.op_type || "";
  const op = payload.op && typeof payload.op === "object" ? payload.op : {};
  const base = OP_TYPE_LABELS[opType] || opType;
  const labelFor = (nid) => {
    if (!nid) return "?";
    if (conflict && conflict.node_a_id === nid && conflict.node_a && conflict.node_a.title) {
      return `"${conflict.node_a.title}"`;
    }
    if (conflict && conflict.node_b_id === nid && conflict.node_b && conflict.node_b.title) {
      return `"${conflict.node_b.title}"`;
    }
    return nid;
  };
  if (opType === "update_node") {
    const parts = [];
    if (op.title) parts.push(`title → "${op.title}"`);
    if (op.n1_full) parts.push("update N1 text");
    if (op.trust_tier) parts.push(`tier → ${TIER_LABELS[op.trust_tier] || op.trust_tier}`);
    return parts.length ? `${base}: ${parts.join(", ")}` : base;
  }
  if (opType === "merge_nodes") {
    return `${base}: keep ${labelFor(op.keep_id)}, absorb ${labelFor(op.drop_id)}`;
  }
  if (opType === "supersede_node") {
    return `${base}: replace ${labelFor(op.old_node_id)}`;
  }
  if (opType === "add_edge" || opType === "deprecate_edge") {
    return `${base}: ${labelFor(op.src_id)} → ${labelFor(op.dst_id)} (${op.relation_type || "?"})`;
  }
  return base;
}

export class ReviewView {
  constructor({ onToast, onRefreshStatus, onOpenNode, onMemoryMutated }) {
    this.onToast = onToast;
    this.onRefreshStatus = onRefreshStatus;
    this.onOpenNode = onOpenNode;
    this.onMemoryMutated = onMemoryMutated;

    this.profileInitialized = false;
    this.activeSubtab = "l0";
    this.dirtySubtabs = new Set(["l0", "conflicts", "history"]);

    // Nodes filter state
    this.nodesLimit = 25;
    this.nodesOffset = 0;
    this.nodesTotal = 0;
    this._searchDebounce = null;

    // Conflicts filter state
    this.conflictStatus = "open";

    // History & Diff state
    this.diffFrom = null;
    this.diffTo = null;
    this.currentDiffFrom = null;
    this.currentDiffTo = null;
    this.historyHeadRef = null;
    this.diffRawLoaded = false;
    this.pendingRollbackPlan = null;
    this._rollbackTargetRef = null;
    this._rollbackExecuting = false;

    this._l0Seq = 0;
    this._nodesSeq = 0;
    this._conflictsSeq = 0;
    this._historySeq = 0;
    this._diffSeq = 0;
    this._planSeq = 0;
    this._execSeq = 0;

    this._bindEvents();
  }

  _bindEvents() {
    // Segmented subtab switch
    for (const btn of document.querySelectorAll("[data-review-subtab]")) {
      btn.addEventListener("click", () => {
        const next = btn.getAttribute("data-review-subtab");
        if (!next || next === this.activeSubtab) return;
        this.switchSubtab(next);
      });
    }

    // Nodes search & filter controls
    const qInput = document.getElementById("review-nodes-q");
    const statusSel = document.getElementById("review-nodes-status");
    const tierSel = document.getElementById("review-nodes-tier");

    qInput.addEventListener("input", () => {
      if (this._searchDebounce !== null) {
        window.clearTimeout(this._searchDebounce);
      }
      this._searchDebounce = window.setTimeout(() => {
        this._searchDebounce = null;
        this.nodesOffset = 0;
        this.loadNodes();
      }, 220);
    });

    qInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        if (event.isComposing || event.keyCode === 229) return;
        if (this._searchDebounce !== null) {
          window.clearTimeout(this._searchDebounce);
          this._searchDebounce = null;
        }
        this.nodesOffset = 0;
        this.loadNodes();
      }
    });

    statusSel.addEventListener("change", () => {
      this.nodesOffset = 0;
      this.loadNodes();
    });
    tierSel.addEventListener("change", () => {
      this.nodesOffset = 0;
      this.loadNodes();
    });

    document.getElementById("review-nodes-prev").addEventListener("click", () => {
      if (this.nodesOffset <= 0) return;
      this.nodesOffset = Math.max(0, this.nodesOffset - this.nodesLimit);
      this.loadNodes();
    });
    document.getElementById("review-nodes-next").addEventListener("click", () => {
      if (this.nodesOffset + this.nodesLimit >= this.nodesTotal) return;
      this.nodesOffset += this.nodesLimit;
      this.loadNodes();
    });

    // Conflicts status filter buttons
    for (const btn of document.querySelectorAll("[data-conflict-filter]")) {
      btn.addEventListener("click", () => {
        const next = btn.getAttribute("data-conflict-filter") || "open";
        if (next === this.conflictStatus) return;
        this.conflictStatus = next;
        for (const b of document.querySelectorAll("[data-conflict-filter]")) {
          const active = b.getAttribute("data-conflict-filter") === next;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-selected", String(active));
        }
        this.loadConflicts();
      });
    }

    // Diff reset button
    document.getElementById("review-diff-latest-btn").addEventListener("click", () => {
      this.diffFrom = null;
      this.diffTo = null;
      this.loadDiff({ includeRaw: false });
    });

    // Rollback modal events
    const rbDialog = document.getElementById("rollback-dialog");
    const rbRequeueChk = document.getElementById("rollback-requeue-chk");
    const rbExecBtn = document.getElementById("rollback-execute-btn");
    const rbCancelBtn = document.getElementById("rollback-cancel-btn");

    rbCancelBtn.addEventListener("click", () => {
      if (this._rollbackExecuting) return;
      if (rbDialog.open) rbDialog.close("cancel");
    });

    rbRequeueChk.addEventListener("change", () => {
      if (this._rollbackTargetRef && rbDialog.open && !this._rollbackExecuting) {
        this._refreshRollbackDialogPlan(
          this._rollbackTargetRef,
          rbRequeueChk.checked
        );
      }
    });

    rbExecBtn.addEventListener("click", () => {
      this._handleExecuteRollback();
    });

    rbDialog.addEventListener("cancel", (event) => {
      if (this._rollbackExecuting) {
        event.preventDefault();
      }
    });

    rbDialog.addEventListener("close", () => {
      this._planSeq += 1;
      this.pendingRollbackPlan = null;
      this._rollbackTargetRef = null;
      this._rollbackExecuting = false;
      rbRequeueChk.disabled = false;
      rbRequeueChk.title = "";
      rbCancelBtn.disabled = false;
    });
  }

  syncStatus(statusPayload) {
    if (!statusPayload) return;
    const prevInit = this.profileInitialized;
    this.profileInitialized = Boolean(statusPayload.initialized);
    const counts = statusPayload.counts || {};
    const openConfs = Number(counts.open_conflicts || 0);

    // Update quiet badge on Review tab & Conflicts subtab
    const navBadge = document.getElementById("nav-conflicts-badge");
    if (navBadge) {
      navBadge.hidden = openConfs <= 0;
      navBadge.textContent = String(openConfs);
    }
    const subBadge = document.getElementById("review-conflicts-tab-badge");
    if (subBadge) {
      subBadge.hidden = openConfs <= 0;
      subBadge.textContent = String(openConfs);
    }

    if (prevInit !== this.profileInitialized) {
      this.invalidateAll();
    }
  }

  invalidateAll() {
    this.dirtySubtabs.add("l0");
    this.dirtySubtabs.add("conflicts");
    this.dirtySubtabs.add("history");
  }

  resetForProfileChange() {
    if (this._searchDebounce !== null) {
      window.clearTimeout(this._searchDebounce);
      this._searchDebounce = null;
    }
    this._l0Seq += 1;
    this._nodesSeq += 1;
    this._conflictsSeq += 1;
    this._historySeq += 1;
    this._diffSeq += 1;
    this._planSeq += 1;
    this._execSeq += 1;

    this.nodesOffset = 0;
    this.nodesTotal = 0;
    this.conflictStatus = "open";
    this.diffFrom = null;
    this.diffTo = null;
    this.currentDiffFrom = null;
    this.currentDiffTo = null;
    this.historyHeadRef = null;
    this.diffRawLoaded = false;
    this.pendingRollbackPlan = null;
    this._rollbackTargetRef = null;
    this._rollbackExecuting = false;

    const qInput = document.getElementById("review-nodes-q");
    if (qInput) qInput.value = "";
    const statusSel = document.getElementById("review-nodes-status");
    if (statusSel) statusSel.value = "active_non_l0";
    const tierSel = document.getElementById("review-nodes-tier");
    if (tierSel) tierSel.value = "";
    for (const b of document.querySelectorAll("[data-conflict-filter]")) {
      const active = b.getAttribute("data-conflict-filter") === "open";
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-selected", String(active));
    }
    const rbDialog = document.getElementById("rollback-dialog");
    if (rbDialog && rbDialog.open) {
      rbDialog.close("profile_changed");
    }
    this.invalidateAll();
  }

  switchSubtab(subtab) {
    this.activeSubtab = subtab;
    for (const btn of document.querySelectorAll("[data-review-subtab]")) {
      const match = btn.getAttribute("data-review-subtab") === subtab;
      btn.classList.toggle("is-active", match);
      btn.setAttribute("aria-selected", String(match));
    }
    for (const panel of document.querySelectorAll("[data-review-panel]")) {
      panel.hidden = panel.getAttribute("data-review-panel") !== subtab;
    }
    this.ensureLoaded();
  }

  async ensureLoaded() {
    const uninitEl = document.getElementById("review-uninitialized");
    const panelsWrap = document.getElementById("review-panels-wrap");
    if (!this.profileInitialized) {
      uninitEl.hidden = false;
      panelsWrap.hidden = true;
      return;
    }
    uninitEl.hidden = true;
    panelsWrap.hidden = false;

    const subtab = this.activeSubtab;
    if (!this.dirtySubtabs.has(subtab)) return;
    this.dirtySubtabs.delete(subtab);

    let results = [];
    if (subtab === "l0") {
      results = await Promise.all([this.loadL0(), this.loadNodes()]);
    } else if (subtab === "conflicts") {
      results = [await this.loadConflicts()];
    } else if (subtab === "history") {
      results = await Promise.all([
        this.loadHistory(),
        this.loadDiff({ includeRaw: false }),
      ]);
    }
    if (results.some((ok) => ok === false)) {
      this.dirtySubtabs.add(subtab);
    }
  }

  async refreshActiveAfterMutation() {
    this.invalidateAll();
    await this.onRefreshStatus();
    this.onMemoryMutated();
    await this.ensureLoaded();
  }

  // -------------------------------------------------------------------------
  // Subtab 1: L0 & Nodes Registry
  // -------------------------------------------------------------------------

  async loadL0() {
    if (!this.profileInitialized) return true;
    const seq = ++this._l0Seq;
    try {
      const data = await getL0State();
      if (seq !== this._l0Seq) return true;
      this._renderL0(data);
      return true;
    } catch (err) {
      if (seq !== this._l0Seq) return true;
      this.onToast(`Failed to load L0: ${err.message}`, "error");
      return false;
    }
  }

  _renderL0(data) {
    const budgetEl = document.getElementById("review-l0-budget");
    const warnEl = document.getElementById("review-l0-warn");
    const warnText = document.getElementById("review-l0-warn-text");
    const pinnedList = document.getElementById("review-l0-pinned-list");
    const candCard = document.getElementById("review-l0-candidates-card");
    const candList = document.getElementById("review-l0-candidates-list");

    const used = Number(data.l0_tokens_used || 0);
    const maxTok = Number(data.max_l0_tokens || 800);
    const exceeded = Boolean(data.l0_budget_exceeded);

    budgetEl.textContent = `${formatInt(used)} / ${formatInt(maxTok)} tok`;
    budgetEl.classList.toggle("is-warn", exceeded);

    if (exceeded) {
      warnEl.hidden = false;
      warnText.textContent =
        `Soft L0 threshold exceeded (${formatInt(used)} > ${formatInt(maxTok)} tokens). ` +
        "All pinned nodes continue to be passed in full at level N1 without automatic compression.";
    } else {
      warnEl.hidden = true;
      warnText.textContent = "";
    }

    const pinned = Array.isArray(data.pinned) ? data.pinned : [];
    pinnedList.replaceChildren();
    if (pinned.length === 0) {
      const p = document.createElement("p");
      p.className = "review-empty";
      p.textContent = "No pinned L0 nodes yet. You can pin an important fact from the registry below.";
      pinnedList.append(p);
    } else {
      for (const n of pinned) {
        const li = document.createElement("li");
        li.className = "review-row";

        const copy = document.createElement("div");
        copy.className = "review-row-copy";
        const titleBtn = this._makeNodeLink(n.node_id, n.title, n.trust_tier);
        const preview = document.createElement("p");
        preview.className = "review-row-desc";
        preview.textContent = n.n1_full;
        copy.append(titleBtn, preview);

        const acts = document.createElement("div");
        acts.className = "review-row-actions";
        const unpinBtn = document.createElement("button");
        unpinBtn.type = "button";
        unpinBtn.className = "btn btn-ghost btn-sm";
        unpinBtn.textContent = "Unpin";
        unpinBtn.addEventListener("click", async () => {
          const ok = await confirmAction({
            title: "Unpin node from L0?",
            message: `Node "${n.title}" will no longer be injected into the system prefix on every turn, but will remain active in the L1 graph.`,
            confirmLabel: "Unpin from L0",
            destructive: false,
          });
          if (!ok) return;
          unpinBtn.disabled = true;
          try {
            await unpinNodeL0(n.node_id, { dismiss: false });
            this.onToast("Node unpinned from L0", "ok");
            await this.refreshActiveAfterMutation();
          } catch (err) {
            this.onToast(err.message, "error");
          } finally {
            unpinBtn.disabled = false;
          }
        });
        acts.append(unpinBtn);
        li.append(copy, acts);
        pinnedList.append(li);
      }
    }

    const candidates = Array.isArray(data.candidates) ? data.candidates : [];
    candList.replaceChildren();
    if (candidates.length === 0) {
      candCard.hidden = true;
    } else {
      candCard.hidden = false;
      for (const c of candidates) {
        const li = document.createElement("li");
        li.className = "review-row";

        const copy = document.createElement("div");
        copy.className = "review-row-copy";
        const titleBtn = this._makeNodeLink(c.node_id, c.title, c.trust_tier);
        const reason = document.createElement("p");
        reason.className = "review-row-desc";
        reason.textContent = c.l0_candidate_reason || c.n2_summary;
        copy.append(titleBtn, reason);

        const acts = document.createElement("div");
        acts.className = "review-row-actions";

        const pinBtn = document.createElement("button");
        pinBtn.type = "button";
        pinBtn.className = "btn btn-primary btn-sm";
        pinBtn.textContent = "Pin";
        pinBtn.addEventListener("click", async () => {
          pinBtn.disabled = true;
          try {
            const res = await pinNodeL0(c.node_id);
            if (res.warnings && res.warnings.length > 0) {
              this.onToast(res.warnings[0], "warn");
            } else {
              this.onToast("Candidate pinned to L0", "ok");
            }
            await this.refreshActiveAfterMutation();
          } catch (err) {
            this.onToast(err.message, "error");
          } finally {
            pinBtn.disabled = false;
          }
        });

        const disBtn = document.createElement("button");
        disBtn.type = "button";
        disBtn.className = "btn btn-ghost btn-sm";
        disBtn.textContent = "Dismiss";
        disBtn.addEventListener("click", async () => {
          const ok = await confirmAction({
            title: "Dismiss L0 candidate?",
            message: `Node "${c.title}" will be marked as dismissed for L0 and will not be suggested again during Sleep.`,
            confirmLabel: "Dismiss",
            destructive: false,
          });
          if (!ok) return;
          disBtn.disabled = true;
          try {
            await dismissL0Candidate(c.node_id);
            this.onToast("L0 candidate dismissed", "ok");
            await this.refreshActiveAfterMutation();
          } catch (err) {
            this.onToast(err.message, "error");
          } finally {
            disBtn.disabled = false;
          }
        });

        acts.append(pinBtn, disBtn);
        li.append(copy, acts);
        candList.append(li);
      }
    }
  }

  async loadNodes({ allowClampRetry = true } = {}) {
    if (!this.profileInitialized) return true;
    const seq = ++this._nodesSeq;
    const rawStatus =
      document.getElementById("review-nodes-status").value || "active_non_l0";
    const status = rawStatus === "active_non_l0" ? "active" : rawStatus;
    const l0Status = rawStatus === "active_non_l0" ? "non_l0" : "";
    const tier = document.getElementById("review-nodes-tier").value || "";
    const q = document.getElementById("review-nodes-q").value.trim();

    try {
      const data = await listNodes({
        status,
        tier,
        l0Status,
        q,
        limit: this.nodesLimit,
        offset: this.nodesOffset,
      });
      if (seq !== this._nodesSeq) return true;
      this.nodesTotal = Number(data.total || 0);
      if (allowClampRetry && this.nodesTotal > 0 && this.nodesOffset >= this.nodesTotal) {
        this.nodesOffset =
          Math.floor((this.nodesTotal - 1) / this.nodesLimit) * this.nodesLimit;
        return await this.loadNodes({ allowClampRetry: false });
      }
      this._renderNodes(data.nodes || []);
      return true;
    } catch (err) {
      if (seq !== this._nodesSeq) return true;
      this.onToast(`Failed to load nodes: ${err.message}`, "error");
      return false;
    }
  }

  _renderNodes(nodes) {
    const listEl = document.getElementById("review-nodes-list");
    const countEl = document.getElementById("review-nodes-count");
    const pagerEl = document.getElementById("review-nodes-pager");
    const prevBtn = document.getElementById("review-nodes-prev");
    const nextBtn = document.getElementById("review-nodes-next");
    const pageInfo = document.getElementById("review-nodes-page-info");

    countEl.textContent = `${formatInt(this.nodesTotal)} ${this.nodesTotal === 1 ? "item" : "items"}`;
    listEl.replaceChildren();

    if (nodes.length === 0) {
      const p = document.createElement("p");
      p.className = "review-empty";
      p.textContent = "No nodes match the current filters.";
      listEl.append(p);
    } else {
      for (const n of nodes) {
        const li = document.createElement("li");
        li.className = "review-row";

        const copy = document.createElement("div");
        copy.className = "review-row-copy";
        const titleBtn = this._makeNodeLink(n.node_id, n.title, n.trust_tier);

        const meta = document.createElement("div");
        meta.className = "review-row-meta";
        const parts = [NODE_TYPE_LABELS[n.node_type] || n.node_type];
        if (n.status !== "active") {
          parts.push(NODE_STATUS_LABELS[n.status] || n.status);
        }
        if (n.l0_status === "pinned") {
          parts.push("Pinned to L0");
        } else if (n.l0_status === "candidate") {
          parts.push("L0 candidate");
        }
        if (n.is_eviction_protected) {
          parts.push("Eviction-protected");
        }
        if (Number(n.activation_count || 0) > 0) {
          parts.push(`Activations: ${n.activation_count}`);
        }
        meta.textContent = parts.join(" · ");

        const summary = document.createElement("p");
        summary.className = "review-row-desc";
        summary.textContent = n.n2_summary || n.beacon;

        copy.append(titleBtn, meta, summary);

        const acts = document.createElement("div");
        acts.className = "review-row-actions";

        if (n.status === "active") {
          if (n.l0_status !== "pinned") {
            const pinBtn = document.createElement("button");
            pinBtn.type = "button";
            pinBtn.className = "btn btn-secondary btn-sm";
            pinBtn.textContent = "Pin L0";
            pinBtn.title = "Pin node to L0";
            pinBtn.addEventListener("click", async () => {
              pinBtn.disabled = true;
              try {
                const res = await pinNodeL0(n.node_id);
                if (res.warnings && res.warnings.length > 0) {
                  this.onToast(res.warnings[0], "warn");
                } else {
                  this.onToast("Node pinned to L0", "ok");
                }
                await this.refreshActiveAfterMutation();
              } catch (err) {
                this.onToast(err.message, "error");
              } finally {
                pinBtn.disabled = false;
              }
            });
            acts.append(pinBtn);
          }

          const protBtn = document.createElement("button");
          protBtn.type = "button";
          protBtn.className = n.is_eviction_protected
            ? "btn btn-ghost btn-sm"
            : "btn btn-secondary btn-sm";
          protBtn.textContent = n.is_eviction_protected ? "Unprotect" : "Protect";
          protBtn.addEventListener("click", async () => {
            protBtn.disabled = true;
            const nextProt = !n.is_eviction_protected;
            try {
              await setNodeProtected(n.node_id, nextProt);
              this.onToast(
                nextProt ? "Eviction protection enabled" : "Eviction protection removed",
                "ok"
              );
              await this.refreshActiveAfterMutation();
            } catch (err) {
              this.onToast(err.message, "error");
            } finally {
              protBtn.disabled = false;
            }
          });
          acts.append(protBtn);
        } else if (n.status === "archived") {
          const restBtn = document.createElement("button");
          restBtn.type = "button";
          restBtn.className = "btn btn-tonal btn-sm";
          restBtn.textContent = "Restore";
          restBtn.addEventListener("click", async () => {
            restBtn.disabled = true;
            try {
              await restoreNode(n.node_id);
              this.onToast("Node restored to active L1", "ok");
              await this.refreshActiveAfterMutation();
            } catch (err) {
              this.onToast(err.message, "error");
            } finally {
              restBtn.disabled = false;
            }
          });
          acts.append(restBtn);
        }

        li.append(copy, acts);
        listEl.append(li);
      }
    }

    if (this.nodesTotal > this.nodesLimit) {
      pagerEl.hidden = false;
      const from = this.nodesOffset + 1;
      const to = Math.min(this.nodesTotal, this.nodesOffset + nodes.length);
      pageInfo.textContent = `${formatInt(from)}–${formatInt(to)} of ${formatInt(this.nodesTotal)}`;
      prevBtn.disabled = this.nodesOffset <= 0;
      nextBtn.disabled = this.nodesOffset + this.nodesLimit >= this.nodesTotal;
    } else {
      pagerEl.hidden = true;
    }
  }

  // -------------------------------------------------------------------------
  // Subtab 2: Conflicts
  // -------------------------------------------------------------------------

  async loadConflicts() {
    if (!this.profileInitialized) return true;
    const seq = ++this._conflictsSeq;
    try {
      const data = await listConflicts({ status: this.conflictStatus });
      if (seq !== this._conflictsSeq) return true;
      this._renderConflicts(data.conflicts || []);
      return true;
    } catch (err) {
      if (seq !== this._conflictsSeq) return true;
      this.onToast(`Failed to load conflicts: ${err.message}`, "error");
      return false;
    }
  }

  _renderConflicts(conflicts) {
    const listEl = document.getElementById("review-conflicts-list");
    listEl.replaceChildren();

    if (conflicts.length === 0) {
      const p = document.createElement("p");
      p.className = "review-empty";
      p.textContent =
        this.conflictStatus === "open"
          ? "No open conflicts — all Trust Ring and merge changes are aligned."
          : "No conflicts with the selected status.";
      listEl.append(p);
      return;
    }

    for (const c of conflicts) {
      const item = document.createElement("article");
      item.className = "conflict-row";

      const head = document.createElement("div");
      head.className = "conflict-row-head";
      const typeLabel = document.createElement("span");
      typeLabel.className = "conflict-type";
      typeLabel.textContent = CONFLICT_TYPE_LABELS[c.conflict_type] || c.conflict_type;

      const meta = document.createElement("span");
      meta.className = "review-row-meta";
      meta.textContent = `${CONFLICT_STATUS_LABELS[c.status] || c.status} · ${formatShortDate(c.created_at)}`;
      head.append(typeLabel, meta);
      item.append(head);

      // Affected nodes (clickable -> NodeDrawer)
      const nodesLine = document.createElement("div");
      nodesLine.className = "conflict-nodes-line";
      const aLbl = document.createElement("span");
      aLbl.className = "conflict-node-role";
      aLbl.textContent = c.node_b_id ? "Node A:" : "Node:";
      const aBtn = this._makeNodeLink(
        c.node_a_id,
        c.node_a ? c.node_a.title : c.node_a_id,
        c.node_a ? c.node_a.trust_tier : null
      );
      nodesLine.append(aLbl, aBtn);
      if (c.node_b_id) {
        const sep = document.createElement("span");
        sep.className = "path-sep";
        sep.textContent = "·";
        const bLbl = document.createElement("span");
        bLbl.className = "conflict-node-role";
        bLbl.textContent = "Node B:";
        const bBtn = this._makeNodeLink(
          c.node_b_id,
          c.node_b ? c.node_b.title : c.node_b_id,
          c.node_b ? c.node_b.trust_tier : null
        );
        nodesLine.append(sep, bLbl, bBtn);
      }
      item.append(nodesLine);

      const desc = document.createElement("p");
      desc.className = "conflict-desc";
      desc.textContent = c.description;
      item.append(desc);

      const opSummary = summarizeProposedOp(c.proposed_payload, c);
      if (opSummary) {
        const opLine = document.createElement("p");
        opLine.className = "conflict-op-summary";
        opLine.textContent = opSummary;
        item.append(opLine);
      }

      if (c.proposed_payload_json) {
        const det = document.createElement("details");
        det.className = "inline-details inline-details-quiet";
        const sum = document.createElement("summary");
        sum.className = "inline-details-summary";
        const sumTitle = document.createElement("span");
        sumTitle.className = "inline-details-title";
        sumTitle.textContent = "Operation details (JSON)";
        sum.append(sumTitle);
        const body = document.createElement("div");
        body.className = "inline-details-body";
        const pre = document.createElement("pre");
        pre.className = "code-preview";
        pre.textContent = c.proposed_payload
          ? JSON.stringify(c.proposed_payload, null, 2)
          : c.proposed_payload_json;
        body.append(pre);
        det.append(sum, body);
        item.append(det);
      }

      if (c.resolution_note) {
        const noteP = document.createElement("p");
        noteP.className = "review-row-meta";
        noteP.textContent = `Note: ${c.resolution_note}`;
        item.append(noteP);
      }

      if (c.status === "open") {
        const controls = document.createElement("div");
        controls.className = "conflict-actions-bar";

        const noteInput = document.createElement("input");
        noteInput.type = "text";
        noteInput.className = "conflict-note-input";
        noteInput.placeholder = "Resolution note (optional)";
        noteInput.setAttribute("aria-label", "Conflict resolution note");

        const btnGroup = document.createElement("div");
        btnGroup.className = "review-row-actions";

        const resBtn = document.createElement("button");
        resBtn.type = "button";
        resBtn.className = "btn btn-primary btn-sm";
        resBtn.textContent = "Approve";
        resBtn.addEventListener("click", async () => {
          resBtn.disabled = true;
          disBtn.disabled = true;
          try {
            await resolveConflict(c.conflict_id, { note: noteInput.value.trim() || null });
            this.onToast("Conflict approved, change applied to L1", "ok");
            await this.refreshActiveAfterMutation();
          } catch (err) {
            this.onToast(err.message, "error");
          } finally {
            resBtn.disabled = false;
            disBtn.disabled = false;
          }
        });

        const disBtn = document.createElement("button");
        disBtn.type = "button";
        disBtn.className = "btn btn-ghost btn-sm";
        disBtn.textContent = "Dismiss";
        disBtn.addEventListener("click", async () => {
          const extra =
            c.conflict_type === "ambiguous_merge"
              ? " This pair will be recorded in distinct_pairs so Archivist will not propose merging them again."
              : "";
          const ok = await confirmAction({
            title: "Dismiss conflict?",
            message: `The proposed change will not be applied.${extra}`,
            confirmLabel: "Dismiss",
            destructive: false,
          });
          if (!ok) return;
          resBtn.disabled = true;
          disBtn.disabled = true;
          try {
            await dismissConflict(c.conflict_id, { note: noteInput.value.trim() || null });
            this.onToast("Conflict dismissed", "ok");
            await this.refreshActiveAfterMutation();
          } catch (err) {
            this.onToast(err.message, "error");
          } finally {
            resBtn.disabled = false;
            disBtn.disabled = false;
          }
        });

        btnGroup.append(disBtn, resBtn);
        controls.append(noteInput, btnGroup);
        item.append(controls);
      }

      listEl.append(item);
    }
  }

  // -------------------------------------------------------------------------
  // Subtab 3: History, Diff & 2-step Rollback
  // -------------------------------------------------------------------------

  async loadHistory() {
    if (!this.profileInitialized) return true;
    const seq = ++this._historySeq;
    try {
      const data = await getHistory({ limit: 30 });
      if (seq !== this._historySeq) return true;
      this._renderHistory(data);
      return true;
    } catch (err) {
      if (seq !== this._historySeq) return true;
      this.onToast(`Failed to load history: ${err.message}`, "error");
      return false;
    }
  }

  _renderHistory(data) {
    const headMeta = document.getElementById("review-history-head-meta");
    const tbody = document.getElementById("review-history-tbody");
    const emptyEl = document.getElementById("review-history-empty");
    const tableWrap = document.getElementById("review-history-table-wrap");
    const snapsList = document.getElementById("review-git-snapshots-list");
    const snapsDetails = document.getElementById("review-git-snapshots-details");

    this.historyHeadRef = data.head_ref || null;
    const hasUncommitted = Boolean(data.has_uncommitted_diff);
    headMeta.classList.toggle("history-meta-warn", hasUncommitted);
    if (hasUncommitted) {
      headMeta.textContent = "Unsaved edits";
    } else if (data.head_ref) {
      headMeta.textContent = "Synced with L1 graph version";
    } else {
      headMeta.textContent = "No L1 versions yet";
    }
    headMeta.title = data.head_ref ? `HEAD: ${data.head_ref}` : "";

    const runs = Array.isArray(data.runs) ? data.runs : [];
    tbody.replaceChildren();
    if (runs.length === 0) {
      emptyEl.hidden = false;
      tableWrap.hidden = true;
    } else {
      emptyEl.hidden = true;
      tableWrap.hidden = false;
      for (const r of runs) {
        const tr = document.createElement("tr");

        const thId = document.createElement("th");
        thId.scope = "row";
        thId.textContent = `#${r.sleep_run_id}`;

        const tdStatus = document.createElement("td");
        tdStatus.textContent = RUN_STATUS_LABELS[r.status] || r.status;

        const tdCounts = document.createElement("td");
        tdCounts.className = "num-cell";
        tdCounts.textContent = `${r.events_processed_count} / ${r.ops_applied_count}`;

        const tdRef = document.createElement("td");
        tdRef.className = "mono-cell";
        const refToShow = r.post_snapshot_ref || r.pre_snapshot_ref;
        const refWrap = document.createElement("div");
        refWrap.className = "history-ref-cell";
        const refSpan = document.createElement("span");
        refSpan.textContent = shortSha(refToShow);
        if (refToShow) refSpan.title = refToShow;
        refWrap.append(refSpan);
        if (refToShow && data.head_ref && refToShow === data.head_ref) {
          const headTag = document.createElement("span");
          headTag.className = "head-tag";
          headTag.textContent = "HEAD";
          refWrap.append(headTag);
        }
        tdRef.append(refWrap);

        tr.dataset.preRef = r.pre_snapshot_ref || "";
        tr.dataset.postRef = r.post_snapshot_ref || "";
        tr.dataset.isHead = String(
          Boolean(refToShow && data.head_ref && refToShow === data.head_ref)
        );

        const tdAct = document.createElement("td");
        tdAct.className = "table-actions-cell";

        if (r.is_pre_attach) {
          const note = document.createElement("span");
          note.className = "review-row-meta";
          note.textContent = "pre-restore";
          tdAct.append(note);
        } else if (!r.rollback_available) {
          const note = document.createElement("span");
          note.className = "review-row-meta";
          note.textContent = "not in Git";
          tdAct.append(note);
        } else {
          const actWrap = document.createElement("div");
          actWrap.className = "table-actions-wrap";
          const hasDiffBtn = Boolean(r.pre_ref_in_git && r.post_ref_in_git);
          const targetRef = r.post_ref_in_git ? r.post_snapshot_ref : r.pre_snapshot_ref;
          const isCurrentHead = Boolean(targetRef && data.head_ref && targetRef === data.head_ref);
          const showRollbackBtn = !(isCurrentHead && !hasUncommitted);

          if (hasDiffBtn) {
            const diffBtn = document.createElement("button");
            diffBtn.type = "button";
            diffBtn.className = "table-link-btn";
            diffBtn.dataset.diffAction = "1";
            diffBtn.textContent = "Diff";
            diffBtn.addEventListener("click", () => {
              this.diffFrom = r.pre_snapshot_ref;
              this.diffTo = r.post_snapshot_ref;
              this.loadDiff({ includeRaw: false });
            });
            actWrap.append(diffBtn);
            if (showRollbackBtn) {
              const sep = document.createElement("span");
              sep.className = "table-actions-sep";
              sep.setAttribute("aria-hidden", "true");
              actWrap.append(sep);
            }
          }

          if (showRollbackBtn) {
            const rbBtn = document.createElement("button");
            rbBtn.type = "button";
            rbBtn.className = "table-link-btn table-link-danger";
            rbBtn.textContent = isCurrentHead ? "Reset edits" : "Rollback";
            rbBtn.title = `Roll back L1 graph to version ${shortSha(targetRef)}`;
            rbBtn.addEventListener("click", () => {
              this._openRollbackPlanDialog(targetRef);
            });
            actWrap.append(rbBtn);
          } else if (!hasDiffBtn) {
            const curBadge = document.createElement("span");
            curBadge.className = "head-current-badge";
            curBadge.textContent = "Current version";
            actWrap.append(curBadge);
          }
          tdAct.append(actWrap);
        }

        tr.append(thId, tdStatus, tdCounts, tdRef, tdAct);
        tbody.append(tr);
      }
      this._syncHistorySelection();
    }

    // All Git commits (init, checkpoints, rollbacks) in collapsible <details>
    const snaps = Array.isArray(data.snapshots) ? data.snapshots : [];
    snapsList.replaceChildren();
    if (snaps.length === 0) {
      snapsDetails.hidden = true;
    } else {
      snapsDetails.hidden = false;
      for (const s of snaps) {
        const li = document.createElement("li");
        li.className = "snapshot-commit-row";

        const copy = document.createElement("div");
        copy.className = "snapshot-commit-copy";
        const shaEl = document.createElement("code");
        shaEl.className = "snapshot-sha";
        shaEl.textContent = shortSha(s.ref);
        shaEl.title = s.ref;
        const lbl = document.createElement("span");
        lbl.className = "snapshot-label";
        lbl.textContent = s.label;
        const tm = document.createElement("span");
        tm.className = "review-row-meta";
        tm.textContent = formatShortDate(s.timestamp);
        copy.append(shaEl, lbl, tm);

        const acts = document.createElement("div");
        acts.className = "review-row-actions";
        if (!s.is_head) {
          const diffBtn = document.createElement("button");
          diffBtn.type = "button";
          diffBtn.className = "table-link-btn";
          diffBtn.textContent = "Diff→HEAD";
          diffBtn.addEventListener("click", () => {
            this.diffFrom = s.ref;
            this.diffTo = "HEAD";
            this.loadDiff({ includeRaw: false });
          });
          acts.append(diffBtn);
        }
        if (s.is_head && !hasUncommitted) {
          const curBadge = document.createElement("span");
          curBadge.className = "head-current-badge";
          curBadge.textContent = "Current version";
          acts.append(curBadge);
        } else {
          const rbBtn = document.createElement("button");
          rbBtn.type = "button";
          rbBtn.className = "table-link-btn table-link-danger";
          rbBtn.textContent = s.is_head ? "Reset edits" : "Rollback";
          rbBtn.addEventListener("click", () => {
            this._openRollbackPlanDialog(s.ref);
          });
          acts.append(rbBtn);
        }

        li.append(copy, acts);
        snapsList.append(li);
      }
      if (snaps.length <= 1 && !hasUncommitted) {
        const noteLi = document.createElement("li");
        noteLi.className = "snapshot-empty-note";
        noteLi.textContent = "Nothing to roll back yet — only the initial L1 graph version exists.";
        snapsList.append(noteLi);
      }
    }
  }

  async loadDiff({ includeRaw = false } = {}) {
    if (!this.profileInitialized) return true;
    const seq = ++this._diffSeq;
    try {
      const data = await getDiff({
        fromRef: this.diffFrom,
        toRef: this.diffTo,
        raw: includeRaw,
      });
      if (seq !== this._diffSeq) return true;
      this.diffRawLoaded = includeRaw;
      this._renderDiff(data);
      return true;
    } catch (err) {
      if (seq !== this._diffSeq) return true;
      const body = document.getElementById("review-diff-body");
      const p = document.createElement("p");
      p.className = "verify-msg verify-msg-error";
      p.textContent = err.message;
      body.replaceChildren(p);
      return false;
    }
  }

  _syncHistorySelection() {
    const tbody = document.getElementById("review-history-tbody");
    if (!tbody) return;
    for (const tr of tbody.querySelectorAll("tr")) {
      const pre = tr.dataset.preRef || "";
      const post = tr.dataset.postRef || "";
      const isHead = tr.dataset.isHead === "true";
      const exactRunMatch =
        Boolean(pre && post) &&
        this.currentDiffFrom === pre &&
        this.currentDiffTo === post;
      const workingHeadMatch =
        this.currentDiffTo === "WORKING" &&
        (isHead || (post && this.currentDiffFrom === post));
      const selected = exactRunMatch || workingHeadMatch;
      tr.classList.toggle("is-selected", selected);
      const diffBtn = tr.querySelector('[data-diff-action="1"]');
      if (diffBtn) {
        diffBtn.classList.toggle("is-active", exactRunMatch);
        diffBtn.setAttribute("aria-pressed", String(exactRunMatch));
        diffBtn.textContent = exactRunMatch ? "Viewing" : "Diff";
      }
    }
  }

  _renderDiff(data) {
    const rangeEl = document.getElementById("review-diff-range");
    const body = document.getElementById("review-diff-body");
    const latestBtn = document.getElementById("review-diff-latest-btn");

    this.currentDiffFrom = data.from_ref || null;
    this.currentDiffTo = data.to_ref || null;
    this._syncHistorySelection();

    if (data.to_ref === "WORKING") {
      rangeEl.classList.remove("mono-text");
      rangeEl.textContent = "HEAD → current edits";
      rangeEl.title = `${shortSha(data.from_ref)} → WORKING`;
    } else {
      rangeEl.classList.add("mono-text");
      rangeEl.textContent = `${shortSha(data.from_ref)} → ${shortSha(data.to_ref)}`;
      rangeEl.title = `${data.from_ref} → ${data.to_ref}`;
    }
    latestBtn.hidden = this.diffFrom === null && this.diffTo === null;
    body.replaceChildren();

    if (data.is_empty) {
      const p = document.createElement("p");
      p.className = "review-empty";
      p.textContent = "No L1 changes between the selected snapshots.";
      body.append(p);
      return;
    }

    const summaries = data.node_summaries || {};
    const addNodeGroup = (title, items, renderExtra = null) => {
      if (!items || items.length === 0) return;
      const sec = document.createElement("div");
      sec.className = "diff-group";
      const h = document.createElement("h3");
      h.className = "diff-group-title";
      h.textContent = `${title} · ${items.length}`;
      const ul = document.createElement("ul");
      ul.className = "diff-node-list";
      for (const item of items) {
        const nid = typeof item === "string" ? item : item.node_id;
        const info = summaries[nid];
        const li = document.createElement("li");
        li.className = "diff-node-row";
        const link = this._makeNodeLink(
          nid,
          info ? info.title : nid,
          info ? info.trust_tier : null
        );
        li.append(link);
        if (renderExtra) {
          const extraNode = renderExtra(item);
          if (extraNode) {
            li.append(extraNode);
          }
        }
        ul.append(li);
      }
      sec.append(h, ul);
      body.append(sec);
    };

    addNodeGroup("Nodes added", data.nodes_added);
    addNodeGroup("Nodes updated", data.nodes_updated, (u) => {
      const changes = Array.isArray(u.changes) ? u.changes : [];
      if (changes.length > 0) {
        const list = document.createElement("ul");
        list.className = "diff-change-list";
        for (const ch of changes) {
          const row = document.createElement("li");
          row.className = "diff-change-item";
          const sign = document.createElement("span");
          sign.className = "diff-change-sign";
          sign.textContent = "~";
          sign.setAttribute("aria-hidden", "true");
          const label = document.createElement("span");
          label.className = "diff-change-field";
          label.textContent = `${DIFF_FIELD_LABELS[ch.field] || ch.field}:`;
          const val = document.createElement("span");
          val.className = "diff-change-values";
          const beforeEl = document.createElement("span");
          beforeEl.className = "diff-val-before";
          beforeEl.textContent = formatDiffFieldValue(ch.field, ch.before);
          const arrowEl = document.createElement("span");
          arrowEl.className = "diff-val-arrow";
          arrowEl.textContent = "→";
          arrowEl.setAttribute("aria-hidden", "true");
          const afterEl = document.createElement("span");
          afterEl.className = "diff-val-after";
          afterEl.textContent = formatDiffFieldValue(ch.field, ch.after);
          val.append(beforeEl, arrowEl, afterEl);
          row.append(sign, label, val);
          list.append(row);
        }
        return list;
      }
      if (Array.isArray(u.fields) && u.fields.length > 0) {
        const span = document.createElement("span");
        span.className = "review-row-meta";
        span.textContent = u.fields
          .map((f) => DIFF_FIELD_LABELS[f] || f)
          .join(", ");
        return span;
      }
      return null;
    });
    addNodeGroup("Archived", data.nodes_archived);
    addNodeGroup("Merged", data.nodes_merged);

    const extraParts = [];
    if ((data.edges_changed || []).length > 0) {
      extraParts.push(`Edges changed: ${data.edges_changed.length}`);
    }
    if ((data.triggers_added || []).length > 0) {
      extraParts.push(`Triggers added: ${data.triggers_added.length}`);
    }
    if ((data.conflicts_added || []).length > 0) {
      extraParts.push(`Conflicts added: ${data.conflicts_added.length}`);
    }
    if ((data.distinct_pairs_added || []).length > 0) {
      extraParts.push(`Distinct pairs: ${data.distinct_pairs_added.length}`);
    }
    if (extraParts.length > 0) {
      const p = document.createElement("p");
      p.className = "review-row-meta";
      p.textContent = extraParts.join(" · ");
      body.append(p);
    }

    // Raw unified diff in quiet collapsed <details> (lazy-fetched on toggle, seq-guarded against races)
    const capturedDiffSeq = this._diffSeq;
    let localRawLoaded = Boolean(this.diffRawLoaded && data.raw_diff);
    const det = document.createElement("details");
    det.className = "inline-details inline-details-quiet history-footer-details";
    if (localRawLoaded) {
      det.open = true;
    }
    const sum = document.createElement("summary");
    sum.className = "inline-details-summary";
    const sumTitle = document.createElement("span");
    sumTitle.className = "inline-details-title";
    sumTitle.textContent = "Line-by-line diff (JSONL)";
    sum.append(sumTitle);

    const detBody = document.createElement("div");
    detBody.className = "inline-details-body";
    const pre = document.createElement("pre");
    pre.className = "code-preview";
    pre.textContent = data.raw_diff || "Expand to load text diff…";
    detBody.append(pre);
    det.append(sum, detBody);

    det.addEventListener("toggle", async () => {
      if (det.open && !localRawLoaded) {
        pre.textContent = "Loading unified diff…";
        try {
          const fullDiff = await getDiff({
            fromRef: data.from_ref,
            toRef: data.to_ref,
            raw: true,
          });
          if (capturedDiffSeq !== this._diffSeq || !det.isConnected) return;
          localRawLoaded = true;
          this.diffRawLoaded = true;
          pre.textContent = fullDiff.raw_diff || "(empty)";
        } catch (err) {
          if (capturedDiffSeq !== this._diffSeq || !det.isConnected) return;
          pre.textContent = `Load error: ${err.message}`;
        }
      }
    });

    body.append(det);
  }

  async _openRollbackPlanDialog(targetRef) {
    if (this._rollbackExecuting) return;
    const dialog = document.getElementById("rollback-dialog");
    const chk = document.getElementById("rollback-requeue-chk");
    const cancelBtn = document.getElementById("rollback-cancel-btn");
    chk.checked = true;
    chk.disabled = false;
    chk.title = "";
    cancelBtn.disabled = false;
    this.pendingRollbackPlan = null;
    this._rollbackTargetRef = targetRef;
    this._rollbackExecuting = false;
    if (!dialog.open) {
      dialog.showModal();
    }
    await this._refreshRollbackDialogPlan(targetRef, true);
  }

  async _refreshRollbackDialogPlan(ref, requeueEvents) {
    const dialog = document.getElementById("rollback-dialog");
    if (!dialog.open || this._rollbackExecuting) return;
    const seq = ++this._planSeq;
    const summaryEl = document.getElementById("rollback-plan-summary");
    const warnEl = document.getElementById("rollback-plan-warnings");
    const execBtn = document.getElementById("rollback-execute-btn");
    const chk = document.getElementById("rollback-requeue-chk");

    this.pendingRollbackPlan = null;
    summaryEl.textContent = "Calculating rollback plan…";
    warnEl.hidden = true;
    warnEl.replaceChildren();
    execBtn.disabled = true;

    try {
      const res = await planRollback({ ref, requeueEvents });
      if (seq !== this._planSeq || !dialog.open || this._rollbackExecuting) return;
      const plan = res.plan;
      this.pendingRollbackPlan = plan;

      const runsCount = (plan.sleep_run_ids_to_rollback || []).length;
      chk.disabled = runsCount === 0;
      chk.title =
        runsCount === 0 ? "No rolled-back Sleep runs to requeue events from" : "";

      const dl = document.createElement("dl");
      dl.className = "verify-grid";
      const addKv = (k, v) => {
        const item = document.createElement("div");
        item.className = "verify-item";
        const dt = document.createElement("dt");
        dt.textContent = k;
        const dd = document.createElement("dd");
        dd.textContent = String(v);
        item.append(dt, dd);
        dl.append(item);
      };
      addKv("Target snapshot", shortSha(plan.target_sha));
      addKv("Sleep runs rolled back", runsCount);
      addKv("Events → pending", plan.events_to_requeue_count);
      addKv(
        "Manual edits",
        plan.has_manual_changes ? "checkpoint will be saved" : "none"
      );

      const ruleP = document.createElement("p");
      ruleP.className = "review-row-meta";
      ruleP.textContent =
        ROLLBACK_RULE_LABELS[plan.matched_rule] || `Rule ${plan.matched_rule}`;

      summaryEl.replaceChildren(ruleP, dl);

      const warnings = Array.isArray(plan.warnings) ? plan.warnings : [];
      if (plan.has_manual_changes) {
        warnings.unshift(
          "Current unsaved manual L1 edits will be saved automatically into a separate commit: manual-checkpoint-before-rollback."
        );
      }
      if (warnings.length > 0) {
        warnEl.hidden = false;
        for (const w of warnings) {
          const p = document.createElement("p");
          p.className = "verify-msg verify-msg-warn";
          p.textContent = w;
          warnEl.append(p);
        }
      }
      execBtn.disabled = false;
    } catch (err) {
      if (seq !== this._planSeq || !dialog.open || this._rollbackExecuting) return;
      this.pendingRollbackPlan = null;
      summaryEl.textContent = `Failed to build rollback plan: ${err.message}`;
      execBtn.disabled = true;
    }
  }

  async _handleExecuteRollback() {
    if (!this.pendingRollbackPlan || this._rollbackExecuting) return;
    const plan = this.pendingRollbackPlan;
    const dialog = document.getElementById("rollback-dialog");
    const execBtn = document.getElementById("rollback-execute-btn");
    const cancelBtn = document.getElementById("rollback-cancel-btn");
    const chk = document.getElementById("rollback-requeue-chk");

    const execSeq = ++this._execSeq;
    this._rollbackExecuting = true;
    this._planSeq += 1;
    execBtn.disabled = true;
    cancelBtn.disabled = true;
    chk.disabled = true;

    try {
      const res = await executeRollback({
        targetSha: plan.target_sha,
        requeueEvents: Boolean(plan.requeue_events),
      });
      if (execSeq !== this._execSeq) return;
      this._rollbackExecuting = false;
      if (dialog.open) dialog.close("executed");
      this.diffFrom = null;
      this.diffTo = null;
      this.onToast(
        `Rollback complete (${shortSha(res.rollback_commit_ref)}): ${res.requeued_events_count} events requeued`,
        "ok"
      );
      await this.refreshActiveAfterMutation();
    } catch (err) {
      if (execSeq !== this._execSeq) return;
      this._rollbackExecuting = false;
      execBtn.disabled = false;
      cancelBtn.disabled = false;
      chk.disabled = (plan.sleep_run_ids_to_rollback || []).length === 0;
      this.onToast(err.message, "error");
    }
  }

  _makeNodeLink(nodeId, title, tier) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "node-link-btn";
    btn.textContent = title || nodeId;
    btn.title = nodeId;
    btn.addEventListener("click", () => {
      this.onOpenNode(nodeId);
    });
    if (!tier) return btn;

    const wrap = document.createElement("span");
    wrap.className = "node-title-group";
    const tag = document.createElement("span");
    tag.className = "tier-tag";
    tag.textContent = TIER_LABELS[tier] || tier;
    tag.title = TIER_TITLES[tier] || tier;
    wrap.append(btn, tag);
    return wrap;
  }
}
