/**
 * Minimal fetch wrapper with per-process CSRF token and unified error translation.
 */

function readCsrfToken() {
  const meta = document.querySelector('meta[name="csrf-token"]');
  return meta ? meta.getAttribute("content") || "" : "";
}

export class ApiError extends Error {
  constructor(status, code, message, details = {}) {
    super(message || `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.code = code || "api_error";
    this.details = details;
  }
}

export async function apiRequest(method, path, body = undefined, { signal } = {}) {
  const headers = {
    Accept: "application/json",
  };
  const isMutation = method !== "GET" && method !== "HEAD";
  if (isMutation) {
    headers["X-AI-Memory-Token"] = readCsrfToken();
  }

  const options = {
    method,
    headers,
    credentials: "same-origin",
  };
  if (signal) {
    options.signal = signal;
  }

  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }

  const response = await fetch(path, options);
  let payload = null;
  try {
    payload = await response.json();
  } catch (_) {
    payload = null;
  }

  if (!response.ok || (payload && payload.ok === false)) {
    const code = payload && payload.code ? payload.code : `http_${response.status}`;
    const msg =
      (payload && payload.message) ||
      `Запрос завершился с ошибкой HTTP ${response.status}`;
    const details = (payload && payload.details) || {};
    throw new ApiError(response.status, code, msg, details);
  }

  return payload;
}

export function getStatus() {
  return apiRequest("GET", "/api/v1/status");
}

export function initProfile() {
  return apiRequest("POST", "/api/v1/profile/init", {});
}

export function getConfig() {
  return apiRequest("GET", "/api/v1/config");
}

export function saveConfigFile(payload) {
  return apiRequest("PUT", "/api/v1/config/file", payload);
}

export function patchRuntimeSettings(updates) {
  return apiRequest("PATCH", "/api/v1/config/runtime", { updates });
}

export function probeLlm(payload, { signal } = {}) {
  return apiRequest("POST", "/api/v1/llm/probe", payload, { signal });
}

export function encodeAsciiJsonHeader(obj) {
  return JSON.stringify(obj).replace(/[\u007f-\uffff]/g, (ch) => {
    return `\\u${ch.charCodeAt(0).toString(16).padStart(4, "0")}`;
  });
}

export function apiUploadBinary(
  path,
  file,
  { extraHeaders = {}, onProgress = null, signal = null } = {}
) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", path, true);
    xhr.responseType = "text";
    xhr.setRequestHeader("Accept", "application/json");
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.setRequestHeader("X-AI-Memory-Token", readCsrfToken());
    for (const [k, v] of Object.entries(extraHeaders)) {
      if (v !== undefined && v !== null && v !== "") {
        xhr.setRequestHeader(k, String(v));
      }
    }

    const onAbort = () => {
      xhr.abort();
    };
    if (signal) {
      if (signal.aborted) {
        reject(new DOMException("Aborted", "AbortError"));
        return;
      }
      signal.addEventListener("abort", onAbort, { once: true });
    }

    const cleanup = () => {
      if (signal) {
        signal.removeEventListener("abort", onAbort);
      }
    };

    if (typeof onProgress === "function") {
      xhr.upload.addEventListener("progress", (evt) => {
        if (evt.lengthComputable && evt.total > 0) {
          onProgress(evt.loaded, evt.total);
        }
      });
    }

    xhr.addEventListener("load", () => {
      cleanup();
      let payload = null;
      try {
        payload = xhr.responseText ? JSON.parse(xhr.responseText) : null;
      } catch (_) {
        payload = null;
      }
      if (xhr.status < 200 || xhr.status >= 300 || (payload && payload.ok === false)) {
        const code = (payload && payload.code) || `http_${xhr.status}`;
        const msg =
          (payload && payload.message) ||
          `Запрос завершился с ошибкой HTTP ${xhr.status}`;
        const details = (payload && payload.details) || {};
        reject(new ApiError(xhr.status, code, msg, details));
        return;
      }
      resolve(payload);
    });

    xhr.addEventListener("error", () => {
      cleanup();
      reject(new ApiError(0, "network_error", "Сетевая ошибка при передаче файла"));
    });

    xhr.addEventListener("abort", () => {
      cleanup();
      reject(new DOMException("Aborted", "AbortError"));
    });

    xhr.send(file);
  });
}

export function verifyProfile({ signal } = {}) {
  return apiRequest("GET", "/api/v1/profile/verify", undefined, { signal });
}

export async function downloadProfileExport({ bundle = false } = {}) {
  const url = `/api/v1/profile/export?bundle=${bundle ? "1" : "0"}`;
  const response = await fetch(url, {
    method: "GET",
    credentials: "same-origin",
  });
  if (!response.ok) {
    let payload = null;
    try {
      payload = await response.json();
    } catch (_) {
      payload = null;
    }
    const code = (payload && payload.code) || `http_${response.status}`;
    const msg =
      (payload && payload.message) ||
      `Не удалось скачать бэкап (HTTP ${response.status})`;
    const details = (payload && payload.details) || {};
    throw new ApiError(response.status, code, msg, details);
  }

  const disp = response.headers.get("Content-Disposition") || "";
  const match = disp.match(/filename="([^"]+)"/);
  const filename = match ? match[1] : bundle ? "ai-memory-backup.zip" : "ai-memory-backup.db";
  const blob = await response.blob();
  const objUrl = URL.createObjectURL(blob);
  try {
    const link = document.createElement("a");
    link.href = objUrl;
    link.download = filename;
    document.body.append(link);
    link.click();
    link.remove();
  } finally {
    window.setTimeout(() => URL.revokeObjectURL(objUrl), 2000);
  }
  return { filename, sizeBytes: blob.size };
}

export function attachProfileFile(file, { force = false, onProgress, signal } = {}) {
  const qs = new URLSearchParams({
    filename: file.name || "profile.db",
    force: force ? "1" : "0",
  });
  return apiUploadBinary(`/api/v1/profile/attach?${qs.toString()}`, file, {
    onProgress,
    signal,
  });
}

function buildImportQuery(
  file,
  { format = "auto", seqMode = "turns", startSleep = false } = {}
) {
  const qs = new URLSearchParams({
    filename: file.name || "dialogue.md",
    format,
  });
  if (seqMode) {
    qs.set("seq_mode", seqMode);
  }
  if (startSleep) {
    qs.set("start_sleep", "1");
  }
  return qs.toString();
}

export function importPreviewFile(
  file,
  { format = "auto", seqMode = "turns", speakerMap = null, onProgress, signal } = {}
) {
  const extraHeaders = {};
  if (speakerMap && Object.keys(speakerMap).length > 0) {
    extraHeaders["X-Speaker-Map"] = encodeAsciiJsonHeader(speakerMap);
  }
  return apiUploadBinary(
    `/api/v1/import/preview?${buildImportQuery(file, { format, seqMode })}`,
    file,
    { extraHeaders, onProgress, signal }
  );
}

export function importApplyFile(
  file,
  {
    format = "auto",
    seqMode = "turns",
    speakerMap = null,
    startSleep = false,
    onProgress,
    signal,
  } = {}
) {
  const extraHeaders = {};
  if (speakerMap && Object.keys(speakerMap).length > 0) {
    extraHeaders["X-Speaker-Map"] = encodeAsciiJsonHeader(speakerMap);
  }
  return apiUploadBinary(
    `/api/v1/import/apply?${buildImportQuery(file, { format, seqMode, startSleep })}`,
    file,
    { extraHeaders, onProgress, signal }
  );
}

// --- Stage U3: Jobs polling, Sessions, Chat turns, TurnTrace, Background Sleep ---

export function getActiveJobs({ signal } = {}) {
  return apiRequest("GET", "/api/v1/jobs/active", undefined, { signal });
}

export function getJob(jobId, { signal } = {}) {
  return apiRequest(
    "GET",
    `/api/v1/jobs/${encodeURIComponent(jobId)}`,
    undefined,
    { signal }
  );
}

export function cancelJob(jobId) {
  return apiRequest("POST", `/api/v1/jobs/${encodeURIComponent(jobId)}/cancel`, {});
}

export function listSessions({ limit = 50, signal } = {}) {
  return apiRequest("GET", `/api/v1/sessions?limit=${encodeURIComponent(limit)}`, undefined, {
    signal,
  });
}

export function getSessionMessages(sessionId, { limit = 200, signal } = {}) {
  return apiRequest(
    "GET",
    `/api/v1/sessions/${encodeURIComponent(sessionId)}/messages?limit=${encodeURIComponent(limit)}`,
    undefined,
    { signal }
  );
}

export function startChatTurn({ sessionId, message, noMemory = false, projectionMode = null }) {
  const payload = {
    session_id: sessionId,
    message,
    no_memory: Boolean(noMemory),
  };
  if (projectionMode) {
    payload.projection_mode = projectionMode;
  }
  return apiRequest("POST", "/api/v1/chat/turns", payload);
}

export function getTurnTrace(assistantEventId, { signal } = {}) {
  return apiRequest(
    "GET",
    `/api/v1/traces/${encodeURIComponent(assistantEventId)}`,
    undefined,
    { signal }
  );
}

export function getSleepPlan({ maxBatches = null, signal } = {}) {
  const qs = maxBatches ? `?max_batches=${encodeURIComponent(maxBatches)}` : "";
  return apiRequest("GET", `/api/v1/sleep/plan${qs}`, undefined, { signal });
}

export function startSleep({
  maxBatches = null,
  forceForgetting = false,
  recompressPreset = null,
} = {}) {
  const payload = {
    force_forgetting: Boolean(forceForgetting),
  };
  if (maxBatches !== null && maxBatches !== undefined && maxBatches !== "") {
    payload.max_batches = maxBatches;
  }
  if (recompressPreset) {
    payload.recompress_preset = recompressPreset;
  }
  return apiRequest("POST", "/api/v1/sleep/start", payload);
}
