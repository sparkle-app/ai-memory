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
