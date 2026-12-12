import * as CodoxearUrls from "./app_application.js";
const perfWindow = 200;
  const perfSamples = new Map();

  function pushSample(name, valueMs) {
    if (!(valueMs >= 0)) return;
    const arr = perfSamples.get(name) || [];
    arr.push(valueMs);
    if (arr.length > perfWindow) arr.splice(0, arr.length - perfWindow);
    perfSamples.set(name, arr);
  }

  function percentile(sorted, p) {
    if (!sorted.length) return 0;
    if (sorted.length === 1) return sorted[0];
    const pos = Math.max(0, Math.min(1, p)) * (sorted.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, sorted.length - 1);
    const frac = pos - lo;
    return sorted[lo] * (1 - frac) + sorted[hi] * frac;
  }

  function summarize() {
    const out = {};
    for (const [k, arr] of perfSamples.entries()) {
      if (!arr.length) continue;
      const s = arr.slice().sort((a, b) => a - b);
      out[k] = {
        count: s.length,
        p50_ms: Math.round(percentile(s, 0.5) * 100) / 100,
        p95_ms: Math.round(percentile(s, 0.95) * 100) / 100,
        max_ms: Math.round(s[s.length - 1] * 100) / 100,
        last_ms: Math.round(arr[arr.length - 1] * 100) / 100,
      };
    }
    return out;
  }

  const codoxearPerfHelpers = { pushSample, summarize };

  const apiEtags = new Map();
  const API_NOT_MODIFIED = Symbol("api.notModified");
  const API_RESPONSE_STALE = Symbol("api.responseStale");

  const API_TRANSPORT_LIVE = "live";
  const API_TRANSPORT_STALE = "stale";
  const API_TRANSPORT_FAILED = "failed";

  // Connection state belongs to the client, not to whichever session's request
  // happens to run: every response here is transport evidence, so a session
  // switch, a file read, or a send updates the indicator as promptly as a poll
  // tick does. This layer is the only producer of that evidence.
  let transportReporter = null;
  let restLockHandler = null;
  let restLockNotified = false;
  function setRestLockHandler(handler) { restLockHandler = typeof handler === "function" ? handler : null; }
  function resetRestLock() { restLockNotified = false; }
  function claimRestLock() { restLockNotified = true; }

  function setTransportReporter(reporter) {
    transportReporter = typeof reporter === "function" ? reporter : null;
  }

  function reportTransport(kind) {
    if (!transportReporter) return;
    try {
      transportReporter(kind);
    } catch (error) {
      // A broken reporter must never turn into a failed request.
      console.error("api: transport reporter failed", error);
    }
  }

  function apiResponseNotModified(obj) {
    return !!(obj && obj[API_NOT_MODIFIED]);
  }

  // True when the service worker answered from its offline cache instead of
  // the server (marked with X-Codoxear-Stale). The payload is cached data
  // whatever the mark's reason, so callers must not treat it as fresh.
  function apiResponseStale(obj) {
    return !!(obj && obj[API_RESPONSE_STALE]);
  }

  function clearApiCache() {
    apiEtags.clear();
  }

  const RESPONSE_BODY_TIMEOUT_MS = 60000;

  // fetch() reports download progress and nothing about the request body, so a
  // multi-megabyte upload on a slow link is silent for its whole duration. This
  // path exists only for callers that asked to observe those bytes. Everything
  // afterwards (headers, status, JSON, errors, transport reporting) reads the
  // same response shape, so the fetch contract is unchanged for every other
  // caller and for the upload's own outcome handling.
  function transportError(message, name) {
    const error = new TypeError(message);
    error.name = name;
    return error;
  }

  function uploadWithProgress(url, {
    method, headers: requestHeaders, body, signal, onUploadProgress, onResponseHeaders,
  }) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      let settled = false;
      const finish = (fn, value) => {
        if (settled) return;
        settled = true;
        signal?.removeEventListener("abort", onAbort);
        fn(value);
      };
      const onAbort = () => {
        try { xhr.abort(); } catch (_) {}
        finish(reject, Object.assign(new Error("Request cancelled"), { name: "AbortError" }));
      };
      if (signal && signal.aborted) return onAbort();
      // No timeout while the body is in flight: the same rule as the fetch path,
      // which arms its response budget only after headers arrive.
      xhr.open(method, url, true);
      xhr.timeout = 0;
      xhr.withCredentials = true;
      for (const [name, value] of Object.entries(requestHeaders)) {
        try { xhr.setRequestHeader(name, value); } catch (_) { /* Non-settable header: fetch would reject; the server sees the same absence. */ }
      }
      if (xhr.upload) {
        xhr.upload.onprogress = (event) => {
          if (settled || !onUploadProgress) return;
          const total = event.lengthComputable && event.total > 0 ? event.total : 0;
          try {
            onUploadProgress({ sent: event.loaded, total });
          } catch (error) {
            // A reporting failure must never fail the transfer.
            console.error("api: upload progress reporter failed", error);
          }
        };
      }
      xhr.onreadystatechange = () => {
        // Response headers are in: the request body has been delivered, which
        // is the exact moment the caller's upload phase ends and the server's
        // confirmation phase begins.
        if (xhr.readyState !== XMLHttpRequest.HEADERS_RECEIVED || onResponseHeaders == null) return;
        const report = onResponseHeaders;
        onResponseHeaders = null;
        try { report(); } catch (error) { console.error("api: response reporter failed", error); }
      };
      xhr.onload = () => {
        const responseText = xhr.responseText;
        // Same shape the fetch path reads: a synchronous status/header surface
        // plus an awaitable body, so the shared parsing below is one code path.
        finish(resolve, {
          ok: xhr.status >= 200 && xhr.status < 300,
          status: xhr.status,
          text: () => Promise.resolve(responseText),
          header: (name) => xhr.getResponseHeader(name),
        });
      };
      xhr.onerror = () => finish(reject, transportError("Network request failed", "TypeError"));
      xhr.onabort = () => finish(reject, Object.assign(new Error("Request cancelled"), { name: "AbortError" }));
      xhr.ontimeout = () => finish(reject, requestTimeout());
      signal?.addEventListener("abort", onAbort, { once: true });
      xhr.send(body ?? null);
    });
  }

  function requestTimeout() {
    return Object.assign(new Error("Request deadline exceeded"), { name: "TimeoutError", code: "REQUEST_TIMEOUT" });
  }

  async function api(path, { method = "GET", body, rawBody, headers, cache, signal, timeoutMs, onUploadProgress, onUploadSent } = {}) {
    if (body !== undefined && rawBody !== undefined) throw new TypeError("body and rawBody are mutually exclusive");
    if (onUploadProgress !== undefined && rawBody === undefined) throw new TypeError("onUploadProgress requires rawBody");
    if (timeoutMs !== undefined && !(Number.isFinite(timeoutMs) && timeoutMs > 0)) {
      throw new TypeError("timeoutMs must be a positive finite duration");
    }
    const t0 = performance.now();
    const rawPath = String(path ?? "");
    // Completion results are ephemeral keystroke reads, never offline snapshots.
    // The restate source belongs to the same class for a stronger reason: its
    // answer is not rendered but *sent*, so a cache-served copy (the worker
    // falls back to the exact-URL body when a read is unconfirmed) would quote
    // a request that is no longer the last one, silently.
    const authoritative = /\/(?:attachments\/upload-status|file\/complete|messages\/last-user)(?:\?|$)/.test(rawPath);
    const cacheMode = authoritative ? "no-store" : cache;
    // The session-list URL may carry the selected session so only its row
    // ships the backend command inventory; the ETag channel is keyed by the
    // whole URL, so the cache check must ignore the query.
    const sessionsListPath = rawPath.split("?")[0] === "/api/sessions";
    const cacheableSessionsRequest = method === "GET" && sessionsListPath && cacheMode !== "no-store";
    const requestHeaders = {};
    // Keep a plain header record for existing callers, accepting Headers and tuples too.
    if (headers) {
      const entries = typeof headers[Symbol.iterator] === "function" ? headers : Object.entries(headers);
      for (const [name, value] of entries) requestHeaders[name] = value;
    }
    const hasHeader = (name) => Object.keys(requestHeaders).some((key) => key.toLowerCase() === name.toLowerCase());
    const opts = { method, headers: requestHeaders, signal };
    if (cacheMode !== undefined) opts.cache = cacheMode;
    if (cacheableSessionsRequest && apiEtags.has(rawPath) && !hasHeader("If-None-Match")) {
      requestHeaders["If-None-Match"] = apiEtags.get(rawPath).etag;
    }
    if (body !== undefined) {
      if (!hasHeader("Content-Type")) requestHeaders["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    } else if (rawBody !== undefined) {
      if (!hasHeader("Content-Type")) requestHeaders["Content-Type"] = "application/octet-stream";
      opts.body = rawBody;
    }
    const url = CodoxearUrls.resolveAppUrl(path);
    // GET reads have a finite total lifecycle. Uploads may take minutes: their
    // default response-body budget starts only after response headers arrive.
    const controller = new AbortController();
    opts.signal = controller.signal;
    let timer, timedOut = false, rejectDeadline;
    const deadline = new Promise((_resolve, reject) => { rejectDeadline = reject; });
    const armDeadline = (ms) => {
      timer = setTimeout(() => {
        timedOut = true;
        rejectDeadline(requestTimeout());
        controller.abort();
      }, ms);
    };
    const cancel = () => {
      controller.abort();
      rejectDeadline(Object.assign(new Error("Request cancelled"), { name: "AbortError" }));
    };
    if (signal) {
      signal.addEventListener("abort", cancel, { once: true });
      if (signal.aborted) cancel();
    }
    const totalTimeoutMs = timeoutMs ?? (method === "GET" ? RESPONSE_BODY_TIMEOUT_MS : undefined);
    if (totalTimeoutMs !== undefined) armDeadline(totalTimeoutMs);
    let res, stale, responseComplete = false;
    try {
      // Both transports race the delivery deadline, so an abort or a timeout
      // settles the request (and no rejected deadline is left unobserved).
      res = await Promise.race([
        onUploadProgress
          ? uploadWithProgress(url, {
            method, headers: requestHeaders, body: opts.body, signal, onUploadProgress,
            onResponseHeaders: typeof onUploadSent === "function" ? onUploadSent : null,
          })
          : fetch(url, opts),
        deadline,
      ]);
      if (onUploadProgress && totalTimeoutMs === undefined) armDeadline(RESPONSE_BODY_TIMEOUT_MS);
      stale = res.header ? res.header("X-Codoxear-Stale") : res.headers.get("X-Codoxear-Stale");
      const transport = res.header ? res.header("X-Codoxear-Transport") : res.headers.get("X-Codoxear-Transport");
      if (transport === "deadline" || transport === "capacity") {
        if (transport === "deadline") throw requestTimeout();
        throw Object.assign(new Error("Retained read capacity exhausted"), { name: "ReadCapacityError", code: "READ_CAPACITY" });
      }
      if (!res.header && totalTimeoutMs === undefined && res.body) armDeadline(RESPONSE_BODY_TIMEOUT_MS);
      const txt = await Promise.race([res.text(), deadline]);
      responseComplete = true;
      // Complete bytes prove contact, regardless of HTTP status or JSON validity.
      // Cached bytes only describe freshness; only failure-backed/offline cache
      // marks feed the connection indicator. A delivery timeout is no verdict.
      if (!stale) reportTransport(API_TRANSPORT_LIVE);
      else if (stale === "offline" || stale === "suspect") reportTransport(API_TRANSPORT_STALE);
      const dt = performance.now() - t0;
      if (sessionsListPath && method === "GET") codoxearPerfHelpers.pushSample("api_sessions_ms", dt);
      else if (rawPath.includes("/messages") && method === "GET") {
        codoxearPerfHelpers.pushSample(rawPath.includes("init=1") ? "api_messages_init_ms" : "api_messages_poll_ms", dt);
      }
      if (res.status === 304 && cacheableSessionsRequest && apiEtags.has(rawPath)) {
        const cached = JSON.parse(apiEtags.get(rawPath).text);
        Object.defineProperty(cached, API_NOT_MODIFIED, { value: true });
        if (stale) Object.defineProperty(cached, API_RESPONSE_STALE, { value: true });
        return cached;
      }
      let obj;
      try {
        obj = JSON.parse(txt);
      } catch (error) {
        console.error("api: invalid json response", { path, url, method, status: res.status, txt });
        // Preserve SyntaxError identity and upstream HTTP/body diagnostics. A
        // successful HTTP status still cannot confirm an upload's commit JSON.
        const snippet = String(txt || "").replace(/\s+/g, " ").trim().slice(0, 120);
        error.status = res.status;
        error.rawText = txt;
        error.message = `HTTP ${res.status} · response was not JSON${snippet ? `: ${snippet}` : " (empty body)"}`;
        throw error;
      }
      if (res.status === 423 && obj.error === "rest" && !restLockNotified && restLockHandler) {
        restLockNotified = true;
        try { restLockHandler(obj.rest); } catch (error) { console.error("rest lock handler failed", error); }
      }
      if (!res.ok) throw Object.assign(new Error(obj.error || "request failed"), { status: res.status, obj });
      if (stale && obj && typeof obj === "object") Object.defineProperty(obj, API_RESPONSE_STALE, { value: true });
      const etag = cacheableSessionsRequest && !stale ? res.headers.get("ETag") : null;
      if (etag) apiEtags.set(rawPath, { etag, text: txt });
      return obj;
    } catch (error) {
      // Body stream failures count just like fetch failures; HTTP/JSON errors,
      // caller cancellation and our own delivery deadline do not imply outage.
      if (timedOut) throw requestTimeout();
      if (!responseComplete && !onUploadProgress && !stale && !signal?.aborted && error?.name !== "AbortError" && error?.name !== "TimeoutError"
          && error?.name !== "ReadCapacityError" && !error?.status && error?.name !== "SyntaxError") {
        reportTransport(API_TRANSPORT_FAILED);
      }
      throw error;
    } finally {
      if (timer !== undefined) clearTimeout(timer);
      signal?.removeEventListener("abort", cancel);
    }
  }

export { pushSample, summarize, api, apiResponseNotModified, apiResponseStale, clearApiCache, setTransportReporter, setRestLockHandler, resetRestLock, claimRestLock };
