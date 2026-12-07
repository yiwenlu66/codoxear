/* Foreground live-tail read acknowledgment for completed assistant replies.
 *
 * Acknowledgment is strictly bounded to the rendered transcript view's
 * committed live-tail horizon (`transcriptView().committedHorizon()`), never
 * the active transport cursor. Public session listings remain the sole writer
 * of `unread_count`: this controller never optimistically forces a count to 0;
 * on HTTP 200 it triggers `refreshSessions()` when unread replies are shown so
 * the authoritative listing reflects the new server watermark immediately. */

function requireFunction(value, name) {
  if (typeof value !== "function") throw new TypeError(`unread ack dependency missing: ${name}`);
  return value;
}

function requireObject(value, name) {
  if (!value || typeof value !== "object") throw new TypeError(`unread ack dependency missing: ${name}`);
  return value;
}

function createUnreadAckController(options = {}) {
  if (!options || typeof options !== "object") throw new TypeError("unread ack dependency missing: options");
  const sessionState = requireObject(options.sessionState, "sessionState");
  requireFunction(sessionState.get, "sessionState.get");
  requireFunction(sessionState.subscribe, "sessionState.subscribe");
  const sessionCatalog = requireObject(options.sessionCatalog, "sessionCatalog");
  requireFunction(sessionCatalog.get, "sessionCatalog.get");
  requireFunction(sessionCatalog.subscribe, "sessionCatalog.subscribe");
  const transcriptView = requireFunction(options.transcriptView, "transcriptView");
  const transcriptScrollRuntime = requireObject(options.transcriptScrollRuntime, "transcriptScrollRuntime");
  requireFunction(transcriptScrollRuntime.isAtLiveTail, "transcriptScrollRuntime.isAtLiveTail");
  requireFunction(transcriptScrollRuntime.subscribeLiveTail, "transcriptScrollRuntime.subscribeLiveTail");
  const transcriptPositionController = requireObject(options.transcriptPositionController, "transcriptPositionController");
  requireFunction(transcriptPositionController.snapshot, "transcriptPositionController.snapshot");
  requireFunction(transcriptPositionController.subscribeRestore, "transcriptPositionController.subscribeRestore");
  const activeTranscriptSnapshot = requireFunction(options.activeTranscriptSnapshot, "activeTranscriptSnapshot");
  const modalPolicyController = requireObject(options.modalPolicyController, "modalPolicyController");
  requireFunction(modalPolicyController.isIsolated, "modalPolicyController.isIsolated");
  requireFunction(modalPolicyController.subscribeVisibility, "modalPolicyController.subscribeVisibility");
  const subscribeSidebarOpen = requireFunction(options.subscribeSidebarOpen, "subscribeSidebarOpen");
  const isSidebarCoveringTranscript = requireFunction(options.isSidebarCoveringTranscript, "isSidebarCoveringTranscript");
  const documentTarget = requireObject(options.documentTarget, "documentTarget");
  const windowTarget = requireObject(options.windowTarget, "windowTarget");
  const addAppEvent = requireFunction(options.addAppEvent, "addAppEvent");
  const browserOffline = requireFunction(options.browserOffline, "browserOffline");
  const isAppDisposed = requireFunction(options.isAppDisposed, "isAppDisposed");
  const api = requireFunction(options.api, "api");
  const refreshSessions = requireFunction(options.refreshSessions, "refreshSessions");
  const handleAuthLoss = requireFunction(options.handleAuthLoss, "handleAuthLoss");
  const scheduleMicrotask = typeof options.scheduleMicrotask === "function"
    ? options.scheduleMicrotask
    : (callback) => {
      if (typeof queueMicrotask === "function") queueMicrotask(callback);
      else Promise.resolve().then(callback);
    };
  const setTimeoutFn = typeof options.setTimeout === "function"
    ? options.setTimeout
    : (...args) => globalThis.setTimeout(...args);
  const clearTimeoutFn = typeof options.clearTimeout === "function"
    ? options.clearTimeout
    : (...args) => globalThis.clearTimeout(...args);
  const retryDelaysMs = Array.isArray(options.retryDelaysMs)
    ? options.retryDelaysMs.filter((ms) => Number.isFinite(ms) && ms >= 0)
    : [2000, 5000, 15000];
  const consoleWarn = typeof options.consoleWarn === "function" ? options.consoleWarn : null;

  const ackedCursorByScope = new Map();
  const ackedFinalCursorByScope = new Map();
  const invalidCursorByScope = new Map();
  let inFlight = null;
  let scheduled = false;
  let failedAttempt = null;
  let retryTimer = null;
  let disposed = false;

  function clearRetryTimer() {
    if (retryTimer === null) return;
    clearTimeoutFn(retryTimer);
    retryTimer = null;
  }

  function clearRetryState() {
    clearRetryTimer();
    failedAttempt = null;
  }

  function armRetryTimer(delayMs) {
    clearRetryTimer();
    if (disposed || isAppDisposed()) return;
    retryTimer = setTimeoutFn(() => {
      retryTimer = null;
      if (disposed || isAppDisposed()) return;
      evaluateNow();
    }, delayMs);
  }

  function scopeKey(sessionId, transcriptKey) {
    return `${sessionId}\0${transcriptKey || ""}`;
  }

  function currentCatalogSession(sessionId) {
    const index = sessionCatalog.get("sessionIndex");
    return index && typeof index.get === "function" ? index.get(sessionId) || null : null;
  }

  function resolveCandidate() {
    if (disposed || isAppDisposed()) return null;
    if (documentTarget.visibilityState !== "visible") return null;
    if (browserOffline()) return null;
    if (modalPolicyController.isIsolated()) return null;
    if (isSidebarCoveringTranscript()) return null;
    const position = transcriptPositionController.snapshot();
    if (position && position.restoringAnchor) return null;
    if (!transcriptScrollRuntime.isAtLiveTail()) return null;

    const view = transcriptView();
    const horizon = view && typeof view.committedHorizon === "function" ? view.committedHorizon() : null;
    if (!horizon || !horizon.sessionId || !horizon.liveCursor) return null;
    const selected = sessionState.get("selected");
    if (!selected || selected !== horizon.sessionId) return null;

    const active = activeTranscriptSnapshot();
    if (!active || active.state !== "bound") return null;
    if (horizon.transcriptKey && active.key && active.key !== horizon.transcriptKey) return null;

    const session = currentCatalogSession(selected);
    if (!session) return null;
    if (typeof session.unread_count !== "number" || !Number.isFinite(session.unread_count)) return null;
    const sessionThreadId = typeof session.thread_id === "string" ? session.thread_id.trim() : "";
    const activeThreadId = typeof active.threadId === "string" ? active.threadId.trim() : "";
    if (sessionThreadId && activeThreadId && sessionThreadId !== activeThreadId) return null;
    const sessionLogPath = typeof session.log_path === "string" ? session.log_path.trim() : "";
    const activeLogPath = typeof active.logPath === "string" ? active.logPath.trim() : "";
    if (sessionLogPath && activeLogPath && sessionLogPath !== activeLogPath) return null;

    const key = scopeKey(selected, active.key || horizon.transcriptKey);
    if (ackedCursorByScope.get(key) === horizon.liveCursor) return null;
    if (invalidCursorByScope.get(key) === horizon.liveCursor) return null;

    const unreadCount = Math.floor(session.unread_count);
    const hasUnread = unreadCount > 0;
    const finalReplyCursor = typeof horizon.finalReplyCursor === "string" && horizon.finalReplyCursor.trim()
      ? horizon.finalReplyCursor.trim()
      : null;
    const hasUnackedFinal = Boolean(finalReplyCursor && ackedFinalCursorByScope.get(key) !== finalReplyCursor);
    if (!hasUnread && !hasUnackedFinal) return null;

    return Object.freeze({
      sessionId: selected,
      scope: key,
      liveCursor: horizon.liveCursor,
      finalReplyCursor,
      hadUnread: hasUnread,
    });
  }

  function evaluateNow() {
    scheduled = false;
    if (disposed || isAppDisposed() || inFlight) return false;
    const candidate = resolveCandidate();
    if (!candidate) {
      clearRetryTimer();
      return false;
    }
    const sameFailed = Boolean(
      failedAttempt
      && failedAttempt.scope === candidate.scope
      && failedAttempt.liveCursor === candidate.liveCursor,
    );
    if (sameFailed) {
      if (retryTimer !== null) return false;
      if (failedAttempt.count > retryDelaysMs.length) return false;
    } else if (failedAttempt) {
      clearRetryState();
    }

    inFlight = candidate;
    let shouldReschedule = false;
    let transientFailure = false;
    let authLost = false;
    void Promise.resolve()
      .then(() => api(`/api/sessions/${candidate.sessionId}/read`, {
        method: "POST",
        body: { live_cursor: candidate.liveCursor },
      }))
      .then(() => {
        if (disposed || isAppDisposed()) return;
        ackedCursorByScope.set(candidate.scope, candidate.liveCursor);
        if (candidate.finalReplyCursor) ackedFinalCursorByScope.set(candidate.scope, candidate.finalReplyCursor);
        invalidCursorByScope.delete(candidate.scope);
        clearRetryState();
        shouldReschedule = true;
        const latest = currentCatalogSession(candidate.sessionId);
        const latestUnread = latest && typeof latest.unread_count === "number" ? Math.floor(latest.unread_count) : 0;
        if (candidate.hadUnread || (Number.isFinite(latestUnread) && latestUnread > 0)) {
          void Promise.resolve(refreshSessions()).catch((error) => {
            if (error && error.status === 401) handleAuthLoss();
            else if (consoleWarn) consoleWarn("unread ack refreshSessions failed", error);
          });
        }
      })
      .catch((error) => {
        if (disposed || isAppDisposed()) return;
        if (error && error.status === 401) {
          clearRetryState();
          authLost = true;
          handleAuthLoss();
          return;
        }
        if (error && (error.status === 400 || error.status === 409)) {
          invalidCursorByScope.set(candidate.scope, candidate.liveCursor);
          clearRetryState();
          shouldReschedule = true;
          return;
        }
        transientFailure = true;
        const prevCount = failedAttempt
          && failedAttempt.scope === candidate.scope
          && failedAttempt.liveCursor === candidate.liveCursor
          ? failedAttempt.count
          : 0;
        failedAttempt = { scope: candidate.scope, liveCursor: candidate.liveCursor, count: prevCount + 1 };
        if (consoleWarn) consoleWarn("unread ack request failed", error);
      })
      .finally(() => {
        if (inFlight === candidate) inFlight = null;
        if (disposed || isAppDisposed() || authLost) return;
        if (shouldReschedule) {
          schedule();
          return;
        }
        if (!transientFailure) return;
        const next = resolveCandidate();
        if (!next) {
          clearRetryTimer();
          return;
        }
        if (next.scope !== candidate.scope || next.liveCursor !== candidate.liveCursor) {
          clearRetryState();
          schedule();
          return;
        }
        if (failedAttempt && failedAttempt.count <= retryDelaysMs.length) {
          armRetryTimer(retryDelaysMs[failedAttempt.count - 1]);
        }
      });
    return true;
  }

  function schedule() {
    if (disposed || isAppDisposed() || scheduled) return;
    scheduled = true;
    scheduleMicrotask(() => {
      if (!scheduled) return;
      evaluateNow();
    });
  }

  const unsubscribers = [];
  const view = transcriptView();
  if (view && typeof view.subscribeCommittedHorizon === "function") {
    unsubscribers.push(view.subscribeCommittedHorizon(() => schedule()));
  }
  unsubscribers.push(transcriptScrollRuntime.subscribeLiveTail(() => schedule()));
  unsubscribers.push(transcriptPositionController.subscribeRestore(() => schedule()));
  unsubscribers.push(modalPolicyController.subscribeVisibility(() => schedule()));
  unsubscribers.push(subscribeSidebarOpen(() => schedule()));
  unsubscribers.push(sessionCatalog.subscribe("sessionIndex", () => schedule()));
  unsubscribers.push(sessionState.subscribe("selected", () => schedule()));

  addAppEvent(documentTarget, "visibilitychange", () => {
    if (documentTarget.visibilityState === "visible") {
      clearRetryState();
      schedule();
    } else {
      clearRetryTimer();
    }
  });
  addAppEvent(windowTarget, "pageshow", () => schedule());
  addAppEvent(windowTarget, "online", () => {
    clearRetryState();
    schedule();
  });
  addAppEvent(windowTarget, "offline", () => {
    clearRetryTimer();
  });
  addAppEvent(windowTarget, "resize", () => schedule());

  function dispose() {
    if (disposed) return;
    disposed = true;
    scheduled = false;
    inFlight = null;
    clearRetryState();
    for (const unsubscribe of unsubscribers.splice(0)) {
      if (typeof unsubscribe === "function") unsubscribe();
    }
  }

  function snapshot() {
    return Object.freeze({
      disposed,
      scheduled,
      inFlight: inFlight ? Object.freeze({ sessionId: inFlight.sessionId, liveCursor: inFlight.liveCursor }) : null,
      retryPending: retryTimer !== null,
      ackedScopes: ackedCursorByScope.size,
    });
  }

  return Object.freeze({
    schedule,
    evaluateNow,
    snapshot,
    dispose,
  });
}

export { createUnreadAckController };
