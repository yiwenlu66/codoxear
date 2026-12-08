/* Read acknowledgment for completed assistant replies.
 *
 * Two acknowledgements exist, and both name one committed horizon of the
 * transcript (a signed cursor), never an inferred "latest":
 *
 * - A **switch** acknowledges the tail that switch itself installed, whatever
 *   the viewport then shows (a fresh live tail, a restored reading position, or
 *   a detached history page). Its cursor is captured at the commit that follows
 *   the selection and spent with it, so a reply that arrives afterwards is
 *   unread again.
 * - The **foreground live tail** acknowledges what the reader has reached: it
 *   requires a visible, uncovered viewport at the live tail.
 *
 * Public session listings remain the sole writer of `unread_count`: this
 * controller never optimistically forces a count to 0; on HTTP 200 it triggers
 * `refreshSessions()` when unread replies were shown so the authoritative
 * listing reflects the new server watermark immediately. */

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
  // A selection adopts the horizon of the tail it installs. `selectionPermit`
  // names the session whose switch is still waiting for that commit; the
  // captured horizon is then spent by exactly one acknowledgment.
  let selectionPermit = null;
  let selectionHorizon = null;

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

  // A candidate is one horizon plus the catalog row that asked for it. A
  // horizon whose transcript identity no longer matches the bound slot, or that
  // this page already acknowledged, is not a candidate.
  function candidateFor({ selected, active, session, horizon, switched }) {
    if (horizon.transcriptKey && active.key && active.key !== horizon.transcriptKey) return null;
    const key = scopeKey(selected, active.key || horizon.transcriptKey);
    if (ackedCursorByScope.get(key) === horizon.liveCursor) return null;
    if (invalidCursorByScope.get(key) === horizon.liveCursor) return null;
    const hasUnread = Math.floor(session.unread_count) > 0;
    const finalReplyCursor = !switched && typeof horizon.finalReplyCursor === "string" && horizon.finalReplyCursor.trim()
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
      switched: Boolean(switched),
    });
  }

  function resolveCandidate() {
    if (disposed || isAppDisposed()) return null;
    if (documentTarget.visibilityState !== "visible") return null;
    if (browserOffline()) return null;
    if (modalPolicyController.isIsolated()) return null;
    if (isSidebarCoveringTranscript()) return null;

    const selected = sessionState.get("selected");
    if (!selected) return null;
    const active = activeTranscriptSnapshot();
    if (!active || active.state !== "bound") return null;
    const session = currentCatalogSession(selected);
    if (!session) return null;
    if (typeof session.unread_count !== "number" || !Number.isFinite(session.unread_count)) return null;
    const sessionThreadId = typeof session.thread_id === "string" ? session.thread_id.trim() : "";
    const activeThreadId = typeof active.threadId === "string" ? active.threadId.trim() : "";
    if (sessionThreadId && activeThreadId && sessionThreadId !== activeThreadId) return null;
    const sessionLogPath = typeof session.log_path === "string" ? session.log_path.trim() : "";
    const activeLogPath = typeof active.logPath === "string" ? active.logPath.trim() : "";
    if (sessionLogPath && activeLogPath && sessionLogPath !== activeLogPath) return null;

    // Switching to a session reads it: the horizon its own tail install
    // committed is acknowledged without asking where the viewport ended up.
    // The horizon is kept until an acknowledgement settles it, because the
    // catalog row that shows the count can arrive after the switch; it names a
    // fixed cursor, so it can never acknowledge output that came later.
    if (selectionHorizon && selectionHorizon.sessionId === selected && selectionHorizon.liveCursor) {
      const transport = typeof active.liveCursor === "string" ? active.liveCursor.trim() : "";
      if (transport && transport !== selectionHorizon.liveCursor) {
        // The transcript has moved past the tail the switch installed, so that
        // moment is over; new output is judged by the foreground rule.
        selectionHorizon = null;
      } else {
        const adopted = candidateFor({ selected, active, session, horizon: selectionHorizon, switched: true });
        if (adopted) return adopted;
      }
    }

    const position = transcriptPositionController.snapshot();
    if (position && position.restoringAnchor) return null;
    if (!transcriptScrollRuntime.isAtLiveTail()) return null;
    const view = transcriptView();
    const horizon = view && typeof view.committedHorizon === "function" ? view.committedHorizon() : null;
    if (!horizon || !horizon.sessionId || horizon.sessionId !== selected) return null;
    return candidateFor({ selected, active, session, horizon, switched: false });
  }

  // The first horizon committed after a selection is that switch's tail: the
  // selection survives until then (a fresh Pi session binds its log later) and
  // is spent here, so later output cannot ride the same permit.
  function noteCommittedHorizon(horizon) {
    if (selectionPermit && horizon && horizon.sessionId === selectionPermit.sessionId && horizon.liveCursor) {
      selectionHorizon = Object.freeze({
        sessionId: horizon.sessionId,
        transcriptKey: horizon.transcriptKey,
        liveCursor: horizon.liveCursor,
        finalReplyCursor: null,
      });
      selectionPermit = null;
      clearRetryState();
    }
    schedule();
  }

  function spendSelection(candidate) {
    if (!candidate || !candidate.switched) return;
    if (selectionHorizon && selectionHorizon.sessionId === candidate.sessionId) selectionHorizon = null;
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
        spendSelection(candidate);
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
          spendSelection(candidate);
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
    unsubscribers.push(view.subscribeCommittedHorizon((horizon) => noteCommittedHorizon(horizon)));
  }
  unsubscribers.push(transcriptScrollRuntime.subscribeLiveTail(() => schedule()));
  unsubscribers.push(transcriptPositionController.subscribeRestore(() => schedule()));
  unsubscribers.push(modalPolicyController.subscribeVisibility(() => schedule()));
  unsubscribers.push(subscribeSidebarOpen(() => schedule()));
  unsubscribers.push(sessionCatalog.subscribe("sessionIndex", () => schedule()));
  unsubscribers.push(sessionState.subscribe("selected", (selected) => {
    const sessionId = typeof selected === "string" ? selected.trim() : "";
    // Only a selection *change* is a switch; a re-click of the active card is
    // the same selection and keeps the foreground rule.
    selectionPermit = sessionId ? { sessionId } : null;
    selectionHorizon = null;
    schedule();
  }));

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
    selectionPermit = null;
    selectionHorizon = null;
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
