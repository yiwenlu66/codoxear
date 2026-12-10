import * as CodoxearPolling from "./app_polling.js";
import * as CodoxearNetwork from "./app_network.js";
import * as CodoxearTranscript from "./app_transcript.js";


// Message data-flow authority. Owns confirmed sends, initial-tail/poll request
  // cancellation, SSE connection/retry state, polling cadence/backoff, the
  // shared SSE/poll live-delta reducer, and typing-count reconciliation. Session
  // selection itself remains in app.js; selected id + generation are injected
  // so every asynchronous result is rejected after a selection change.



  function requireFunction(value, name) {
    if (typeof value !== "function") throw new TypeError(`message flow dependency missing: ${name}`);
    return value;
  }

  const CONTROL_SLASH_COMMANDS = new Set(["model", "effort", "thinking", "new"]);

  // The server's 409 for "a staged attachment exists but this request did not
  // ask to send it". It only fires when the browser counted zero staged files
  // while the server holds one, so it is a divergence signal, not a refusal to
  // relay: the browser re-reads the authoritative list and offers the choice.
  // Matching the exact server text keeps an unrelated 409 on the ordinary path.
  function isPendingAttachmentSendConflict(error) {
    if (!error || error.status !== 409) return false;
    const message = String((error.obj && error.obj.error) || error.message || "");
    return /pending attachment/i.test(message) && !/broker/i.test(message);
  }

  function slashCommandName(raw) {
    const match = String(raw || "").trim().match(/^\/([^\s/]+)/);
    return match ? match[1].toLowerCase() : "";
  }

  function isKnownControlSlashCommand(raw, session) {
    const command = slashCommandName(raw);
    if (!command) return false;
    if (CONTROL_SLASH_COMMANDS.has(command)) return true;
    return Array.isArray(session && session.slash_commands)
      && session.slash_commands.some((entry) => String(entry && entry.name || "").replace(/^\//, "").toLowerCase() === command);
  }

  function isModelControlCommand(raw) {
    return slashCommandName(raw) === "model";
  }

  // Send identity: the server echoes it back inside the session row's
  // send_verdict, which is how a verdict finds the exact send it judges.
  // Charset/length mirror the server's send_id validation.
  const OUTSTANDING_DELIVERY_CAP = 32;
  const OUTSTANDING_DELIVERY_MAX_AGE_SECONDS = 15 * 60;
  let sendIdCounter = 0;

  function nextSendId(nowMs) {
    sendIdCounter += 1;
    return `s${sendIdCounter}-${Math.floor(nowMs).toString(36)}`;
  }

  function createMessageFlowController(options = {}) {
    if (!options || typeof options !== "object") throw new TypeError("message flow dependency missing: options");

    const currentGeneration = requireFunction(options.currentGeneration, "currentGeneration");
    const isAppDisposed = requireFunction(options.isAppDisposed, "isAppDisposed");
    const sessionState = options.sessionState;
    if (!sessionState || typeof sessionState.get !== "function" || typeof sessionState.set !== "function" || typeof sessionState.applyRuntime !== "function") {
      throw new TypeError("message flow dependency missing: sessionState");
    }
    const sessionCatalog = options.sessionCatalog;
    if (!sessionCatalog || typeof sessionCatalog.get !== "function" || typeof sessionCatalog.patchSession !== "function") {
      throw new TypeError("message flow dependency missing: sessionCatalog");
    }
    const getSessionInfo = (sessionId) => sessionCatalog.get("sessionIndex").get(sessionId) || null;
    const sessionLaunchFailed = requireFunction(options.sessionLaunchFailed, "sessionLaunchFailed");
    const api = requireFunction(options.api, "api");
    const apiResponseStale = typeof options.apiResponseStale === "function" ? options.apiResponseStale : () => false;
    const resolveAppUrl = requireFunction(options.resolveAppUrl, "resolveAppUrl");
    const handleAppAuthLoss = requireFunction(options.handleAppAuthLoss, "handleAppAuthLoss");
    const refreshSessions = requireFunction(options.refreshSessions, "refreshSessions");
    const openSession = requireFunction(options.openSession, "openSession");
    const clearSelectedSessionAfterRemoval = requireFunction(options.clearSelectedSessionAfterRemoval, "clearSelectedSessionAfterRemoval");
    const activeTranscriptSnapshot = requireFunction(options.activeTranscriptSnapshot, "activeTranscriptSnapshot");
    const updateSessionTranscriptSlot = requireFunction(options.updateSessionTranscriptSlot, "updateSessionTranscriptSlot");
    const renderPendingTranscriptSlot = requireFunction(options.renderPendingTranscriptSlot, "renderPendingTranscriptSlot");
    const renderSessionTail = requireFunction(options.renderSessionTail, "renderSessionTail");
    const applySessionRuntimeFromTail = requireFunction(options.applySessionRuntimeFromTail, "applySessionRuntimeFromTail");
    const resetChatRenderState = requireFunction(options.resetChatRenderState, "resetChatRenderState");
    const setAttachCount = requireFunction(options.setAttachCount, "setAttachCount");
    const setLiveCursor = requireFunction(options.setLiveCursor, "setLiveCursor");
    const appendEvents = typeof options.appendEvents === "function"
      ? options.appendEvents
      : (events) => {
        const appendEvent = requireFunction(options.appendEvent, "appendEvents");
        let changed = false;
        for (const event of Array.isArray(events) ? events : []) changed = appendEvent(event) || changed;
        return changed;
      };
    const appendTailSnapshotEvents = requireFunction(options.appendTailSnapshotEvents, "appendTailSnapshotEvents");
    const initPageLimit = requireFunction(options.initPageLimit, "initPageLimit");
    const typingRowRuntime = options.typingRowRuntime;
    if (
      !typingRowRuntime ||
      typeof typingRowRuntime.snapshot !== "function" ||
      typeof typingRowRuntime.updateTypingStats !== "function" ||
      typeof typingRowRuntime.resetTypingStats !== "function" ||
      typeof typingRowRuntime.updateActivityPeek !== "function"
    )
      throw new TypeError("message flow dependency missing: typingRowRuntime");

    // Confirmed-send effects. The composer owns input/modal UI only and calls
    // this controller at the send boundary.
    const getStagedAttachments = requireFunction(options.getStagedAttachments, "getStagedAttachments");
    const hasPendingUploads = typeof options.hasPendingUploads === "function" ? options.hasPendingUploads : () => false;
    const normalizedStagedAttachments = requireFunction(options.normalizedStagedAttachments, "normalizedStagedAttachments");
    const setSelectedSessionPendingAttachment = requireFunction(options.setSelectedSessionPendingAttachment, "setSelectedSessionPendingAttachment");
    const uploadProgressSummary = typeof options.uploadProgressSummary === "function" ? options.uploadProgressSummary : () => "";
    const flashPendingUploads = typeof options.flashPendingUploads === "function" ? options.flashPendingUploads : () => {};
    const applySendAttachmentResource = typeof options.applySendAttachmentResource === "function" ? options.applySendAttachmentResource : () => {};
    // Attachment recovery is a capability of the surface that owns the staged
    // tray. Without it a 409 keeps its ordinary error path instead of refusing
    // to construct the controller.
    const recoverAttachments = typeof options.recoverAttachments === "function" ? options.recoverAttachments : null;
    const discardAttachments = typeof options.discardAttachments === "function" ? options.discardAttachments : null;
    const confirmAction = requireFunction(options.confirmAction, "confirmAction");
    const chooseAction = typeof options.chooseAction === "function" ? options.chooseAction : null;
    const setToast = requireFunction(options.setToast, "setToast");
    const isTranscriptRenewalCommand = requireFunction(options.isTranscriptRenewalCommand, "isTranscriptRenewalCommand");
    const nextLocalEchoId = requireFunction(options.nextLocalEchoId, "nextLocalEchoId");
    const renderedAtLiveTail = requireFunction(options.renderedAtLiveTail, "renderedAtLiveTail");
    // Sending is the reader asking to see their own message, which lives at the
    // log's end. When the transcript is showing history, the tail is installed
    // first instead of splicing the echo into an old page.
    const attachTail = requireFunction(options.attachTail, "attachTail");
    const getSessionTranscriptSlot = requireFunction(options.getSessionTranscriptSlot, "getSessionTranscriptSlot");
    const addPendingUser = requireFunction(options.addPendingUser, "addPendingUser");
    const deleteTailCache = requireFunction(options.deleteTailCache, "deleteTailCache");
    const beginTranscriptRenewal = requireFunction(options.beginTranscriptRenewal, "beginTranscriptRenewal");
    const clearLiveCursor = requireFunction(options.clearLiveCursor, "clearLiveCursor");
    const invalidateOlderLoad = requireFunction(options.invalidateOlderLoad, "invalidateOlderLoad");
    const dropPendingUser = requireFunction(options.dropPendingUser, "dropPendingUser");
    const removePendingUserRow = requireFunction(options.removePendingUserRow, "removePendingUserRow");
    const hasPendingForSession = requireFunction(options.hasPendingForSession, "hasPendingForSession");
    const restoreUndeliveredDraft = requireFunction(options.restoreUndeliveredDraft, "restoreUndeliveredDraft");
    const markPendingUserUnconfirmed = requireFunction(options.markPendingUserUnconfirmed, "markPendingUserUnconfirmed");

    const visibilityState = typeof options.visibilityState === "function" ? options.visibilityState : () => document.visibilityState;
    const navigatorValue = typeof options.navigatorValue === "function" ? options.navigatorValue : () => (typeof navigator === "undefined" ? undefined : navigator);
    // An opened live stream is proof the server answered; every other transport
    // signal rides on the shared transport layer (see app_api setTransportReporter).
    const reportTransportSuccess = typeof options.reportTransportSuccess === "function" ? options.reportTransportSuccess : () => {};
    const EventSourceCtor = Object.prototype.hasOwnProperty.call(options, "EventSource") ? options.EventSource : window.EventSource;
    const AbortControllerCtor = Object.prototype.hasOwnProperty.call(options, "AbortController") ? options.AbortController : window.AbortController;
    const setTimeoutFn = typeof options.setTimeout === "function" ? options.setTimeout : window.setTimeout.bind(window);
    const clearTimeoutFn = typeof options.clearTimeout === "function" ? options.clearTimeout : window.clearTimeout.bind(window);
    const now = typeof options.now === "function" ? options.now : () => Date.now();
    const consoleWarn = typeof options.consoleWarn === "function" ? options.consoleWarn : console.warn.bind(console);
    const consoleError = typeof options.consoleError === "function" ? options.consoleError : console.error.bind(console);

    let openSessionTailAbortController = null;
    let messagePollAbortController = null;
    let messageEventSource = null;
    let messageSseRetryTimer = null;
    let messageSseOpen = false;
    let messageSseFallbackUntil = 0;
    let pollTimer = null;
    let pollLoopBusy = false;
    let pollKickPending = false;
    let pollKickDelayMs = null;
    let messagePollErrorStreak = 0;
    let messageTransportUnavailable = false;
    let pollFastUntilMs = 0;
    // Plain idle-origin sends awaiting a delivery verdict, keyed by sendId.
    // Insertion order is age order, so the first key is always the oldest.
    const outstandingDeliveries = new Map();

    function recordOutstandingDelivery(sendId, record) {
      for (const [id, entry] of outstandingDeliveries) {
        if (record.ts - entry.ts > OUTSTANDING_DELIVERY_MAX_AGE_SECONDS) outstandingDeliveries.delete(id);
      }
      outstandingDeliveries.set(sendId, record);
      while (outstandingDeliveries.size > OUTSTANDING_DELIVERY_CAP) {
        outstandingDeliveries.delete(outstandingDeliveries.keys().next().value);
      }
    }

    // Two verdicts, two very different claims. `undelivered` is positive proof
    // the prompt never reached the backend's agent loop (a blocking dialog held
    // the keyboard, or Pi's editor still holds the text), so the optimistic echo
    // is a lie and the recovery below runs. `unconfirmed` only means the broker
    // stopped seeing delivery evidence: the backend may simply still be in
    // preflight, so the echo stays exactly where it is and is marked, and the
    // composer is never touched. Retracting on silence is what turned slow
    // sends into phantom failures. Deleting the record first makes a repeated
    // verdict (every catalog snapshot re-carries it) a no-op.
    function reconcileUndeliveredSends() {
      if (!outstandingDeliveries.size) return;
      const index = sessionCatalog.get("sessionIndex");
      for (const [sendId, record] of [...outstandingDeliveries]) {
        const row = index && typeof index.get === "function" ? index.get(record.sessionId) : null;
        const verdict = row && row.send_verdict;
        if (!verdict || typeof verdict !== "object" || verdict.send_id !== sendId) continue;
        if (verdict.verdict !== "undelivered" && verdict.verdict !== "unconfirmed") continue;
        outstandingDeliveries.delete(sendId);
        const { sessionId, localId, text, outgoing, stagedRestate, attachmentCount } = record;
        if (verdict.verdict === "unconfirmed") {
          // Nothing is withdrawn: the row stays pending in the transcript and
          // says so, and everything the send was holding (staged blocks,
          // attachments) stays attached to the in-flight submission.
          markPendingUserUnconfirmed(sessionId, localId);
          continue;
        }
        record.undelivered = true;
        const recoveredComments = outgoing?.recover();
        const recoveredRestate = stagedRestate?.recover();
        dropPendingUser(sessionId, localId);
        removePendingUserRow(localId);
        if (!hasPendingForSession(sessionId) && sessionState.get("selected") === sessionId) {
          sessionState.set("turnOpen", false);
          sessionState.applyRuntime({ running: false });
        }
        const hasText = Boolean(text.trim());
        const restored = hasText && restoreUndeliveredDraft(sessionId, text);
        const recoveredBlock = recoveredComments || recoveredRestate;
        const notice = restored || (!hasText && recoveredBlock)
          ? "prompt did not reach the backend — restored to draft"
          : recoveredBlock ? "staged blocks restored — recall the prompt with ↑ on an empty composer"
          : hasText ? "prompt did not reach the backend — recall it with ↑ on an empty composer"
          : "prompt did not reach the backend";
        setToast(attachmentCount ? `${notice}; reattach the files to retry` : notice);
      }
    }

    const unsubscribeSessionIndex = typeof sessionCatalog.subscribe === "function"
      ? sessionCatalog.subscribe("sessionIndex", reconcileUndeliveredSends)
      : () => {};

    function isCurrent(sessionId, generation) {
      return !isAppDisposed() && sessionState.get("selected") === sessionId && currentGeneration() === generation;
    }

    function abortController(controller) {
      if (!controller || typeof controller.abort !== "function") return;
      try { controller.abort(); } catch (_error) {}
    }

    function abortOpenSessionTailRequest() {
      const controller = openSessionTailAbortController;
      openSessionTailAbortController = null;
      abortController(controller);
    }

    function beginOpenSessionTailRequest(sessionId, generation) {
      abortOpenSessionTailRequest();
      const controller = typeof AbortControllerCtor === "function" ? new AbortControllerCtor() : null;
      openSessionTailAbortController = controller;
      return Object.freeze({ sessionId, generation, controller, signal: controller ? controller.signal : undefined });
    }

    function isCurrentOpenSessionTailRequest(request) {
      return Boolean(request && sessionState.get("selected") === request.sessionId && currentGeneration() === request.generation);
    }

    function isOpenSessionTailAbortError(request, error) {
      return Boolean(error && error.name === "AbortError" && request && request.signal && request.signal.aborted);
    }

    function finishOpenSessionTailRequest(request) {
      if (request && openSessionTailAbortController === request.controller) openSessionTailAbortController = null;
    }

    function abortMessagePollRequest() {
      const controller = messagePollAbortController;
      messagePollAbortController = null;
      abortController(controller);
    }

    function beginMessagePollRequest(sessionId, generation) {
      abortMessagePollRequest();
      const controller = typeof AbortControllerCtor === "function" ? new AbortControllerCtor() : null;
      messagePollAbortController = controller;
      return Object.freeze({ sessionId, generation, controller, signal: controller ? controller.signal : undefined });
    }

    function isMessagePollAbortError(request, error) {
      return Boolean(error && error.name === "AbortError" && request && request.signal && request.signal.aborted);
    }

    function finishMessagePollRequest(request) {
      if (request && messagePollAbortController === request.controller) messagePollAbortController = null;
    }

    function browserOffline() {
      return CodoxearPolling.browserOffline(navigatorValue());
    }

    function messagePollDelayMs(at = now()) {
      return CodoxearPolling.messagePollDelayMs({
        now: at,
        visibilityState: visibilityState(),
        offline: browserOffline(),
        errorStreak: messagePollErrorStreak,
        pollFastUntilMs,
        turnOpen: sessionState.get("turnOpen"),
      });
    }

    function markMessagePollSuccess() {
      messagePollErrorStreak = 0;
      messageTransportUnavailable = false;
    }

    function markMessagePollFailure(transportFailed = true) {
      messagePollErrorStreak = Math.min(messagePollErrorStreak + 1, 20);
      if (!transportFailed) return;
      messageTransportUnavailable = true;
      closeMessageEventSource();
    }

    function resetMessagePollBackoff() {
      messagePollErrorStreak = 0;
    }

    function normalizeMessagePollKickDelay(ms = 0) {
      return CodoxearPolling.normalizeMessagePollKickDelay({
        requested: ms,
        visibilityState: visibilityState(),
        offline: browserOffline(),
        errorStreak: messagePollErrorStreak,
        pollFastUntilMs,
        turnOpen: sessionState.get("turnOpen"),
      });
    }

    function closeMessageEventSource() {
      if (messageSseRetryTimer) clearTimeoutFn(messageSseRetryTimer);
      messageSseRetryTimer = null;
      const source = messageEventSource;
      messageEventSource = null;
      messageSseOpen = false;
      if (source && typeof source.close === "function") {
        try { source.close(); } catch (_error) {}
      }
    }

    function scheduleMessageEventSourceRetry(sessionId, generation) {
      if (messageTransportUnavailable || !isCurrent(sessionId, generation) || messageSseRetryTimer || visibilityState() !== "visible") return;
      const delay = Math.max(1000, messageSseFallbackUntil - now());
      messageSseRetryTimer = setTimeoutFn(() => {
        messageSseRetryTimer = null;
        if (isCurrent(sessionId, generation) && visibilityState() === "visible") openMessageEventSource(sessionId, generation);
      }, delay);
    }

    function openMessageEventSource(sessionId = sessionState.get("selected"), generation = currentGeneration()) {
      if (!sessionId || !isCurrent(sessionId, generation) || visibilityState() !== "visible" || typeof EventSourceCtor !== "function") return false;
      const snapshot = activeTranscriptSnapshot();
      if (snapshot.state !== "bound" || !snapshot.liveCursor) return false;
      // A visibility resume can occur before EventSource calls `open`. Reuse
      // that in-flight connection instead of starting both a second stream and
      // a fallback HTTP poll for the same cursor.
      if (messageEventSource) return true;
      const url = resolveAppUrl(`/api/sessions/${sessionId}/live?cursor=${encodeURIComponent(snapshot.liveCursor)}`);
      const source = new EventSourceCtor(url);
      messageEventSource = source;
      source.onopen = () => {
        if (messageEventSource !== source || !isCurrent(sessionId, generation)) return;
        messageSseOpen = true;
        messageSseFallbackUntil = 0;
        markMessagePollSuccess();
        reportTransportSuccess();
        abortMessagePollRequest();
        if (pollTimer) clearTimeoutFn(pollTimer);
        pollTimer = null;
      };
      source.addEventListener("message", (event) => {
        if (messageEventSource !== source || !isCurrent(sessionId, generation)) return;
        let data;
        try { data = JSON.parse(event.data); } catch (error) {
          consoleWarn("message SSE payload was invalid", error);
          return;
        }
        Promise.resolve(applyLiveMessageData(sessionId, generation, data)).catch((error) => {
          consoleWarn("message SSE update failed", error);
          source.close();
          if (messageEventSource === source) {
            messageEventSource = null;
            messageSseOpen = false;
            messageSseFallbackUntil = now() + 6000;
            kickPoll(0);
            scheduleMessageEventSourceRetry(sessionId, generation);
          }
        });
      });
      source.addEventListener("error", () => {
        if (messageEventSource !== source || !isCurrent(sessionId, generation)) return;
        source.close();
        messageEventSource = null;
        messageSseOpen = false;
        messageSseFallbackUntil = now() + 6000;
        markMessagePollFailure(false);
        kickPoll(0);
        scheduleMessageEventSourceRetry(sessionId, generation);
      });
      return true;
    }

    function resumeLiveDelivery() {
      if (isAppDisposed() || visibilityState() !== "visible" || !sessionState.get("selected")) return;
      if (!messageSseOpen && !openMessageEventSource()) kickPoll(0);
    }

    function clearPollSchedule() {
      if (pollTimer) clearTimeoutFn(pollTimer);
      pollTimer = null;
      pollKickPending = false;
      pollKickDelayMs = null;
    }

    function prepareSessionOpen() {
      closeMessageEventSource();
      abortOpenSessionTailRequest();
      abortMessagePollRequest();
      clearPollSchedule();
    }

    function stop() {
      closeMessageEventSource();
      abortOpenSessionTailRequest();
      abortMessagePollRequest();
      clearPollSchedule();
      messagePollErrorStreak = 0;
      messageTransportUnavailable = false;
      pollFastUntilMs = 0;
      unsubscribeSessionIndex();
      outstandingDeliveries.clear();
    }

    function updateTypingStatsFromSession(session, { updateRuntime = true, updateSubagents = true } = {}) {
      // updateSubagents is the pre-store-migration suppression name still used
      // by tail/cache callers that apply their payload runtime separately.
      const shouldApplyRuntime = updateRuntime && updateSubagents;
      const running = Boolean(session && session.busy);
      if (shouldApplyRuntime && running) sessionState.set("turnOpen", true);

      if (session) {
        const thinkingMode = CodoxearTranscript.thinkingModeForTokens(session.thinking_tokens);
        const stats = {
          thinking: session.thinking,
          thinkingTokens: session.thinking_tokens,
          thinkingMode,
          tools: session.tools,
        };
        // Live deltas are exact; session-list snapshots are resumable but can
        // lag. While the turn is open a snapshot may raise counters but never
        // lower exact values already observed from the live feed.
        if (!sessionState.get("turnOpen")) {
          typingRowRuntime.updateTypingStats(stats);
        } else {
          const current = typingRowRuntime.snapshot().stats || { thinking: 0, thinkingTokens: 0, tools: 0 };
          typingRowRuntime.updateTypingStats({
            thinking: Math.max(current.thinking, stats.thinking || 0),
            thinkingTokens: Math.max(current.thinkingTokens, stats.thinkingTokens || 0),
            thinkingMode,
            tools: Math.max(current.tools, stats.tools || 0),
          });
        }
      }
      if (shouldApplyRuntime) {
        const queueLen = session && Number.isFinite(Number(session.queue_len)) ? Number(session.queue_len) : 0;
        const subagentsRunning = session ? Math.max(0, Math.floor(Number(session.subagents_running) || 0)) : 0;
        const subagentDetails = session && Array.isArray(session.subagent_details) ? session.subagent_details.slice() : [];
        sessionState.set("turnOpen", running);
        sessionState.applyRuntime({ running, queueLen, token: session ? session.token || null : null, subagentsRunning, subagentDetails });
      }
    }

    function applyTypingMetaDelta(data, { duplicate = false } = {}) {
      if (duplicate) return;
      const delta = data && data.meta_delta;
      if (!delta || typeof delta !== "object") return;
      const currentStats = typingRowRuntime.snapshot().stats || { thinkingTokens: 0 };
      const thinkingMode = CodoxearTranscript.thinkingModeForTokens(
        Math.max(Number(currentStats.thinkingTokens) || 0, Number(delta.thinking_tokens) || 0),
      );
      typingRowRuntime.updateTypingStats(
        {
          thinking: delta.thinking,
          thinkingTokens: delta.thinking_tokens,
          thinkingMode,
          tools: delta.tool,
        },
        { delta: true },
      );
    }

    async function applyLiveMessageData(sessionId, generation, data) {
      if (!isCurrent(sessionId, generation)) return;
      markMessagePollSuccess();
      const slotInfo = CodoxearTranscript.transcriptSnapshotFromData(data);
      const nowBusy = Boolean(data.busy);
      const wasTurnOpen = sessionState.get("turnOpen");
      const active = activeTranscriptSnapshot();
      if (active.state === "bound" && slotInfo.state === "pending_bind") {
        // Server is re-binding the log, but our existing messages are still
        // valid. Do NOT clear the DOM — just update the slot metadata and
        // let the next poll/SSE append events on top of what's visible.
        updateSessionTranscriptSlot(sessionId, data);
        applySessionRuntimeFromTail(sessionId, data);
        return;
      }
      if (active.state === "bound" && slotInfo.state === "bound" && slotInfo.logPath !== active.logPath) {
        // Log path changed — but don't clear the visible transcript until
        // we have replacement content. If the reload fails, the user keeps
        // seeing their existing messages instead of a blank panel.
        try {
          await openSession(sessionId, { useCache: false });
        } catch (e) {
          if (e && e.status === 401) handleAppAuthLoss();
          else console.error("log path change reload failed, keeping existing transcript", e);
        }
        return;
      }
      const nextLiveCursor = typeof data.live_cursor === "string" && data.live_cursor ? data.live_cursor : null;
      const duplicateLiveWindow = Boolean(nextLiveCursor && nextLiveCursor === active.liveCursor);
      setLiveCursor(nextLiveCursor);
      const events = Array.isArray(data.events) ? data.events : [];
      const committedLiveCursor = !apiResponseStale(data) && nextLiveCursor ? nextLiveCursor : null;
      appendEvents(events, { liveCursor: committedLiveCursor });
      const turnStart = Boolean(data.turn_start);
      const turnEnd = Boolean(data.turn_end);
      const turnAborted = Boolean(data.turn_aborted);
      const turnBoundaries = Array.isArray(data.turn_boundaries)
        ? data.turn_boundaries.filter((boundary) => boundary === "start" || boundary === "end" || boundary === "aborted")
        : [];
      const turnActivity = Boolean(data.turn_activity);
      const newTurn = CodoxearTranscript.startsTypingCountWindow({ wasTurnOpen, turnStart, nowBusy });
      if (newTurn && CodoxearTranscript.hasHumanOriginatedUserEvent(events)) typingRowRuntime.resetTypingStats();
      let turnOpen = wasTurnOpen;
      if (turnBoundaries.length) {
        for (const boundary of turnBoundaries) turnOpen = boundary === "start";
      } else {
        if (turnStart) turnOpen = true;
        if ((turnEnd || turnAborted) && turnOpen) turnOpen = false;
      }
      const terminalBoundary = turnBoundaries.length ? turnBoundaries[turnBoundaries.length - 1] !== "start" : (turnEnd || turnAborted);
      if (!turnOpen && (turnActivity || nowBusy) && !terminalBoundary) turnOpen = true;
      sessionState.set("turnOpen", turnOpen);
      applyTypingMetaDelta(data, { duplicate: duplicateLiveWindow });
      // An absent field leaves the peek alone; an explicit null clears it.
      if (!duplicateLiveWindow && Object.prototype.hasOwnProperty.call(data, "activity")) typingRowRuntime.updateActivityPeek(data.activity);
      const running = Boolean(turnOpen || nowBusy);
      const queueLen = Number.isFinite(Number(data.queue_len)) ? Number(data.queue_len) : 0;
      sessionState.applyRuntime({ running, queueLen, token: data.token || null });
      const session = getSessionInfo(sessionId);
      if (events.length) {
        appendTailSnapshotEvents(sessionId, events, {
          session,
          liveCursor: nextLiveCursor,
          busy: running,
          queueLen: data.queue_len,
          token: data.token,
          identityData: data,
        });
      }
    }

    async function pollMessages(sessionId = sessionState.get("selected"), generation = currentGeneration()) {
      if (isAppDisposed() || !sessionId) return;
      const reconnectSseAfterSuccess = messageTransportUnavailable;
      let pollRequest = null;
      try {
        const active = activeTranscriptSnapshot();
        if (!active.liveCursor) {
          if (active.state === "pending_bind") {
            pollRequest = beginMessagePollRequest(sessionId, generation);
            const data = await api(`/api/sessions/${sessionId}/messages/tail?limit=${initPageLimit()}`, { signal: pollRequest.signal });
            if (!isCurrent(sessionId, generation)) return;
            markMessagePollSuccess();
            const slotChange = updateSessionTranscriptSlot(sessionId, data);
            if (slotChange.ignoredStaleBound) {
              applySessionRuntimeFromTail(sessionId, { transcript_state: "pending_bind", busy: data.busy, queue_len: data.queue_len, token: data.token });
              return;
            }
            // Polling must NEVER clear and re-render the transcript.
            // Append any events we don't already have (dedup handles
            // duplicates) and set the liveCursor for incremental polling.
            // Full re-render only happens in openSession (initial load).
            applySessionRuntimeFromTail(sessionId, data);
            const tailEvents = Array.isArray(data.events) ? data.events : [];
            const tailCommittedCursor =
              slotChange.current.state === "bound" && !apiResponseStale(data) && typeof data.live_cursor === "string" && data.live_cursor
                ? data.live_cursor
                : null;
            appendEvents(tailEvents, { liveCursor: tailCommittedCursor });
            if (reconnectSseAfterSuccess) resumeLiveDelivery();
            return;
          }
          if (active.state === "failed") return;
          // Bound but no cursor (rare): fetch tail, append events, set
          // cursor. Same no-clear policy as pending_bind above.
          pollRequest = beginMessagePollRequest(sessionId, generation);
          const boundData = await api(`/api/sessions/${sessionId}/messages/tail?limit=${initPageLimit()}`, { signal: pollRequest.signal });
          if (!isCurrent(sessionId, generation)) return;
          markMessagePollSuccess();
          const boundSlotChange = updateSessionTranscriptSlot(sessionId, boundData);
          applySessionRuntimeFromTail(sessionId, boundData);
          const boundEvents = Array.isArray(boundData.events) ? boundData.events : [];
          const boundCommittedCursor =
            boundSlotChange.current.state === "bound" && !apiResponseStale(boundData) && typeof boundData.live_cursor === "string" && boundData.live_cursor
              ? boundData.live_cursor
              : null;
          appendEvents(boundEvents, { liveCursor: boundCommittedCursor });
          if (reconnectSseAfterSuccess) resumeLiveDelivery();
          return;
        }
        const requestedCursor = active.liveCursor;
        pollRequest = beginMessagePollRequest(sessionId, generation);
        const data = await api(`/api/sessions/${sessionId}/messages/live?cursor=${encodeURIComponent(requestedCursor)}`, { signal: pollRequest.signal });
        await applyLiveMessageData(sessionId, generation, data);
        if (reconnectSseAfterSuccess) resumeLiveDelivery();
      } catch (error) {
        if (error && error.status === 401) {
          handleAppAuthLoss();
          return;
        }
        if (isMessagePollAbortError(pollRequest, error)) return;
        if (!isCurrent(sessionId, generation)) return;
        if (error && error.status === 409) {
          await openSession(sessionId, { useCache: false });
          return;
        }
        if (error && error.status === 404) {
          clearSelectedSessionAfterRemoval(sessionId, { incrementPollGen: true, clearPollState: true });
          try {
            await refreshSessions();
          } catch (refreshError) {
            consoleError("refreshSessions failed after session disappeared", refreshError);
            setToast(`refresh error: ${refreshError && refreshError.message ? refreshError.message : "unknown error"}`);
          }
          return;
        }
        markMessagePollFailure(!(error && typeof error.status === "number"));
        if (error && typeof error.status === "number") setToast(`error: ${error.message}`);
        else consoleWarn("message poll network error", error && error.message);
      } finally {
        finishMessagePollRequest(pollRequest);
      }
    }

    async function pollLoop() {
      if (isAppDisposed() || !sessionState.get("selected") || messageSseOpen) return;
      if (pollLoopBusy) {
        pollKickPending = true;
        return;
      }
      pollLoopBusy = true;
      const sessionId = sessionState.get("selected");
      const generation = currentGeneration();
      try {
        await pollMessages(sessionId, generation);
      } finally {
        pollLoopBusy = false;
      }
      if (pollKickPending) {
        const delay = pollKickDelayMs == null ? 0 : pollKickDelayMs;
        pollKickPending = false;
        pollKickDelayMs = null;
        kickPoll(delay);
        return;
      }
      if (!isCurrent(sessionId, generation)) return;
      pollTimer = setTimeoutFn(pollLoop, messagePollDelayMs());
    }

    function kickPoll(ms = 0) {
      if (isAppDisposed() || messageSseOpen) return;
      const delay = normalizeMessagePollKickDelay(ms);
      if (pollTimer) {
        clearTimeoutFn(pollTimer);
        pollTimer = null;
      }
      if (pollLoopBusy) {
        pollKickPending = true;
        pollKickDelayMs = delay;
        return;
      }
      pollTimer = setTimeoutFn(pollLoop, delay);
    }

    function setPollFastUntilMs(value) {
      pollFastUntilMs = Number(value) || 0;
    }

    // The composer keeps `raw` in every branch: whichever choice the user
    // makes, typed text survives a failed send. Only the attachment decision
    // differs.
    async function resolvePendingAttachmentConflict(sessionId, text, pendingUploads) {
      if (!recoverAttachments || !discardAttachments) return false;
      let staged = [];
      try {
        staged = await recoverAttachments(sessionId);
      } catch (error) {
        if (error && error.status === 401) {
          handleAppAuthLoss();
          return false;
        }
        setToast(`could not read staged attachments: ${error && error.message ? error.message : "unknown error"}`);
        return false;
      }
      if (!staged.length) {
        // The 409 named an attachment the server no longer holds (a concurrent
        // send consumed it). Nothing to decide; the next attempt is clean.
        setToast("the pending attachment is gone; send again");
        return false;
      }
      const count = staged.length;
      const noun = count === 1 ? "attachment" : "attachments";
      const names = staged.slice(0, 3).map((item) => item.display_name || item.filename || "file").join(", ");
      const more = count > 3 ? ` and ${count - 3} more` : "";
      if (pendingUploads) {
        setToast(`that ${noun} is now staged: ${names}${more}. Send it, discard it, or cancel`);
      }
      const choice = chooseAction
        ? await chooseAction({
          title: `Send with the staged ${noun}?`,
          message: `This session has ${count} staged ${noun} (${names}${more}) that this page had not shown. `
            + "Send with the text, or discard the files and keep the text?",
          confirmText: `Send with ${noun}`,
          alternateText: `Discard ${noun}`,
          alternateDestructive: true,
          cancelText: "Cancel",
        })
        : (await confirmAction({
          title: `Send with the staged ${noun}?`,
          message: `This session has ${count} staged ${noun} (${names}${more}) that this page had not shown. Send it with the text?`,
          confirmText: `Send with ${noun}`,
          cancelText: "Cancel",
        }) ? "confirm" : "cancel");
      if (choice === "confirm") return sendText(text, { sid: sessionId, attachmentsRecovered: true, reentrant: true });
      if (choice === "alternate") {
        try {
          await discardAttachments(sessionId);
        } catch (error) {
          if (error && error.status === 401) {
            handleAppAuthLoss();
            return false;
          }
          setToast(`discard attachments error: ${error && error.message ? error.message : "unknown error"}`);
          return false;
        }
        setToast(`discarded ${count} ${noun}; your text is still in the composer`);
        return false;
      }
      return false;
    }

    async function sendText(raw, { sid = null, attachmentsRecovered = false, reentrant = false, composeComments = true } = {}) {
      const sessionId = sid || sessionState.get("selected");
      // A recovered send re-enters while the original attempt still owns the
      // in-flight flag it will clear in its own `finally`.
      if (!sessionId || (!reentrant && sessionState.get("sending"))) return false;
      // Two staged blocks can frame one send. Review comments are the subject of
      // the composer's draft; a staged restate is the frame around both, so it
      // is composed last and its `---` rule sits above the comment block.
      const outgoing = composeComments ? options.reviewCommentsStore?.prepareOutgoing(sessionId, raw) : null;
      const withComments = outgoing?.text ?? raw;
      const stagedRestate = options.restateStage?.prepareOutgoing(sessionId, withComments) ?? null;
      const text = stagedRestate?.text ?? withComments;
      if (CodoxearNetwork.browserOffline(navigatorValue())) {
        setToast("Offline — reconnect to send.");
        return false;
      }
      const renderHere = sessionId === sessionState.get("selected");
      const renewsTranscript = isTranscriptRenewalCommand(raw, sessionId);
      const sessionInfo = getSessionInfo(sessionId) || null;
      const isControlSlashCommand = isKnownControlSlashCommand(raw, sessionInfo);
      const modelControlCommand = isModelControlCommand(raw);
      if (sessionInfo && sessionLaunchFailed(sessionInfo)) {
        setToast("failed launch cannot receive messages");
        return false;
      }
      const stagedAttachments = getStagedAttachments();
      if (renderHere && hasPendingUploads()) {
        // An in-flight upload is not yet a server-side pending attachment, so
        // neither the local staged list nor the pending flag can see it;
        // sending now would silently drop the file the user just attached.
        // Name the transfer and its real progress so the refusal points at the
        // chip that is visibly moving rather than at an absence.
        const summary = uploadProgressSummary();
        setToast(summary ? `wait for the attachment upload to finish — ${summary}` : "wait for the attachment upload to finish");
        if (renderHere) flashPendingUploads();
        return false;
      }
      const attachmentCount = (renderHere && stagedAttachments.length) || normalizedStagedAttachments(sessionInfo?.staged_attachments).length;
      const hasText = Boolean(text?.trim());
      if (!hasText && !attachmentCount) return false;
      let allowPendingAttachment = attachmentCount > 0;
      if (!allowPendingAttachment && sessionInfo && sessionInfo.pending_attachment) {
        const confirmed = await confirmAction({
          title: "Send pending attachment?",
          message: "This session has a pending file attachment. Send it with this message?",
          confirmText: "Send with attachment",
          cancelText: "Cancel",
        });
        if (!confirmed) return false;
        allowPendingAttachment = true;
      }
      const continuesOpenTurn = renderHere && sessionState.get("running");
      sessionState.set("sending", true);
      setToast("sending...");

      const localId = nextLocalEchoId();
      const startedAt = now() / 1000;
      // Only a send that opens a turn can be judged undelivered: a steering
      // send into a busy turn, or a control command, has no new turn to miss.
      const awaitsVerdict = renderHere && !sessionInfo?.external && !continuesOpenTurn && !isControlSlashCommand;
      const sendId = awaitsVerdict ? nextSendId(now()) : null;
      const deliveryRecord = { sessionId, localId, text: raw, outgoing, stagedRestate, attachmentCount, ts: startedAt, undelivered: false };
      if (sendId) recordOutstandingDelivery(sendId, deliveryRecord);
      if (renderHere && !continuesOpenTurn && !isControlSlashCommand) typingRowRuntime.resetTypingStats();
      if (renderHere && !renewsTranscript && !isControlSlashCommand) {
        // NEVER clear the transcript on send. Just scroll to bottom
        // so the user sees the new message and the response.
        //
        // "Scroll to bottom" only means anything when the bottom *is* the log's
        // end. A reader who sent from the middle of the history gets the tail
        // installed first (one fetch), because the pending echo and the answer
        // that follows are end-of-log rows: appending them to a detached window
        // is what used to strand the working bubble after an old message.
        if (!renderedAtLiveTail()) await attachTail();
        const slot = getSessionTranscriptSlot(sessionId);
        // Public staged entries have no paths. Show a nonempty pending row;
        // the backend transcript supplies the real attachment refs on commit.
        const echoText = hasText ? text : `${attachmentCount} ${attachmentCount === 1 ? "attachment" : "attachments"}`;
        addPendingUser({ id: localId, sessionId, epoch: slot.epoch, text: echoText, t0: startedAt });
        appendEvents([{ role: "user", text: echoText, pending: true, localId, ts: startedAt }]);
        sessionState.set("turnOpen", true);
        sessionState.applyRuntime({ running: true });
      }
      try {
        const response = await api(`/api/sessions/${sessionId}/send`, { method: "POST", body: { text, allow_pending_attachment: allowPendingAttachment, ...(sendId ? { send_id: sendId } : {}) } });
        // A matching verdict can win the race with the HTTP response. In
        // that case reconciliation already retracted the echo; don't clear.
        if (sendId && deliveryRecord.undelivered) return false;
        stagedRestate?.confirm();
        outgoing?.confirm();
        if (renderHere && renewsTranscript) {
          deleteTailCache(sessionId);
          beginTranscriptRenewal(sessionId);
          // A send may advance the transcript epoch, but it must never clear
          // or replace the currently visible conversation. The next bound tail
          // supplies the explicit replacement boundary if one is needed.
          clearLiveCursor();
          invalidateOlderLoad();
        }
        const attachmentCleanupError = response && (response.attachment_cleanup_error || response.attachments_cleanup_error)
          ? String(response.attachment_cleanup_error || response.attachments_cleanup_error)
          : "";
        const sendStateCleanupError = response && response.send_state_cleanup_error ? String(response.send_state_cleanup_error) : "";
        const deliveredToast = response.queued ? `queued (queue ${response.queue_len})` : "sent";
        const cleanupWarnings = [];
        if (attachmentCleanupError) cleanupWarnings.push(`attachment cleanup failed: ${attachmentCleanupError}`);
        if (sendStateCleanupError) cleanupWarnings.push(`send state cleanup failed: ${sendStateCleanupError}`);
        setToast(cleanupWarnings.length ? `${deliveredToast}; ${cleanupWarnings.join("; ")}` : deliveredToast);
        if (allowPendingAttachment && !attachmentCleanupError) {
          if (response && Array.isArray(response.attachments)) {
            // The send response is the authority for what it consumed; it
            // supersedes the local copy the count above was derived from.
            applySendAttachmentResource(sessionId, response);
          }
          setSelectedSessionPendingAttachment(sessionId, false);
          setAttachCount(0);
        }
        setPollFastUntilMs(now() + 5000);
        kickPoll(0);
        void refreshSessions().catch((error) => {
          if (error && error.status === 401) handleAppAuthLoss();
          else consoleError("refreshSessions failed", error);
        });
        if (modelControlCommand) {
          setTimeoutFn(() => {
            void refreshSessions().catch((error) => {
              if (error && error.status === 401) handleAppAuthLoss();
              else consoleError("refreshSessions failed after model change", error);
            });
          }, 1500);
        }
        return true;
      } catch (error) {
        // The send failed in transit and the composer keeps the text, so
        // there is no verdict to wait for.
        if (sendId) outstandingDeliveries.delete(sendId);
        if (error && error.status === 401) {
          handleAppAuthLoss();
          return false;
        }
        if (!attachmentsRecovered && isPendingAttachmentSendConflict(error)) {
          // The server holds a staged attachment this page never showed. Read
          // the authoritative list, show the chips, and let the user choose;
          // the composer keeps the text in every branch.
          if (renderHere) {
            dropPendingUser(sessionId, localId);
            removePendingUserRow(localId);
            if (!hasPendingForSession(sessionId)) {
              sessionState.set("turnOpen", false);
              sessionState.applyRuntime({ running: false });
            }
          }
          return resolvePendingAttachmentConflict(sessionId, text, true);
        }
        const commitUnknown = Boolean(error && error.obj && error.obj.commit_unknown);
        if (commitUnknown) {
          setToast("send status unknown; check transcript before retrying");
          sessionCatalog.patchSession(sessionId, {
            commit_unknown_send: true,
            commit_unknown_send_text: text,
            commit_unknown_send_ts: now() / 1000,
          });
          setPollFastUntilMs(now() + 4000);
          kickPoll(0);
          void refreshSessions().catch((refreshError) => {
            if (refreshError && refreshError.status === 401) handleAppAuthLoss();
            else consoleError("refreshSessions failed", refreshError);
          });
        } else {
          setToast(`send error: ${error && error.message ? error.message : "unknown error"}`);
        }
        if (!commitUnknown && sessionInfo && sessionInfo.pending_attachment && /broker must be restarted/i.test(String(error && error.message ? error.message : ""))) {
          const clearPending = await confirmAction({
            title: "Clear pending attachment state?",
            message: "This session has a pending attachment but the current broker cannot confirm sends. Clear the browser pending-attachment state only if you already handled it in the terminal?",
            confirmText: "Clear state",
            cancelText: "Cancel",
            destructive: true,
          });
          if (clearPending) {
            try {
              await api(`/api/sessions/${sessionId}/pending_attachment/clear`, { method: "POST", body: {} });
              setToast("pending attachment state cleared");
              if (sessionState.get("selected") === sessionId) setSelectedSessionPendingAttachment(sessionId, false);
              void refreshSessions().catch((refreshError) => {
                if (refreshError && refreshError.status === 401) handleAppAuthLoss();
                else consoleError("refreshSessions failed", refreshError);
              });
            } catch (clearError) {
              if (clearError && clearError.status === 401) {
                handleAppAuthLoss();
                return false;
              }
              setToast(`clear pending attachment error: ${clearError && clearError.message ? clearError.message : "unknown error"}`);
            }
          }
        }
        if (renderHere) {
          dropPendingUser(sessionId, localId);
          removePendingUserRow(localId);
          if (!hasPendingForSession(sessionId)) {
            sessionState.set("turnOpen", false);
            sessionState.applyRuntime({ running: false });
          }
        }
        return false;
      } finally {
        sessionState.set("sending", false);
      }
    }

    return Object.freeze({
      abortMessagePollRequest,
      abortOpenSessionTailRequest,
      applyLiveMessageData,
      beginOpenSessionTailRequest,
      clearPollSchedule,
      closeMessageEventSource,
      finishOpenSessionTailRequest,
      isCurrentOpenSessionTailRequest,
      isOpenSessionTailAbortError,
      kickPoll,
      markMessagePollFailure,
      markMessagePollSuccess,
      messagePollDelayMs,
      openMessageEventSource,
      pollMessages,
      prepareSessionOpen,
      resetMessagePollBackoff,
      resumeLiveDelivery,
      sendText,
      setPollFastUntilMs,
      stop,
      updateTypingStatsFromSession,
      snapshot: () => Object.freeze({
        messageSseOpen,
        messagePollErrorStreak,
        messageTransportUnavailable,
        pollFastUntilMs,
        hasEventSource: Boolean(messageEventSource),
        hasRetryTimer: Boolean(messageSseRetryTimer),
      }),
    });
  }

export { createMessageFlowController };
