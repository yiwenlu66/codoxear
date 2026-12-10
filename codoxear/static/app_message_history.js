import * as CodoxearTranscript from "./app_transcript.js";


/* Older-message paging, cursor state, and transcript lifecycle rendering. */
  function requireFunction(value, name) {
    if (typeof value !== "function") throw new TypeError(`message history dependency missing: ${name}`);
    return value;
  }
  function requireObject(value, name) {
    if (!value || typeof value !== "object") throw new TypeError(`message history dependency missing: ${name}`);
    return value;
  }
  function requireNode(value, name) {
    if (!value || typeof value !== "object") throw new TypeError(`message history dependency missing: ${name}`);
    return value;
  }

  function createOlderLoadRuntime(options = {}) {
    const wrap = requireNode(options.olderWrap, "olderWrap");
    const button = requireNode(options.olderButton, "olderButton");
    const error = requireNode(options.olderError, "olderError");
    const errorText = requireNode(options.olderErrorText, "olderErrorText");
    const AbortControllerCtor = requireFunction(options.AbortControllerCtor, "AbortControllerCtor");
    const nowMs = requireFunction(options.nowMs, "nowMs");
    const autoCooldownMs = Math.max(0, Number(options.autoCooldownMs) || 0);
    let hasMore = false;
    let isLoading = false;
    let requestId = 0;
    let controller = null;
    let cancelOnScroll = true;
    let autoTriggerAt = 0;

    function snapshot() {
      return Object.freeze({ hasMore, isLoading, requestId, cancelOnScroll, hasController: Boolean(controller) });
    }

    function clearError() {
      error.style.display = "none";
      errorText.textContent = "";
    }

    function showError(message = "Couldn’t load older messages.") {
      errorText.textContent = String(message || "Couldn’t load older messages.");
      error.style.display = "flex";
    }

    function setState({ hasMore: nextHasMore, isLoading: nextLoading } = {}) {
      hasMore = Boolean(nextHasMore);
      isLoading = Boolean(nextLoading);
      wrap.style.display = hasMore ? "flex" : "none";
      button.disabled = isLoading;
      button.textContent = isLoading ? "Loading..." : "Load older messages";
      if (isLoading || !hasMore) clearError();
      return snapshot();
    }

    function resetAutoTrigger() {
      autoTriggerAt = 0;
    }

    function markAutoTrigger() {
      const now = Number(nowMs()) || 0;
      if (now - autoTriggerAt < autoCooldownMs) return false;
      autoTriggerAt = now;
      return true;
    }

    function beginLoad({ cancelOnScroll: nextCancelOnScroll = true } = {}) {
      requestId += 1;
      const ctl = new AbortControllerCtor();
      controller = ctl;
      cancelOnScroll = Boolean(nextCancelOnScroll);
      setState({ hasMore, isLoading: true });
      return Object.freeze({ requestId, controller: ctl, signal: ctl.signal });
    }

    function isCurrent(load) {
      const id = load && typeof load === "object" ? load.requestId : load;
      return id === requestId;
    }

    function finishLoad(load) {
      if (load && typeof load === "object" && controller === load.controller) controller = null;
      cancelOnScroll = true;
      return snapshot();
    }

    function invalidate() {
      if (!isLoading && !controller) return snapshot();
      requestId += 1;
      if (controller) {
        const ctl = controller;
        controller = null;
        try {
          ctl.abort();
        } catch (_) {}
      }
      cancelOnScroll = true;
      if (isLoading) setState({ hasMore, isLoading: false });
      return snapshot();
    }

    function shouldCancelOnScroll() {
      return Boolean(isLoading && cancelOnScroll);
    }

    return Object.freeze({
      beginLoad,
      clearError,
      finishLoad,
      invalidate,
      isCurrent,
      markAutoTrigger,
      resetAutoTrigger,
      setState,
      shouldCancelOnScroll,
      showError,
      snapshot,
    });
  }

  function createMessageHistoryController(options = {}) {
    const currentGeneration = options.currentGeneration;
    if (typeof currentGeneration !== "function") {
      throw new TypeError("message history dependency missing: currentGeneration");
    }
    const sessionCatalog = options.sessionCatalog;
    if (!sessionCatalog || typeof sessionCatalog.get !== "function") throw new TypeError("message history dependency missing: sessionCatalog");
    const getSessionIndex = () => sessionCatalog.get("sessionIndex");
    const getSessionLifecycleController = requireFunction(options.getSessionLifecycleController, "getSessionLifecycleController");
    const getSessionRefreshController = requireFunction(options.getSessionRefreshController, "getSessionRefreshController");
    const getSendLifecycleController = requireFunction(options.getSendLifecycleController, "getSendLifecycleController");
    const transcript = requireObject(options.transcript, "transcript");
    const sessionState = requireObject(options.sessionState, "sessionState");
    if (typeof sessionState.get !== "function" || typeof sessionState.set !== "function" || typeof sessionState.applyRuntime !== "function") {
      throw new TypeError("message history dependency missing: sessionState");
    }
    const { wiring, olderWrap, olderBtn, olderError, olderErrorText, AbortController, performance,
      OLDER_AUTO_COOLDOWN_MS, OLDER_PAGE_LIMIT, INIT_PAGE_LIMIT, api, handleAppAuthLoss,
      sessionLaunchFailed, confirmApp, setToast, codoxearDisplay, redactedLaunchErrorText,
      sessionIdFromHash, sessionSelectable } = options;
    const { transcriptSlotRuntime, transcriptScrollRuntime, setOlderState,
      restorePendingUserRowsForSession, markClickFirstPaint, updateSessionTranscriptSlot,
      syncActiveTranscriptSlot, rememberTailSnapshot, updateTypingStatsFromSession,
      clearOlderLoadError, showOlderLoadError } = transcript;
    const transcriptView = () => transcript.transcriptView();
    const refreshSessions = () => getSessionRefreshController().refreshSessions();
    const kickPoll = (delay = 0) => getSendLifecycleController().kickPoll(delay);
    let pendingHashSessionId = "";
    let pendingHashSessionSelectInFlight = false;
    // Forward paging lane. One request in flight; failures back off so a broken
    // link cannot be hammered by scroll events, while a successful page never
    // pays a cooldown (the page it just inserted is what restores the prefetch
    // margin).
    let newerLoad = null;
    let newerRequestId = 0;
    let newerFailUntilMs = 0;
    const olderLoadRuntime = createOlderLoadRuntime(wiring.createOlderLoadOptions({
      olderWrap, olderButton: olderBtn, olderError, olderErrorText, AbortControllerCtor: AbortController,
      nowMs: () => performance.now(), autoCooldownMs: OLDER_AUTO_COOLDOWN_MS,
    }));
    function invalidateOlderLoad() {
      olderLoadRuntime.invalidate();
      // Forward paging belongs to the same window: a session switch, a
      // transcript renewal or an explicit reset must abandon both lanes and
      // leave whichever loading state the view was in.
      newerRequestId += 1;
      if (newerLoad) {
        const controller = newerLoad.controller;
        newerLoad = null;
        try {
          controller.abort();
        } catch (_error) {}
      }
      const view = typeof transcriptView === "function" ? transcriptView() : null;
      if (view && typeof view.olderLoadFailed === "function") view.olderLoadFailed();
      if (view && typeof view.newerLoadFailed === "function") view.newerLoadFailed();
    }

    function usableOlderHistoryCursor(data) {
      return CodoxearTranscript.hasUsableOlderHistory(data) ? CodoxearTranscript.historyCursorFromPayload(data) : null;
    }

    function oldestRenderedHistoryCursor() {
      return transcriptView().oldestRenderedHistoryCursor() || transcriptView().historyCursor();
    }

    function clearRenderedTranscriptRange() {
      transcriptView().replaceWith([]);
    }

    function initPageLimit() {
      return INIT_PAGE_LIMIT;
    }

    function olderPageLimit() {
      return OLDER_PAGE_LIMIT;
    }


async function loadTranscriptWindowAtCursor(cursor, { before = 30, after = 30 } = {}) {
  const cleanCursor = String(cursor || "").trim();
  if (!sessionState.get("selected") || !cleanCursor) return null;
  const sid = sessionState.get("selected");
  const gen = currentGeneration();
  invalidateOlderLoad();
  const beforeLimit = Math.max(0, Math.floor(Number(before) || 0));
  const afterLimit = Math.max(0, Math.floor(Number(after) || 0));
  try {
    const data = await api(`/api/sessions/${sid}/messages/window?cursor=${encodeURIComponent(cleanCursor)}&before=${beforeLimit}&after=${afterLimit}`);
    if (sessionState.get("selected") !== sid || currentGeneration() !== gen) return null;
    const events = Array.isArray(data.events) ? data.events : [];
    const nextCursor = usableOlderHistoryCursor(data);
    const hasNewer = data ? data.has_newer !== false : true;
    const liveCursor = data && typeof data.live_cursor === "string" ? data.live_cursor : null;
    transcriptView().replaceWith(events, {
      detached: true,
      cursor: nextCursor,
      nextHasMore: Boolean(nextCursor),
      hasNewer,
      liveCursor,
    });
    if (!hasNewer && liveCursor) transcriptSlotRuntime.setLiveCursor(liveCursor);
    return data;
  } catch (error) {
    if (error && error.status === 401) handleAppAuthLoss();
    else if (sessionState.get("selected") === sid && currentGeneration() === gen) showOlderLoadError();
    return null;
  }
}

function prependOlderEvents(allEvents, { preserveViewport = false, historyCursor = null, hasMore = false } = {}) {
  return transcriptView().prependEvents(allEvents, { preserveViewport, cursor: historyCursor, nextHasMore: hasMore });
}

async function loadOlderMessages({ auto = false, cancelOnScroll = true, forcePreserveViewport = null } = {}) {
  const state = olderLoadRuntime.snapshot();
  if (!sessionState.get("selected") || !state.hasMore || state.isLoading) return false;
  if (auto && !olderLoadRuntime.markAutoTrigger()) return false;
  const sid = sessionState.get("selected");
  const gen = currentGeneration();
  const load = olderLoadRuntime.beginLoad({ cancelOnScroll });
  const view = typeof transcriptView === "function" ? transcriptView() : null;
  if (view && !view.beginOlderLoad()) {
    olderLoadRuntime.finishLoad(load);
    return false;
  }
  try {
    const reqCursor = oldestRenderedHistoryCursor();
    if (!reqCursor) throw new Error("history cursor missing");
    const data = await api(`/api/sessions/${sid}/messages/history?cursor=${encodeURIComponent(reqCursor)}&limit=${olderPageLimit()}`, {
      signal: load.signal,
    });
    if (sessionState.get("selected") !== sid || currentGeneration() !== gen || !olderLoadRuntime.isCurrent(load)) return false;
    const evs = Array.isArray(data.events) ? data.events : [];
    const nextCursor = usableOlderHistoryCursor(data);
    const nextHasOlder = Boolean(nextCursor);
    clearOlderLoadError();
    if (evs.length) {
      if (view) view.prependEvents(evs, { preserveViewport: forcePreserveViewport !== null ? forcePreserveViewport : auto, cursor: nextCursor, nextHasMore: nextHasOlder });
      else {
        prependOlderEvents(evs, { preserveViewport: forcePreserveViewport !== null ? forcePreserveViewport : auto, historyCursor: nextCursor, hasMore: nextHasOlder });
        setOlderState({ hasMore: nextHasOlder, isLoading: false });
      }
      return true;
    }
    if (view) {
      view.olderLoadFailed();
      view.setHistory({ cursor: nextCursor, nextHasMore: nextHasOlder });
    } else {
      setOlderState({ hasMore: nextHasOlder, isLoading: false });
    }
    return false;
  } catch (e) {
    if (e && e.status === 401) {
      handleAppAuthLoss();
      return false;
    }
    if (sessionState.get("selected") !== sid || currentGeneration() !== gen || !olderLoadRuntime.isCurrent(load)) return false;
    if (e && e.status === 409) {
      await getSessionLifecycleController().openSession(sid, { useCache: false });
      return false;
    }
    if (view) view.olderLoadFailed();
    else setOlderState({ hasMore: olderLoadRuntime.snapshot().hasMore, isLoading: false });
    showOlderLoadError();
    return false;
  } finally {
    olderLoadRuntime.finishLoad(load);
    // A page restores the prefetch margin it consumed; re-evaluate both edges so
    // a fast reader never arrives at an edge the loader has not refilled.
    if (transcriptScrollRuntime && typeof transcriptScrollRuntime.requestPrefetch === "function") transcriptScrollRuntime.requestPrefetch();
  }
}

function lastRenderedHistoryCursor() {
  const rows = transcriptView().renderedMessageRows();
  for (let index = rows.length - 1; index >= 0; index -= 1) {
    const row = rows[index];
    const cursor = row && row.dataset ? row.dataset.historyCursor : "";
    if (cursor) return String(cursor);
  }
  return "";
}

// Forward paging: the mirror of loadOlderMessages. It is what makes the
// transcript one continuous conversation instead of a document whose end is the
// last thing that happened to be loaded. The server page carries `has_newer`
// (does the log continue past this page?) and, when it does not, the `live_cursor`
// of that edge, so the live stream can be re-based onto the tail without a
// second request and without losing rows written during the fetch.
async function loadNewerMessages({ auto = false } = {}) {
  if (!sessionState.get("selected")) return false;
  const view = typeof transcriptView === "function" ? transcriptView() : null;
  if (!view || typeof view.beginNewerLoad !== "function") return false;
  if (view.state().renderedAtLiveTail) return false;
  if (newerLoad) return false;
  if (auto && performance.now() < newerFailUntilMs) return false;
  const sid = sessionState.get("selected");
  const gen = currentGeneration();
  const cursor = lastRenderedHistoryCursor();
  if (!cursor) return false;
  if (!view.beginNewerLoad()) return false;
  newerRequestId += 1;
  const requestId = newerRequestId;
  const controller = new AbortController();
  newerLoad = { requestId, controller };
  try {
    const data = await api(`/api/sessions/${sid}/messages/newer?cursor=${encodeURIComponent(cursor)}&limit=${olderPageLimit()}`, {
      signal: controller.signal,
    });
    if (sessionState.get("selected") !== sid || currentGeneration() !== gen || newerRequestId !== requestId) return false;
    newerFailUntilMs = 0;
    const events = Array.isArray(data.events) ? data.events : [];
    const hasNewer = Boolean(data.has_newer);
    if (!events.length && hasNewer) {
      // The page reached the end of a rotated log file whose session continues
      // elsewhere: no row can be appended here, so asking again would spin. Back
      // off like a failure; the jump control still installs the bound tail.
      newerFailUntilMs = performance.now() + OLDER_AUTO_COOLDOWN_MS;
      return false;
    }
    const liveCursor = typeof data.live_cursor === "string" && data.live_cursor ? data.live_cursor : null;
    view.appendNewerEvents(events, { hasNewer, liveCursor });
    if (!hasNewer && liveCursor) transcriptSlotRuntime.setLiveCursor(liveCursor);
    return true;
  } catch (error) {
    if (sessionState.get("selected") !== sid || currentGeneration() !== gen || newerRequestId !== requestId) return false;
    if (error && error.status === 401) {
      handleAppAuthLoss();
      return false;
    }
    if (error && error.status === 409) {
      await getSessionLifecycleController().openSession(sid, { useCache: false });
      return false;
    }
    newerFailUntilMs = performance.now() + OLDER_AUTO_COOLDOWN_MS;
    return false;
  } finally {
    if (newerRequestId === requestId) {
      newerLoad = null;
      view.newerLoadFailed();
    }
    if (transcriptScrollRuntime && typeof transcriptScrollRuntime.requestPrefetch === "function") transcriptScrollRuntime.requestPrefetch();
  }
}

// Install the transcript's live tail. This is the one operation behind the jump
// control, `G`, and "sending follows your own message": it fetches, verifies the
// transcript identity, installs the window, and re-bases the live stream. It
// cannot leave the view claiming to be at the end when it is not, because the
// only thing that sets that claim is the installed window itself.
async function attachTail({ force = false } = {}) {
  const sid = sessionState.get("selected");
  if (!sid) return false;
  const gen = currentGeneration();
  const view = typeof transcriptView === "function" ? transcriptView() : null;
  if (!view) return false;
  if (!force && view.state().renderedAtLiveTail) return true;
  invalidateOlderLoad();
  try {
    const data = await api(`/api/sessions/${sid}/messages/tail?limit=${initPageLimit()}`);
    if (sessionState.get("selected") !== sid || currentGeneration() !== gen) return false;
    const listed = CodoxearTranscript.transcriptSnapshotFromData(data);
    const current = typeof transcriptSlotRuntime.activeSnapshot === "function" ? transcriptSlotRuntime.activeSnapshot() : null;
    if (
      current &&
      current.state === "bound" &&
      listed.state === "bound" &&
      current.key &&
      listed.key &&
      current.key !== listed.key
    ) {
      // The backend replaced the working context; only openSession owns that
      // replacement boundary.
      await getSessionLifecycleController().openSession(sid, { useCache: false, forceRender: true });
      return true;
    }
    if (listed.state === "pending_bind") {
      await getSessionLifecycleController().openSession(sid, { useCache: false });
      return false;
    }
    if (listed.state !== "bound") {
      // A failed or unknown tail has no content to install; clearing the visible
      // transcript because a fetch went wrong is the one thing this operation
      // must never do.
      return false;
    }
    updateSessionTranscriptSlot(sid, data);
    const events = Array.isArray(data.events) ? data.events : [];
    const cursor = usableOlderHistoryCursor(data);
    view.replaceWith(events, {
      cursor,
      nextHasMore: Boolean(cursor),
      liveCursor: typeof data.live_cursor === "string" ? data.live_cursor : null,
    });
    applySessionRuntimeFromTail(sid, data);
    markClickFirstPaint();
    kickPoll(0);
    return true;
  } catch (error) {
    if (error && error.status === 401) {
      handleAppAuthLoss();
      return false;
    }
    if (error && error.status === 409) {
      await getSessionLifecycleController().openSession(sid, { useCache: false });
      return true;
    }
    return false;
  }
}

// Older-history search window loading (loadNearestOlderChatSearchWindow /
// loadChatSearchCursorWindow) now lives in the CodoxearChatSearch
// controller (codoxear/static/app_chat_search.js). app.js keeps the
// transcript/older-load authority those paths invoke through injected
// deps (olderLoadRuntime, loadOlderMessages, renderDetachedTranscript
// Window, openSession, handleAppAuthLoss, invalidateOlderLoad,
// setOlderState, showOlderLoadError).

function maybeAutoLoadOlder() {
  // The scroll runtime detects the top edge; this controller owns the policy
  // transition into LOADING_OLDER.
  return transcriptView().state().state === "BROWSING";
}

function applySessionRuntimeFromTail(sessionId, data) {
  const slot = syncActiveTranscriptSlot(sessionId);
  transcriptSlotRuntime.setLiveCursor(slot.state === "bound" && typeof data.live_cursor === "string" && data.live_cursor ? data.live_cursor : null);
  // Only update the older-history cursor when the payload actually carries
  // older-history metadata. Poll/SSE responses omit it; overwriting with null
  // would hide the "load older messages" affordance and break scrolling up.
  const incomingCursor = usableOlderHistoryCursor(data);
  const payloadHasOlderInfo = data && (typeof data.has_older !== "undefined" || typeof data.history_cursor !== "undefined");
  if (payloadHasOlderInfo) {
    transcriptView().setHistory({ cursor: incomingCursor, nextHasMore: Boolean(incomingCursor) });
  }
  const nowBusy = Boolean(data && data.busy);
  sessionState.set("turnOpen", nowBusy);
  const queueLen = data && Number.isFinite(Number(data.queue_len)) ? Number(data.queue_len) : 0;
  const session = getSessionIndex().get(sessionId);
  updateTypingStatsFromSession(session, { updateSubagents: false });
  const subagentsRunning = session ? Math.max(0, Math.floor(Number(session.subagents_running) || 0)) : 0;
  const subagentDetails = session && Array.isArray(session.subagent_details) ? session.subagent_details.slice() : [];
  // Applied before the runtime commit so a non-busy tail's setVisible(false)
  // clears it. An absent field leaves the peek alone; an explicit null clears it.
  if (data && Object.prototype.hasOwnProperty.call(data, "activity")) transcript.typingRowRuntime.updateActivityPeek(data.activity);
  sessionState.applyRuntime({ running: nowBusy, queueLen, token: data ? data.token || null : null, subagentsRunning, subagentDetails });
  if (slot.state === "bound") {
    const s = getSessionIndex().get(sessionId);
    if (s) rememberTailSnapshot(sessionId, s, data);
  } else {
    transcriptSlotRuntime.deleteTailCache(sessionId);
  }
}

function renderSessionTail(events, { historyCursor = null, hasMore = false } = {}) {
  transcriptView().replaceWith(events, { cursor: historyCursor, nextHasMore: hasMore });
  markClickFirstPaint();
}


function recoveryPromptPreview(text, maxLen = 320) {
  return codoxearDisplay.recoveryPromptPreview(text, maxLen);
}

function recoveryDetailsText(sessionId, s) {
  const lines = [
    "Codoxear recovery details",
    `Session: ${sessionId}`,
  ];
  if (s && s.cwd) lines.push(`cwd: ${s.cwd}`);
  if (s && s.agent_backend) lines.push(`backend: ${s.agent_backend}`);
  if (s && sessionLaunchFailed(s)) {
    lines.push("state: launch failed");
    if (s.launch_stage) lines.push(`launch stage: ${s.launch_stage}`);
    const safeLaunchError = redactedLaunchErrorText(s.launch_error);
    if (safeLaunchError) lines.push(`launch error: ${safeLaunchError}`);
    if (s.model_provider) lines.push(`model provider: ${s.model_provider}`);
    if (s.model) lines.push(`model: ${s.model}`);
    if (s.reasoning_effort) lines.push(`reasoning: ${s.reasoning_effort}`);
    if (s.service_tier) lines.push(`service tier: ${s.service_tier}`);
    if (s.tmux_session || s.tmux_window) lines.push(`tmux: ${s.tmux_session || "-"}${s.tmux_window ? ":" + s.tmux_window : ""}`);
    const submitted = Number.isFinite(Number(s.submitted_user_message_count)) ? Number(s.submitted_user_message_count) : 0;
    if (submitted > 0) lines.push(`submitted prompts: ${submitted}`);
  }
  if (s && s.orphan_recovery) lines.push("state: missing session/orphan recovery");
  if (s && s.queue_recovery) lines.push("state: queued recovery items present");
  if (s && s.commit_unknown_send) lines.push("state: direct send commit unknown");
  const qn = s && Number.isFinite(Number(s.queue_len)) ? Number(s.queue_len) : 0;
  if (qn > 0) lines.push(`queued recovery items: ${qn}`);
  const preview = recoveryPromptPreview(s && s.commit_unknown_send_text ? s.commit_unknown_send_text : "", 2000);
  if (preview) lines.push("", "Unknown-send prompt:", preview);
  return lines.join("\n");
}

async function dismissFailedLaunchRecord(sessionId) {
  const s = getSessionIndex().get(sessionId);
  if (!sessionLaunchFailed(s)) {
    setToast("launch record is not failed");
    return;
  }
  const confirmed = await confirmApp({
    title: "Dismiss launch record?",
    message: "Dismiss this launch record?",
    confirmText: "Dismiss",
    cancelText: "Cancel",
    destructive: true,
  });
  if (!confirmed) return;
  try {
    await api(`/api/sessions/${sessionId}/delete`, { method: "POST", body: {} });
    getSessionLifecycleController().clearDeletedSessionClientState(sessionId);
    await refreshSessions();
    setToast("Dismissed launch record");
  } catch (err) {
    setToast(`dismiss error: ${err && err.message ? err.message : "unknown error"}`);
  }
}

function renderPendingTranscriptSlot(sessionId) {
  transcriptView().replaceWith([]);
  restorePendingUserRowsForSession(sessionId);
  markClickFirstPaint();
}

function renderTranscriptLoading(sessionId) {
  transcriptView().replaceWithLoading();
  restorePendingUserRowsForSession(sessionId);
  markClickFirstPaint();
}

function renderTranscriptLoadError(sessionId, err, { preserveTranscript = false } = {}) {
  if (!preserveTranscript) {
    transcriptView().replaceWith([]);
    restorePendingUserRowsForSession(sessionId);
  }
  const reason = err && err.message ? ` ${err.message}` : "";
  transcriptView().showLoadError({
    message: `Could not load transcript.${reason}`,
    onRetry: (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (sessionState.get("selected") !== sessionId) return;
      void getSessionLifecycleController().openSession(sessionId, { useCache: true });
    },
  });
  sessionState.set("turnOpen", false);
  sessionState.applyRuntime({ running: false });
  markClickFirstPaint();
}

function applyCachedTail(sessionId, cache, sessionMeta) {
  updateSessionTranscriptSlot(sessionId, {
    transcript_state: "bound",
    thread_id: cache.threadId || (sessionMeta ? sessionMeta.thread_id : null),
    log_path: cache.logPath || (sessionMeta ? sessionMeta.log_path : null),
  });
  syncActiveTranscriptSlot(sessionId);
  transcriptSlotRuntime.setLiveCursor(cache.liveCursor || null);
  transcriptView().setHistory({
    cursor: typeof cache.historyCursor === "string" && cache.historyCursor ? cache.historyCursor : null,
    nextHasMore: Boolean(cache.hasOlder),
  });
  renderSessionTail(cache.events, {
    historyCursor: typeof cache.historyCursor === "string" && cache.historyCursor ? cache.historyCursor : null,
    hasMore: Boolean(cache.hasOlder),
  });
  const metaBusy = Boolean(sessionMeta && sessionMeta.busy);
  const cachedBusy = Boolean(cache.busy) || metaBusy;
  const queueLen =
    sessionMeta && Number.isFinite(Number(sessionMeta.queue_len))
      ? Number(sessionMeta.queue_len)
      : Number.isFinite(Number(cache.queueLen))
        ? Number(cache.queueLen)
        : 0;
  sessionState.set("turnOpen", cachedBusy);
  updateTypingStatsFromSession(sessionMeta, { updateSubagents: false });
  const subagentsRunning = sessionMeta ? Math.max(0, Math.floor(Number(sessionMeta.subagents_running) || 0)) : 0;
  const subagentDetails = sessionMeta && Array.isArray(sessionMeta.subagent_details) ? sessionMeta.subagent_details.slice() : [];
  sessionState.applyRuntime({
    running: cachedBusy,
    queueLen,
    token: cache.token || (sessionMeta ? sessionMeta.token || null : null),
    subagentsRunning,
    subagentDetails,
  });
}

async function applyLiveMessageData(sid, gen, data) {
  return getSendLifecycleController().messageFlowController.applyLiveMessageData(sid, gen, data);
}

async function pollMessages(sid = sessionState.get("selected"), gen = currentGeneration()) {
  return getSendLifecycleController().messageFlowController.pollMessages(sid, gen);
}

async function jumpToLatest() {
  if (!sessionState.get("selected")) return;
  const sid = sessionState.get("selected");
  invalidateOlderLoad();
  const ok = await attachTail({ force: true });
  if (sessionState.get("selected") !== sid) return;
  if (!ok) setToast("Could not load the latest messages");
  kickPoll(0);
}

function rememberPendingHashSession(sid) {
  pendingHashSessionId = String(sid || "").trim();
}

function maybeSelectPendingHashSession() {
  const sid = pendingHashSessionId;
  if (!sid || pendingHashSessionSelectInFlight) return;
  if (sessionIdFromHash() !== sid) {
    rememberPendingHashSession("");
    return;
  }
  if (sid === sessionState.get("selected")) {
    rememberPendingHashSession("");
    return;
  }
  const session = getSessionIndex().get(sid);
  if (!sessionSelectable(session)) return;
  rememberPendingHashSession("");
  pendingHashSessionSelectInFlight = true;
  void getSessionLifecycleController().selectSession(sid)
    .catch((e) => {
      if (e && e.status === 401) handleAppAuthLoss();
      else console.error("pending hash session select failed", e);
    })
    .finally(() => {
      pendingHashSessionSelectInFlight = false;
    });
}
    return Object.freeze({
      olderLoadRuntime, invalidateOlderLoad, clearOlderLoadError, showOlderLoadError, setOlderState,
      loadTranscriptWindowAtCursor, loadOlderMessages, loadNewerMessages, attachTail,
      maybeAutoLoadOlder, clearRenderedTranscriptRange,
      applySessionRuntimeFromTail, renderSessionTail, recoveryDetailsText,
      renderPendingTranscriptSlot, renderTranscriptLoading, renderTranscriptLoadError, applyCachedTail,
      applyLiveMessageData, pollMessages, jumpToLatest, rememberPendingHashSession, maybeSelectPendingHashSession,
    });
  }

export { createOlderLoadRuntime, createMessageHistoryController };
