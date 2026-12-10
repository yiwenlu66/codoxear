
  const VIEW_STATES = Object.freeze({
    LIVE: "LIVE",
    BROWSING: "BROWSING",
    LOADING_OLDER: "LOADING_OLDER",
    LOADING_NEWER: "LOADING_NEWER",
    REPLACING: "REPLACING",
  });

  function requireFunction(value, name) {
    if (typeof value !== "function") throw new TypeError(`transcript view dependency missing: ${name}`);
    return value;
  }

  function requireObject(value, name) {
    if (!value || typeof value !== "object") throw new TypeError(`transcript view dependency missing: ${name}`);
    return value;
  }

  // This is the policy boundary for the transcript. Rendering, scrolling, and
  // older-page mechanics remain in their focused runtimes; this controller is
  // the only code allowed to decide when each mechanic may mutate the view.
  function createTranscriptViewController(options = {}) {
    const root = requireObject(options.root, "root");
    const el = requireFunction(options.el, "el");
    const bottomSentinel = requireObject(options.bottomSentinel, "bottomSentinel");
    const messageRows = requireObject(options.messageRows, "messageRows");
    const transcript = requireObject(options.transcript, "transcript");
    const getMessageRowDeps = requireFunction(options.getMessageRowDeps, "getMessageRowDeps");
    const getSelectedSessionId = requireFunction(options.getSelectedSessionId, "getSelectedSessionId");
    const getTranscriptKey = typeof options.getTranscriptKey === "function" ? options.getTranscriptKey : () => "";
    const policyRuntime = requireObject(options.policyRuntime, "policyRuntime");
    const afterReplace = typeof options.afterReplace === "function" ? options.afterReplace : null;
    const domRuntime = requireObject(policyRuntime.domRuntime, "policyRuntime.domRuntime");
    const scrollRuntime = requireObject(policyRuntime.scrollRuntime, "policyRuntime.scrollRuntime");
    const setOlderState = requireFunction(policyRuntime.setOlderState, "policyRuntime.setOlderState");
    const getScrollTop = requireFunction(policyRuntime.getScrollTop, "policyRuntime.getScrollTop");
    const safeMakeRow = (event, rowOptions) => {
      const rowDeps = getMessageRowDeps();
      return requireFunction(messageRows.safeMakeRow, "messageRows.safeMakeRow")(event, rowOptions, {
        el: rowDeps?.el,
        chatMarkdownHtmlCached: rowDeps?.chatMarkdownHtmlCached,
        upgradeCandidateFileRefs: rowDeps?.upgradeCandidateFileRefs,
        time24: rowDeps?.time24,
        iconSvg: rowDeps?.iconSvg,
        copyToClipboard: rowDeps?.copyToClipboard,
        setToast: rowDeps?.setToast,
        chatAssistantDedupeKey: rowDeps?.chatAssistantDedupeKey,
        setTimeout: rowDeps?.setTimeout,
        consoleError: rowDeps?.consoleError,
        selectedSessionId: getSelectedSessionId(),
      });
    };

    function renderedMessageRows() {
      return requireFunction(messageRows.renderedMessageRows, "messageRows.renderedMessageRows")(root);
    }

    const renderRuntime = requireFunction(transcript.createTranscriptRenderRuntime, "transcript.createTranscriptRenderRuntime")({
      document: options.document,
      bottomSentinel,
      root,
      safeMakeRow,
      normalizeEvents: options.renderRuntime?.normalizeEvents,
      consumePendingUserIfMatches: options.renderRuntime?.consumePendingUserIfMatches,
      isDuplicateEvent: options.renderRuntime?.isDuplicateEvent,
      isAdjacentAssistantDuplicateEvent: options.renderRuntime?.isAdjacentAssistantDuplicateEvent,
      markEventSeen: options.renderRuntime?.markEventSeen,
      markFirstPaint: options.renderRuntime?.markFirstPaint,
      restorePendingRows: options.renderRuntime?.restorePendingRows,
      resetRecentEvents: options.renderRuntime?.resetRecentEvents,
      setOlderState: options.renderRuntime?.setOlderState,
      firstVisibleMessageRow: options.renderRuntime?.firstVisibleMessageRow,
      getScrollTop: options.renderRuntime?.getScrollTop,
      getSelectedSessionId: options.renderRuntime?.getSelectedSessionId,
      domRuntime: options.renderRuntime?.domRuntime,
      scrollRuntime: options.renderRuntime?.scrollRuntime,
      typingRowRuntime: options.renderRuntime?.typingRowRuntime,
      historySlackRows: options.renderRuntime?.historySlackRows,
    });

    let currentState = VIEW_STATES.LIVE;
    let historyCursor = null;
    let hasMore = false;
    let queuedLiveEvents = [];
    let queuedLiveCursor = null;
    // The committed live-tail horizon belongs to the rendered transcript view,
    // distinct from the transport's active liveCursor: it advances only when a
    // non-stale live-tail snapshot or delta actually commits to live-tail DOM,
    // queues behind LOADING_OLDER until flush, and clears on detach/reset.
    // `finalReplyCursor` is scoped to the current (sessionId, transcriptKey)
    // and is set only when live append / queued flush actually renders a new
    // `final_response` row (never on historical replaceWith).
    let committedLiveHorizon = null;
    const committedHorizonListeners = new Set();

    function normalizeLiveCursor(cursor) {
      return typeof cursor === "string" && cursor.trim() ? cursor.trim() : null;
    }

    function isFinalAssistantReply(event) {
      return Boolean(event && event.role === "assistant" && event.message_class === "final_response");
    }

    function notifyCommittedHorizon() {
      const snapshot = committedHorizon();
      for (const listener of Array.from(committedHorizonListeners)) listener(snapshot);
    }

    function committedHorizon() {
      if (!committedLiveHorizon) return null;
      if (!scrollRuntime.snapshot().renderedAtLiveTail) return null;
      return committedLiveHorizon;
    }

    function clearCommittedHorizon() {
      queuedLiveCursor = null;
      if (!committedLiveHorizon) return false;
      committedLiveHorizon = null;
      notifyCommittedHorizon();
      return true;
    }

    function commitLiveHorizon(cursor, { sawFinal = false, resetFinal = false } = {}) {
      const nextCursor = normalizeLiveCursor(cursor);
      const sessionId = String(getSelectedSessionId() || "").trim();
      if (!scrollRuntime.snapshot().renderedAtLiveTail) {
        clearCommittedHorizon();
        return false;
      }
      if (!nextCursor || !sessionId) return false;
      const transcriptKey = String(getTranscriptKey() || "").trim();
      const sameScope = Boolean(
        committedLiveHorizon
        && committedLiveHorizon.sessionId === sessionId
        && committedLiveHorizon.transcriptKey === transcriptKey,
      );
      const finalReplyCursor = sawFinal
        ? nextCursor
        : (!resetFinal && sameScope ? committedLiveHorizon.finalReplyCursor : null);
      if (
        sameScope
        && committedLiveHorizon.liveCursor === nextCursor
        && committedLiveHorizon.finalReplyCursor === finalReplyCursor
      ) {
        return false;
      }
      committedLiveHorizon = Object.freeze({
        sessionId,
        transcriptKey,
        liveCursor: nextCursor,
        finalReplyCursor,
      });
      notifyCommittedHorizon();
      return true;
    }

    function subscribeCommittedHorizon(listener) {
      requireFunction(listener, "listener");
      committedHorizonListeners.add(listener);
      return () => committedHorizonListeners.delete(listener);
    }

    function setHistory({ cursor = historyCursor, nextHasMore = hasMore } = {}) {
      historyCursor = typeof cursor === "string" && cursor ? cursor : null;
      hasMore = Boolean(nextHasMore && historyCursor);
      setOlderState({ hasMore, isLoading: currentState === VIEW_STATES.LOADING_OLDER });
    }

    function enter(state) {
      currentState = state;
      setOlderState({ hasMore, isLoading: currentState === VIEW_STATES.LOADING_OLDER });
      return state;
    }

    // Whether the rendered window ends at the log's end is the fact that decides
    // if the in-flight turn may be drawn, so every mutation that can change it
    // must let the projection owner re-read it. Containers that never change it
    // pass through here without firing.
    function reprojectIfAttachmentChanged(wasAttached) {
      const isAttached = Boolean(scrollRuntime.snapshot().renderedAtLiveTail);
      if (isAttached === wasAttached) return false;
      if (typeof afterReplace === "function") afterReplace();
      return true;
    }

    function appendNow(events) {
      let changed = false;
      let appendedFinal = false;
      for (const event of events) {
        if (renderRuntime.appendEvent(event)) {
          changed = true;
          if (isFinalAssistantReply(event)) appendedFinal = true;
        }
      }
      return { changed, appendedFinal };
    }

    function appendEvents(events, { liveCursor = null } = {}) {
      const list = Array.isArray(events) ? events : [];
      const nextCursor = normalizeLiveCursor(liveCursor);
      if (currentState === VIEW_STATES.REPLACING) return false;
      // A live delta arriving while an older page is in flight must not be
      // dropped merely because prepend owns the viewport for that moment.
      // Its horizon queues with the events and commits only on flush.
      // Detached older windows do not host the live tail, so they must never
      // enqueue live deltas or cursors while loading older pages.
      if (currentState === VIEW_STATES.LOADING_OLDER || currentState === VIEW_STATES.LOADING_NEWER) {
        if (!scrollRuntime.snapshot().renderedAtLiveTail) {
          clearCommittedHorizon();
          return false;
        }
        if (list.length) queuedLiveEvents.push(...list);
        if (nextCursor) queuedLiveCursor = nextCursor;
        return false;
      }
      if (!list.length && !nextCursor) return false;
      if (!scrollRuntime.snapshot().renderedAtLiveTail) {
        const { changed } = list.length ? appendNow(list) : { changed: false };
        clearCommittedHorizon();
        return changed;
      }
      const attachedBefore = Boolean(scrollRuntime.snapshot().renderedAtLiveTail);
      const { changed, appendedFinal } = list.length ? appendNow(list) : { changed: false, appendedFinal: false };
      if (!scrollRuntime.snapshot().renderedAtLiveTail) clearCommittedHorizon();
      else if (nextCursor) commitLiveHorizon(nextCursor, { sawFinal: appendedFinal });
      reprojectIfAttachmentChanged(attachedBefore);
      return changed;
    }

    function flushQueuedLiveEvents() {
      if (!queuedLiveEvents.length && !queuedLiveCursor) return false;
      const queued = queuedLiveEvents;
      const nextCursor = queuedLiveCursor;
      queuedLiveEvents = [];
      queuedLiveCursor = null;
      if (!scrollRuntime.snapshot().renderedAtLiveTail) {
        clearCommittedHorizon();
        return false;
      }
      const { changed, appendedFinal } = queued.length ? appendNow(queued) : { changed: false, appendedFinal: false };
      if (!scrollRuntime.snapshot().renderedAtLiveTail) clearCommittedHorizon();
      else if (nextCursor) commitLiveHorizon(nextCursor, { sawFinal: appendedFinal });
      return changed;
    }

    function beginOlderLoad() {
      // An explicit older-page request must also be legal from LIVE: a
      // transcript shorter than the viewport cannot scroll, so the
      // scroll-driven LIVE -> BROWSING transition never fires and a
      // BROWSING-only gate leaves the "Load older messages" button
      // permanently dead. Scroll-edge auto-loads stay gated on BROWSING by
      // maybeAutoLoadOlder, so widening this gate only affects explicit
      // requests.
      if ((currentState !== VIEW_STATES.BROWSING && currentState !== VIEW_STATES.LIVE) || !hasMore) return false;
      enter(VIEW_STATES.LOADING_OLDER);
      return true;
    }

    function prependEvents(events, { cursor = historyCursor, nextHasMore = hasMore, preserveViewport = true } = {}) {
      if (currentState !== VIEW_STATES.LOADING_OLDER) return false;
      const attachedBefore = Boolean(scrollRuntime.snapshot().renderedAtLiveTail);
      const changed = renderRuntime.prependOlderEvents(events, { preserveViewport });
      enter(VIEW_STATES.BROWSING);
      setHistory({ cursor, nextHasMore });
      if (!scrollRuntime.snapshot().renderedAtLiveTail) clearCommittedHorizon();
      flushQueuedLiveEvents();
      reprojectIfAttachmentChanged(attachedBefore);
      return changed;
    }

    // Forward paging. A forward page is appended below the viewport, so it never
    // moves what the reader is looking at, and the page's `hasNewer` flag is
    // what re-establishes the tail: the window now ends at the log's end, the
    // live transport is re-based onto that edge, and the in-flight turn becomes
    // renderable again.
    function beginNewerLoad() {
      if (currentState === VIEW_STATES.REPLACING || currentState === VIEW_STATES.LOADING_OLDER || currentState === VIEW_STATES.LOADING_NEWER) return false;
      if (scrollRuntime.snapshot().renderedAtLiveTail) return false;
      enter(VIEW_STATES.LOADING_NEWER);
      return true;
    }

    function appendNewerEvents(events, { hasNewer = true, liveCursor = null } = {}) {
      if (currentState !== VIEW_STATES.LOADING_NEWER) return false;
      const attachedBefore = Boolean(scrollRuntime.snapshot().renderedAtLiveTail);
      const changed = renderRuntime.appendNewerEvents(events, { hasNewer: Boolean(hasNewer) });
      const attached = Boolean(scrollRuntime.snapshot().renderedAtLiveTail);
      enter(attached ? VIEW_STATES.LIVE : VIEW_STATES.BROWSING);
      if (attached) {
        const nextCursor = normalizeLiveCursor(liveCursor);
        if (nextCursor) commitLiveHorizon(nextCursor, { sawFinal: false, resetFinal: false });
        else clearCommittedHorizon();
      } else {
        clearCommittedHorizon();
      }
      flushQueuedLiveEvents();
      reprojectIfAttachmentChanged(attachedBefore);
      return changed;
    }

    function newerLoadFailed() {
      if (currentState !== VIEW_STATES.LOADING_NEWER) return false;
      enter(VIEW_STATES.BROWSING);
      flushQueuedLiveEvents();
      return true;
    }

    function olderLoadFailed() {
      if (currentState !== VIEW_STATES.LOADING_OLDER) return false;
      enter(VIEW_STATES.BROWSING);
      flushQueuedLiveEvents();
      return true;
    }

    function replaceWith(events, { cursor = null, nextHasMore = false, preserveScroll = false, detached = false, liveCursor = null, hasNewer = true } = {}) {
      enter(VIEW_STATES.REPLACING);
      queuedLiveEvents = [];
      queuedLiveCursor = null;
      setHistory({ cursor, nextHasMore });
      const changed = detached
        ? renderRuntime.renderDetachedTranscriptWindow(events, { hasMore: Boolean(nextHasMore && cursor), hasNewer: Boolean(hasNewer) })
        : renderRuntime.renderTranscript(events, { preserveScroll });
      if (!detached) {
        scrollRuntime.enableAutoScroll();
        scrollRuntime.markLiveTail();
        scrollRuntime.scheduleScrollToBottom({ double: true, reason: "attach" });
      }
      const attached = Boolean(scrollRuntime.snapshot().renderedAtLiveTail);
      enter(attached ? VIEW_STATES.LIVE : VIEW_STATES.BROWSING);
      const nextCursor = normalizeLiveCursor(liveCursor);
      if (attached && nextCursor) commitLiveHorizon(nextCursor, { sawFinal: false, resetFinal: true });
      else clearCommittedHorizon();
      // DOM replacement detaches store-projected rows (typing/subagent activity);
      // their owner re-projects from the state authority after every rebuild.
      if (typeof afterReplace === "function") afterReplace();
      return changed;
    }

    function replaceWithPlaceholder(renderPlaceholder, { cursor = null, nextHasMore = false } = {}) {
      enter(VIEW_STATES.REPLACING);
      queuedLiveEvents = [];
      queuedLiveCursor = null;
      setHistory({ cursor, nextHasMore });
      // renderTranscript owns event/decorations reset; an empty replacement is
      // still a replacement and is the only path that may clear the DOM.
      renderRuntime.renderTranscript([], { preserveScroll: false });
      requireFunction(renderPlaceholder, "renderPlaceholder")();
      scrollRuntime.enableAutoScroll();
      scrollRuntime.markLiveTail();
      enter(VIEW_STATES.LIVE);
      clearCommittedHorizon();
      if (typeof afterReplace === "function") afterReplace();
    }

    function replaceWithLoading({ cursor = null, nextHasMore = false } = {}) {
      replaceWithPlaceholder(() => {
        const row = el("div", { class: "msg-row assistant typing-row transcript-loading-row" });
        row.dataset.role = "assistant";
        row.appendChild(el("div", { class: "msg assistant loading", role: "status", "aria-live": "polite", text: "Loading transcript…" }));
        root.insertBefore(row, bottomSentinel);
      }, { cursor, nextHasMore });
    }

    function showLoadError({ message, onRetry }) {
      for (const row of Array.from(root.querySelectorAll(".transcript-error-row"))) row.remove();
      const row = el("div", { class: "msg-row assistant typing-row transcript-error-row" });
      row.dataset.role = "assistant";
      const bubble = el("div", { class: "msg assistant error transcript-error", role: "alert" });
      bubble.appendChild(el("span", { class: "transcriptErrorText", text: message }));
      const retryBtn = el("button", {
        class: "icon-btn text-btn transcriptRetryBtn",
        type: "button",
        text: "Retry",
        title: "Retry loading this transcript",
        "aria-label": "Retry loading this transcript",
      });
      retryBtn.onclick = onRetry;
      bubble.appendChild(retryBtn);
      row.appendChild(bubble);
      root.insertBefore(row, bottomSentinel);
    }

    function scrollToBottom({ force = false, events = null, cursor = null, nextHasMore = false, liveCursor = null } = {}) {
      if (force && Array.isArray(events)) return replaceWith(events, { cursor, nextHasMore, liveCursor });
      if (currentState === VIEW_STATES.REPLACING) return false;
      // Only a fresh tail replacement may transition a detached older window
      // back to live tail; scrolling a detached DOM must never mark it live
      // or flush queued deltas onto stale history rows.
      if (!scrollRuntime.snapshot().renderedAtLiveTail) return false;
      scrollRuntime.enableAutoScroll();
      scrollRuntime.markLiveTail();
      scrollRuntime.scheduleScrollToBottom({ syncJump: true, reason: "attach" });
      enter(VIEW_STATES.LIVE);
      flushQueuedLiveEvents();
      return true;
    }

    function observeScroll(method, event) {
      const action = requireFunction(scrollRuntime[method], `scrollRuntime.${method}`);
      // The scroll runtime may synchronously request an older page at the top
      // edge. Move policy into BROWSING first so that request can legally
      // transition to LOADING_OLDER instead of being rejected as LIVE.
      if (currentState === VIEW_STATES.LIVE && !scrollRuntime.shouldStickToBottom()) enter(VIEW_STATES.BROWSING);
      const result = action(event);
      if (currentState === VIEW_STATES.REPLACING || currentState === VIEW_STATES.LOADING_OLDER) return result;
      enter(scrollRuntime.shouldStickToBottom() ? VIEW_STATES.LIVE : VIEW_STATES.BROWSING);
      return result;
    }

    function noteUserScroll() {
      // A reader gesture on the transcript (wheel, touch, scrollbar grab) — it
      // only records who owns the scroll position, so it changes no view
      // state and needs no policy transition.
      return requireFunction(scrollRuntime.noteUserScroll, "scrollRuntime.noteUserScroll")();
    }

    function state() {
      const scroll = scrollRuntime.snapshot();
      return Object.freeze({
        state: currentState,
        scrollTop: Number(getScrollTop()) || 0,
        renderedAtLiveTail: Boolean(scroll.renderedAtLiveTail),
        hasMore,
      });
    }

    return Object.freeze({
      VIEW_STATES,
      safeMakeRow,
      renderedMessageRows,
      loadedUserMessageRows: () => messageRows.loadedUserMessageRows(root),
      loadedCopyMessageRows: () => messageRows.loadedCopyMessageRows(root),
      rowSearchText: (row) => messageRows.rowSearchText(row),
      clearChatSearchMarks: () => messageRows.clearChatSearchMarks(renderedMessageRows()),
      applyChatSearchMarks: (matches, currentRow, query) => messageRows.applyChatSearchMarks(matches, currentRow, query),
      oldestRenderedHistoryCursor: () => messageRows.oldestRenderedHistoryCursor(renderedMessageRows()),
      firstVisibleMessageRow: (scrollTop) => messageRows.firstVisibleMessageRow(renderedMessageRows(), scrollTop),
      appendEvents,
      appendNewerEvents,
      beginNewerLoad,
      beginOlderLoad,
      newerLoadFailed,
      olderLoadFailed,
      prependEvents,
      replaceWith,
      replaceWithPlaceholder,
      replaceWithLoading,
      scrollToBottom,
      observeScroll,
      noteUserScroll,
      setHistory,
      historyCursor: () => historyCursor,
      committedHorizon,
      clearCommittedHorizon,
      subscribeCommittedHorizon,
      showLoadError,
      state,
    });
  }

export { createTranscriptViewController, VIEW_STATES };
