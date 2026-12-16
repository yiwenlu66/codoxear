
  function normalizeTextForPendingMatch(s) {
    return String(s || "").replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  }

  function pendingMatchKey(s) {
    const t = normalizeTextForPendingMatch(s);
    return t.replace(/[ \t]+$/gm, "").replace(/\s+$/, "");
  }

  function isTranscriptEvent(ev) {
    return Boolean(ev && (ev.role === "user" || ev.role === "assistant" || (ev.role === "system" && (ev.kind === "compaction" || ev.kind === "intercom"))));
  }

  function eventKey(ev) {
    if (ev?.kind === "compaction" || ev?.kind === "intercom") return ev.message_id || `${ev.kind}|${ev.ts ?? ""}|${ev.text ?? ""}`;
    if (!ev || (ev.role !== "user" && ev.role !== "assistant")) return "";
    const ts = typeof ev.ts === "number" && Number.isFinite(ev.ts) ? ev.ts : null;
    if (ts === null) return "";
    const tsMs = Math.round(ts * 1000);
    const text = typeof ev.text === "string" ? pendingMatchKey(ev.text) : "";
    return `${ev.role}|${tsMs}|${text}`;
  }

  function chatAssistantDedupeKey(ev) {
    if (!ev || ev.role !== "assistant") return "";
    const raw = typeof ev.text === "string" ? ev.text : "";
    const text = pendingMatchKey(raw).replace(/\s+/g, " ").trim();
    if (!text) return "";
    const messageClass = typeof ev.message_class === "string" ? ev.message_class : "";
    return `${messageClass}|${text}`;
  }

  function createPendingUserController(options = {}) {
    function requirePendingUserFunction(value, name) {
      if (typeof value !== "function") throw new TypeError(`pending user controller dependency missing: ${name}`);
      return value;
    }

    const sessionState = options.sessionState;
    if (!sessionState || typeof sessionState.get !== "function") throw new TypeError("pending user controller dependency missing: sessionState");
    const takePendingUserMatch = requirePendingUserFunction(options.takePendingUserMatch, "takePendingUserMatch");
    const chatInner = options.chatInner;
    if (!chatInner || typeof chatInner.querySelector !== "function") throw new TypeError("pending user controller dependency missing: chatInner");
    const markdownHtml = requirePendingUserFunction(options.markdownHtml, "markdownHtml");
    const time24 = requirePendingUserFunction(options.time24, "time24");
    const rebuildDecorations = requirePendingUserFunction(options.rebuildDecorations, "rebuildDecorations");
    const markEventSeen = requirePendingUserFunction(options.markEventSeen, "markEventSeen");
    const upgradeCandidateFileRefs = requirePendingUserFunction(options.upgradeCandidateFileRefs, "upgradeCandidateFileRefs");

    function consumePendingUserIfMatches(event, sessionId = sessionState.get("selected")) {
      const match = takePendingUserMatch(event, sessionId);
      if (!match) return false;
      const { id } = match;
      const pendingElement = chatInner.querySelector(`.msg.user[data-local-id="${id}"]`);
      if (!pendingElement) return false;

      pendingElement.style.opacity = "1";
      pendingElement.removeAttribute("data-local-id");
      pendingElement.removeAttribute("data-pending");
      // The log row is the truth, so any "not confirmed" mark from an earlier
      // broker judgement is retired with the pending state that carried it.
      pendingElement.removeAttribute("data-unconfirmed");
      const staleNote = pendingElement.querySelector(".pendingNote");
      if (staleNote) staleNote.remove();

      const markdownElement = pendingElement.querySelector(".md");
      if (markdownElement && typeof event.text === "string") {
        markdownElement.innerHTML = markdownHtml(event.text, sessionId);
        // The swapped content is fresh markdown: re-run the same candidate
        // file-ref upgrade makeRow applies at construction, or freshly
        // revealed paths (server-injected attachment lines) stay inert spans.
        void upgradeCandidateFileRefs(markdownElement);
      }

      const row = pendingElement.closest(".msg-row");
      if (row && typeof event.text === "string") row.copyText = event.text;
      if (row && typeof event.ts === "number" && Number.isFinite(event.ts)) row.dataset.ts = String(event.ts);
      const timestamp = pendingElement.querySelector(".ts");
      if (timestamp && typeof event.ts === "number" && Number.isFinite(event.ts)) timestamp.textContent = time24(new Date(event.ts * 1000));
      rebuildDecorations({ preserveScroll: true });
      markEventSeen(event);
      return true;
    }

    return Object.freeze({ consumePendingUserIfMatches });
  }

  function normalizeTailEvent(ev) {
    if (!isTranscriptEvent(ev)) return null;
    const compaction = ev.kind === "compaction";
    if (!compaction && (typeof ev.text !== "string" || !ev.text.trim())) return null;
    const out = compaction ? { role: "system", kind: "compaction" } : ev.kind === "intercom"
      ? { role: "system", kind: "intercom", text: ev.text, intercom_source: ev.intercom_source }
      : { role: ev.role, text: ev.text };
    if (compaction) {
      for (const key of ["tokens_before", "tokens_after", "kept_messages"]) {
        if (Number.isInteger(ev[key]) && ev[key] >= 0) out[key] = ev[key];
      }
      if (ev.trigger === "auto" || ev.trigger === "manual") out.trigger = ev.trigger;
    }
    if (typeof ev.ts === "number" && Number.isFinite(ev.ts)) out.ts = ev.ts;
    if (typeof ev.message_class === "string") out.message_class = ev.message_class;
    if (typeof ev.message_id === "string") out.message_id = ev.message_id;
    if (typeof ev.notification_text === "string") out.notification_text = ev.notification_text;
    if (typeof ev.history_cursor === "string" && ev.history_cursor) out.history_cursor = ev.history_cursor;
    return out;
  }

  function normalizeTranscriptState(data) {
    const raw = data && typeof data.transcript_state === "string" ? data.transcript_state : "";
    if (raw === "bound" || raw === "pending_bind" || raw === "failed") return raw;
    return data && typeof data.log_path === "string" && data.log_path ? "bound" : "pending_bind";
  }

  function transcriptKey(threadId, logPath) {
    if (typeof threadId !== "string" || !threadId) return null;
    if (typeof logPath !== "string" || !logPath) return null;
    return `${threadId}\n${logPath}`;
  }

  function historyCursorFromPayload(data) {
    if (!data || typeof data !== "object") return null;
    if (typeof data.history_cursor === "string" && data.history_cursor) return data.history_cursor;
    for (const ev of Array.isArray(data.events) ? data.events : []) {
      if (typeof ev?.history_cursor === "string" && ev.history_cursor) return ev.history_cursor;
    }
    return null;
  }

  function hasUsableOlderHistory(data) {
    return Boolean(data && data.has_older && historyCursorFromPayload(data));
  }

  function transcriptSnapshotFromData(data) {
    const state = normalizeTranscriptState(data);
    const threadId = state === "bound" && typeof data?.thread_id === "string" && data.thread_id ? data.thread_id : null;
    const logPath = state === "bound" && typeof data?.log_path === "string" && data.log_path ? data.log_path : null;
    return {
      state,
      threadId,
      logPath,
      key: state === "bound" ? transcriptKey(threadId, logPath) : null,
    };
  }

  function transcriptIdentityFromData(data, fallback = null) {
    const dataThreadId = typeof data?.thread_id === "string" && data.thread_id ? data.thread_id : null;
    const dataLogPath = typeof data?.log_path === "string" && data.log_path ? data.log_path : null;
    const fallbackThreadId =
      fallback && typeof fallback.thread_id === "string" && fallback.thread_id
        ? fallback.thread_id
        : fallback && typeof fallback.threadId === "string" && fallback.threadId
          ? fallback.threadId
          : null;
    const fallbackLogPath =
      fallback && typeof fallback.log_path === "string" && fallback.log_path
        ? fallback.log_path
        : fallback && typeof fallback.logPath === "string" && fallback.logPath
          ? fallback.logPath
          : null;
    return { threadId: dataThreadId || fallbackThreadId, logPath: dataLogPath || fallbackLogPath };
  }

  function tailCacheMatchesSession(cache, session) {
    if (!cache || !session) return false;
    const cacheThreadId = typeof cache.threadId === "string" ? cache.threadId : null;
    const cacheLogPath = typeof cache.logPath === "string" ? cache.logPath : null;
    const sessionThreadId = typeof session.thread_id === "string" ? session.thread_id : null;
    const sessionLogPath = typeof session.log_path === "string" ? session.log_path : null;
    return cacheThreadId === sessionThreadId && cacheLogPath === sessionLogPath;
  }

  function rememberTailSnapshot(tailCache, sessionId, session, data, maxEvents) {
    if (!sessionId || !session || !data || typeof data !== "object") return;
    if (normalizeTranscriptState(data) !== "bound") {
      tailCache.delete(sessionId);
      return;
    }
    const events = [];
    for (const ev of Array.isArray(data.events) ? data.events : []) {
      const norm = normalizeTailEvent(ev);
      if (norm) events.push(norm);
    }
    const limit = Math.max(0, Number(maxEvents) || 0);
    if (limit && events.length > limit) events.splice(0, events.length - limit);
    const identity = transcriptIdentityFromData(data, session);
    tailCache.set(sessionId, {
      threadId: identity.threadId,
      logPath: identity.logPath,
      liveCursor: typeof data.live_cursor === "string" && data.live_cursor ? data.live_cursor : null,
      historyCursor: historyCursorFromPayload(data),
      hasOlder: hasUsableOlderHistory(data),
      busy: Boolean(data.busy),
      queueLen: Number.isFinite(Number(data.queue_len)) ? Number(data.queue_len) : 0,
      token: data.token || null,
      events,
    });
  }

  function appendTailSnapshotEvents(tailCache, sessionIndex, sessionId, events, { session = null, identityData = null, liveCursor: nextLiveCursor, busy, queueLen, token, maxEvents = 0 } = {}) {
    if (!sessionId || !events || !events.length) return;
    const current = tailCache.get(sessionId);
    const list = current && Array.isArray(current.events) ? current.events.slice() : [];
    for (const ev of events) {
      const norm = normalizeTailEvent(ev);
      if (!norm) continue;
      list.push(norm);
    }
    const limit = Math.max(0, Number(maxEvents) || 0);
    if (limit && list.length > limit) list.splice(0, list.length - limit);
    const meta = session || sessionIndex.get(sessionId) || null;
    const identity = transcriptIdentityFromData(identityData, meta || current || null);
    tailCache.set(sessionId, {
      threadId: identity.threadId,
      logPath: identity.logPath,
      liveCursor: typeof nextLiveCursor === "string" && nextLiveCursor ? nextLiveCursor : current ? current.liveCursor : null,
      historyCursor: current ? current.historyCursor || null : null,
      hasOlder: current ? Boolean(current.hasOlder && current.historyCursor) : false,
      busy: typeof busy === "boolean" ? busy : current ? Boolean(current.busy) : false,
      queueLen: Number.isFinite(Number(queueLen)) ? Number(queueLen) : current ? Number(current.queueLen || 0) : 0,
      token: token !== undefined ? token : current ? current.token : null,
      events: list,
    });
  }

  function requireFunction(value, name) {
    if (typeof value !== "function") throw new TypeError(`transcript dependency missing: ${name}`);
    return value;
  }

  function requireNode(value, name) {
    if (!value || typeof value !== "object") throw new TypeError(`transcript dependency missing: ${name}`);
    return value;
  }

  function createTranscriptSlotRuntime(options = {}) {
    const sessionIndex = options.sessionIndex && typeof options.sessionIndex.get === "function" ? options.sessionIndex : new Map();
    const getSession = typeof options.getSession === "function" ? options.getSession : (sessionId) => sessionIndex.get(sessionId) || null;
    const sessionLookup = Object.freeze({ get: (sessionId) => getSession(sessionId) || null });
    const maxTailEvents = Math.max(0, Number(options.maxTailEvents) || 0);
    const slots = new Map();
    const tailCache = new Map();
    let active = defaultSlot();
    let liveCursor = null;

    function defaultSlot() {
      return { state: "pending_bind", threadId: null, logPath: null, key: null, epoch: 0, ignoredKey: null };
    }

    function cloneSlot(slot) {
      return slot ? { ...slot } : defaultSlot();
    }

    function getSlot(sessionId) {
      if (!sessionId) return defaultSlot();
      return cloneSlot(slots.get(sessionId) || defaultSlot());
    }

    function syncActiveSlot(sessionId) {
      active = getSlot(sessionId);
      return activeSnapshot();
    }

    function activeSnapshot() {
      return Object.freeze({ ...active, liveCursor });
    }

    function setActivePending() {
      active = defaultSlot();
      liveCursor = null;
      return activeSnapshot();
    }

    function setActiveFailed() {
      active = { ...defaultSlot(), state: "failed" };
      liveCursor = null;
      return activeSnapshot();
    }

    function setLiveCursor(value) {
      liveCursor = typeof value === "string" && value ? value : null;
      return activeSnapshot();
    }

    function clearLiveCursor() {
      return setLiveCursor(null);
    }

    function updateSlot(sessionId, data) {
      const prev = getSlot(sessionId);
      const snap = transcriptSnapshotFromData(data);
      if (prev.state === "pending_bind" && prev.ignoredKey && snap.state === "bound" && snap.key === prev.ignoredKey) {
        const next = { ...prev };
        if (sessionId) slots.set(sessionId, next);
        return Object.freeze({ previous: prev, current: cloneSlot(next), resetPending: false, ignoredStaleBound: true });
      }
      let epoch = prev.epoch;
      let resetPending = false;
      let ignoredKey = null;
      if (snap.state === "pending_bind") {
        if (prev.state === "bound") {
          epoch += 1;
          resetPending = true;
          // A pending snapshot from the server has no proof that the old log is
          // stale. Only beginRenewal() is a client-confirmed new-transcript
          // boundary, so only it may retain an ignored prior key.
          ignoredKey = null;
        } else {
          ignoredKey = prev.ignoredKey || null;
        }
      } else if (prev.state === "bound" && prev.key !== snap.key) {
        epoch += 1;
        resetPending = true;
      }
      const next = { ...snap, epoch, ignoredKey };
      if (sessionId) slots.set(sessionId, next);
      return Object.freeze({ previous: prev, current: cloneSlot(next), resetPending, ignoredStaleBound: false });
    }

    function beginRenewal(sessionId) {
      if (!sessionId) return null;
      const prev = getSlot(sessionId);
      const next = {
        state: "pending_bind",
        threadId: null,
        logPath: null,
        key: null,
        epoch: Number(prev.epoch || 0) + 1,
        ignoredKey: prev.state === "bound" ? prev.key : prev.ignoredKey || null,
      };
      slots.set(sessionId, next);
      return Object.freeze({ previous: prev, current: cloneSlot(next), resetPending: true });
    }

    function deleteSession(sessionId) {
      slots.delete(sessionId);
      tailCache.delete(sessionId);
    }

    function getTailCache(sessionId) {
      return tailCache.get(sessionId) || null;
    }

    function deleteTailCache(sessionId) {
      return tailCache.delete(sessionId);
    }

    function rememberTail(sessionId, session, data) {
      return rememberTailSnapshot(tailCache, sessionId, session, data, maxTailEvents);
    }

    function appendTailEvents(sessionId, events, options = {}) {
      return appendTailSnapshotEvents(tailCache, sessionLookup, sessionId, events, {
        session: options.session,
        identityData: options.identityData,
        liveCursor: options.liveCursor,
        busy: options.busy,
        queueLen: options.queueLen,
        token: options.token,
        maxEvents: maxTailEvents,
      });
    }

    function snapshot() {
      return Object.freeze({ active: activeSnapshot(), slotCount: slots.size, tailCacheCount: tailCache.size });
    }

    return Object.freeze({
      activeSnapshot,
      appendTailEvents,
      beginRenewal,
      clearLiveCursor,
      deleteSession,
      deleteTailCache,
      getSlot,
      getTailCache,
      rememberTail,
      setActiveFailed,
      setActivePending,
      setLiveCursor,
      snapshot,
      syncActiveSlot,
      tailCacheMatchesSession,
      updateSlot,
    });
  }

  const AGENT_INTERNAL_DELIVERY_PREFIXES = [
    "Subagent progress update.",
    "Background task completed:",
  ];

  function isAgentInternalDeliveryUserEvent(event) {
    if (!event || event.role !== "user") return false;
    if (event.agent_internal_delivery === true) return true;
    const text = typeof event.text === "string" ? event.text.trimStart() : "";
    return AGENT_INTERNAL_DELIVERY_PREFIXES.some((prefix) => text.startsWith(prefix));
  }

  function hasHumanOriginatedUserEvent(events) {
    return Array.isArray(events) && events.some((event) => event && event.role === "user" && !isAgentInternalDeliveryUserEvent(event));
  }

  function startsTypingCountWindow({ wasTurnOpen, turnStart, nowBusy } = {}) {
    // A steering user row is part of the already-open agent turn. Only an
    // idle→active transition opens a fresh counting window.
    return !Boolean(wasTurnOpen) && (Boolean(turnStart) || Boolean(nowBusy));
  }

  function thinkingModeForTokens(thinkingTokens) {
    return Number.isFinite(Number(thinkingTokens)) && Number(thinkingTokens) > 0 ? "tokens" : "blocks";
  }

  function createTypingRowRuntime(options = {}) {
    const root = requireNode(options.root, "root");
    const bottomSentinel = requireNode(options.bottomSentinel, "bottomSentinel");
    const el = requireFunction(options.el, "el");
    const shouldAutoScroll = requireFunction(options.shouldAutoScroll, "shouldAutoScroll");
    const scheduleScrollToBottom = requireFunction(options.scheduleScrollToBottom, "scheduleScrollToBottom");
    let typingRow = null;
    let typingStatsNode = null;
    let typingSubagentDetailsNode = null;
    let activityPeekNode = null;
    let typingRowVisible = false;
    let typingStats = { thinking: 0, thinkingTokens: 0, thinkingMode: "blocks", tools: 0 };
    let typingSubagents = 0;
    let typingSubagentDetails = [];
    // Ephemeral "current action" line: chrome, not transcript content. Newer
    // activity replaces it; resetTypingStats (turn close, new human turn,
    // reset) clears it.
    let activityPeek = null;
    let subagentActivityRow = null;
    let subagentActivityTextNode = null;
    let subagentActivityDetailsNode = null;

    function normalizeTypingCount(value) {
      const count = Number(value);
      return Number.isFinite(count) && count > 0 ? Math.floor(count) : 0;
    }

    function formatThinkingTokens(value) {
      const tokens = normalizeTypingCount(value);
      if (tokens >= 1000000) return `${(tokens / 1000000).toFixed(1)}M`;
      if (tokens >= 1000) return `${(tokens / 1000).toFixed(1)}k`;
      return String(tokens);
    }

    function subagentDetailText(detail) {
      const record = detail && typeof detail === "object" ? detail : {};
      const role = typeof record.role === "string" && record.role.trim() ? record.role.trim() : "Subagent";
      const parts = [role];
      if (typeof record.model === "string" && record.model.trim()) {
        const model = record.model.trim();
        parts.push(model.slice(model.lastIndexOf("/") + 1));
      }
      if (record.tools !== null && record.tools !== undefined && Number.isFinite(Number(record.tools)) && Number(record.tools) >= 0) {
        parts.push(`tools: ${Math.floor(Number(record.tools))}`);
      }
      if (record.tokens !== null && record.tokens !== undefined && Number.isFinite(Number(record.tokens)) && Number(record.tokens) >= 0) {
        parts.push(`tokens: ${formatThinkingTokens(record.tokens)}`);
      }
      return parts.join(" · ");
    }

    function renderSubagentDetailsNode(node) {
      if (!node) return;
      node.textContent = "";
      if (typingSubagents < 1) return;
      for (const detail of typingSubagentDetails.slice(0, typingSubagents)) {
        node.appendChild(el("div", { class: "subagentDetailLine", text: subagentDetailText(detail) }));
      }
    }

    function renderSubagentDetails() {
      renderSubagentDetailsNode(typingSubagentDetailsNode);
      renderSubagentDetailsNode(subagentActivityDetailsNode);
    }

    function renderTypingStats() {
      if (!typingStatsNode) return;
      const { thinking, thinkingTokens, thinkingMode, tools } = typingStats;
      const hasThinking = thinkingMode === "tokens" && thinkingTokens > 0;
      const parts = [];
      if (tools) parts.push(`tools: ${tools}`);
      if (hasThinking) parts.push(`thinking: ${formatThinkingTokens(thinkingTokens)}`);
      const activity = parts.join(" · ");
      const subagents = typingSubagents ? `subagents: ${typingSubagents}` : "";
      const text = [activity, subagents].filter(Boolean).join(" · ");
      typingStatsNode.textContent = text || (typingRowVisible ? "working" : "");
    }

    function renderActivityPeek() {
      if (!activityPeekNode) return;
      activityPeekNode.textContent = activityPeek ? `${activityPeek.label}${activityPeek.running ? "…" : ""}` : "";
    }

    function ensureSubagentActivityRow() {
      if (subagentActivityRow && subagentActivityRow.isConnected) return subagentActivityRow;
      const row = el("div", { class: "msg-row assistant subagent-activity-row" });
      row.dataset.role = "assistant";
      const bubble = el("div", { class: "msg assistant subagentActivity" });
      const squares = el("span", { class: "subagentActivitySquares", "aria-hidden": "true" }, [
        el("span", { class: "subagentActivitySquare" }),
        el("span", { class: "subagentActivitySquare" }),
      ]);
      subagentActivityTextNode = el("span", { class: "subagentActivityText" });
      subagentActivityDetailsNode = el("div", { class: "subagentDetails" });
      const header = el("div", { class: "subagentActivityHeader" }, [squares, subagentActivityTextNode]);
      bubble.appendChild(header);
      bubble.appendChild(subagentActivityDetailsNode);
      row.appendChild(bubble);
      subagentActivityRow = row;
      renderSubagentActivity();
      renderSubagentDetails();
      return row;
    }

    function renderSubagentActivity() {
      if (subagentActivityTextNode) {
        const count = typingSubagents;
        subagentActivityTextNode.textContent = `▸${count} subagent${count === 1 ? "" : "s"} working`;
      }
    }

    function setSubagentVisible(show) {
      if (!show || typingSubagents < 1) {
        if (subagentActivityRow && subagentActivityRow.isConnected && typeof subagentActivityRow.remove === "function") subagentActivityRow.remove();
        return snapshot();
      }
      const row = ensureSubagentActivityRow();
      renderSubagentActivity();
      if (!row.isConnected) root.insertBefore(row, bottomSentinel);
      else if (row.nextSibling !== bottomSentinel) root.insertBefore(row, bottomSentinel);
      if (shouldAutoScroll()) scheduleScrollToBottom();
      return snapshot();
    }

    function ensureRow() {
      if (typingRow && typingRow.isConnected) return typingRow;
      const row = el("div", { class: "msg-row assistant typing-row" });
      row.dataset.role = "assistant";
      const bubble = el("div", { class: "msg assistant typing" });
      const dots = el("div", { class: "typingDots", "aria-label": "Running", title: "Running" }, [
        el("span", { class: "typingDot" }),
        el("span", { class: "typingDot" }),
        el("span", { class: "typingDot" }),
      ]);
      typingStatsNode = el("span", { class: "typingStats", "aria-hidden": "true" });
      activityPeekNode = el("div", { class: "activityPeekLine" });
      typingSubagentDetailsNode = el("div", { class: "subagentDetails" });
      const header = el("div", { class: "subagentActivityHeader" }, [dots, typingStatsNode]);
      bubble.appendChild(header);
      bubble.appendChild(activityPeekNode);
      bubble.appendChild(typingSubagentDetailsNode);
      row.appendChild(bubble);
      typingRow = row;
      renderTypingStats();
      renderActivityPeek();
      renderSubagentDetails();
      return row;
    }

    function updateTypingStats({ thinking, thinkingTokens, thinkingMode, tools } = {}, { delta = false } = {}) {
      const next = {
        thinking: normalizeTypingCount(thinking),
        thinkingTokens: normalizeTypingCount(thinkingTokens),
        thinkingMode: thinkingMode === "tokens" ? "tokens" : "blocks",
        tools: normalizeTypingCount(tools),
      };
      typingStats = delta
        ? {
            thinking: typingStats.thinking + next.thinking,
            thinkingTokens: typingStats.thinkingTokens + next.thinkingTokens,
            thinkingMode: typeof thinkingMode === "string" ? next.thinkingMode : typingStats.thinkingMode,
            tools: typingStats.tools + next.tools,
          }
        : next;
      renderTypingStats();
      return snapshot();
    }

    function resetTypingStats({ resetGauge = false } = {}) {
      typingStats = { thinking: 0, thinkingTokens: 0, thinkingMode: "blocks", tools: 0 };
      activityPeek = null;
      renderActivityPeek();
      if (resetGauge) {
        typingSubagents = 0;
        typingSubagentDetails = [];
      }
      renderTypingStats();
      renderSubagentDetails();
      return snapshot();
    }

    // peek is {label, running}, the flip-only signal {label: null,
    // running: false} ("the shown call finished; keep the text, drop the
    // marker"), or null (clear). Anything else malformed clears, so a bad
    // payload cannot leave a stale action on screen.
    function updateActivityPeek(peek) {
      if (peek && typeof peek === "object" && peek.label === null && peek.running === false) {
        if (activityPeek) {
          activityPeek = Object.freeze({ label: activityPeek.label, running: false });
          renderActivityPeek();
        }
        return snapshot();
      }
      const label = peek && typeof peek === "object" && typeof peek.label === "string" ? peek.label.trim() : "";
      const hadPeek = Boolean(activityPeek);
      activityPeek = label ? Object.freeze({ label, running: peek.running === true }) : null;
      renderActivityPeek();
      if (!hadPeek && activityPeek && shouldAutoScroll()) scheduleScrollToBottom();
      return snapshot();
    }

    function updateSubagentDetails(details) {
      typingSubagentDetails = Array.isArray(details) ? details.filter((detail) => detail && typeof detail === "object") : [];
      renderSubagentDetails();
      if (typingSubagents > 0 && shouldAutoScroll()) scheduleScrollToBottom();
      return snapshot();
    }

    function updateSubagentGauge(count) {
      typingSubagents = normalizeTypingCount(count);
      renderTypingStats();
      renderSubagentDetails();
      renderSubagentActivity();
      if (!typingSubagents && subagentActivityRow && subagentActivityRow.isConnected && typeof subagentActivityRow.remove === "function") subagentActivityRow.remove();
      return snapshot();
    }

    function anchor() {
      if (typingRow && typingRow.isConnected) return typingRow;
      if (subagentActivityRow && subagentActivityRow.isConnected) return subagentActivityRow;
      return bottomSentinel;
    }

    function setVisible(show) {
      typingRowVisible = Boolean(show);
      if (!show) {
        resetTypingStats({ resetGauge: false });
        if (typingRow && typingRow.isConnected && typeof typingRow.remove === "function") typingRow.remove();
        return snapshot();
      }
      const row = ensureRow();
      if (!row.isConnected) {
        root.insertBefore(row, bottomSentinel);
      } else if (row.nextSibling !== bottomSentinel) {
        root.insertBefore(row, bottomSentinel);
      }
      if (shouldAutoScroll()) scheduleScrollToBottom();
      return snapshot();
    }

    function reset() {
      resetTypingStats({ resetGauge: true });
      if (typingRow && typingRow.isConnected && typeof typingRow.remove === "function") typingRow.remove();
      if (subagentActivityRow && subagentActivityRow.isConnected && typeof subagentActivityRow.remove === "function") subagentActivityRow.remove();
      typingRow = null;
      typingStatsNode = null;
      typingSubagentDetailsNode = null;
      activityPeekNode = null;
      subagentActivityRow = null;
      subagentActivityTextNode = null;
      subagentActivityDetailsNode = null;
      return snapshot();
    }

    function snapshot() {
      return Object.freeze({
        connected: Boolean(typingRow && typingRow.isConnected),
        stats: Object.freeze({ ...typingStats }),
        activity: activityPeek,
      });
    }

    return Object.freeze({
      anchor,
      reset,
      resetTypingStats,
      setVisible,
      setSubagentVisible,
      snapshot,
      updateActivityPeek,
      updateSubagentDetails,
      updateSubagentGauge,
      updateTypingStats,
    });
  }

  function normalizedTranscriptEvents(events, options = {}) {
    const eventKey = requireFunction(options.eventKey, "eventKey");
    const consumePending = Boolean(options.consumePending);
    const takePendingMatch = consumePending ? requireFunction(options.takePendingMatch, "takePendingMatch") : null;
    const selectedSessionId = options.selectedSessionId;
    const msgs = [];
    const seen = new Set();
    for (const ev of events || []) {
      if (!isTranscriptEvent(ev)) continue;
      if (consumePending && ev.kind !== "compaction") takePendingMatch(ev, selectedSessionId, { allowUntimedCommit: false });
      const key = eventKey(ev);
      if (key && seen.has(key)) continue;
      if (key) seen.add(key);
      msgs.push(ev);
    }
    return msgs;
  }

  function firstUnreadMessageRow(rows, eventId) {
    const target = String(eventId || "").trim();
    if (!target) return null;
    return (Array.isArray(rows) ? rows : []).find((row) => row && row.dataset && row.dataset.messageId === target) || null;
  }

  function createTranscriptRenderRuntime(options = {}) {
    const root = requireNode(options.root, "root");
    const bottomSentinel = requireNode(options.bottomSentinel, "bottomSentinel");
    const documentLike = requireNode(options.document, "document");
    const safeMakeRow = requireFunction(options.safeMakeRow, "safeMakeRow");
    const normalizeEvents = requireFunction(options.normalizeEvents, "normalizeEvents");
    const consumePendingUserIfMatches = requireFunction(options.consumePendingUserIfMatches, "consumePendingUserIfMatches");
    const isDuplicateEvent = requireFunction(options.isDuplicateEvent, "isDuplicateEvent");
    const isAdjacentAssistantDuplicateEvent = requireFunction(options.isAdjacentAssistantDuplicateEvent, "isAdjacentAssistantDuplicateEvent");
    const markEventSeen = requireFunction(options.markEventSeen, "markEventSeen");
    const markFirstPaint = requireFunction(options.markFirstPaint, "markFirstPaint");
    const restorePendingRows = requireFunction(options.restorePendingRows, "restorePendingRows");
    const resetRecentEvents = requireFunction(options.resetRecentEvents, "resetRecentEvents");
    const setOlderState = requireFunction(options.setOlderState, "setOlderState");
    const firstVisibleMessageRow = requireFunction(options.firstVisibleMessageRow, "firstVisibleMessageRow");
    const getScrollTop = requireFunction(options.getScrollTop, "getScrollTop");
    const getSelectedSessionId = requireFunction(options.getSelectedSessionId, "getSelectedSessionId");
    const domRuntime = requireNode(options.domRuntime, "domRuntime");
    requireFunction(domRuntime.clear, "domRuntime.clear");
    requireFunction(domRuntime.rebuildDecorations, "domRuntime.rebuildDecorations");
    requireFunction(domRuntime.trimRenderedRows, "domRuntime.trimRenderedRows");
    const scrollRuntime = requireNode(options.scrollRuntime, "scrollRuntime");
    requireFunction(scrollRuntime.shouldStickToBottom, "scrollRuntime.shouldStickToBottom");
    requireFunction(scrollRuntime.snapshot, "scrollRuntime.snapshot");
    requireFunction(scrollRuntime.syncJumpButton, "scrollRuntime.syncJumpButton");
    requireFunction(scrollRuntime.scheduleScrollToBottom, "scrollRuntime.scheduleScrollToBottom");
    requireFunction(scrollRuntime.markLiveTail, "scrollRuntime.markLiveTail");
    requireFunction(scrollRuntime.disableAutoScroll, "scrollRuntime.disableAutoScroll");
    requireFunction(scrollRuntime.setRenderedAtLiveTail, "scrollRuntime.setRenderedAtLiveTail");
    requireFunction(scrollRuntime.setScrollTop, "scrollRuntime.setScrollTop");
    const typingRowRuntime = requireNode(options.typingRowRuntime, "typingRowRuntime");
    requireFunction(typingRowRuntime.anchor, "typingRowRuntime.anchor");
    const historySlackRows = Math.max(1, Math.floor(Number(options.historySlackRows) || 1));

    function fragmentFor(events, { markSeen = false, pending = false } = {}) {
      const frag = documentLike.createDocumentFragment();
      for (const ev of events) {
        const ts = typeof ev.ts === "number" && Number.isFinite(ev.ts) ? ev.ts : pending && ev.pending ? Date.now() / 1000 : null;
        if (markSeen) markEventSeen(ev);
        frag.appendChild(safeMakeRow(ev, { ts, pending }).row);
      }
      return frag;
    }

    function appendEvent(ev) {
      if (!isTranscriptEvent(ev)) return false;
      if (ev.kind !== "compaction" && consumePendingUserIfMatches(ev)) return false;
      if (isDuplicateEvent(ev)) return false;
      if (isAdjacentAssistantDuplicateEvent(ev)) {
        markEventSeen(ev);
        return false;
      }
      const pending = Boolean(ev.pending);
      // Every row that belongs to the log's end — live deltas and the reader's
      // own prompt echo alike — may only be rendered by a window whose last row
      // *is* the log's end. A detached window holds the middle of the
      // conversation; appending an end-of-log row there is what once put the
      // working bubble (and the sent prompt) after an old message.
      const atTail = scrollRuntime.snapshot().renderedAtLiveTail;
      if (!atTail) {
        // Dropped is not rendered: do not mark the event seen. A forward page or
        // a re-based live delta must still be able to deliver this row, and a
        // pending echo must survive to be restored with the next tail install.
        scrollRuntime.syncJumpButton();
        return false;
      }
      if (pending) {
        // Sending is the reader asking to be at the log's end: a pending echo
        // releases a placement hold and re-arms following, exactly as the
        // composer's "scroll to bottom on send" contract promises.
        scrollRuntime.enableAutoScroll();
      }
      const stick = pending || scrollRuntime.shouldStickToBottom();
      const ts = typeof ev.ts === "number" && Number.isFinite(ev.ts) ? ev.ts : ev.pending ? Date.now() / 1000 : null;
      const { row } = safeMakeRow(ev, { ts, pending });
      root.insertBefore(row, typingRowRuntime.anchor());
      domRuntime.trimRenderedRows({ fromTop: stick, claimLiveTail: stick && atTail });
      domRuntime.rebuildDecorations({ preserveScroll: false });
      if (!ev.pending) markFirstPaint();
      markEventSeen(ev);
      if (stick) scrollRuntime.scheduleScrollToBottom();
      scrollRuntime.syncJumpButton();
      return true;
    }

    function scrollToFirstUnread(eventId) {
      const targetId = String(eventId || "").trim();
      if (!targetId) return false;
      const row = firstUnreadMessageRow(Array.from(root.querySelectorAll(".msg-row")), targetId);
      if (!row) return false;
      if (typeof row.scrollIntoView === "function") row.scrollIntoView({ block: "start", behavior: "auto" });
      else scrollRuntime.setScrollTop(Math.max(0, Number(row.offsetTop) || 0));
      scrollRuntime.disableAutoScroll();
      return true;
    }

    function renderTranscript(events, { preserveScroll = false, firstUnreadEventId = "" } = {}) {
      const selectedSessionId = getSelectedSessionId();
      const msgs = normalizeEvents(events, { consumePending: true });
      scrollRuntime.markLiveTail();
      domRuntime.clear();
      if (!msgs.length) {
        restorePendingRows(selectedSessionId);
        return false;
      }
      resetRecentEvents();
      root.insertBefore(fragmentFor(msgs, { markSeen: true, pending: false }), bottomSentinel);
      domRuntime.rebuildDecorations({ preserveScroll });
      if (firstUnreadEventId) scrollToFirstUnread(firstUnreadEventId);
      restorePendingRows(selectedSessionId);
      return true;
    }

    function renderDetachedTranscriptWindow(events, { hasMore = false, hasNewer = true } = {}) {
      const msgs = normalizeEvents(events, { consumePending: false });
      scrollRuntime.disableAutoScroll();
      // A window installed at a cursor is only "detached" while rows exist below
      // it; one that already reaches the log's end hosts the live tail like any
      // other attached window.
      scrollRuntime.setRenderedAtLiveTail(!hasNewer);
      domRuntime.clear();
      setOlderState({ hasMore: Boolean(hasMore), isLoading: false });
      if (!msgs.length) {
        scrollRuntime.syncJumpButton();
        return false;
      }
      resetRecentEvents();
      root.insertBefore(fragmentFor(msgs, { markSeen: true, pending: false }), bottomSentinel);
      domRuntime.rebuildDecorations({ preserveScroll: false });
      scrollRuntime.setScrollTop(1);
      scrollRuntime.syncJumpButton();
      return true;
    }

    // A page fetch may overlap what is already rendered (a forward page repeats
    // its anchor row, a re-fetched range repeats everything). Dedupe by the
    // server-assigned message id, which is the only identity stable across
    // windows.
    function eventsNotRendered(allEvents) {
      const renderedMessageIds = new Set();
      const renderedRows = typeof root.querySelectorAll === "function" ? Array.from(root.querySelectorAll(".msg-row[data-message-id]")) : [];
      for (const row of renderedRows) {
        const messageId = typeof row.dataset?.messageId === "string" ? row.dataset.messageId : "";
        if (messageId) renderedMessageIds.add(messageId);
      }
      const batchMessageIds = new Set();
      const msgs = [];
      for (const ev of allEvents || []) {
        if (!isTranscriptEvent(ev)) continue;
        const messageId = typeof ev.message_id === "string" ? ev.message_id : "";
        if (messageId && (renderedMessageIds.has(messageId) || batchMessageIds.has(messageId))) continue;
        if (messageId) batchMessageIds.add(messageId);
        msgs.push(ev);
      }
      return msgs;
    }

    function prependOlderEvents(allEvents, { preserveViewport = false } = {}) {
      const msgs = eventsNotRendered(allEvents);
      if (!msgs.length) return false;
      scrollRuntime.disableAutoScroll();
      const frag = fragmentFor(msgs, { markSeen: false, pending: false });
      const anchorRow = preserveViewport ? firstVisibleMessageRow() : null;
      const anchorOffset = anchorRow ? anchorRow.offsetTop - getScrollTop() : 0;
      const firstMsg = root.querySelector(".msg-row:not(.typing-row)");
      root.insertBefore(frag, firstMsg || typingRowRuntime.anchor());
      const wasAtLiveTail = scrollRuntime.snapshot().renderedAtLiveTail;
      if (!preserveViewport) scrollRuntime.setScrollTop(1);
      domRuntime.trimRenderedRows({ fromTop: false, maxRows: historySlackRows });
      if (wasAtLiveTail && scrollRuntime.snapshot().renderedAtLiveTail === false) {
        scrollRuntime.disableAutoScroll();
      }
      domRuntime.rebuildDecorations({ preserveScroll: false });
      if (preserveViewport && anchorRow && anchorRow.isConnected) {
        scrollRuntime.setScrollTop(Math.max(0, anchorRow.offsetTop - anchorOffset));
      } else {
        scrollRuntime.setScrollTop(1);
      }
      scrollRuntime.syncJumpButton();
      return true;
    }

    // Older pages are prepended above the viewport; newer pages are appended
    // below it. Both are invisible: appending below moves nothing, and the
    // prepend path restores the anchor row it measured. `hasNewer` is the
    // server's statement about the *log* — when it is false the rendered window
    // now ends where the conversation ends, which is what re-enables live
    // appends and the in-flight turn.
    function appendNewerEvents(allEvents, { hasNewer = false } = {}) {
      const msgs = eventsNotRendered(allEvents);
      if (!msgs.length) {
        scrollRuntime.setRenderedAtLiveTail(!hasNewer);
        scrollRuntime.syncJumpButton();
        return false;
      }
      const frag = fragmentFor(msgs, { markSeen: true, pending: false });
      root.insertBefore(frag, typingRowRuntime.anchor());
      // Bound the DOM from the side the reader has already passed. Removing rows
      // above the viewport never moves what is on screen.
      domRuntime.trimRenderedRows({ fromTop: true, maxRows: historySlackRows, claimLiveTail: false });
      domRuntime.rebuildDecorations({ preserveScroll: false });
      scrollRuntime.setRenderedAtLiveTail(!hasNewer);
      markFirstPaint();
      scrollRuntime.syncJumpButton();
      return true;
    }

    return Object.freeze({
      appendEvent,
      appendNewerEvents,
      prependOlderEvents,
      renderDetachedTranscriptWindow,
      renderTranscript,
      scrollToFirstUnread,
    });
  }

  function createTranscriptDomRuntime(options = {}) {
    const root = requireNode(options.root, "root");
    requireFunction(root.appendChild, "root.appendChild");
    requireFunction(root.insertBefore, "root.insertBefore");
    requireFunction(root.querySelectorAll, "root.querySelectorAll");
    const olderWrap = requireNode(options.olderWrap, "olderWrap");
    const bottomSentinel = requireNode(options.bottomSentinel, "bottomSentinel");
    const el = requireFunction(options.el, "el");
    const ymd = requireFunction(options.ymd, "ymd");
    const dayLabel = requireFunction(options.dayLabel, "dayLabel");
    const getRenderedRows = requireFunction(options.getRenderedRows, "getRenderedRows");
    const trimRenderedRowTargets = requireFunction(options.trimRenderedRowTargets, "trimRenderedRowTargets");
    const trimRowsBeforeViewportTargets = requireFunction(options.trimRowsBeforeViewportTargets, "trimRowsBeforeViewportTargets");
    const afterDecorate = requireFunction(options.afterDecorate, "afterDecorate");
    const scrollRuntime = requireNode(options.scrollRuntime, "scrollRuntime");
    requireFunction(scrollRuntime.captureScrollPosition, "scrollRuntime.captureScrollPosition");
    requireFunction(scrollRuntime.preserveScrollFrom, "scrollRuntime.preserveScrollFrom");
    requireFunction(scrollRuntime.snapshot, "scrollRuntime.snapshot");
    requireFunction(scrollRuntime.scheduleScrollToBottom, "scrollRuntime.scheduleScrollToBottom");
    requireFunction(scrollRuntime.syncJumpButton, "scrollRuntime.syncJumpButton");
    requireFunction(scrollRuntime.setRenderedAtLiveTail, "scrollRuntime.setRenderedAtLiveTail");
    const defaultWindowRows = Math.max(1, Math.floor(Number(options.defaultWindowRows) || 1));
    // Optional viewport probe. When present, trimming only ever removes rows
    // that are entirely outside the viewport, so a bounded DOM can never take
    // away the paragraph the reader is looking at.
    const getViewport = typeof options.getViewport === "function" ? options.getViewport : null;

    function offscreenRows(targets) {
      if (!getViewport) return targets;
      const view = getViewport() || {};
      const top = Number(view.scrollTop) || 0;
      const bottom = top + (Number(view.clientHeight) || 0);
      return targets.filter((row) => {
        const rowTop = Number(row.offsetTop) || 0;
        const rowBottom = rowTop + (Number(row.offsetHeight) || 0);
        return rowBottom <= top || rowTop >= bottom;
      });
    }

    function clear() {
      root.innerHTML = "";
      root.appendChild(olderWrap);
      root.appendChild(bottomSentinel);
    }

    function rebuildDecorations({ preserveScroll = false } = {}) {
      const scrollPosition = scrollRuntime.captureScrollPosition();
      for (const n of Array.from(root.querySelectorAll(".day-sep"))) n.remove();
      const rows = getRenderedRows();
      let prevRole = null;
      let prevDay = null;
      let lastDay = null;
      for (const row of rows) {
        const role = row.dataset.role === "system" ? "system" : row.classList.contains("user") ? "user" : "assistant";
        const ts = Number(row.dataset.ts || "0");
        const day = ts ? ymd(new Date(ts * 1000)) : null;
        row.classList.remove("grouped");
        if (role !== "system" && prevRole === role && prevDay && day && prevDay === day) row.classList.add("grouped");
        prevRole = role;
        prevDay = day;
        if (day && day !== lastDay) {
          const d = new Date(ts * 1000);
          const sep = el("div", { class: "day-sep", text: dayLabel(d) });
          sep.dataset.day = day;
          root.insertBefore(sep, row);
          lastDay = day;
        }
      }
      if (preserveScroll) scrollRuntime.preserveScrollFrom(scrollPosition);
      if (scrollRuntime.snapshot().autoScroll) scrollRuntime.scheduleScrollToBottom();
      scrollRuntime.syncJumpButton();
      afterDecorate();
    }

    function trimRenderedRows({ fromTop, maxRows = defaultWindowRows, claimLiveTail = Boolean(fromTop) } = {}) {
      const targets = offscreenRows(trimRenderedRowTargets(getRenderedRows(), fromTop, maxRows, defaultWindowRows));
      if (!targets.length) return 0;
      for (const row of targets) row.remove();
      // Trimming is how a window stops reaching the log's end, so the caller
      // states whether this trim leaves one. A pending prompt spliced onto a
      // detached window trims from the top while the window's end is still the
      // middle of the log, and claiming the tail there would make every later
      // live row render after an old message.
      scrollRuntime.setRenderedAtLiveTail(Boolean(claimLiveTail));
      return targets.length;
    }

    function trimRowsBeforeViewport({ maxRows = defaultWindowRows, viewportTop = 0 } = {}) {
      const targets = trimRowsBeforeViewportTargets(getRenderedRows(), maxRows, defaultWindowRows, viewportTop);
      if (!targets.length) return 0;
      for (const row of targets) row.remove();
      return targets.length;
    }

    return Object.freeze({
      clear,
      rebuildDecorations,
      trimRenderedRows,
      trimRowsBeforeViewport,
    });
  }

  function createTranscriptScrollRuntime(options = {}) {
    const chat = requireNode(options.chat, "chat");
    const jumpButton = requireNode(options.jumpButton, "jumpButton");
    const timeChip = requireNode(options.timeChip, "timeChip");
    const requestAnimationFrameFn = requireFunction(options.requestAnimationFrame, "requestAnimationFrame");
    const hasSelection = requireFunction(options.hasSelection, "hasSelection");
    const isSearchOpen = requireFunction(options.isSearchOpen, "isSearchOpen");
    const firstVisibleMessageRow = requireFunction(options.firstVisibleMessageRow, "firstVisibleMessageRow");
    const dayLabel = requireFunction(options.dayLabel, "dayLabel");
    const time24 = requireFunction(options.time24, "time24");
    const shouldCancelOlderLoad = requireFunction(options.shouldCancelOlderLoad, "shouldCancelOlderLoad");
    const cancelOlderLoad = requireFunction(options.cancelOlderLoad, "cancelOlderLoad");
    const autoLoadOlder = requireFunction(options.autoLoadOlder, "autoLoadOlder");
    // Forward paging is the mirror of older paging: the reader moving down must
    // meet new content before reaching the rendered window's edge. Optional so a
    // harness without the lane still constructs a runtime.
    const autoLoadNewer = typeof options.autoLoadNewer === "function" ? options.autoLoadNewer : null;
    const bottomThresholdPx = Math.max(0, Number(options.bottomThresholdPx) || 80);
    // Prefetch is measured in viewport heights, not in "distance from the
    // scroll extremes": a page must be requested while the reader still has a
    // screen or two of content ahead of them, so the fetch completes before they
    // arrive. Triggering at the edge (the old 1 px rule) guarantees a visible
    // stop on every page.
    const prefetchViewports = Math.max(0.25, Number(options.prefetchViewports) || 2);
    // Content box whose height changes when the transcript grows (a new row, a
    // day separator, or an image whose ratio arrives after paint). Watching it
    // is what makes "follow the tail" an invariant instead of a single write.
    const content = options.content ? requireNode(options.content, "content") : null;
    const ResizeObserverCtor = typeof options.resizeObserver === "function" ? options.resizeObserver : null;
    let autoScroll = true;
    let renderedAtLiveTail = true;
    let lastScrollTop = Number(chat.scrollTop) || 0;
    // Writers other than this runtime (a caller placing a remembered row) use
    // these counters to know whether they still own the position: `writeSeq`
    // counts this module's own writes, `unownedScrollSeq` counts scroll events
    // whose delta this module did not produce (a reader gesture, a
    // `scrollIntoView` from navigation, or the platform's own anchoring).
    let writeSeq = 0;
    let unownedScrollSeq = 0;
    let scheduledBottomToken = 0;
    // Who owns the scroll position right now. Leaving the live tail is a
    // reader decision, so only a scroll event the reader is actually driving
    // may clear `autoScroll`. A phone's soft keyboard produces scroll events
    // nobody asked for — the platform clamping the container when the composer
    // or the keyboard changes its height, and its caret-reveal pan settling —
    // and treating those as "the reader scrolled away" made the date chip and
    // the jump button strobe at keystroke cadence (they used to render this
    // predicate; they now render geometry, which the platform's clamp keeps at
    // the tail).
    let readerOwnsScroll = false;
    let touchY = null;
    // A deliberate placement (a navigation seek, a restored reading position)
    // owns the viewport until the reader takes it back. Automatic bottom writes
    // express *policy* ("keep the log's end in view"), and policy must never
    // overwrite a placement: the writer that produced the reported "previous
    // message lands at the bottom of the window" jump lived outside the
    // transcript entirely (a composer resize driven by a session-list poll), so
    // this cannot be enforced by asking each caller to consult a predicate.
    let viewportHeld = false;
    const liveTailListeners = new Set();

    function notifyLiveTail() {
      const atTail = isAtLiveTail();
      for (const listener of Array.from(liveTailListeners)) listener(atTail);
    }

    function subscribeLiveTail(listener) {
      requireFunction(listener, "listener");
      liveTailListeners.add(listener);
      return () => liveTailListeners.delete(listener);
    }

    // Remembering where a reader was inside a transcript is a position problem,
    // not a scroll-offset problem: it belongs to the session-view controller
    // (app_transcript_position.js), which stores a message row plus its offset.

    function snapshot() {
      return Object.freeze({ autoScroll, renderedAtLiveTail, lastScrollTop });
    }

    function isNearBottom() {
      const scrollHeight = Number(chat.scrollHeight) || 0;
      const scrollTop = Number(chat.scrollTop) || 0;
      const clientHeight = Number(chat.clientHeight) || 0;
      return scrollHeight - (scrollTop + clientHeight) <= bottomThresholdPx;
    }

    function shouldStickToBottom() {
      return Boolean(renderedAtLiveTail && (autoScroll || isNearBottom()));
    }

    function shouldAutoScrollOrNearBottom() {
      return Boolean(autoScroll || isNearBottom());
    }

    function syncVisibleTimeIndicator() {
      if (!hasSelection() || isSearchOpen() || isAtLiveTail()) {
        timeChip.style.display = "none";
        timeChip.textContent = "";
        return Object.freeze({ visible: false, text: "" });
      }
      const row = firstVisibleMessageRow();
      const ts = row ? Number(row.dataset && row.dataset.ts ? row.dataset.ts : "0") : 0;
      if (!Number.isFinite(ts) || ts <= 0) {
        timeChip.style.display = "none";
        timeChip.textContent = "";
        return Object.freeze({ visible: false, text: "" });
      }
      const d = new Date(ts * 1000);
      const text = `${dayLabel(d)} · ${time24(d)}`;
      timeChip.textContent = text;
      timeChip.style.display = "inline-flex";
      return Object.freeze({ visible: true, text });
    }

    // The live tail is a geometric fact: the rendered window ends at the tail
    // AND the viewport holds the bottom. `autoScroll` alone is intent, and the
    // two disagree for a moment after any late layout change.
    function isAtLiveTail() {
      return Boolean(renderedAtLiveTail && isNearBottom());
    }

    function syncJumpButton() {
      // The affordance is rendered from geometry, never from intent: content
      // that grows below the viewport (an image whose ratio arrives after
      // paint) leaves the intent flag saying "following the tail" while the
      // reader sits a screen above it, and hiding the control there removes the
      // only way back.
      jumpButton.style.display = isAtLiveTail() ? "none" : "inline-flex";
      syncVisibleTimeIndicator();
      notifyLiveTail();
      return snapshot();
    }

    function setAutoScroll(nextAutoScroll) {
      autoScroll = Boolean(nextAutoScroll);
      return snapshot();
    }

    function enableAutoScroll() {
      readerOwnsScroll = false;
      // Following the log's end is the opposite of holding a placement.
      viewportHeld = false;
      return setAutoScroll(true);
    }

    function disableAutoScroll() {
      return setAutoScroll(false);
    }

    function setRenderedAtLiveTail(nextRenderedAtLiveTail) {
      renderedAtLiveTail = Boolean(nextRenderedAtLiveTail);
      return snapshot();
    }

    function markLiveTail() {
      return setRenderedAtLiveTail(true);
    }

    function markDetachedWindow() {
      autoScroll = false;
      renderedAtLiveTail = false;
      return snapshot();
    }

    function maxScrollTop() {
      return Math.max(0, (Number(chat.scrollHeight) || 0) - (Number(chat.clientHeight) || 0));
    }

    function pinnedToTail() {
      return (Number(chat.scrollTop) || 0) >= maxScrollTop() - 1;
    }

    // A scroll interaction the reader is driving: wheel, touch, a scrollbar
    // grab, or a scroll shortcut. Until this module next places the viewport
    // itself, an upward scroll event is attributable to the reader.
    function noteUserScroll() {
      readerOwnsScroll = true;
      viewportHeld = false;
      return snapshot();
    }

    // Take the viewport away from automatic policy until the reader gestures,
    // another placement starts, the tail is attached explicitly, or the
    // session's transcript is reset. A hold belongs to the position, not to the
    // row that was placed, so it survives a late layout change re-placing the
    // same row.
    function holdViewport() {
      viewportHeld = true;
      readerOwnsScroll = false;
      autoScroll = false;
      return snapshot();
    }

    function releaseViewport() {
      viewportHeld = false;
      return snapshot();
    }

    function isViewportHeld() {
      return viewportHeld;
    }

    function setScrollTop(nextTop) {
      const top = Math.max(0, Number(nextTop) || 0);
      writeSeq += 1;
      chat.scrollTop = top;
      readerOwnsScroll = false;
      lastScrollTop = Number(chat.scrollTop) || 0;
      return snapshot();
    }

    // `reason` names who is asking. The default is automatic policy, which a
    // held placement refuses; explicit operations (installing the tail, the
    // reader's own jump, a reset) pass their reason and are allowed through.
    function scrollToBottom({ reason = "automatic" } = {}) {
      if (reason === "automatic" && viewportHeld) return snapshot();
      const target = maxScrollTop();
      readerOwnsScroll = false;
      // Never re-write the position the viewport already holds. The composer's
      // per-keystroke auto-grow used to re-issue `scrollTop = scrollHeight` on
      // every input; on mobile those writes land inside the platform's own
      // keyboard scroll work and its correction came back as an upward scroll
      // event indistinguishable from the reader scrolling away.
      if (Math.abs((Number(chat.scrollTop) || 0) - target) > 1) {
        writeSeq += 1;
        chat.scrollTop = target;
      }
      lastScrollTop = Number(chat.scrollTop) || 0;
      return snapshot();
    }

    // A caller that is about to place the viewport at a remembered row cancels
    // any bottom write already queued for this frame; otherwise the queued
    // write lands after the placement and the reader is thrown to the tail.
    function cancelScheduledBottomWrites() {
      scheduledBottomToken += 1;
      return scheduledBottomToken;
    }

    function scheduleScrollToBottom({ double = false, syncJump = false, reason = "automatic" } = {}) {
      const token = scheduledBottomToken;
      requestAnimationFrameFn(() => {
        if (token !== scheduledBottomToken) return;
        // The decision to write was taken when the caller asked; the write
        // happens 1–2 frames later. A placement that landed in between must win,
        // so the hold is re-checked here, at write time.
        scrollToBottom({ reason });
        if (double) {
          requestAnimationFrameFn(() => {
            if (token !== scheduledBottomToken) return;
            scrollToBottom({ reason });
            notifyLiveTail();
          });
        }
        if (syncJump) syncJumpButton();
        else notifyLiveTail();
      });
    }

    function captureScrollPosition() {
      return Object.freeze({ top: Number(chat.scrollTop) || 0, height: Number(chat.scrollHeight) || 0 });
    }

    function preserveScrollFrom(position) {
      const top = position && Number.isFinite(Number(position.top)) ? Number(position.top) : 0;
      const height = position && Number.isFinite(Number(position.height)) ? Number(position.height) : 0;
      const target = top + ((Number(chat.scrollHeight) || 0) - height);
      // One writer for the position: a bare `chat.scrollTop =` write skips
      // `writeSeq`/`lastScrollTop`, so its own scroll event reads as a foreign
      // scroll and tears down a placement that is holding the viewport.
      setScrollTop(target);
      return snapshot();
    }

    function reset({ scrollTop = 0 } = {}) {
      autoScroll = true;
      viewportHeld = false;
      renderedAtLiveTail = true;
      setScrollTop(scrollTop);
      syncVisibleTimeIndicator();
      jumpButton.style.display = "none";
      return snapshot();
    }

    function prefetchPx() {
      return Math.max(0, Number(chat.clientHeight) || 0) * prefetchViewports;
    }

    function distanceToTop() {
      return Math.max(0, Number(chat.scrollTop) || 0);
    }

    function distanceToBottom() {
      const scrollHeight = Number(chat.scrollHeight) || 0;
      const scrollTop = Number(chat.scrollTop) || 0;
      const clientHeight = Number(chat.clientHeight) || 0;
      return Math.max(0, scrollHeight - (scrollTop + clientHeight));
    }

    function maybeAutoLoadOlder() {
      if (distanceToTop() > prefetchPx()) return false;
      autoLoadOlder();
      return true;
    }

    // Nothing to page forward when the rendered window already ends at the log's
    // end; the loader itself owns the "already loading" and cooldown gates.
    function maybeAutoLoadNewer() {
      if (!autoLoadNewer || renderedAtLiveTail) return false;
      if (distanceToBottom() > prefetchPx()) return false;
      autoLoadNewer();
      return true;
    }

    function requestPrefetch() {
      const older = maybeAutoLoadOlder();
      const newer = maybeAutoLoadNewer();
      return Boolean(older || newer);
    }

    function handleScroll() {
      const cur = Number(chat.scrollTop) || 0;
      const delta = cur - lastScrollTop;
      lastScrollTop = cur;
      // A non-zero delta means something other than this module moved the
      // viewport: a reader gesture, a `scrollIntoView` from navigation, or the
      // platform's own anchoring. A caller settling a remembered row uses this
      // to stand down instead of fighting the movement.
      if (delta !== 0) unownedScrollSeq += 1;
      // A scroll event can only prove the reader left the tail when the reader
      // is driving the scroll and the event does not simply end pinned at the
      // (possibly new) tail — a clamp to a smaller bottom scroll offset looks
      // like an upward move but lands exactly at the tail.
      if (delta < 0 && readerOwnsScroll && !pinnedToTail()) autoScroll = false;
      else if (isNearBottom()) autoScroll = true;
      // Cancel an in-flight older page only when the reader has moved *away*
      // from the region it serves: downward, and beyond the prefetch margin.
      // The page is requested while the reader is still up to two viewports from
      // the edge, so cancelling on any scroll past a fixed 48 px throttled the
      // load with the very gesture that asked for it — a burst/pause scroll then
      // re-requested and re-cancelled forever while the older button (which does
      // not cancel) still worked.
      if (shouldCancelOlderLoad() && delta > 0 && cur > prefetchPx()) cancelOlderLoad();
      if (delta !== 0) requestPrefetch();
      syncJumpButton();
      return Object.freeze({ delta, ...snapshot() });
    }

    function handleWheel(event) {
      noteUserScroll();
      if (event && Number(event.deltaY) < 0) {
        autoScroll = false;
        syncJumpButton();
      }
      requestPrefetch();
      return snapshot();
    }

    function handleTouchStart(event) {
      noteUserScroll();
      const touch = event && event.touches && event.touches[0];
      touchY = touch ? Number(touch.clientY) : null;
      return snapshot();
    }

    function handleTouchMove(event) {
      noteUserScroll();
      const touch = event && event.touches && event.touches[0];
      if (!touch || touchY === null) return snapshot();
      const y = Number(touch.clientY);
      const deltaY = y - touchY;
      touchY = y;
      if (deltaY > 0) {
        autoScroll = false;
        syncJumpButton();
      }
      requestPrefetch();
      return snapshot();
    }

    // "Following the tail" is an invariant over content growth, not one write.
    // An image that reserves no box until its header dimensions arrive, or a
    // row inserted after the last scroll, moves the bottom away from the
    // viewport without any scroll event. Re-assert it whenever the rendered
    // content changes size while the reader is meant to be following.
    if (content && ResizeObserverCtor) {
      const pinObserver = new ResizeObserverCtor(() => {
        if (!shouldStickToBottom()) return;
        scrollToBottom();
        syncJumpButton();
      });
      pinObserver.observe(content);
    }

    return Object.freeze({
      cancelScheduledBottomWrites,
      captureScrollPosition,
      disableAutoScroll,
      enableAutoScroll,
      handleScroll,
      handleTouchMove,
      handleTouchStart,
      handleWheel,
      holdViewport,
      isNearBottom,
      isViewportHeld,
      markDetachedWindow,
      markLiveTail,
      maybeAutoLoadNewer,
      maybeAutoLoadOlder,
      distanceToBottom,
      distanceToTop,
      requestPrefetch,
      noteUserScroll,
      preserveScrollFrom,
      releaseViewport,
      reset,
      scheduleScrollToBottom,
      scrollToBottom,
      setAutoScroll,
      setRenderedAtLiveTail,
      setScrollTop,
      isAtLiveTail,
      shouldAutoScrollOrNearBottom,
      shouldStickToBottom,
      snapshot,
      subscribeLiveTail,
      syncJumpButton,
      syncVisibleTimeIndicator,
      unownedScrollSeq: () => unownedScrollSeq,
      writeSeq: () => writeSeq,
    });
  }

  function createTranscriptEventRuntime(options = {}) {
    const eventKey = requireFunction(options.eventKey, "eventKey");
    const pendingMatchKey = requireFunction(options.pendingMatchKey, "pendingMatchKey");
    const normalizePendingText = requireFunction(options.normalizePendingText, "normalizePendingText");
    const assistantDedupeKey = requireFunction(options.assistantDedupeKey, "assistantDedupeKey");
    const maxRecentEventKeys = Math.max(1, Number(options.maxRecentEventKeys) || 320);
    const recentEventKeys = [];
    const recentEventKeySet = new Set();
    let localEchoSeq = 0;
    let pendingUsers = [];

    function clonePending(item) {
      return item ? { ...item } : item;
    }

    function snapshot() {
      return Object.freeze({
        localEchoSeq,
        pendingCount: pendingUsers.length,
        recentEventKeys: recentEventKeys.slice(),
      });
    }

    function resetRecentEvents() {
      recentEventKeys.length = 0;
      recentEventKeySet.clear();
      return snapshot();
    }

    function markEventSeen(ev) {
      const key = eventKey(ev);
      if (!key) return false;
      if (recentEventKeySet.has(key)) return false;
      recentEventKeySet.add(key);
      recentEventKeys.push(key);
      if (recentEventKeys.length > maxRecentEventKeys) {
        const drop = recentEventKeys.splice(0, recentEventKeys.length - maxRecentEventKeys);
        for (const k of drop) recentEventKeySet.delete(k);
      }
      return true;
    }

    function isDuplicateEvent(ev) {
      const key = eventKey(ev);
      if (!key) return false;
      return recentEventKeySet.has(key);
    }

    function isAdjacentAssistantDuplicateEvent(ev, { renderedAtLiveTail = false, rows = [] } = {}) {
      if (!renderedAtLiveTail || !ev || ev.pending || ev.role !== "assistant") return false;
      const key = assistantDedupeKey(ev);
      if (!key) return false;
      const list = Array.isArray(rows) ? rows : [];
      const last = list.length ? list[list.length - 1] : null;
      return Boolean(last && last.dataset && last.dataset.role === "assistant" && last.dataset.assistantDedupeKey === key);
    }

    function nextLocalEchoId() {
      localEchoSeq += 1;
      return localEchoSeq;
    }

    function addPendingUser({ id = null, sessionId = "", epoch = 0, text = "", t0 = 0 } = {}) {
      const pendingId = Number.isFinite(Number(id)) && Number(id) > 0 ? Number(id) : nextLocalEchoId();
      if (pendingId > localEchoSeq) localEchoSeq = pendingId;
      const raw = String(text || "");
      const item = {
        id: pendingId,
        sessionId,
        epoch: Number(epoch || 0),
        key: pendingMatchKey(raw),
        loose: normalizePendingText(raw),
        t0: Number(t0 || 0),
        text: raw,
        // Set when the broker judged this send with no delivery evidence: the
        // echo stays (the text may still be in flight) and says so.
        unconfirmed: false,
      };
      pendingUsers.push(item);
      return clonePending(item);
    }

    function pendingUsersForSession(sessionId, epoch) {
      const slotEpoch = Number(epoch || 0);
      return pendingUsers
        .filter((item) => item && item.sessionId === sessionId && Number(item.epoch || 0) === slotEpoch)
        .sort((a, b) => Number(a.t0 || 0) - Number(b.t0 || 0))
        .map(clonePending);
    }

    function dropPendingUsers(sessionId, predicate = null) {
      const pred = typeof predicate === "function" ? predicate : () => true;
      const kept = [];
      const dropped = [];
      for (const item of pendingUsers) {
        const match = Boolean(item && item.sessionId === sessionId && pred(clonePending(item)));
        if (match) dropped.push(clonePending(item));
        else kept.push(item);
      }
      pendingUsers = kept;
      return dropped;
    }

    function markPendingUnconfirmed(sessionId, localId) {
      const id = Number(localId);
      if (!sessionId || !Number.isFinite(id)) return null;
      for (const item of pendingUsers) {
        if (!item || item.sessionId !== sessionId || Number(item.id) !== id) continue;
        item.unconfirmed = true;
        return clonePending(item);
      }
      return null;
    }

    function hasPendingForSession(sessionId) {
      return pendingUsers.some((pending) => pending && pending.sessionId === sessionId);
    }

    function takePendingUserMatch(ev, sessionId, epoch, { allowUntimedCommit = true } = {}) {
      if (!ev || ev.role !== "user" || ev.pending) return false;
      const slotEpoch = Number(epoch || 0);
      const key = pendingMatchKey(ev.text);
      const loose = normalizePendingText(ev.text);
      const evTs = typeof ev.ts === "number" && Number.isFinite(ev.ts) ? ev.ts : null;
      const sameSlot = [];
      const exactCandidates = [];
      for (let i = 0; i < pendingUsers.length; i += 1) {
        const x = pendingUsers[i];
        if (!x || x.sessionId !== sessionId || Number(x.epoch || 0) !== slotEpoch) continue;
        const candidate = { i, x };
        sameSlot.push(candidate);
        if (x.key === key || x.loose === loose) exactCandidates.push(candidate);
      }
      const candidates = exactCandidates.length
        ? exactCandidates
        : sameSlot.filter(({ x }) => (evTs !== null ? evTs >= Number(x.t0 || 0) - 5 : allowUntimedCommit));
      if (!candidates.length) return false;
      let best = candidates[0];
      if (exactCandidates.length && evTs !== null) {
        let bestD = Math.abs(evTs - (best.x.t0 || evTs));
        for (const c of candidates.slice(1)) {
          const d = Math.abs(evTs - (c.x.t0 || evTs));
          if (d < bestD) {
            best = c;
            bestD = d;
          }
        }
      }
      const idx = best.i;
      if (idx < 0) return null;
      const match = pendingUsers[idx];
      pendingUsers.splice(idx, 1);
      return clonePending(match) || null;
    }

    return Object.freeze({
      addPendingUser,
      dropPendingUsers,
      markPendingUnconfirmed,
      hasPendingForSession,
      isAdjacentAssistantDuplicateEvent,
      isDuplicateEvent,
      markEventSeen,
      nextLocalEchoId,
      pendingUsersForSession,
      resetRecentEvents,
      snapshot,
      takePendingUserMatch,
    });
  }

export { createPendingUserController, normalizeTextForPendingMatch, pendingMatchKey, eventKey, chatAssistantDedupeKey, normalizeTailEvent, normalizeTranscriptState, transcriptKey, historyCursorFromPayload, hasUsableOlderHistory, transcriptSnapshotFromData, transcriptIdentityFromData, tailCacheMatchesSession, rememberTailSnapshot, appendTailSnapshotEvents, createTranscriptSlotRuntime, isAgentInternalDeliveryUserEvent, hasHumanOriginatedUserEvent, startsTypingCountWindow, thinkingModeForTokens, createTypingRowRuntime, normalizedTranscriptEvents, firstUnreadMessageRow, createTranscriptRenderRuntime, createTranscriptDomRuntime, createTranscriptScrollRuntime, createTranscriptEventRuntime };
