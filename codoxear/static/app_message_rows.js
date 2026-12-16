
  function requireFunction(value, name) {
    if (typeof value !== "function") throw new TypeError(`message row dependency missing: ${name}`);
    return value;
  }

  function requireRoot(value, name) {
    if (!value || typeof value.querySelectorAll !== "function") throw new TypeError(`message row dependency missing: ${name}`);
    return value;
  }

  function formatCompactionTokens(value) {
    if (value >= 1000000) return `${Number((value / 1000000).toFixed(1))}M`;
    if (value >= 1000) return `${Number((value / 1000).toFixed(value < 10000 ? 1 : 0))}k`;
    return String(value);
  }

  function makeCompactionRow(ev, { ts }, deps) {
    const el = requireFunction(deps && deps.el, "el");
    const time24 = requireFunction(deps && deps.time24, "time24");
    const row = el("div", { class: "msg-row compaction-row", role: "separator", "aria-label": "Context compacted" });
    row.dataset.role = "system";
    row.dataset.kind = "compaction";
    if (typeof ts === "number" && Number.isFinite(ts)) row.dataset.ts = String(ts);
    if (typeof ev.message_id === "string" && ev.message_id) row.dataset.messageId = ev.message_id;
    if (typeof ev.history_cursor === "string" && ev.history_cursor) row.dataset.historyCursor = ev.history_cursor;
    const mark = el("div", { class: "compactionMark" });
    const label = el("span", { class: "compactionLabel" });
    label.appendChild(el("span", { "aria-hidden": "true", html: '<svg class="compactionIcon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 4h16"/><path d="M4 20h16"/><path d="m9 8 3 3 3-3"/><path d="m9 16 3-3 3 3"/></svg>' }));
    label.appendChild(el("span", { class: "compactionTitle", text: "Context compacted" }));
    const validCount = (value) => Number.isInteger(value) && value >= 0;
    const before = validCount(ev.tokens_before) ? ev.tokens_before : null;
    const after = validCount(ev.tokens_after) ? ev.tokens_after : null;
    if (before !== null || after !== null) {
      const tokens = el("span", { class: "compactionTokens" });
      if (before !== null) tokens.appendChild(el("b", { text: formatCompactionTokens(before) }));
      if (before !== null && after !== null) tokens.appendChild(el("span", { text: " → " }));
      if (after !== null) tokens.appendChild(el("b", { text: formatCompactionTokens(after) }));
      label.appendChild(tokens);
    }
    mark.appendChild(label);
    row.appendChild(mark);
    const segments = [];
    if (ev.trigger === "auto" || ev.trigger === "manual") segments.push(ev.trigger);
    if (validCount(ev.kept_messages)) segments.push(`kept last ${ev.kept_messages} ${ev.kept_messages === 1 ? "message" : "messages"}`);
    if (typeof ts === "number" && Number.isFinite(ts)) segments.push(time24(new Date(ts * 1000)));
    if (segments.length) {
      const meta = el("div", { class: "compactionMeta" });
      segments.forEach((segment, index) => {
        if (index) meta.appendChild(el("span", { text: " · " }));
        const isTime = index === segments.length - 1 && typeof ts === "number" && Number.isFinite(ts);
        meta.appendChild(el("span", { class: isTime ? "ts" : "", text: segment }));
      });
      row.appendChild(meta);
    }
    return { row, bubble: null };
  }

  function makeIntercomRow(ev, { ts }, deps) {
    const el = requireFunction(deps && deps.el, "el");
    const time24 = requireFunction(deps && deps.time24, "time24");
    const row = el("div", { class: "msg-row intercom-row" });
    row.dataset.role = "system";
    row.dataset.kind = "intercom";
    row.dataset.commentary = "1";
    if (typeof ts === "number" && Number.isFinite(ts)) row.dataset.ts = String(ts);
    if (ev.message_id) row.dataset.messageId = ev.message_id;
    if (ev.history_cursor) row.dataset.historyCursor = ev.history_cursor;
    row.appendChild(el("span", { "aria-hidden": "true", html: '<svg class="intercom-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 11.5a8.5 8.5 0 0 1-8.5 8.5 9 9 0 0 1-4-.9L3 21l1.9-5.5a9 9 0 0 1-.9-4A8.5 8.5 0 0 1 12.5 3"/><path d="M19 3v6m-3-3h6"/></svg>' }));
    const body = el("div", { class: "intercom-body" });
    const header = el("div", { class: "intercom-header" });
    header.appendChild(el("span", { class: "intercom-source", text: ev.intercom_source || "Intercom" }));
    header.appendChild(el("span", { class: "intercom-direction", text: "→ this session" }));
    if (typeof ts === "number" && Number.isFinite(ts)) header.appendChild(el("span", { class: "intercom-time", text: time24(new Date(ts * 1000)) }));
    body.appendChild(header);
    const text = el("div", { class: "intercom-text", text: ev.text });
    body.appendChild(text);
    const expand = el("button", { class: "intercom-expand", type: "button", text: "Show more", "aria-expanded": "false" });
    expand.hidden = true;
    expand.onclick = () => {
      const expanded = expand.getAttribute("aria-expanded") === "true";
      text.classList.toggle("truncated", expanded);
      expand.setAttribute("aria-expanded", expanded ? "false" : "true");
      expand.textContent = expanded ? "Show more" : "Show less";
    };
    body.appendChild(expand);
    row.appendChild(body);
    // Measure after the row has a viewport width; a ResizeObserver retries when
    // commentary was initially collapsed and the row becomes visible.
    text.classList.add("truncated");
    if (typeof ResizeObserver === "function") {
      const observer = new ResizeObserver(() => {
        if (!row.isConnected) { observer.disconnect(); return; }
        if (!text.clientHeight) return;
        expand.hidden = text.scrollHeight <= text.clientHeight + 1;
        if (expand.hidden) text.classList.remove("truncated");
        observer.disconnect();
      });
      observer.observe(text);
    } else {
      expand.hidden = ev.text.length < 120 && ev.text.split("\n").length <= 3;
      if (expand.hidden) text.classList.remove("truncated");
    }
    return { row, bubble: null };
  }

  function makeRow(ev, { ts, pending }, deps) {
    if (ev.kind === "compaction") return makeCompactionRow(ev, { ts }, deps);
    if (ev.kind === "intercom") return makeIntercomRow(ev, { ts }, deps);
    const el = requireFunction(deps && deps.el, "el");
    const chatMarkdownHtmlCached = requireFunction(deps && deps.chatMarkdownHtmlCached, "chatMarkdownHtmlCached");
    const upgradeCandidateFileRefs = requireFunction(deps && deps.upgradeCandidateFileRefs, "upgradeCandidateFileRefs");
    const time24 = requireFunction(deps && deps.time24, "time24");
    const iconSvg = requireFunction(deps && deps.iconSvg, "iconSvg");
    const copyToClipboard = requireFunction(deps && deps.copyToClipboard, "copyToClipboard");
    const setToast = requireFunction(deps && deps.setToast, "setToast");
    const chatAssistantDedupeKey = requireFunction(deps && deps.chatAssistantDedupeKey, "chatAssistantDedupeKey");
    const setTimeoutFn = requireFunction(deps && deps.setTimeout, "setTimeout");
    const selectedSessionId = deps ? deps.selectedSessionId : undefined;

    const role = ev.role === "user" ? "user" : "assistant";
    const row = el("div", { class: `msg-row ${role}` });
    row.dataset.role = role;
    if (typeof ts === "number" && Number.isFinite(ts)) row.dataset.ts = String(ts);
    if (!pending && typeof ev.message_id === "string" && ev.message_id) row.dataset.messageId = ev.message_id;
    if (!pending && typeof ev.history_cursor === "string" && ev.history_cursor) row.dataset.historyCursor = ev.history_cursor;
    const messageClass = typeof ev.message_class === "string" ? ev.message_class : "";
    // The class is the row's semantic identity, not just a styling hint: the
    // commentary view hides "commentary" rows and trusts "final_response" as
    // proof that a turn has an answer. Stamp it once here so every consumer
    // reads the DOM instead of re-classifying the event.
    if (messageClass) row.dataset.messageClass = messageClass;
    if (messageClass === "commentary") row.dataset.commentary = "1";
    const assistantDedupeKey = role === "assistant" ? chatAssistantDedupeKey(ev) : "";
    if (assistantDedupeKey) row.dataset.assistantDedupeKey = assistantDedupeKey;

    const bubble = el("div", { class: role === "user" ? "msg user" : "msg assistant" });
    if (role === "assistant" && (messageClass === "error" || messageClass === "warning" || messageClass === "info")) {
      bubble.classList.add(messageClass);
    }
    const md = el("div", { class: "md", html: chatMarkdownHtmlCached(ev.text, selectedSessionId) });
    bubble.appendChild(md);
    void upgradeCandidateFileRefs(md);
    if (typeof ts === "number" && Number.isFinite(ts)) bubble.appendChild(el("div", { class: "ts", text: time24(new Date(ts * 1000)) }));

    // The row owns the copyable text. Construction seeds it from the event;
    // the pending-commit path (consumePendingUserIfMatches) rewrites this same
    // slot when the backend-committed event lands, because the committed text
    // may differ from the echoed composer text (server-injected attachment
    // prefix lines). The click handler reads the row at click time, never a
    // construction-time closure.
    row.copyText = typeof ev.text === "string" ? ev.text : "";
    let copyBtn = null;
    if (typeof ev.text === "string" && ev.text.length) {
      copyBtn = el("button", {
        class: "icon-btn msg-copy-btn",
        type: "button",
        title: "Copy raw markdown",
        "aria-label": "Copy raw markdown",
        tabindex: "-1",
        html: iconSvg("copy"),
      });
      copyBtn.onclick = async (e) => {
        e.preventDefault();
        e.stopPropagation();
        try {
          await copyToClipboard(row.copyText);
          copyBtn.classList.add("copied");
          setTimeoutFn(() => copyBtn.classList.remove("copied"), 1200);
          setToast("Copied markdown");
        } catch (err) {
          setToast(`copy failed: ${err && err.message ? err.message : "unknown error"}`);
        }
      };
    }
    if (pending) {
      bubble.style.opacity = "0.72";
      bubble.setAttribute("data-pending", "1");
      if (ev.localId) bubble.setAttribute("data-local-id", String(ev.localId));
    }

    const shell = el("div", { class: `msg-shell ${role}` });
    shell.appendChild(bubble);
    if (copyBtn) shell.appendChild(copyBtn);

    row.appendChild(shell);
    return { row, bubble };
  }

  function safeMakeRow(ev, opts, deps) {
    const el = requireFunction(deps && deps.el, "el");
    const time24 = requireFunction(deps && deps.time24, "time24");
    const chatAssistantDedupeKey = requireFunction(deps && deps.chatAssistantDedupeKey, "chatAssistantDedupeKey");
    const consoleError = requireFunction(deps && deps.consoleError, "consoleError");
    try {
      return makeRow(ev, opts, deps);
    } catch (err) {
      consoleError("makeRow failed", err);
      const role = ev && ev.role === "user" ? "user" : "assistant";
      const ts = opts && typeof opts.ts === "number" && Number.isFinite(opts.ts) ? opts.ts : null;
      const pending = Boolean(opts && opts.pending);
      const row = el("div", { class: `msg-row ${role}` });
      row.dataset.role = role;
      if (ts !== null) row.dataset.ts = String(ts);
      if (!pending && typeof ev?.message_id === "string" && ev.message_id) row.dataset.messageId = ev.message_id;
      if (!pending && typeof ev?.history_cursor === "string" && ev.history_cursor) row.dataset.historyCursor = ev.history_cursor;
      const messageClass = typeof ev?.message_class === "string" ? ev.message_class : "";
      if (messageClass) row.dataset.messageClass = messageClass;
      if (messageClass === "commentary") row.dataset.commentary = "1";
      const assistantDedupeKey = role === "assistant" ? chatAssistantDedupeKey(ev) : "";
      if (assistantDedupeKey) row.dataset.assistantDedupeKey = assistantDedupeKey;
      const bubble = el("div", { class: role === "user" ? "msg user" : "msg assistant" });
      if (role === "assistant" && (messageClass === "error" || messageClass === "warning" || messageClass === "info")) {
        bubble.classList.add(messageClass);
      }
      const md = el("div", { class: "md" });
      md.textContent = typeof ev?.text === "string" ? ev.text : String(ev?.text ?? "");
      bubble.appendChild(md);
      if (ts !== null) bubble.appendChild(el("div", { class: "ts", text: time24(new Date(ts * 1000)) }));
      if (pending) {
        bubble.style.opacity = "0.72";
        bubble.setAttribute("data-pending", "1");
        if (ev && ev.localId) bubble.setAttribute("data-local-id", String(ev.localId));
      }
      const shell = el("div", { class: `msg-shell ${role}` });
      shell.appendChild(bubble);
      row.appendChild(shell);
      return { row, bubble };
    }
  }

  function messageCopyButtonForRow(row) {
    return row && typeof row.querySelector === "function" ? row.querySelector(".msg-copy-btn") : null;
  }

  function renderedMessageRows(chatInner) {
    return Array.from(chatInner.querySelectorAll(".msg-row")).filter((row) => !row.classList.contains("typing-row") && !row.classList.contains("recovery-panel-row"));
  }

  function loadedUserMessageRows(chatInner) {
    return renderedMessageRows(chatInner).filter((row) => row.dataset.role === "user");
  }

  function loadedCopyMessageRows(chatInner) {
    return renderedMessageRows(chatInner).filter((row) => messageCopyButtonForRow(row));
  }

  function activeElementIsMessageCopyButton(documentLike) {
    return Boolean(documentLike.activeElement && documentLike.activeElement.classList && documentLike.activeElement.classList.contains("msg-copy-btn"));
  }

  function rowSearchText(row) {
    if (row?.dataset?.kind === "compaction") return "";
    const md = row ? row.querySelector(".md") : null;
    return String((md || row || {}).textContent || "");
  }

  function compareRowsInDomOrder(a, b, nodeLike) {
    if (a === b) return 0;
    if (!a || !b || !a.compareDocumentPosition) return 0;
    const pos = a.compareDocumentPosition(b);
    const nodeConstants = nodeLike || window.Node;
    if (pos & nodeConstants.DOCUMENT_POSITION_FOLLOWING) return -1;
    if (pos & nodeConstants.DOCUMENT_POSITION_PRECEDING) return 1;
    return 0;
  }

  function loadedUserJumpTarget(rows, direction, threshold) {
    if (!rows.length) return { reason: "none", target: null };
    // Use getBoundingClientRect for coordinate-system-independent comparison.
    // offsetTop is relative to offsetParent, which may not match the scroll
    // container's coordinate space, causing repeated clicks to land on the
    // same message instead of advancing. Fall back to offsetTop when bounding
    // rects are unavailable (e.g. in non-DOM test contexts).
    let chatTop;
    if (rows[0].closest && rows[0].getBoundingClientRect) {
      const chatEl = rows[0].closest("#chat") || rows[0].closest(".chatWrap");
      chatTop = chatEl ? chatEl.getBoundingClientRect().top + 1 : threshold;
    } else {
      chatTop = threshold;
    }
    if (direction < 0) {
      for (let i = rows.length - 1; i >= 0; i -= 1) {
        const rect = rows[i].getBoundingClientRect ? rows[i].getBoundingClientRect() : null;
        const rowTop = rect ? rect.top : rows[i].offsetTop;
        const rowBottom = rect ? rect.bottom : (rows[i].offsetTop + (rows[i].offsetHeight || 0));
        // Compare bottom edge: after scrollIntoView the current message sits at
        // the viewport top, so its top ≈ chatTop. Using the bottom edge ensures
        // we only match rows fully above the viewport, not the current row.
        if (rowBottom <= chatTop) return { reason: "target", target: rows[i] };
      }
      return { reason: "first", target: null };
    }
    for (const row of rows) {
      const rowTop = row.getBoundingClientRect ? row.getBoundingClientRect().top : row.offsetTop;
      if (rowTop > chatTop + 2) return { reason: "target", target: row };
    }
    return { reason: "last", target: null };
  }

  function loadedCopyJumpTarget(rows, activeRow, direction, threshold) {
    if (!rows.length) return { reason: "none", target: null };
    let idx = activeRow && activeRow.isConnected ? rows.indexOf(activeRow) : -1;
    if (idx < 0) {
      if (direction < 0) {
        for (let i = rows.length - 1; i >= 0; i -= 1) {
          if (rows[i].offsetTop < threshold) {
            idx = i + 1;
            break;
          }
        }
      } else {
        for (let i = 0; i < rows.length; i += 1) {
          if (rows[i].offsetTop > threshold) {
            idx = i - 1;
            break;
          }
        }
      }
      if (idx < 0) idx = direction < 0 ? rows.length : -1;
    }
    const nextIndex = idx + (direction < 0 ? -1 : 1);
    if (nextIndex < 0) return { reason: "first", target: null };
    if (nextIndex >= rows.length) return { reason: "last", target: null };
    return { reason: "target", target: rows[nextIndex] };
  }

  function createMessageCopyNavigationRuntime(options = {}) {
    const root = requireRoot(options.root, "root");
    let activeRow = null;

    function copyButtons() {
      return Array.from(root.querySelectorAll(".msg-copy-btn"));
    }

    function activeRowSnapshot() {
      return activeRow && activeRow.isConnected ? activeRow : null;
    }

    function syncTabStops(rows = renderedMessageRows(root)) {
      const buttons = copyButtons();
      let activeBtn = messageCopyButtonForRow(activeRowSnapshot());
      if (!activeBtn || !activeBtn.isConnected) {
        activeBtn = null;
        for (let i = rows.length - 1; i >= 0; i -= 1) {
          const candidate = messageCopyButtonForRow(rows[i]);
          if (candidate) {
            activeBtn = candidate;
            break;
          }
        }
      }
      activeRow = activeBtn && typeof activeBtn.closest === "function" ? activeBtn.closest(".msg-row") : null;
      for (const btn of buttons) {
        const active = btn === activeBtn;
        btn.tabIndex = active ? 0 : -1;
        btn.disabled = false;
        btn.removeAttribute("aria-hidden");
      }
      return activeRowSnapshot();
    }

    function setActiveRow(row, { focusCopy = false } = {}) {
      activeRow = row && row.isConnected && messageCopyButtonForRow(row) ? row : null;
      const current = syncTabStops();
      if (focusCopy && current) {
        const btn = messageCopyButtonForRow(current);
        if (btn && btn.tabIndex >= 0 && typeof btn.focus === "function") btn.focus({ preventScroll: true });
      }
      return current;
    }

    function jumpTarget(rows, direction, threshold) {
      return loadedCopyJumpTarget(rows, activeRowSnapshot(), direction, threshold);
    }

    function toggleTouchRow(row) {
      if (!row || !row.isConnected) return null;
      const shown = row.classList.contains("show-copy");
      const hasCopy = Boolean(messageCopyButtonForRow(row));
      for (const candidate of root.querySelectorAll(".msg-row.show-copy")) candidate.classList.remove("show-copy");
      if (!shown && hasCopy) row.classList.add("show-copy");
      return !shown && hasCopy ? row : null;
    }

    function reset() {
      activeRow = null;
      for (const row of root.querySelectorAll(".msg-row.show-copy")) row.classList.remove("show-copy");
      return syncTabStops();
    }

    return Object.freeze({
      activeRow: activeRowSnapshot,
      jumpTarget,
      reset,
      setActiveRow,
      syncTabStops,
      toggleTouchRow,
    });
  }

  function clearChatSearchMarks(rows) {
    for (const row of rows) {
      const hits = row && typeof row.querySelectorAll === "function" ? Array.from(row.querySelectorAll("mark.searchHit")) : [];
      for (const hit of hits) {
        const parent = hit.parentNode;
        if (!parent || typeof parent.replaceChild !== "function") continue;
        const doc = hit.ownerDocument;
        if (!doc || typeof doc.createTextNode !== "function") continue;
        parent.replaceChild(doc.createTextNode(hit.textContent || ""), hit);
        if (typeof parent.normalize === "function") parent.normalize();
      }
      if (row && row.classList) row.classList.remove("chat-search-hit", "chat-search-current");
    }
  }

  function textNodesForSearch(root) {
    const doc = root && root.ownerDocument;
    if (!doc || typeof doc.createTreeWalker !== "function") return [];
    const showText = doc.defaultView && doc.defaultView.NodeFilter ? doc.defaultView.NodeFilter.SHOW_TEXT : 4;
    const walker = doc.createTreeWalker(root, showText);
    const nodes = [];
    let node;
    while ((node = walker.nextNode())) nodes.push(node);
    return nodes;
  }

  function markSearchHitsInRow(row, query) {
    const cleanQuery = String(query || "").trim().toLowerCase();
    if (!cleanQuery || !row || typeof row.querySelector !== "function") return;
    const md = row.querySelector(".msg .md");
    if (!md) return;
    const doc = md.ownerDocument;
    for (const textNode of textNodesForSearch(md)) {
      const source = String(textNode.nodeValue || "");
      const lower = source.toLowerCase();
      if (!source || !lower.includes(cleanQuery) || !textNode.parentNode || !doc) continue;
      const fragment = doc.createDocumentFragment();
      let cursor = 0;
      let index = lower.indexOf(cleanQuery, cursor);
      while (index >= 0) {
        if (index > cursor) fragment.appendChild(doc.createTextNode(source.slice(cursor, index)));
        const hit = doc.createElement("mark");
        hit.className = "searchHit";
        hit.textContent = source.slice(index, index + cleanQuery.length);
        fragment.appendChild(hit);
        cursor = index + cleanQuery.length;
        index = lower.indexOf(cleanQuery, cursor);
      }
      if (cursor < source.length) fragment.appendChild(doc.createTextNode(source.slice(cursor)));
      textNode.parentNode.replaceChild(fragment, textNode);
    }
  }

  function applyChatSearchMarks(matches, currentRow, query) {
    for (const match of matches) {
      match.classList.add("chat-search-hit");
      markSearchHitsInRow(match, query);
    }
    if (!currentRow) return;
    currentRow.classList.add("chat-search-current");
    if (typeof currentRow.querySelectorAll !== "function") return;
    for (const hit of currentRow.querySelectorAll("mark.searchHit")) hit.classList.add("searchHitCurrent");
  }

  function oldestRenderedHistoryCursor(rows) {
    for (const row of rows) {
      const cursor = typeof row.dataset.historyCursor === "string" ? row.dataset.historyCursor : "";
      if (cursor) return cursor;
    }
    return null;
  }

  function firstVisibleMessageRow(rows, viewportTop) {
    for (const row of rows) {
      if ((row.offsetTop + row.offsetHeight) > viewportTop) return row;
    }
    return rows.length ? rows[rows.length - 1] : null;
  }

  function trimRenderedRowTargets(rows, fromTop, maxRows, defaultMaxRows) {
    const allowedRows = Number.isFinite(Number(maxRows))
      ? Math.max(1, Math.floor(Number(maxRows)))
      : defaultMaxRows;
    if (rows.length <= allowedRows) return [];
    const extra = rows.length - allowedRows;
    return fromTop ? rows.slice(0, extra) : rows.slice(rows.length - extra);
  }

  function trimRowsBeforeViewportTargets(rows, maxRows, defaultMaxRows, viewportTop) {
    const allowedRows = Number.isFinite(Number(maxRows))
      ? Math.max(defaultMaxRows, Math.floor(Number(maxRows)))
      : defaultMaxRows;
    if (rows.length <= allowedRows) return [];
    const extra = rows.length - allowedRows;
    let firstVisible = 0;
    while (firstVisible < rows.length) {
      const row = rows[firstVisible];
      if ((row.offsetTop + row.offsetHeight) > viewportTop) break;
      firstVisible += 1;
    }
    const removable = Math.min(extra, firstVisible);
    if (removable <= 0) return [];
    return rows.slice(0, removable);
  }

export { makeRow, safeMakeRow, messageCopyButtonForRow, renderedMessageRows, loadedUserMessageRows, loadedCopyMessageRows, activeElementIsMessageCopyButton, createMessageCopyNavigationRuntime, rowSearchText, compareRowsInDomOrder, loadedUserJumpTarget, loadedCopyJumpTarget, clearChatSearchMarks, applyChatSearchMarks, oldestRenderedHistoryCursor, firstVisibleMessageRow, trimRenderedRowTargets, trimRowsBeforeViewportTargets };
