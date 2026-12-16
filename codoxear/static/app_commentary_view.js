// Commentary view: the show/hide filter for assistant text that is not the
// end-of-turn answer.
//
// Data: the backend adapters already classify every assistant message
// (`message_class`), so this module never guesses from layout. A row is
// commentary when its class is "commentary"; app_message_rows stamps it as
// `data-commentary="1"` at construction, which makes every later rule a DOM
// read instead of a second classification.
//
// Structure: a maximal run of adjacent commentary rows collapses to one stub.
// Stubs are DERIVED artifacts, rebuilt by one reconcile pass exactly like day
// separators — the DOM window trims rows freely, so nothing here may hold a
// reference across a render. The reconcile pass is subscribed to the
// transcript's commit boundary (afterDecorate), which runs after the search
// controller applies its marks, so a search hit inside hidden commentary can
// reveal its run in the same pass.
//
// The guarantee that makes the toggle safe: a run is hideable only when its
// turn also contains a final answer (or the turn is still open, where the
// stub's live line carries the newest commentary). A turn that ends with no
// final answer auto-reveals its runs when the turn closes, so the toggle can
// never hide a turn's only substantive output.
const MODE_KEY = "codoxear.commentary.v1";
const HIDDEN = "hidden";
const SHOWN = "shown";
const LATEST_LINE_CHARS = 72;

function requireFunction(value, name) {
  if (typeof value !== "function") throw new TypeError(`commentary view dependency missing: ${name}`);
  return value;
}

function requireNode(value, name) {
  if (!value || typeof value !== "object" || typeof value.appendChild !== "function") {
    throw new TypeError(`commentary view dependency missing: ${name}`);
  }
  return value;
}

function isMessageRow(element) {
  if (!element || !element.classList) return false;
  if (!element.classList.contains("msg-row")) return false;
  if (element.classList.contains("typing-row")) return false;
  if (element.classList.contains("recovery-panel-row")) return false;
  return true;
}

function runIdentity(row) {
  const messageId = row && row.dataset ? String(row.dataset.messageId || "") : "";
  if (messageId) return messageId;
  const ts = row && row.dataset ? String(row.dataset.ts || "") : "";
  return ts ? "ts:" + ts : "";
}

function clockLabel(row, time24) {
  const ts = Number(row && row.dataset ? row.dataset.ts : "");
  if (!Number.isFinite(ts) || !ts) return "";
  return time24(new Date(ts * 1000));
}

function latestLine(row) {
  const md = row && typeof row.querySelector === "function" ? row.querySelector(row.dataset.kind === "intercom" ? ".intercom-text" : ".msg .md") : null;
  const text = String((md && md.textContent) || "").replace(/\s+/g, " ").trim();
  if (!text) return "";
  return text.length > LATEST_LINE_CHARS ? text.slice(0, LATEST_LINE_CHARS - 1) + "\u2026" : text;
}

function createCommentaryViewController(options = {}) {
  if (!options || typeof options !== "object") throw new TypeError("commentary view dependency missing: options");
  const root = requireNode(options.root, "root");
  const sessionState = options.sessionState;
  if (!sessionState || typeof sessionState.get !== "function" || typeof sessionState.subscribe !== "function") {
    throw new TypeError("commentary view dependency missing: sessionState");
  }
  const documentTarget = requireNode(options.documentTarget, "documentTarget");
  const button = requireNode(options.button, "button");
  const time24 = requireFunction(options.time24, "time24");
  const storageGetItem = requireFunction(options.storageGetItem, "storageGetItem");
  const storageSetItem = requireFunction(options.storageSetItem, "storageSetItem");
  const subscribeTranscriptCommit = requireFunction(options.subscribeTranscriptCommit, "subscribeTranscriptCommit");
  const addAppEvent = requireFunction(options.addAppEvent, "addAppEvent");
  const isModalOpen = requireFunction(options.isModalOpen, "isModalOpen");

  const rootElement = documentTarget.documentElement;
  const expandedRuns = new Set();
  // Default hidden: a long thread's problem is the commentary itself, so the
  // reading filter starts in the state that solves it. Only an explicit choice
  // is stored, so a reader who has never toggled keeps the default.
  let mode = storageGetItem(MODE_KEY) === SHOWN ? SHOWN : HIDDEN;

  function renderMode() {
    if (rootElement && rootElement.dataset) rootElement.dataset.commentary = mode;
    button.setAttribute("aria-pressed", mode === SHOWN ? "true" : "false");
    button.classList.toggle("active", mode === SHOWN);
    button.title = mode === SHOWN
      ? "Commentary: shown — click to hide mid-turn text (Alt+C)"
      : "Commentary: hidden — click to show mid-turn text (Alt+C)";
    button.setAttribute(
      "aria-label",
      mode === SHOWN
        ? "Commentary shown. Click to hide mid-turn assistant text."
        : "Commentary hidden. Click to show mid-turn assistant text."
    );
  }

  function messageRows() {
    const rows = typeof root.querySelectorAll === "function" ? Array.from(root.querySelectorAll(".msg-row")) : [];
    return rows.filter(isMessageRow);
  }

  // A run is hideable when its turn still shows a final answer, or when the
  // turn is the open one (its answer has not arrived yet).
  function runIsHideable(rows, runEnd, turnOpen) {
    let index = runEnd;
    while (index < rows.length) {
      const row = rows[index];
      if (row.dataset && row.dataset.role === "user") return false;
      if (row.dataset && row.dataset.messageClass === "final_response") return true;
      index += 1;
    }
    return Boolean(turnOpen);
  }

  function makeStub(run, identity, turnOpen, isLastRun, expanded) {
    const doc = documentTarget;
    const stub = doc.createElement("div");
    const intercom = run[0].dataset.kind === "intercom";
    stub.className = intercom ? "commentary-stub intercom-stub" : "commentary-stub";
    stub.setAttribute("role", "button");
    stub.setAttribute("tabindex", "0");
    stub.dataset.run = identity;
    stub.dataset.count = String(run.length);

    const first = clockLabel(run[0], time24);
    const last = clockLabel(run[run.length - 1], time24);
    const range = first && last && first !== last ? `${first}\u2013${last}` : first;
    const latest = latestLine(run[run.length - 1]);
    const label = intercom ? "intercom" : "commentary";
    const summary = `${run.length} ${label}${range ? ", " + range : ""}`;
    stub.setAttribute("aria-label", `${summary} \u2014 ${expanded ? "hide" : "show"}`);
    if (expanded) stub.dataset.expanded = "1";

    const caret = doc.createElement("span");
    caret.className = "stubCaret";
    caret.setAttribute("aria-hidden", "true");
    if (intercom) {
      caret.className = "stubIcon";
      caret.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 11.5a8.5 8.5 0 0 1-8.5 8.5 9 9 0 0 1-4-.9L3 21l1.9-5.5a9 9 0 0 1-.9-4A8.5 8.5 0 0 1 12.5 3"/><path d="M19 3v6m-3-3h6"/></svg>';
    } else caret.textContent = expanded ? "\u25be" : "\u25b8";
    stub.appendChild(caret);

    const count = doc.createElement("span");
    count.className = "stubCount";
    count.textContent = `${run.length} ${label}`;
    stub.appendChild(count);

    if (range && !intercom) {
      const sep = doc.createElement("span");
      sep.className = "stubSep";
      sep.setAttribute("aria-hidden", "true");
      sep.textContent = "\u00b7";
      stub.appendChild(sep);
      const rangeNode = doc.createElement("span");
      rangeNode.className = "stubRange";
      rangeNode.textContent = range;
      stub.appendChild(rangeNode);
    }

    if (latest) {
      const sep = doc.createElement("span");
      sep.className = "stubSep";
      sep.setAttribute("aria-hidden", "true");
      sep.textContent = "\u00b7";
      stub.appendChild(sep);
      const latestNode = doc.createElement("span");
      latestNode.className = "stubLatest";
      latestNode.textContent = latest;
      stub.appendChild(latestNode);
    }

    if (turnOpen && isLastRun) {
      const live = doc.createElement("span");
      live.className = "stubLive";
      live.setAttribute("aria-hidden", "true");
      stub.appendChild(live);
    }
    return stub;
  }

  function clearStubs() {
    if (typeof root.querySelectorAll !== "function") return;
    for (const stub of Array.from(root.querySelectorAll(".commentary-stub"))) {
      if (typeof stub.remove === "function") stub.remove();
    }
  }

  function applyHidden(row, hidden) {
    if (hidden) row.setAttribute("data-commentary-hidden", "1");
    else row.removeAttribute("data-commentary-hidden");
  }

  function reconcile() {
    clearStubs();
    const rows = messageRows();
    const turnOpen = Boolean(sessionState.get("turnOpen"));

    // A search hit inside hidden commentary reveals its run: a match the reader
    // cannot see is a broken promise, and the run is exactly the thing search
    // just proved exists.
    for (const row of rows) {
      const hiddenClass = row.classList && (row.classList.contains("chat-search-hit") || row.classList.contains("chat-search-current"));
      if (hiddenClass && row.dataset && row.dataset.commentary === "1") expandedRuns.add(runIdentity(row));
    }

    let index = 0;
    let lastRunStart = -1;
    let lastRunEnd = -1;
    const runs = [];
    while (index < rows.length) {
      if (!(rows[index].dataset && rows[index].dataset.commentary === "1")) {
        applyHidden(rows[index], false);
        index += 1;
        continue;
      }
      const start = index;
      const kind = rows[start].dataset.kind === "intercom" ? "intercom" : "commentary";
      while (index < rows.length && rows[index].dataset && rows[index].dataset.commentary === "1" && (rows[index].dataset.kind === "intercom" ? "intercom" : "commentary") === kind) index += 1;
      runs.push({ start: start, end: index });
    }
    if (runs.length) {
      lastRunStart = runs[runs.length - 1].start;
      lastRunEnd = runs[runs.length - 1].end;
    }

    for (const run of runs) {
      const members = rows.slice(run.start, run.end);
      const hideable = members[0].dataset.kind === "intercom" || runIsHideable(rows, run.end, turnOpen);
      const identity = runIdentity(members[0]);
      const isLastRun = run.start === lastRunStart && run.end === lastRunEnd;
      const expanded = expandedRuns.has(identity);
      if (mode === HIDDEN && hideable && identity) {
        // The stub is the run's control in both states: collapsed it is the
        // only thing shown, expanded it stays as the way back to collapsed.
        const stub = makeStub(members, identity, turnOpen, isLastRun, expanded);
        root.insertBefore(stub, members[0]);
        for (const row of members) applyHidden(row, !expanded);
      } else {
        for (const row of members) applyHidden(row, false);
      }
    }
  }

  function toggleRun(identity) {
    if (!identity) return;
    if (expandedRuns.has(identity)) expandedRuns.delete(identity);
    else expandedRuns.add(identity);
    reconcile();
  }

  function setMode(next) {
    const resolved = next === HIDDEN ? HIDDEN : SHOWN;
    if (resolved === mode) return;
    mode = resolved;
    expandedRuns.clear();
    storageSetItem(MODE_KEY, mode);
    renderMode();
    reconcile();
  }

  function toggle() {
    setMode(mode === HIDDEN ? SHOWN : HIDDEN);
  }

  addAppEvent(button, "click", (event) => {
    event.preventDefault();
    toggle();
  });

  addAppEvent(root, "click", (event) => {
    const target = event && event.target;
    const stub = target && typeof target.closest === "function" ? target.closest(".commentary-stub") : null;
    if (!stub || !root.contains(stub)) return;
    event.preventDefault();
    toggleRun(String((stub.dataset && stub.dataset.run) || ""));
  });

  addAppEvent(root, "keydown", (event) => {
    if (!event || (event.key !== "Enter" && event.key !== " " && event.key !== "Spacebar")) return;
    const target = event.target;
    const stub = target && typeof target.closest === "function" ? target.closest(".commentary-stub") : null;
    if (!stub || !root.contains(stub)) return;
    event.preventDefault();
    toggleRun(String((stub.dataset && stub.dataset.run) || ""));
  });

  addAppEvent(documentTarget, "keydown", (event) => {
    if (!event || event.defaultPrevented || event.isComposing) return;
    if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const key = String(event.key || "").toLowerCase();
    if (key !== "c") return;
    if (isModalOpen()) return;
    event.preventDefault();
    toggle();
  }, true);

  function syncAvailability() {
    button.disabled = !sessionState.get("selected");
  }

  const unsubscribeSelected = sessionState.subscribe("selected", () => {
    expandedRuns.clear();
    syncAvailability();
    reconcile();
  });
  // A turn that closes without a final answer must reveal what it hid: the
  // open-turn case is the only place a run is hidden without proof of an answer.
  const unsubscribeTurnOpen = sessionState.subscribe("turnOpen", () => {
    reconcile();
  });

  const unsubscribeCommit = subscribeTranscriptCommit(() => {
    reconcile();
  });

  renderMode();
  syncAvailability();
  // A page that loads with the preference already hidden must not flash the
  // rows it is about to hide; the first commit reconciles again.
  reconcile();

  return Object.freeze({
    reconcile,
    toggle,
    setMode,
    mode: () => mode,
    dispose() {
      unsubscribeCommit();
      unsubscribeSelected();
      unsubscribeTurnOpen();
      clearStubs();
    },
  });
}

export { createCommentaryViewController };
