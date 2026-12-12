import * as CodoxearRestatePrompt from "./app_restate_prompt.js";

/**
 * Restate: a staged block that quotes the reader's last request.
 *
 * The action does not send. It fetches the newest human request, stores it for
 * the selected session, and shows a chip in the composer tray — the same place
 * and the same visual language as a staged file or a review-comment draft. The
 * next send composes it: the restate block, an `---` rule, then whatever the
 * reader typed, so a request and its instruction travel as one message.
 *
 * Two pieces, split because they have different lifetimes and owners:
 *
 *  - createRestateStore: the per-session staged block and the composition
 *    contract (`prepareOutgoing` -> `{text, confirm, recover}`), which is the
 *    shape the review-comments store already uses. Both send paths (direct send
 *    and enqueue) compose it, and both are built before the button exists, so
 *    the store is created first and passed to each.
 *  - createRestateController: the affordances — the topbar button, Alt+R, the
 *    chip, and the Undo on discard. It is the only writer of the chip.
 */

function createRestateStore() {
  const staged = new Map();
  const listeners = new Set();

  function notify() {
    for (const listener of [...listeners]) {
      try {
        listener();
      } catch (_error) {
        /* a broken subscriber must not break staging */
      }
    }
  }

  function get(sessionId) {
    return (sessionId && staged.get(sessionId)) || null;
  }

  function stage(sessionId, entry) {
    if (!sessionId || !entry || typeof entry.requestText !== "string" || !entry.requestText.trim()) return null;
    const value = Object.freeze({
      requestText: entry.requestText,
      ts: entry.ts ?? null,
      messageId: entry.messageId ?? null,
    });
    staged.set(sessionId, value);
    notify();
    return value;
  }

  function clear(sessionId) {
    if (sessionId && staged.delete(sessionId)) notify();
  }

  function restore(sessionId, entry) {
    if (!sessionId || !entry) return;
    staged.set(sessionId, entry);
    notify();
  }

  // The send-path contract. `confirm` consumes the block only if it is still the
  // one that went out (a refresh between compose and ACK replaces the entry),
  // and `recover` puts it back after an undelivered verdict so a retry cannot
  // lose it.
  function prepareOutgoing(sessionId, typed) {
    const entry = staged.get(sessionId);
    if (!entry) return null;
    return {
      text: CodoxearRestatePrompt.composeRestateMessage(CodoxearRestatePrompt.buildRestatePrompt(entry.requestText), typed),
      confirm() {
        if (staged.get(sessionId) === entry) clear(sessionId);
      },
      recover() {
        if (!staged.has(sessionId)) restore(sessionId, entry);
      },
    };
  }

  function subscribe(listener) {
    if (typeof listener !== "function") return () => {};
    listeners.add(listener);
    return () => listeners.delete(listener);
  }

  return Object.freeze({
    get,
    stage,
    clear,
    restore,
    prepareOutgoing,
    subscribe,
    size: () => staged.size,
  });
}

function requireFunction(value, name) {
  if (typeof value !== "function") throw new TypeError(`restate dependency missing: ${name}`);
  return value;
}

// The answer is an action's input, not a snapshot: a tap that has not produced
// the request within this budget has nothing useful left to say (the server
// answers in milliseconds, and the composer is waiting on it), so it fails
// visibly instead of silently staging a quotation nobody confirmed.
const RESTATE_FETCH_TIMEOUT_MS = 10000;

function requireNode(value, name) {
  if (!value || typeof value !== "object" || typeof value.addEventListener !== "function") {
    throw new TypeError(`restate dependency missing: ${name}`);
  }
  return value;
}

function quotePreview(text, maxChars = 140) {
  const flat = String(text || "").replace(/\s+/g, " ").trim();
  return flat.length > maxChars ? flat.slice(0, maxChars - 1) + "\u2026" : flat;
}

function createRestateController(options = {}) {
  if (!options || typeof options !== "object") throw new TypeError("restate dependency missing: options");
  const button = requireNode(options.button, "button");
  const store = options.store;
  if (!store || typeof store.stage !== "function" || typeof store.subscribe !== "function") {
    throw new TypeError("restate dependency missing: store");
  }
  const sessionState = options.sessionState;
  if (!sessionState || typeof sessionState.get !== "function" || typeof sessionState.subscribe !== "function") {
    throw new TypeError("restate dependency missing: sessionState");
  }
  const documentTarget = requireNode(options.documentTarget, "documentTarget");
  const stagedTray = requireNode(options.stagedTray, "stagedTray");
  const api = requireFunction(options.api, "api");
  const setToast = requireFunction(options.setToast, "setToast");
  const showToastAction = requireFunction(options.showToastAction, "showToastAction");
  const focusComposer = requireFunction(options.focusComposer, "focusComposer");
  const addAppEvent = requireFunction(options.addAppEvent, "addAppEvent");
  const isModalOpen = requireFunction(options.isModalOpen, "isModalOpen");
  const handleAppAuthLoss = requireFunction(options.handleAppAuthLoss, "handleAppAuthLoss");
  const iconHtml = typeof options.iconHtml === "string" ? options.iconHtml : "";

  let inFlight = false;

  // The chip is created once and only its visibility/text changes, so the tray
  // keeps a stable child order and a re-render never steals focus.
  const pill = documentTarget.createElement("div");
  pill.className = "stagedAttachmentChip pcRestatePill";
  pill.hidden = true;
  const label = documentTarget.createElement("span");
  label.className = "pcRestateLabel";
  if (iconHtml) {
    const glyph = documentTarget.createElement("span");
    glyph.className = "pcRestateGlyph";
    glyph.setAttribute("aria-hidden", "true");
    glyph.innerHTML = iconHtml;
    label.appendChild(glyph);
  }
  const textNode = documentTarget.createElement("span");
  textNode.className = "pcRestateText";
  label.appendChild(textNode);
  const removeButton = documentTarget.createElement("button");
  removeButton.type = "button";
  removeButton.className = "stagedAttachmentRemove";
  removeButton.setAttribute("aria-label", "Discard restate block");
  removeButton.title = "Discard restate block";
  removeButton.textContent = "\u00d7";
  pill.append(label, removeButton);
  stagedTray.append(pill);

  function discard() {
    const sessionId = sessionState.get("selected");
    const entry = store.get(sessionId);
    if (!entry) return;
    store.clear(sessionId);
    showToastAction("Restate block discarded", "Undo", () => store.restore(sessionId, entry));
  }

  addAppEvent(removeButton, "click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    discard();
  });

  function sync() {
    const selected = sessionState.get("selected");
    const entry = selected ? store.get(selected) : null;
    button.disabled = !selected;
    button.classList.toggle("active", Boolean(entry));
    button.title = entry
      ? "Restate block staged \u2014 it will be sent with your next message (Alt+R)"
      : "Quote my last request into the composer (Alt+R)";
    button.setAttribute(
      "aria-label",
      entry ? "Restate block staged for the next message" : "Quote my last request into the composer"
    );
    pill.hidden = !entry;
    if (entry) {
      textNode.textContent = "Restate last request";
      pill.title = "Quotes: " + quotePreview(entry.requestText);
    } else {
      pill.removeAttribute("title");
    }
  }

  async function stage() {
    const sessionId = sessionState.get("selected");
    if (!sessionId || inFlight) return false;
    inFlight = true;
    try {
      const query = "?skip_prefix=" + encodeURIComponent(CodoxearRestatePrompt.restateSkipPrefix());
      const response = await api(`/api/sessions/${encodeURIComponent(sessionId)}/messages/last-user${query}`, {
        timeoutMs: RESTATE_FETCH_TIMEOUT_MS,
      });
      if (sessionState.get("selected") !== sessionId) return false;
      const message = response && response.message;
      const requestText = message && typeof message.text === "string" ? message.text : "";
      if (!requestText.trim()) {
        setToast("No earlier request in this session to restate.");
        return false;
      }
      store.stage(sessionId, { requestText, ts: message.ts ?? null, messageId: message.message_id ?? null });
      // The chip is the feedback; the caret goes where the next action is.
      focusComposer();
      return true;
    } catch (error) {
      if (error && error.status === 401) {
        handleAppAuthLoss();
        return false;
      }
      setToast(`restate error: ${error && error.message ? error.message : "unknown error"}`);
      return false;
    } finally {
      inFlight = false;
    }
  }

  addAppEvent(button, "click", (event) => {
    event.preventDefault();
    void stage();
  });

  addAppEvent(documentTarget, "keydown", (event) => {
    if (!event || event.defaultPrevented || event.isComposing) return;
    if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const key = String(event.key || "").toLowerCase();
    if (key !== "r") return;
    if (isModalOpen()) return;
    event.preventDefault();
    void stage();
  }, true);

  const unsubscribeStore = store.subscribe(sync);
  const unsubscribeSelected = sessionState.subscribe("selected", sync);
  sync();

  return Object.freeze({
    stage,
    sync,
    discard,
    dispose() {
      unsubscribeStore();
      unsubscribeSelected();
      pill.remove();
    },
  });
}

export { createRestateController, createRestateStore };
