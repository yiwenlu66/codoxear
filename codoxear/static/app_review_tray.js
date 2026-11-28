import { formatReviewComments, groupReviewComments, formatReviewLocation } from "./app_review_format.js";

/**
 * Review comments: composer tray (Review chip + panel)
 *
 * Shows draft count, opens review panel grouped by source, allows Jump/Delete per item,
 * and Insert into composer. Undo restores the composer text and drafts.
 */

function createReviewTrayController(options = {}) {
  if (!options || typeof options !== "object") throw new TypeError("review tray options required");
  
  const composerCtlStack = options.composerCtlStack;
  const store = options.store;
  const sessionState = options.sessionState;
  const setComposerDraft = options.setComposerDraft;
  const getComposerText = options.getComposerText;
  const focusComposer = options.focusComposer;
  const setToast = options.setToast;
  const confirmAction = options.confirmAction;
  const { jumpToItem, documentTarget: document, windowTarget: view, addAppEvent } = options;
  
  if (!composerCtlStack) throw new TypeError("composerCtlStack required");
  if (!store || typeof store.get !== "function") throw new TypeError("store required");
  if (!sessionState || typeof sessionState.get !== "function") throw new TypeError("sessionState required");
  if (typeof setComposerDraft !== "function") throw new TypeError("setComposerDraft required");
  if (typeof getComposerText !== "function") throw new TypeError("getComposerText required");
  if (typeof formatReviewComments !== "function") throw new TypeError("formatReviewComments required");

  let chipElement = null;
  let panelElement = null;
  let panelTrigger = null;
  let undoState = null;

  function ensureChip() {
    if (chipElement) return chipElement;
    
    const chip = document.createElement("button");
    chip.id = "pcReviewBtn";
    chip.className = "icon-btn pcReviewBtn";
    chip.type = "button";
    chip.title = "Review comments";
    chip.setAttribute("aria-label", "Review comments");
    chip.setAttribute("aria-haspopup", "dialog");
    
    chip.addEventListener("click", (e) => {
      e.preventDefault();
      togglePanel(chip);
    });
    
    const attachBtn = composerCtlStack.querySelector("#attachBtn");
    if (attachBtn) {
      composerCtlStack.insertBefore(chip, attachBtn);
    } else {
      composerCtlStack.appendChild(chip);
    }
    
    chipElement = chip;
    return chip;
  }

  function updateChip() {
    const sessionId = sessionState.get("selected");
    const items = sessionId ? store.get(sessionId) : [];
    const count = items.length;
    
    if (count === 0) {
      if (chipElement) {
        chipElement.style.display = "none";
      }
      return;
    }
    
    const chip = ensureChip();
    chip.style.display = "";
    chip.dataset.n = String(count);
    chip.innerHTML = `<svg class="pcIcon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12a8 8 0 0 1-11.6 7.1L3 21l1.9-5.4A8 8 0 1 1 21 12z"/></svg><span>Review</span><b class="pcCount">${count}</b>`;
    chip.classList.toggle("active", !!panelElement);
  }

  function closePanel() {
    if (panelElement) {
      panelElement.remove();
      panelElement = null;
      panelTrigger = null;
    }
    updateChip();
  }

  function togglePanel(trigger) {
    if (panelElement && panelTrigger === trigger) {
      closePanel();
      return;
    }
    openPanel(trigger);
  }

  function openPanel(trigger = chipElement) {
    closePanel();
    
    const sessionId = sessionState.get("selected");
    if (!sessionId) return;
    
    const items = store.get(sessionId);
    if (!items.length) return;
    
    const panel = document.createElement("div");
    panel.className = "pcPanel";
    panel.setAttribute("role", "dialog");
    panel.setAttribute("aria-label", "Review comments");
    
    const head = document.createElement("div");
    head.className = "pcPanelHead";
    
    const title = document.createElement("span");
    title.textContent = `Review · ${items.length} comment${items.length === 1 ? "" : "s"}`;
    head.appendChild(title);
    
    const spacer = document.createElement("span");
    spacer.className = "pcSpacer";
    head.appendChild(spacer);
    
    const closeBtn = document.createElement("button");
    closeBtn.className = "icon-btn";
    closeBtn.type = "button";
    closeBtn.title = "Close";
    closeBtn.setAttribute("aria-label", "Close");
    closeBtn.innerHTML = `<svg class="pcIcon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6 6 18M6 6l12 12"/></svg>`;
    closeBtn.addEventListener("click", closePanel);
    head.appendChild(closeBtn);
    
    panel.appendChild(head);
    
    const body = document.createElement("div");
    body.className = "pcPanelBody";
    
    for (const group of groupReviewComments(items)) {
      const section = document.createElement("div");
      section.className = group.path ? "pcSection pcPath" : "pcSection";
      section.textContent = group.path || "Previous responses";
      body.appendChild(section);
      for (const item of group.items) body.appendChild(createItemElement(item));
    }

    panel.appendChild(body);
    
    const foot = document.createElement("div");
    foot.className = "pcPanelFoot";
    
    const discardBtn = document.createElement("button");
    discardBtn.className = "pcDanger";
    discardBtn.type = "button";
    discardBtn.textContent = "Discard all";
    discardBtn.addEventListener("click", async () => {
      if (confirmAction) {
        const confirmed = await confirmAction({
          title: "Discard all comments?",
          message: "This will delete all draft comments for this session.",
          confirmText: "Discard",
          cancelText: "Cancel",
          destructive: true,
        });
        if (!confirmed) return;
      }
      store.clear(sessionId);
      closePanel();
    });
    foot.appendChild(discardBtn);
    
    const footSpacer = document.createElement("span");
    footSpacer.className = "pcSpacer";
    foot.appendChild(footSpacer);
    
    const insertBtn = document.createElement("button");
    insertBtn.className = "primary";
    insertBtn.type = "button";
    insertBtn.textContent = "Insert into composer";
    insertBtn.addEventListener("click", () => insertComments(sessionId, items));
    foot.appendChild(insertBtn);
    
    panel.appendChild(foot);
    
    const note = document.createElement("div");
    note.className = "pcFootNote";
    note.textContent = "Appends to the composer. Does not send.";
    panel.appendChild(note);
    
    document.body.appendChild(panel);
    panelElement = panel;
    panelTrigger = trigger;
    
    // Position above composer
    const composer = document.querySelector(".composer");
    if (composer) {
      const composerRect = composer.getBoundingClientRect();
      const width = Math.min(440, view.innerWidth - 24);
      panel.style.width = width + "px";
      const anchor = trigger?.id === "fileReviewBtn" ? trigger.getBoundingClientRect() : null;
      const left = Math.max(12, Math.min(view.innerWidth - width - 12, anchor ? anchor.right - width : composerRect.left));
      const bottom = anchor ? Math.max(12, view.innerHeight - anchor.bottom - 8 - panel.offsetHeight) : view.innerHeight - composerRect.top + 8;
      panel.style.left = left + "px";
      panel.style.bottom = bottom + "px";
    }
    
    updateChip();
    closeBtn.focus({ preventScroll: true });
  }

  function createItemElement(item) {
    const row = document.createElement("div");
    row.className = "pcItem";
    
    const itemHead = document.createElement("div");
    itemHead.className = "pcItemHead";
    
    const num = document.createElement("span");
    num.className = "pcNum";
    num.textContent = String(item.order);
    itemHead.appendChild(num);
    
    const quote = document.createElement("span");
    quote.className = "pcQuote";
    quote.textContent = String(item.quote).split(/\s+/).join(" ").trim();
    itemHead.appendChild(quote);
    
    row.appendChild(itemHead);
    
    const text = document.createElement("div");
    text.className = "pcCardText";
    text.textContent = item.comment;
    row.appendChild(text);
    
    const foot = document.createElement("div");
    foot.className = "pcItemFoot";
    
    const loc = document.createElement("span");
    loc.className = "pcLoc";
    loc.textContent = item.source === "transcript" ? "reply" : formatReviewLocation(item);
    foot.appendChild(loc);
    
    const footSpacer = document.createElement("span");
    footSpacer.className = "pcSpacer";
    foot.appendChild(footSpacer);
    
    const jumpBtn = document.createElement("button");
    jumpBtn.className = "pcLink";
    jumpBtn.type = "button";
    jumpBtn.innerHTML = `<svg class="pcIcon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M7 17 17 7M8 7h9v9"/></svg>Jump`;
    jumpBtn.addEventListener("click", async () => {
      closePanel();
      if (!(await jumpToItem(item)) && sessionState.get("selected") === item.sessionId) {
        setToast("Could not find the quoted passage");
      }
    });
    foot.appendChild(jumpBtn);
    
    const deleteBtn = document.createElement("button");
    deleteBtn.className = "pcLink";
    deleteBtn.type = "button";
    deleteBtn.innerHTML = `<svg class="pcIcon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6 6 18M6 6l12 12"/></svg>Delete`;
    deleteBtn.addEventListener("click", () => {
      store.remove(item.id);
      if (panelElement) {
        // Re-render panel
        openPanel(panelTrigger);
      }
    });
    foot.appendChild(deleteBtn);
    
    row.appendChild(foot);
    
    return row;
  }

  async function insertComments(sessionId, items) {
    if (!(await options.prepareInsert()) || sessionState.get("selected") !== sessionId) return;
    const formatted = formatReviewComments(items);
    if (!formatted) return;
    
    const currentText = getComposerText();
    const newText = currentText ? currentText + "\n\n" + formatted : formatted;
    
    // Save undo state
    undoState = {
      sessionId,
      text: currentText,
      inserted: newText,
      drafts: items,
    };
    
    setComposerDraft(sessionId, newText);
    store.clear(sessionId);
    closePanel();
    
    if (focusComposer) focusComposer();
    
    if (setToast) {
      showUndoToast(`${items.length} comment${items.length === 1 ? "" : "s"} inserted · Undo`);
    }
  }

  function showUndoToast(message) {
    const toast = document.getElementById("toast");
    if (!toast) {
      if (setToast) setToast(message.replace(" · Undo", ""));
      return;
    }
    
    const undo = undoState;
    toast.textContent = message.split(" · ")[0] + " · ";
    toast.classList.add("pcToast");
    
    const undoBtn = document.createElement("button");
    undoBtn.className = "pcToastUndo";
    undoBtn.textContent = "Undo";
    undoBtn.addEventListener("click", () => {
      if (undoState !== undo) return;
      if (sessionState.get("selected") === undo.sessionId && getComposerText() === undo.inserted) {
        setComposerDraft(undo.sessionId, undo.text);
      } else {
        setToast("Composer changed; restored comments without overwriting it");
      }
      store.restoreItems(undo.drafts);
      undoState = null;
      
      if (undoBtn.isConnected) toast.textContent = "";
      toast.classList.remove("pcToast");
      
      if (focusComposer) focusComposer();
    });
    toast.appendChild(undoBtn);
    
    view.setTimeout(() => {
      if (undoState === undo) undoState = null;
      if (undoBtn.isConnected) {
        toast.textContent = "";
        toast.classList.remove("pcToast");
      }
    }, 9000);
  }

  addAppEvent(document, "pointerdown", (event) => {
    if (panelElement && !event.target.closest?.(".pcPanel, #pcReviewBtn, #fileReviewBtn, .appConfirmBackdrop")) closePanel();
  }, true);
  const unwatchStore = store.subscribe(updateChip);
  const unwatchSession = sessionState.subscribe("selected", closePanel);
  updateChip();

  return Object.freeze({
    open: togglePanel,
    close: closePanel,
    handleEscape() {
      if (!panelElement) return false;
      const trigger = panelTrigger;
      closePanel();
      if (trigger?.isConnected) trigger.focus({ preventScroll: true });
      return true;
    },
    dispose() {
      unwatchStore();
      unwatchSession();
      closePanel();
      chipElement?.remove();
    },
  });
}

export { createReviewTrayController };
