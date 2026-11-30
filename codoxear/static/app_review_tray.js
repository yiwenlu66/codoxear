import { formatReviewComments, groupReviewComments, formatReviewLocation } from "./app_review_format.js";
import { REVIEW_ICON } from "./app_review_selection.js";

/**
 * Review comments: composer tray (Review chip + panel)
 *
 * Shows draft count, opens review panel grouped by source, allows Jump/Delete per item,
 * and Insert into composer. Undo restores the composer text and drafts.
 */

function createReviewTrayController(options = {}) {
  if (!options || typeof options !== "object") throw new TypeError("review tray options required");
  
  const { stagedTray, showToastAction } = options;
  const store = options.store;
  const sessionState = options.sessionState;
  const setComposerDraft = options.setComposerDraft;
  const insertComposerText = options.insertComposerText;
  const getComposerText = options.getComposerText;
  const focusComposer = options.focusComposer;
  const setToast = options.setToast;
  const confirmAction = options.confirmAction;
  const { jumpToItem, documentTarget: document, windowTarget: view, addAppEvent } = options;
  
  if (!stagedTray) throw new TypeError("staged tray required");
  if (!store || typeof store.get !== "function") throw new TypeError("store required");
  if (!sessionState || typeof sessionState.get !== "function") throw new TypeError("sessionState required");
  if (typeof setComposerDraft !== "function") throw new TypeError("setComposerDraft required");
  if (typeof insertComposerText !== "function") throw new TypeError("insertComposerText required");
  if (typeof getComposerText !== "function") throw new TypeError("getComposerText required");
  if (typeof formatReviewComments !== "function") throw new TypeError("formatReviewComments required");

  let panelElement = null;
  let panelTrigger = null;
  const pill = document.createElement('div');
  pill.className = 'stagedAttachmentChip pcReviewPill';
  const triggerButton = document.createElement('button');
  triggerButton.type = 'button';
  triggerButton.id = 'pcReviewBtn';
  triggerButton.setAttribute('aria-haspopup', 'dialog');
  triggerButton.innerHTML = `${REVIEW_ICON}<span></span>`;
  triggerButton.onclick = () => togglePanel(triggerButton);
  const removeButton = document.createElement('button');
  removeButton.type = 'button';
  removeButton.className = 'stagedAttachmentRemove';
  removeButton.setAttribute('aria-label', 'Discard draft comments');
  removeButton.title = 'Discard draft comments';
  removeButton.textContent = '×';
  removeButton.onclick = () => discard(sessionState.get('selected'));
  pill.append(triggerButton, removeButton);
  stagedTray.append(pill);

  function updatePill() {
    const count = store.get(sessionState.get('selected')).length;
    if (!count && panelElement) closePanel();
    pill.hidden = !count;
    triggerButton.lastElementChild.textContent = `${count} comment${count === 1 ? '' : 's'}`;
    const expanded = panelTrigger === triggerButton;
    pill.classList.toggle('active', expanded);
    triggerButton.setAttribute('aria-expanded', String(expanded));
  }

  function closePanel() {
    panelElement?.remove();
    panelElement = panelTrigger = null;
    updatePill();
  }

  function discard(sessionId) {
    const drafts = store.get(sessionId);
    if (!drafts.length) return;
    store.clear(sessionId);
    closePanel();
    showToastAction('Draft comments discarded', 'Undo', () => store.restoreItems(drafts));
  }

  function togglePanel(trigger) {
    if (panelElement && panelTrigger === trigger) {
      closePanel();
      return;
    }
    openPanel(trigger);
  }

  function openPanel(trigger = triggerButton) {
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
    head.innerHTML = REVIEW_ICON;
    
    const title = document.createElement("span");
    title.textContent = `Review · ${items.length} comment${items.length === 1 ? "" : "s"}`;
    head.appendChild(title);
    
    const spacer = document.createElement("span");
    spacer.className = "pcSpacer";
    head.appendChild(spacer);
    
    const closeBtn = document.createElement("button");
    closeBtn.className = "pcX";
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
      discard(sessionId);
    });
    foot.appendChild(discardBtn);
    
    const footSpacer = document.createElement("span");
    footSpacer.className = "pcSpacer";
    foot.appendChild(footSpacer);
    
    const insertBtn = document.createElement("button");
    insertBtn.className = "primary";
    insertBtn.type = "button";
    insertBtn.textContent = "Edit as text";
    insertBtn.addEventListener("click", () => insertComments(sessionId, items));
    foot.appendChild(insertBtn);
    
    panel.appendChild(foot);
    
    const note = document.createElement("div");
    note.className = "pcFootNote";
    note.textContent = "Comments are sent with your next message.";
    panel.appendChild(note);
    
    document.body.appendChild(panel);
    panelElement = panel;
    panelTrigger = trigger;
    
    // Anchor the panel to the control that opened it, not the full composer.
    const anchor = trigger.getBoundingClientRect();
    const width = panel.offsetWidth;
    const fromFile = trigger.id === "fileReviewBtn";
    const left = Math.max(12, Math.min(view.innerWidth - width - 12, fromFile ? anchor.right - width : anchor.left));
    const bottom = fromFile ? Math.max(12, view.innerHeight - anchor.bottom - 8 - panel.offsetHeight) : view.innerHeight - anchor.top + 10;
    panel.style.left = left + "px";
    panel.style.bottom = bottom + "px";
    
    updatePill();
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

  // "Edit as text" moves the formatted block into the draft at the caret
  // instead of appending it: the user's draft already has a shape, and the
  // comments belong where they are writing. The drafts leave the store, so the
  // next send carries this one composer text and adds no second block.
  async function insertComments(sessionId, items) {
    if (!(await options.prepareInsert()) || sessionState.get("selected") !== sessionId) return;
    const formatted = formatReviewComments(items);
    if (!formatted) return;
    
    const previousText = getComposerText();
    const newText = insertComposerText(sessionId, formatted);
    if (newText === null) return;
    store.clear(sessionId);
    closePanel();
    focusComposer?.();
    showToastAction('Comments moved to composer', 'Undo', () => {
      if (sessionState.get("selected") === sessionId && getComposerText() === newText) {
        setComposerDraft(sessionId, previousText);
        store.restoreItems(items);
        focusComposer?.();
      } else {
        setToast('Composer changed; comments remain in its text');
      }
    });
  }

  addAppEvent(document, "pointerdown", (event) => {
    if (panelElement && !event.target.closest?.(".pcPanel, .pcReviewPill, #fileReviewBtn, .appConfirmBackdrop")) closePanel();
  }, true);
  const unwatchStore = store.subscribe(updatePill);
  const unwatchSession = sessionState.subscribe("selected", closePanel);
  updatePill();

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
      pill.remove();
    },
  });
}

export { createReviewTrayController };
