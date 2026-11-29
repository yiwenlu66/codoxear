import { captureReviewRange, paintReviewHighlights, projectReviewText, reviewRanges, reviewRects } from "./app_review_anchor.js";

function captureTranscriptReview(root, selection) {
  if (!selection || selection.isCollapsed || !selection.rangeCount) return null;
  const range = selection.getRangeAt(0);
  const passages = [];
  const ranges = [];
  for (const row of root.querySelectorAll('.msg-row[data-role="assistant"][data-message-id]')) {
    const body = row.querySelector('.md');
    if (!body || !range.intersectsNode(body)) continue;
    const projection = projectReviewText(body);
    const anchor = captureReviewRange(projection, range);
    if (!anchor) continue;
    passages.push({
      ...anchor,
      messageId: row.dataset.messageId,
      historyCursor: row.dataset.historyCursor || '',
      timestamp: row.dataset.ts ? Number(row.dataset.ts) : null,
    });
    ranges.push(...reviewRanges(projection, { start: anchor.startOffset, end: anchor.endOffset }));
  }
  if (!passages.length) return null;
  return { passages, ranges, quote: passages.map(passage => passage.exact).join('\n\n') };
}

function createTranscriptReviewCapture({ chatInner, documentTarget, sessionState }) {
  return function readTranscriptSelection() {
    const sessionId = sessionState.get('selected');
    if (!sessionId) return null;
    const selection = documentTarget.getSelection();
    const captured = captureTranscriptReview(chatInner, selection);
    if (!captured) return null;
    const rect = reviewRects(captured.ranges).at(-1);
    if (!rect) return null;
    return {
      sessionId, source: 'transcript', kind: 'message',
      anchor: { passages: captured.passages }, quote: captured.quote,
      rect, ranges: captured.ranges, clearSelection: () => selection.removeAllRanges(),
    };
  };
}

const REVIEW_ICON = '<svg class="pcIcon" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12a8 8 0 0 1-11.6 7.1L3 21l1.9-5.4A8 8 0 1 1 21 12z"/></svg>';

function createReviewSelectionController({ documentTarget: doc, windowTarget: view, addAppEvent, store, sessionState, readSelection, shortcutBlocked, selectionBlocked, hintActive, isSheet, viewportSnapshot, subscribeViewport, coarsePointer, selectionDock }) {
  let chip = null;
  let box = null;
  let timer = null;
  let touchingChip = false;

  function hideChip() {
    chip?.remove();
    chip = null;
    touchingChip = false;
  }

  function closeBox({ restoreFocus = true } = {}) {
    if (!box) return false;
    const { node, focusReturn, highlightView } = box;
    box = null;
    paintReviewHighlights(highlightView, 'codoxear-comment-pending', []);
    node.remove();
    if (restoreFocus && focusReturn?.isConnected) focusReturn.focus({ preventScroll: true });
    return true;
  }

  function sheetGeometry() {
    if (!box?.sheet) return;
    const { bottomInset, height } = viewportSnapshot();
    box.node.style.bottom = `${bottomInset}px`;
    box.node.style.setProperty('--pc-sheet-height', `${height}px`);
  }

  function openBox(selection, editing = null) {
    hideChip();
    closeBox({ restoreFocus: false });
    const node = doc.createElement('div');
    const sheet = isSheet();
    node.className = `pcBox${sheet ? ' pcSheet' : ''}`;
    node.setAttribute('role', 'dialog');
    node.setAttribute('aria-label', editing ? 'Edit comment' : 'Add comment');
    if (sheet) {
      const grab = doc.createElement('div');
      grab.className = 'pcGrab';
      grab.setAttribute('aria-hidden', 'true');
      node.append(grab);
    }
    const quote = doc.createElement('div');
    quote.className = 'pcQuote3';
    quote.textContent = selection.quote;
    const textarea = doc.createElement('textarea');
    textarea.className = 'pcInput';
    textarea.rows = 3;
    textarea.placeholder = 'Comment or question';
    textarea.setAttribute('aria-label', 'Comment');
    textarea.value = editing?.comment || '';
    const footer = doc.createElement('div');
    footer.className = 'pcBoxFoot';
    const hint = doc.createElement('span');
    hint.className = 'pcHint';
    const saveKey = /Mac/.test(view.navigator.platform) ? '⌘↵' : 'Ctrl+↵';
    hint.textContent = sheet ? '' : `${saveKey} save · Esc cancel`;
    const spacer = doc.createElement('span');
    spacer.className = 'pcSpacer';
    const cancel = doc.createElement('button');
    cancel.type = 'button';
    cancel.textContent = 'Cancel';
    cancel.onclick = () => closeBox();
    const save = doc.createElement('button');
    save.type = 'button';
    save.className = 'primary';
    save.textContent = 'Save draft';
    function submit() {
      const { sessionId, source, kind, path, displayPath, anchor, location } = selection;
      const comment = textarea.value.trim();
      closeBox();
      if (sessionState.get('selected') !== sessionId) return;
      selection.clearSelection?.();
      if (editing) store.update(editing.id, { comment });
      else store.add({ sessionId, source, kind, path, displayPath, anchor, quote: selection.quote, location, comment });
    }
    save.onclick = submit;
    textarea.addEventListener('keydown', event => {
      if (!event.isComposing && event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        submit();
      }
    });
    footer.append(hint, spacer, cancel, save);
    node.append(quote, textarea, footer);
    // Picking a file leaves the picker input focused even when the user
    // selects its rendered text. Restoring that input would reopen the
    // dropdown on top of the saved annotation.
    const active = doc.activeElement;
    const highlightView = selection.ranges?.[0]?.startContainer.ownerDocument?.defaultView;
    if (highlightView?.CSS?.highlights && typeof highlightView.Highlight === 'function') {
      paintReviewHighlights(highlightView, 'codoxear-comment-pending', selection.ranges);
      selection.clearSelection?.();
    }
    box = { node, sheet, highlightView, focusReturn: active?.id === 'filePickerInput' ? null : active };
    doc.body.append(node);
    if (sheet) sheetGeometry();
    else {
      const { rect } = selection;
      const width = Math.min(360, view.innerWidth - 24);
      node.style.width = `${width}px`;
      node.style.left = `${Math.max(12, Math.min(view.innerWidth - width - 12, rect.left))}px`;
      const maxTop = view.innerHeight - node.offsetHeight - 12;
      node.style.top = `${Math.max(12, rect.bottom + 8 <= maxTop ? rect.bottom + 8 : Math.min(maxTop, rect.top - 8 - node.offsetHeight))}px`;
    }
    textarea.focus({ preventScroll: true });
  }

  function showChip(selection) {
    if (touchingChip) return;
    hideChip();
    if (!selection || box || selectionBlocked()) return;
    const dock = coarsePointer() && selectionDock(selection.source);
    const node = doc.createElement('button');
    node.className = coarsePointer() ? 'pcChip pcDockedComment icon-btn' : 'pcChip';
    node.type = 'button';
    node.innerHTML = `${REVIEW_ICON}<span>Comment</span>`;
    node.onpointerdown = event => {
      touchingChip = Boolean(dock);
      event.preventDefault();
    };
    if (dock) {
      // Safari may collapse its DOM selection before dispatching click.
      // Hold this node through the gesture; click uses the captured anchor.
      node.addEventListener('touchstart', () => { touchingChip = true; }, { passive: true });
      node.addEventListener('touchcancel', () => { touchingChip = false; refreshSelection(); });
      node.addEventListener('pointercancel', () => { touchingChip = false; refreshSelection(); });
    }
    node.onclick = () => openBox(selection);
    chip = node;
    if (coarsePointer()) {
      const attach = dock && dock.querySelector('#attachBtn');
      if (attach) attach.before(node);
      else if (dock) dock.prepend(node);
      return;
    }
    doc.body.append(node);
    const { rect } = selection;
    const width = node.offsetWidth;
    const maxTop = view.innerHeight - node.offsetHeight - 8;
    const below = rect.bottom + 6;
    node.style.left = `${Math.max(8, Math.min(view.innerWidth - width - 8, rect.right - width / 2))}px`;
    node.style.top = `${Math.max(8, below <= maxTop ? below : rect.top - node.offsetHeight - 6)}px`;
  }

  function refreshSelection(delay = 0) {
    view.clearTimeout(timer);
    timer = view.setTimeout(() => showChip(readSelection()), delay);
  }

  function reset() {
    view.clearTimeout(timer);
    hideChip();
    closeBox({ restoreFocus: false });
  }

  addAppEvent(doc, 'pointerup', event => {
    if (!isSheet() && !event.target.closest?.('.pcBox, .pcChip')) refreshSelection();
  }, true);
  addAppEvent(doc, 'pointerdown', event => {
    if (!event.target.closest?.('.pcChip')) hideChip();
  }, true);
  addAppEvent(doc, 'pointerup', () => {
    if (touchingChip) {
      touchingChip = false;
      refreshSelection(250);
    }
  }, true);
  addAppEvent(doc, 'selectionchange', () => { if (isSheet()) refreshSelection(250); });
  addAppEvent(view, 'scroll', () => { if (!coarsePointer()) hideChip(); }, true);
  const unwatchViewport = subscribeViewport(sheetGeometry);
  const unwatchSession = sessionState.subscribe('selected', reset);

  function handleKey(event) {
    if (event.defaultPrevented || event.isComposing || hintActive()) return false;
    if (event.key === 'Escape') return closeBox();
    if (!(event.code === 'KeyM' || event.key.toLowerCase() === 'm') || !event.altKey || !(event.ctrlKey || event.metaKey) || event.shiftKey || shortcutBlocked(event.target)) return false;
    const selection = readSelection();
    if (!selection) return false;
    openBox(selection);
    return true;
  }

  return Object.freeze({
    open: openBox,
    edit: (item, rect) => openBox({ ...item, rect }, item),
    refreshSelection,
    handleKey,
    reset,
    dispose() {
      reset();
      unwatchSession();
      unwatchViewport();
    },
  });
}

export { captureTranscriptReview, createTranscriptReviewCapture, createReviewSelectionController, REVIEW_ICON };
