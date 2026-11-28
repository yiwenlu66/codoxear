import { REVIEW_ICON } from './app_review_selection.js';
import { captureReviewRange, paintReviewHighlights, projectReviewText, resolveQuoteAnchor, reviewRanges, reviewRects } from './app_review_anchor.js';
import { sourceLines, locateReviewSource, elementReviewQuote, elementReviewSelector, locateReviewElementSource } from './app_review_file_anchor.js';
import { createMonacoReviewAdapter } from './app_review_monaco.js';

const PICK_ICON = '<svg class="pcIcon" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="7"/><path d="M12 1v5m0 12v5M1 12h5m12 0h5"/></svg>';
const MARKDOWN_PICK = 'table, img, pre';
const HTML_PICK_BLOCK = 'table, img, pre, ul, ol, blockquote, figure';

function translateRect(rect, frame) {
  if (!frame) return rect;
  const offset = frame.getBoundingClientRect();
  return { top: rect.top + offset.top, bottom: rect.bottom + offset.top, left: rect.left + offset.left,
    right: rect.right + offset.left, width: rect.width, height: rect.height };
}

function previewContext(surface) {
  if (surface?.frame) {
    const frame = surface.frame;
    const doc = frame.contentDocument;
    // A link followed inside the frame is not the file we opened.
    if (!doc?.body || doc.URL.split('#', 1)[0] !== frame.src.split('#', 1)[0]) return null;
    return { root: doc.body, frame, mode: 'preview' };
  }
  if (!surface?.root) return null;
  const mode = surface.root.matches('.filePlainFallbackText') ? 'source' : 'preview';
  return { root: surface.root, frame: null, mode };
}

function createFileReviewController({ documentTarget: doc, windowTarget: view, viewer, host, addAppEvent, sessionState, store,
  currentSurface, subscribeFileReviewSurface, openFile, canSelectEditor, refreshSelection, editComment, openComment, resetSelection,
  openReview, closeReview, subscribeTheme, handleReviewKey, selectionBlocked }) {
  const actions = viewer.querySelector('.fileViewerHeader .actions');
  const pick = doc.createElement('button');
  pick.id = 'fileReviewPickBtn';
  pick.className = 'icon-btn';
  pick.type = 'button';
  pick.setAttribute('aria-label', 'Pick an element to comment on');
  pick.title = 'Pick an element to comment on';
  pick.innerHTML = PICK_ICON;
  const count = doc.createElement('button');
  count.id = 'fileReviewBtn';
  count.className = 'icon-btn pcFileCount';
  count.type = 'button';
  count.setAttribute('aria-haspopup', 'dialog');
  count.onclick = () => openReview(count);
  const layer = doc.createElement('div');
  layer.className = 'pcFileLayer';
  actions.prepend(pick, count);
  viewer.append(layer);

  let surface = null;
  let watchedFrame = null;
  let frameDocument = null;
  let frameAbort = null;
  let frameStyle = null;
  let monaco = null;
  let picking = false;
  let hovered = null;
  let activeId = null;
  let activeTimer = 0;
  let frameRequest = 0;
  let popover = null;

  function pickContext() {
    if (surface?.kind !== 'markdown' && surface?.kind !== 'html') return null;
    const context = previewContext(surface);
    return context?.mode === 'preview' ? context : null;
  }

  function itemsForSurface() {
    if (!surface || surface.sessionId !== sessionState.get('selected')) return [];
    return store.get(surface.sessionId).filter(item => item.source === 'file' && item.path === surface.path);
  }

  function closePopover() {
    popover?.remove();
    popover = null;
  }

  function setPicking(next) {
    picking = next;
    hovered = null;
    pick.classList.toggle('active', next);
    pick.setAttribute('aria-pressed', String(next));
    if (next) {
      resetSelection();
      closePopover();
    }
    schedulePosition();
  }
  pick.onclick = () => setPicking(!picking);

  function capture(details) {
    const { sessionId, path, kind, displayPath } = surface;
    return { sessionId, path, kind, displayPath, source: 'file', ...details };
  }

  function readSelection() {
    if (!surface || surface.sessionId !== sessionState.get('selected') || picking || selectionBlocked()) return null;
    if (monaco) {
      const selection = monaco.readSelection();
      return selection ? capture(selection) : null;
    }
    const context = previewContext(surface);
    if (!context) return null;
    const { frame, root } = context;
    const selection = (frame ? root.ownerDocument : doc).getSelection();
    if (!selection?.rangeCount || selection.isCollapsed) return null;
    const range = selection.getRangeAt(0);
    const paged = root.matches('.filePdfPages');
    if (!range.intersectsNode(root)) return null;
    const from = range.startContainer.nodeType === 1 ? range.startContainer : range.startContainer.parentElement;
    const to = range.endContainer.nodeType === 1 ? range.endContainer : range.endContainer.parentElement;
    const textRoot = paged ? from?.closest('.filePdfTextLayer') : root;
    if (!textRoot || (paged && (!root.contains(textRoot) || !textRoot.contains(to)))) return null;
    const projection = projectReviewText(textRoot);
    const anchor = captureReviewRange(projection, range, { trim: context.mode !== 'source' });
    if (!anchor) return null;
    const ranges = reviewRanges(projection, { start: anchor.startOffset, end: anchor.endOffset });
    const rect = reviewRects(ranges).at(-1);
    if (!rect) return null;
    Object.assign(anchor, paged ? { surface: 'pdf', page: Number(textRoot.parentElement.dataset.pageNumber) }
      : { surface: context.mode, ...(context.mode === 'source'
        ? sourceLines(projection.text, anchor.startOffset, anchor.endOffset) : locateReviewSource(surface.raw, anchor.exact)) });
    return capture({ anchor, quote: anchor.exact, ranges, rect: translateRect(rect, frame), clearSelection: () => selection.removeAllRanges() });
  }

  function targetForPick(event, context) {
    const node = event.target;
    if (!node?.closest || node === context.root || !context.root.contains(node)) return null;
    const block = node.closest(context.frame ? HTML_PICK_BLOCK : MARKDOWN_PICK);
    const element = block || (context.frame ? node : null);
    return element && context.root.contains(element) ? element : null;
  }

  function pickMove(event) {
    const context = picking && pickContext();
    if (!context) return;
    hovered = targetForPick(event, context);
    schedulePosition();
  }

  function pickClick(event) {
    const context = picking && pickContext();
    if (!context) return;
    const element = targetForPick(event, context);
    if (!element) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    const selector = elementReviewSelector(element, context.root, view.CSS.escape);
    const quote = elementReviewQuote(element);
    setPicking(false);
    if (!selector || !quote) return;
    const projection = projectReviewText(context.root);
    const firstPart = projection.parts.find(({ node }) => element.contains(node) || (element.compareDocumentPosition(node) & 4));
    const anchor = { surface: 'preview', selector, startOffset: firstPart?.start ?? projection.text.length, ...locateReviewElementSource(surface.raw, element, context.root, quote, surface.kind) };
    openComment(capture({ anchor, quote, rect: translateRect(element.getBoundingClientRect(), context.frame) }));
  }

  function updateFrameStyle() {
    if (!frameDocument?.head) return;
    if (!frameStyle) {
      frameStyle = frameDocument.createElement('style');
      frameDocument.head.append(frameStyle);
    }
    const tokens = view.getComputedStyle(doc.documentElement);
    frameStyle.textContent = [
      ['codoxear-file-comment', '--comment-highlight'], ['codoxear-file-comment-active', '--comment-highlight-active'],
    ].map(([name, token]) => `::highlight(${name}) { background-color: ${tokens.getPropertyValue(token)}; }`).join('\n') +
      `\n::highlight(codoxear-comment-pending) { background-color: ${tokens.getPropertyValue('--comment-highlight')}; text-decoration: underline ${tokens.getPropertyValue('--accent')} 2px; }`;
  }

  function disconnectFrame() {
    if (frameDocument) {
      paintReviewHighlights(frameDocument.defaultView, 'codoxear-file-comment', []);
      paintReviewHighlights(frameDocument.defaultView, 'codoxear-file-comment-active', []);
    }
    frameAbort?.abort();
    frameStyle?.remove();
    frameAbort = frameDocument = frameStyle = null;
  }

  function frameLoaded() {
    disconnectFrame();
    const context = previewContext(surface);
    if (context?.frame) {
      frameDocument = context.root.ownerDocument;
      frameAbort = new view.AbortController();
      const listener = { capture: true, signal: frameAbort.signal };
      frameDocument.addEventListener('pointermove', pickMove, listener);
      frameDocument.addEventListener('click', pickClick, listener);
      frameDocument.addEventListener('pointerup', () => refreshSelection(), listener);
      frameDocument.addEventListener('selectionchange', () => refreshSelection(200), listener);
      frameDocument.addEventListener('keydown', handleReviewKey, listener);
      frameDocument.addEventListener('scroll', handleScroll, listener);
      frameDocument.addEventListener('load', schedulePosition, listener);
      updateFrameStyle();
    }
    updateControls();
    schedulePosition();
  }

  function resolveDomItem(item, projections) {
    const context = previewContext(surface);
    if (!context) return null;
    const { anchor, quote } = item;
    const { root, frame, mode } = context;
    if (anchor.selector) {
      if (mode !== 'preview') return null;
      let target;
      try { target = root.querySelector(anchor.selector); } catch { return null; }
      if (!target || elementReviewQuote(target) !== quote) return null;
      return { element: target, frame, rect: translateRect(target.getBoundingClientRect(), frame) };
    }
    const paged = root.matches('.filePdfPages');
    if (paged ? anchor.surface !== 'pdf' : anchor.surface !== mode) return null;
    const textRoot = paged ? root.querySelector(`.filePdfPage[data-page-number="${Number(anchor.page)}"] .filePdfTextLayer`) : root;
    if (!textRoot) return null;
    if (!projections.has(textRoot)) projections.set(textRoot, projectReviewText(textRoot));
    const projection = projections.get(textRoot);
    const ranges = reviewRanges(projection, resolveQuoteAnchor(projection.text, anchor));
    const rect = reviewRects(ranges)[0];
    return rect ? { ranges, frame, rect: translateRect(rect, frame) } : null;
  }

  function showPopover(item, button) {
    const id = popover?.dataset.reviewId;
    closePopover();
    if (id === item.id) return;
    const card = doc.createElement('div');
    card.dataset.reviewId = item.id;
    card.className = 'pcCard pcPop pcFilePop';
    const head = doc.createElement('div');
    head.className = 'pcCardHead';
    const num = doc.createElement('span');
    num.className = 'pcNum';
    num.textContent = String(item.order);
    const excerpt = doc.createElement('span');
    excerpt.className = 'pcQuote';
    excerpt.textContent = item.quote.trim().replace(/\s+/g, ' ');
    head.append(num, excerpt);
    const text = doc.createElement('div');
    text.className = 'pcCardText';
    text.textContent = item.comment;
    const footer = doc.createElement('div');
    footer.className = 'pcItemFoot';
    for (const [label, action] of [['Edit', () => editComment(item, card.getBoundingClientRect())], ['Delete', () => store.remove(item.id)]]) {
      const control = doc.createElement('button');
      control.className = 'pcLink';
      control.type = 'button';
      control.textContent = label;
      control.onclick = () => { action(); closePopover(); };
      footer.append(control);
    }
    card.append(head, text, footer);
    popover = card;
    doc.body.append(card);
    const rect = button.getBoundingClientRect();
    card.style.left = `${Math.max(12, Math.min(view.innerWidth - card.offsetWidth - 12, rect.right - card.offsetWidth))}px`;
    const below = rect.bottom + 6;
    card.style.top = `${below + card.offsetHeight <= view.innerHeight - 12
      ? below : Math.max(12, rect.top - card.offsetHeight - 6)}px`;
    footer.firstElementChild.focus({ preventScroll: true });
  }

  function writePosition() {
    frameRequest = 0;
    const items = itemsForSurface();
    const outer = viewer.getBoundingClientRect();
    const bounds = host.getBoundingClientRect();
    const context = previewContext(surface);
    const frameBounds = context?.frame?.getBoundingClientRect();
    Object.assign(layer.style, {
      left: `${bounds.left - outer.left - viewer.clientLeft}px`, top: `${bounds.top - outer.top - viewer.clientTop}px`,
      width: `${bounds.width}px`, height: `${bounds.height}px`,
    });
    const minTop = Math.max(bounds.top, frameBounds?.top ?? bounds.top);
    const maxBottom = Math.min(bounds.bottom, frameBounds?.bottom ?? bounds.bottom);
    const inBounds = rect => rect.bottom > minTop && rect.top < maxBottom && rect.width > 0 && rect.height > 0;
    const projections = new Map();
    const highlights = [];
    const activeRanges = [];
    const overlays = [];
    if (!monaco && context) {
      const placements = [];
      for (const item of items) {
        const target = resolveDomItem(item, projections);
        if (!target) continue;
        if (target.ranges) (activeId === item.id ? activeRanges : highlights).push(...target.ranges);
        if (!inBounds(target.rect)) continue;
        placements.push({ item, ...target });
      }
      placements.sort((a, b) => a.rect.top - b.rect.top);
      let nextY = 2;
      for (const { item, rect, element } of placements) {
        if (element) overlays.push(outline(rect, bounds, '', activeId === item.id));
        const y = Math.max(rect.top - bounds.top, nextY);
        if (y > bounds.height - 24) continue;
        nextY = y + 24;
        const marker = doc.createElement('button');
        marker.className = `pcMarker${activeId === item.id ? ' active' : ''}`;
        marker.type = 'button';
        marker.dataset.reviewId = item.id;
        marker.setAttribute('aria-label', `Comment ${item.order}`);
        marker.textContent = String(item.order);
        marker.style.top = `${y}px`;
        marker.onclick = () => showPopover(item, marker);
        overlays.push(marker);
      }
    }
    const frameView = frameDocument?.defaultView;
    for (const targetView of [view, frameView].filter(Boolean)) {
      const matching = targetView === (context?.frame ? frameView : view);
      paintReviewHighlights(targetView, 'codoxear-file-comment', matching ? highlights : []);
      paintReviewHighlights(targetView, 'codoxear-file-comment-active', matching ? activeRanges : []);
    }
    if (picking && hovered?.isConnected && context) {
      const rect = translateRect(hovered.getBoundingClientRect(), context.frame);
      if (inBounds(rect)) overlays.push(outline(rect, bounds, elementReviewSelector(hovered, context.root, view.CSS.escape), true));
    }
    layer.replaceChildren(...overlays);
  }

  function outline(rect, bounds, selector, active) {
    const node = doc.createElement('div');
    node.className = `pcElementOutline${active ? ' active' : ''}`;
    Object.assign(node.style, { left: `${rect.left - bounds.left}px`, top: `${rect.top - bounds.top}px`, width: `${rect.width}px`, height: `${rect.height}px` });
    if (selector) {
      const label = doc.createElement('span');
      label.className = 'pcElementTag';
      label.textContent = selector;
      node.append(label);
    }
    return node;
  }

  function schedulePosition() {
    if (!frameRequest) frameRequest = view.requestAnimationFrame(writePosition);
  }

  function handleScroll() {
    closePopover();
    schedulePosition();
  }

  function updateControls() {
    const n = itemsForSurface().length;
    count.hidden = !n;
    count.innerHTML = `${REVIEW_ICON}<span class="pcNum">${n}</span>`;
    count.title = `${n} comment${n === 1 ? '' : 's'} on this file`;
    count.setAttribute('aria-label', count.title);
    pick.hidden = !pickContext();
    if (pick.hidden && picking) setPicking(false);
  }

  function refreshComments() {
    updateControls();
    monaco?.update(itemsForSurface());
    closePopover();
    schedulePosition();
  }

  function surfaceChanged() {
    const candidate = currentSurface();
    const next = candidate?.sessionId === sessionState.get('selected') ? candidate : null;
    if (next === surface) {
      schedulePosition();
      return;
    }
    resetSelection();
    closeReview();
    monaco?.dispose();
    monaco = null;
    watchedFrame?.removeEventListener('load', frameLoaded);
    disconnectFrame();
    surface = next;
    setPicking(false);
    watchedFrame = surface?.frame || null;
    if (watchedFrame) {
      watchedFrame.addEventListener('load', frameLoaded);
      frameLoaded();
    }
    if (surface?.editor) {
      monaco = createMonacoReviewAdapter({
        editor: surface.editor, documentTarget: doc, refreshSelection, refreshComments,
        canSelect: canSelectEditor, edit: editComment, remove: store.remove,
      });
    }
    refreshComments();
  }

  async function waitForFrame(target) {
    if (!target.frame || previewContext(target)) return;
    await new Promise(resolve => {
      function done() {
        target.frame.removeEventListener('load', done);
        view.clearTimeout(timeout);
        resolve();
      }
      const timeout = view.setTimeout(done, 4000);
      target.frame.addEventListener('load', done, { once: true });
    });
  }

  async function jump(item) {
    const mode = item.anchor.surface === 'preview' ? 'preview' : 'file';
    const context = previewContext(surface);
    const compatible = surface?.path === item.path && (item.anchor.surface === 'pdf' || (monaco ? mode === 'file' : context?.mode === item.anchor.surface));
    if (!compatible && !(await openFile({ path: item.path, mode, awaitFile: true }))) return false;
    const target = surface;
    if (target?.path !== item.path || target.sessionId !== item.sessionId) return false;
    if (monaco) return monaco.jump(item);
    if (item.anchor.page) await target.ensurePdfPage(item.anchor.page);
    else await waitForFrame(target);
    if (surface !== target) return false;
    const hit = resolveDomItem(item, new Map());
    if (!hit) return false;
    const hitNode = hit.element || hit.ranges?.[0]?.startContainer?.parentElement;
    if (hit.frame) hit.frame.contentWindow.scrollBy(0, hit.rect.top - hit.frame.getBoundingClientRect().top - hit.frame.clientHeight / 2);
    else if (hit.rect && hitNode) host.scrollTop += hit.rect.top - host.getBoundingClientRect().top - host.clientHeight / 2;
    view.clearTimeout(activeTimer);
    activeId = item.id;
    schedulePosition();
    activeTimer = view.setTimeout(() => { activeId = null; schedulePosition(); }, 1600);
    return true;
  }

  addAppEvent(host, 'pointermove', pickMove, true);
  addAppEvent(host, 'click', pickClick, true);
  addAppEvent(host, 'pointerleave', () => { hovered = null; schedulePosition(); });
  addAppEvent(host, 'scroll', handleScroll, true);
  addAppEvent(host, 'load', schedulePosition, true);
  addAppEvent(doc, 'pointerdown', event => {
    if (!event.target.closest?.('.pcFilePop, .pcFileLayer .pcMarker')) closePopover();
  }, true);
  const resize = new view.ResizeObserver(schedulePosition);
  resize.observe(host);
  const unsubscribeStore = store.subscribe(refreshComments);
  const unsubscribeSession = sessionState.subscribe('selected', surfaceChanged);
  const unsubscribeFileSurface = subscribeFileReviewSurface(surfaceChanged);
  const unsubscribeTheme = subscribeTheme(() => view.requestAnimationFrame(updateFrameStyle));
  updateControls();

  return Object.freeze({ readSelection, jump, handleEscape() {
    if (picking) { setPicking(false); return true; }
    if (popover) { closePopover(); return true; }
    return false;
  }, dispose() {
    view.cancelAnimationFrame(frameRequest);
    view.clearTimeout(activeTimer);
    unsubscribeStore();
    unsubscribeSession();
    unsubscribeFileSurface();
    unsubscribeTheme();
    resize.disconnect();
    monaco?.dispose();
    watchedFrame?.removeEventListener('load', frameLoaded);
    disconnectFrame();
    paintReviewHighlights(view, 'codoxear-file-comment', []);
    paintReviewHighlights(view, 'codoxear-file-comment-active', []);
    closePopover();
    layer.remove();
    pick.remove();
    count.remove();
  } });
}

export { createFileReviewController };
