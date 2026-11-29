import { paintReviewHighlights, projectReviewText, resolveQuoteAnchor, reviewRanges, reviewRects } from "./app_review_anchor.js";

/**
 * Review comments: margin rendering for transcript
 *
 * Displays gutter cards (when space >= 150px) or numbered markers with popovers.
 * Cards hover-link to highlights; hidden when file viewer is open.
 */

function createReviewMarginController(options = {}) {
  if (!options || typeof options !== "object") throw new TypeError("margin controller options required");
  
  const chat = options.chat;
  const chatInner = options.chatInner;
  const jumpBtn = options.jumpBtn;
  const store = options.store;
  const sessionState = options.sessionState;
  const { isFileViewerOpen, requestAnimationFrame, documentTarget: document, windowTarget: view, addAppEvent, subscribeTranscriptCommit, subscribeFileReviewSurface } = options;
  
  if (!chat || !chatInner) throw new TypeError("chat/chatInner required");
  if (!store || typeof store.get !== "function") throw new TypeError("store required");
  if (!sessionState || typeof sessionState.get !== "function") throw new TypeError("sessionState required");

  let layer = null;
  let activeId = null;
  let activeTimer = null;
  let highlights = new Map();
  let popoverElement = null;
  let rafHandle = 0;

  function ensureLayer() {
    if (!layer) {
      layer = document.createElement("div");
      layer.id = "pcLayer";
      layer.className = "pcLayer";
      chat.appendChild(layer);
    }
    return layer;
  }

  function closePopover() {
    if (popoverElement) {
      popoverElement.remove();
      popoverElement = null;
      setActive(null);
    }
  }

  function openPopover(item, anchorElement) {
    const wasOpen = popoverElement?.dataset.id === item.id;
    closePopover();
    if (wasOpen) return;
    view.clearTimeout(activeTimer);
    setActive(item.id);
    
    const pop = document.createElement("div");
    pop.className = "pcCard pcPop";
    pop.dataset.id = item.id;
    
    const head = document.createElement("div");
    head.className = "pcCardHead";
    
    const num = document.createElement("span");
    num.className = "pcNum";
    num.textContent = String(item.order);
    head.appendChild(num);
    
    const quote = document.createElement("span");
    quote.className = "pcQuote";
    quote.textContent = String(item.quote).split(/\s+/).join(" ").trim();
    head.appendChild(quote);
    
    pop.appendChild(head);
    
    const text = document.createElement("div");
    text.className = "pcCardText";
    text.textContent = item.comment;
    pop.appendChild(text);
    
    document.body.appendChild(pop);
    popoverElement = pop;
    
    const rect = anchorElement.getBoundingClientRect();
    const width = pop.offsetWidth;
    const height = pop.offsetHeight;
    const left = Math.max(12, Math.min(view.innerWidth - width - 12, rect.right - width));
    const top = rect.bottom + 8 + height > view.innerHeight - 12
      ? Math.max(12, rect.top - 8 - height)
      : rect.bottom + 8;
    
    pop.style.left = left + "px";
    pop.style.top = top + "px";
  }

  function setActive(id) {
    activeId = id || null;
    paintReviewHighlights(view, "codoxear-comment", [...highlights].flatMap(([id, ranges]) => id === activeId ? [] : ranges));
    paintReviewHighlights(view, "codoxear-comment-active", highlights.get(activeId) || []);
    if (layer) {
      Array.from(layer.querySelectorAll(".pcCard, .pcMarker")).forEach((el) => {
        el.classList.toggle("active", el.dataset.id === activeId);
      });
    }
  }

  function cardElement(item, onDelete) {
    const card = document.createElement("div");
    card.className = "pcCard";
    card.dataset.id = item.id;
    if (item.id === activeId) card.classList.add("active");
    
    const head = document.createElement("div");
    head.className = "pcCardHead";
    
    const num = document.createElement("span");
    num.className = "pcNum";
    num.textContent = String(item.order);
    head.appendChild(num);
    
    const quote = document.createElement("span");
    quote.className = "pcQuote";
    quote.textContent = String(item.quote).split(/\s+/).join(" ").trim();
    head.appendChild(quote);
    
    const deleteBtn = document.createElement("button");
    deleteBtn.className = "pcX";
    deleteBtn.type = "button";
    deleteBtn.title = "Delete comment";
    deleteBtn.setAttribute("aria-label", "Delete comment");
    deleteBtn.innerHTML = `<svg class="pcIcon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6 6 18M6 6l12 12"/></svg>`;
    deleteBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      closePopover();
      onDelete(item.id);
    });
    head.appendChild(deleteBtn);
    
    card.appendChild(head);
    
    const text = document.createElement("div");
    text.className = "pcCardText";
    text.textContent = item.comment;
    card.appendChild(text);
    
    card.addEventListener("mouseenter", () => {
      setActive(item.id);
    });
    
    card.addEventListener("mouseleave", () => {
      setActive(null);
    });
    
    return card;
  }

  function render() {
    const sessionId = sessionState.get("selected");
    const items = !sessionId || isFileViewerOpen() ? [] : store.get(sessionId).filter(it => it.source === "transcript");
    highlights = new Map();
    if (!items.length) {
      if (layer) layer.style.display = "none";
      closePopover();
      paintReviewHighlights(view, "codoxear-comment", []);
      setActive(null);
      return;
    }
    
    ensureLayer();
    layer.style.display = "";
    
    // Compute gutter geometry
    const chatRect = chat.getBoundingClientRect();
    const bubbles = Array.from(chatInner.querySelectorAll(".msg-row.assistant .msg"));
    const maxBubbleRight = bubbles.reduce((right, bubble) => Math.max(right, bubble.getBoundingClientRect().right), chatRect.left);
    
    const gutterX = Math.round(maxBubbleRight + 44 - chatRect.left);
    const gutterW = Math.min(236, chat.clientWidth - 52 - gutterX);
    const mode = gutterW >= 150 ? "gutter" : "marker";
    
    const rows = new Map(Array.from(chatInner.querySelectorAll('.msg-row[data-role="assistant"][data-message-id]'), row => [row.dataset.messageId, row]));
    const projections = new Map();
    const placed = [];
    for (const item of items) {
      const ranges = [];
      let first = null;
      for (const passage of item.anchor.passages || [{ ...item.anchor, exact: item.quote }]) {
        const row = rows.get(passage.messageId);
        const body = row?.querySelector('.md');
        if (!body) continue;
        if (!projections.has(body)) projections.set(body, projectReviewText(body));
        const projection = projections.get(body);
        const matched = reviewRanges(projection, resolveQuoteAnchor(projection.text, passage));
        ranges.push(...matched);
        if (first) continue;
        const rect = reviewRects(matched).at(0);
        if (!rect) continue;
        const rowRect = row.getBoundingClientRect();
        first = { item, row, y: rect.top - chatRect.top + chat.scrollTop,
          rowTop: rowRect.top - chatRect.top + chat.scrollTop, rowBottom: rowRect.bottom - chatRect.top + chat.scrollTop };
      }
      if (first) placed.push(first);
      highlights.set(item.id, ranges);
    }
    setActive(activeId);

    placed.sort((a, b) => a.y - b.y);
    
    const sig = [mode, gutterX, gutterW, chatInner.offsetHeight, ...placed.map(p => `${p.item.id}:${p.item.order}:${p.item.comment}:${p.y}:${p.rowBottom}`)].join("|");
    if (layer.dataset.sig === sig) return;
    layer.dataset.sig = sig;
    
    closePopover();
    layer.textContent = "";
    
    if (mode === "gutter") {
      let prevBottom = -1e9;
      
      for (const { item, y, rowTop, rowBottom } of placed) {
        const card = cardElement(item, (id) => store.remove(id));
        card.style.left = gutterX + "px";
        card.style.width = gutterW + "px";
        layer.appendChild(card);
        
        let height = card.offsetHeight;
        let top = Math.max(Math.min(y, rowBottom - height), rowTop, prevBottom + 8);
        
        if (top + height > rowBottom) {
          card.classList.add("pcCompact");
          height = card.offsetHeight;
          top = Math.max(Math.min(y, rowBottom - height), rowTop, prevBottom + 8);
        }
        
        card.style.top = top + "px";
        prevBottom = top + height;
      }
    } else {
      // Reserve the jump control's lane even when it is hidden, so a
      // scroll that reveals it cannot cover a comment marker.
      const jumpStyle = view.getComputedStyle(jumpBtn);
      const jumpLane = (parseFloat(jumpStyle.right) || 0) + (parseFloat(jumpStyle.width) || 0) + 12;
      let prevY = -1e9;
      
      for (const { item, y, row } of placed) {
        const bubble = row.querySelector(".msg");
        const bubbleRect = bubble ? bubble.getBoundingClientRect() : row.getBoundingClientRect();
        
        const marker = document.createElement("button");
        marker.className = "pcMarker";
        marker.type = "button";
        marker.dataset.id = item.id;
        marker.setAttribute("aria-label", `Comment ${item.order}`);
        marker.textContent = String(item.order);
        if (item.id === activeId) marker.classList.add("active");
        
        marker.addEventListener("click", (e) => {
          e.stopPropagation();
          openPopover(item, marker);
        });
        
        const top = Math.max(y, prevY + 24);
        // Keep the marker's painted face out of the passage's text column.
        marker.style.top = Math.round(top) + "px";
        layer.appendChild(marker);
        marker.style.left = Math.round(Math.min(bubbleRect.right - chatRect.left - 6, chat.clientWidth - jumpLane - marker.offsetWidth)) + "px";
        
        prevY = top;
      }
    }
  }

  function scheduleRender() {
    if (rafHandle) return;
    rafHandle = requestAnimationFrame(() => {
      rafHandle = 0;
      render();
    });
  }

  function passageRect(row, passage) {
    const body = row?.querySelector('.md');
    if (!body) return null;
    const projection = projectReviewText(body);
    return reviewRects(reviewRanges(projection, resolveQuoteAnchor(projection.text, passage)))[0] || null;
  }

  function flash(id) {
    view.clearTimeout(activeTimer);
    setActive(id);
    activeTimer = view.setTimeout(() => setActive(null), 1800);
  }

  addAppEvent(document, 'pointerdown', (event) => {
    if (!event.target.closest?.('.pcPop, .pcMarker')) closePopover();
  }, true);
  addAppEvent(chat, 'scroll', closePopover, { passive: true });
  const observer = view.ResizeObserver ? new view.ResizeObserver(scheduleRender) : null;
  observer?.observe(chat);
  observer?.observe(chatInner);
  const unwatchStore = store.subscribe(scheduleRender);
  const unwatchSession = sessionState.subscribe('selected', scheduleRender);
  const unwatchTranscript = subscribeTranscriptCommit(scheduleRender);
  const unwatchViewer = subscribeFileReviewSurface(scheduleRender);
  scheduleRender();

  return Object.freeze({
    flash,
    passageRect,
    dispose() {
      view.cancelAnimationFrame(rafHandle);
      view.clearTimeout(activeTimer);
      observer?.disconnect();
      unwatchStore();
      unwatchSession();
      unwatchTranscript();
      unwatchViewer();
      closePopover();
      layer?.remove();
      highlights.clear();
      setActive(null);
    },
  });
}

export { createReviewMarginController };
