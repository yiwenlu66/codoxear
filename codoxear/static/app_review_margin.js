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
  const store = options.store;
  const sessionState = options.sessionState;
  const isFileViewerOpen = options.isFileViewerOpen || (() => false);
  const requestAnimationFrame = options.requestAnimationFrame || window.requestAnimationFrame.bind(window);
  
  if (!chat || !chatInner) throw new TypeError("chat/chatInner required");
  if (!store || typeof store.get !== "function") throw new TypeError("store required");
  if (!sessionState || typeof sessionState.get !== "function") throw new TypeError("sessionState required");

  let layer = null;
  let activeId = null;
  let hoverCardId = null;
  let hoverPassageId = null;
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
    }
  }

  function openPopover(item, anchorElement) {
    closePopover();
    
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
    const left = Math.max(12, Math.min(window.innerWidth - width - 12, rect.right - width));
    const top = rect.bottom + 8 + height > window.innerHeight - 12
      ? Math.max(12, rect.top - 8 - height)
      : rect.bottom + 8;
    
    pop.style.left = left + "px";
    pop.style.top = top + "px";
  }

  function setActive(id) {
    activeId = id || null;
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
      hoverCardId = item.id;
      setActive(item.id);
    });
    
    card.addEventListener("mouseleave", () => {
      hoverCardId = null;
      setActive(hoverPassageId || null);
    });
    
    return card;
  }

  function render() {
    const sessionId = sessionState.get("selected");
    if (!sessionId || isFileViewerOpen()) {
      if (layer) layer.style.display = "none";
      return;
    }
    
    const items = store.get(sessionId).filter(it => it.source === "transcript");
    if (!items.length) {
      if (layer) layer.style.display = "none";
      return;
    }
    
    ensureLayer();
    layer.style.display = "";
    
    // Compute gutter geometry
    const chatRect = chat.getBoundingClientRect();
    const bubbles = Array.from(chatInner.querySelectorAll(".msg-row.assistant .msg"));
    const maxBubbleRight = bubbles.length
      ? Math.max(...bubbles.map(b => b.getBoundingClientRect().right))
      : chatRect.left;
    
    const gutterX = Math.round(maxBubbleRight + 44 - chatRect.left);
    const gutterW = Math.min(236, chat.clientWidth - 52 - gutterX);
    const mode = gutterW >= 150 ? "gutter" : "marker";
    
    // Find anchored items
    const placed = [];
    for (const item of items) {
      const row = chatInner.querySelector(`.msg-row[data-message-id="${item.anchor.messageId}"]`);
      if (!row) continue;
      
      const mdBubble = row.querySelector(".md");
      if (!mdBubble) continue;
      
      // Re-resolve range from anchor
      const fullText = mdBubble.textContent || "";
      const start = item.anchor.startOffset || 0;
      const end = item.anchor.endOffset || start;
      
      if (start >= fullText.length) continue;
      
      const range = document.createRange();
      const walker = document.createTreeWalker(mdBubble, NodeFilter.SHOW_TEXT);
      let offset = 0;
      let node;
      let startSet = false;
      
      while ((node = walker.nextNode())) {
        const len = node.nodeValue.length;
        if (!startSet && start <= offset + len) {
          range.setStart(node, Math.min(start - offset, len));
          startSet = true;
        }
        if (startSet && end <= offset + len) {
          range.setEnd(node, Math.min(end - offset, len));
          break;
        }
        offset += len;
      }
      
      const rects = Array.from(range.getClientRects()).filter(r => r.width > 0 && r.height > 0);
      if (!rects.length) continue;
      
      const rowRect = row.getBoundingClientRect();
      placed.push({
        item,
        row,
        y: rects[0].top - chatRect.top + chat.scrollTop,
        rowTop: rowRect.top - chatRect.top + chat.scrollTop,
        rowBottom: rowRect.bottom - chatRect.top + chat.scrollTop,
      });
    }
    
    placed.sort((a, b) => a.y - b.y);
    
    const sig = [mode, gutterX, gutterW, chatInner.offsetHeight, ...placed.map(p => `${p.item.id}:${p.item.order}:${p.item.comment}`)].join("|");
    if (layer.dataset.sig === sig) return;
    layer.dataset.sig = sig;
    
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
        marker.style.left = Math.round(bubbleRect.right - chatRect.left - 16) + "px";
        marker.style.top = Math.round(top) + "px";
        layer.appendChild(marker);
        
        prevY = top;
      }
    }
  }

  function scheduleRender() {
    cancelAnimationFrame(rafHandle);
    rafHandle = requestAnimationFrame(render);
  }

  // Hover on highlighted passage activates its card
  chat.addEventListener("mousemove", (e) => {
    const sessionId = sessionState.get("selected");
    if (!sessionId || hoverCardId) return;
    
    // Check if pointer is over a highlighted range (would need CSS.highlights integration)
    // For now, simplified: no passage hover tracking
  });

  document.addEventListener("pointerdown", (e) => {
    if (popoverElement && !(e.target.closest && e.target.closest(".pcPop, .pcMarker"))) {
      closePopover();
    }
  }, true);

  return Object.freeze({
    render: scheduleRender,
    setActive,
    dispose: () => {
      cancelAnimationFrame(rafHandle);
      closePopover();
      if (layer) layer.remove();
    },
  });
}

export { createReviewMarginController };
