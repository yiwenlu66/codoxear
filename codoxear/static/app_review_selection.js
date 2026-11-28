/**
 * Review comments: transcript selection UI
 *
 * Handles text selection within assistant message bubbles, displays the
 * "Comment" chip, and opens the comment box. Anchors are text offsets with
 * prefix/suffix context for re-resolution after transcript updates.
 */

function createTranscriptSelectionAdapter(options = {}) {
  if (!options || typeof options !== "object") throw new TypeError("selection adapter options required");
  
  const document = options.document || window.document;
  const store = options.store;
  const sessionState = options.sessionState;
  const isCoarse = options.isCoarse || (() => false);
  
  if (!store || typeof store.add !== "function") throw new TypeError("store required");
  if (!sessionState || typeof sessionState.get !== "function") throw new TypeError("sessionState required");

  let chipElement = null;
  let boxElement = null;
  let boxCleanup = null;
  let selectionTimer = 0;

  // Extract selection within assistant .md bubbles only
  function readSelection() {
    const sel = document.getSelection();
    if (!sel || sel.isCollapsed || !sel.rangeCount) return null;
    
    const range = sel.getRangeAt(0);
    const container = range.commonAncestorContainer;
    const element = container.nodeType === Node.ELEMENT_NODE ? container : container.parentElement;
    if (!element || !element.closest) return null;

    const msgRow = element.closest('.msg-row[data-role="assistant"]');
    if (!msgRow) return null;
    
    const mdBubble = msgRow.querySelector('.md');
    if (!mdBubble || !mdBubble.contains(range.commonAncestorContainer)) return null;

    const quote = sel.toString().trim();
    if (!quote) return null;

    // Compute text offsets within the .md bubble
    const walker = document.createTreeWalker(mdBubble, NodeFilter.SHOW_TEXT);
    let offset = 0;
    let startOffset = -1;
    let node;
    
    while ((node = walker.nextNode())) {
      if (node === range.startContainer || node.contains(range.startContainer)) {
        startOffset = offset + range.startOffset;
      }
      if (startOffset >= 0 && (node === range.endContainer || node.contains(range.endContainer))) {
        const endOffset = offset + range.endOffset;
        
        // Extract prefix/suffix for re-anchoring
        const fullText = mdBubble.textContent || "";
        const prefix = fullText.slice(Math.max(0, startOffset - 32), startOffset);
        const suffix = fullText.slice(endOffset, Math.min(fullText.length, endOffset + 32));
        
        const rects = Array.from(range.getClientRects()).filter(r => r.width > 0 && r.height > 0);
        if (!rects.length) return null;
        
        return {
          quote,
          messageId: msgRow.dataset.messageId || "",
          historyCursor: msgRow.dataset.historyCursor || "",
          startOffset,
          endOffset,
          prefix,
          suffix,
          lastRect: rects[rects.length - 1],
          range: range.cloneRange(),
        };
      }
      offset += node.nodeValue.length;
    }
    
    return null;
  }

  function hideChip() {
    if (chipElement) {
      chipElement.remove();
      chipElement = null;
    }
  }

  function showChip(selection) {
    hideChip();
    
    const chip = document.createElement("button");
    chip.className = "pcChip";
    chip.type = "button";
    chip.innerHTML = `<svg class="pcIcon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12a8 8 0 0 1-11.6 7.1L3 21l1.9-5.4A8 8 0 1 1 21 12z"/></svg><span>Comment</span>`;
    
    chip.addEventListener("click", () => {
      hideChip();
      openBox(selection);
    });
    
    document.body.appendChild(chip);
    chipElement = chip;
    
    const rect = selection.lastRect;
    const width = chip.offsetWidth;
    const left = Math.max(8, Math.min(window.innerWidth - width - 8, rect.right - width / 2));
    const top = Math.min(rect.bottom + 6, window.innerHeight - 40);
    
    chip.style.left = left + "px";
    chip.style.top = top + "px";
  }

  function closeBox() {
    if (boxElement) {
      boxElement.remove();
      boxElement = null;
    }
    if (boxCleanup) {
      boxCleanup();
      boxCleanup = null;
    }
  }

  function openBox(selection) {
    closeBox();
    
    const isSheet = isCoarse() || window.innerWidth <= 600;
    const box = document.createElement("div");
    box.className = "pcBox" + (isSheet ? " pcSheet" : "");
    box.setAttribute("role", "dialog");
    box.setAttribute("aria-label", "Add comment");
    
    if (isSheet) {
      const grab = document.createElement("div");
      grab.className = "pcGrab";
      grab.setAttribute("aria-hidden", "true");
      box.appendChild(grab);
    }
    
    const quoteDiv = document.createElement("div");
    quoteDiv.className = "pcQuote3";
    quoteDiv.textContent = selection.quote;
    box.appendChild(quoteDiv);
    
    const textarea = document.createElement("textarea");
    textarea.className = "pcInput";
    textarea.rows = "3";
    textarea.placeholder = "Comment or question";
    textarea.setAttribute("aria-label", "Comment");
    box.appendChild(textarea);
    
    const foot = document.createElement("div");
    foot.className = "pcBoxFoot";
    
    const hint = document.createElement("span");
    hint.className = "pcHint";
    hint.textContent = "⌘↵ save · Esc cancel";
    foot.appendChild(hint);
    
    const spacer = document.createElement("span");
    spacer.className = "pcSpacer";
    foot.appendChild(spacer);
    
    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.textContent = "Cancel";
    cancelBtn.addEventListener("click", closeBox);
    foot.appendChild(cancelBtn);
    
    const saveBtn = document.createElement("button");
    saveBtn.className = "primary";
    saveBtn.type = "button";
    saveBtn.textContent = "Save draft";
    foot.appendChild(saveBtn);
    
    box.appendChild(foot);
    document.body.appendChild(box);
    boxElement = box;
    
    if (!isSheet) {
      const width = Math.min(360, window.innerWidth - 24);
      box.style.width = width + "px";
      const height = box.offsetHeight;
      const rect = selection.lastRect;
      const left = Math.max(12, Math.min(window.innerWidth - width - 12, rect.left));
      const top = rect.bottom + 8 + height > window.innerHeight - 12
        ? Math.max(12, rect.top - 8 - height)
        : rect.bottom + 8;
      box.style.left = left + "px";
      box.style.top = top + "px";
    }
    
    const save = () => {
      const comment = textarea.value.trim();
      if (!comment) {
        textarea.focus();
        return;
      }
      
      const sessionId = sessionState.get("selected");
      if (!sessionId) {
        closeBox();
        return;
      }
      
      store.add({
        sessionId,
        source: "transcript",
        kind: "message",
        anchor: {
          messageId: selection.messageId,
          historyCursor: selection.historyCursor,
          startOffset: selection.startOffset,
          endOffset: selection.endOffset,
          prefix: selection.prefix,
          suffix: selection.suffix,
        },
        quote: selection.quote,
        comment,
      });
      
      closeBox();
      document.getSelection().removeAllRanges();
    };
    
    saveBtn.addEventListener("click", save);
    
    textarea.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        save();
      } else if (e.key === "Escape") {
        e.preventDefault();
        closeBox();
      }
    });
    
    textarea.focus({ preventScroll: true });
  }

  function evalSelection() {
    const selection = readSelection();
    if (!selection) {
      hideChip();
      return;
    }
    showChip(selection);
  }

  function bindEvents() {
    // Desktop: mouseup outside Monaco
    document.addEventListener("mouseup", (e) => {
      if (e.target.closest && e.target.closest(".pcBox, .pcChip, .monaco-editor")) return;
      setTimeout(() => evalSelection(), 0);
    }, true);
    
    // Hide chip on mousedown outside it
    document.addEventListener("mousedown", (e) => {
      if (!(e.target.closest && e.target.closest(".pcChip"))) hideChip();
    }, true);
    
    // Touch: selectionchange with debounce
    document.addEventListener("selectionchange", () => {
      if (!isCoarse()) return;
      clearTimeout(selectionTimer);
      selectionTimer = setTimeout(() => evalSelection(), 350);
    });
    
    // Hide on scroll
    window.addEventListener("scroll", hideChip, true);
    
    // Global Esc/Enter handlers for the box
    window.addEventListener("keydown", (e) => {
      if (!boxElement) return;
      if (e.key === "Escape" && boxElement.contains(e.target)) {
        e.preventDefault();
        e.stopImmediatePropagation();
        closeBox();
      }
    }, true);
  }

  bindEvents();

  return Object.freeze({
    dispose: () => {
      hideChip();
      closeBox();
    },
  });
}

export { createTranscriptSelectionAdapter };
