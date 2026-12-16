/* Desktop sidebar geometry. Keep the limits in sync with --sidebar-w in app.css. */
const DESKTOP_MIN_VIEWPORT = 881;
const DESKTOP_RESIZE_MEDIA = "(min-width: 881px) and (hover: hover) and (pointer: fine)";
const DEFAULT_WIDTH = 380;
const MIN_WIDTH = 300;
const MAX_WIDTH = 720;
const MAIN_MIN_WIDTH = 320;
const STORAGE_KEY = "codexweb.sidebarWidth";

function maxWidth(viewportWidth) {
  return Math.max(MIN_WIDTH, Math.min(MAX_WIDTH, Math.floor(viewportWidth - MAIN_MIN_WIDTH)));
}

function clampWidth(width, viewportWidth) {
  return Math.max(MIN_WIDTH, Math.min(maxWidth(viewportWidth), Math.round(width)));
}

function parseStoredWidth(raw) {
  if (typeof raw !== "string" || !/^\d+(?:\.\d+)?$/.test(raw.trim())) return null;
  const width = Math.round(Number(raw));
  return width >= MIN_WIDTH && width <= MAX_WIDTH ? width : null;
}

// undefined = unhandled key; null = reset to the CSS default.
function nextWidthForKey(key, width, viewportWidth, shiftKey) {
  const step = shiftKey ? 48 : 16;
  switch (key) {
    case "ArrowLeft": return clampWidth(width - step, viewportWidth);
    case "ArrowRight": return clampWidth(width + step, viewportWidth);
    case "Home": return MIN_WIDTH;
    case "End": return maxWidth(viewportWidth);
    case "Enter":
    case "0":
    case "Backspace": return null;
    default: return undefined;
  }
}

function createSidebarResizeController(options) {
  const { sidebarResizer, documentTarget, windowTarget, subscribeSidebarCollapsed,
    storageGetItem, storageSetItem, storageRemoveItem, onWidthChange } = options;
  const { documentElement: root, body } = documentTarget;
  let preference = parseStoredWidth(storageGetItem(STORAGE_KEY));
  let drag = null;
  let renderedWidth;
  const listeners = [];
  const mediaQuery = typeof windowTarget.matchMedia === "function"
    ? windowTarget.matchMedia(DESKTOP_RESIZE_MEDIA) : null;

  function isDesktop() {
    return mediaQuery ? Boolean(mediaQuery.matches) : windowTarget.innerWidth >= DESKTOP_MIN_VIEWPORT;
  }

  function canResize() {
    return isDesktop() && !body.classList.contains("sidebar-collapsed");
  }

  function effectiveWidth(width = preference) {
    return clampWidth(width ?? DEFAULT_WIDTH, windowTarget.innerWidth);
  }

  function applyWidth(notify = true) {
    // A viewport clamp constrains the layout, not the user's saved preference.
    const width = drag?.preview ?? preference;
    if (width === null) root.style.removeProperty("--sidebar-user-w");
    else root.style.setProperty("--sidebar-user-w", `${width}px`);
    const effective = effectiveWidth(width);
    sidebarResizer.setAttribute("aria-valuemax", String(maxWidth(windowTarget.innerWidth)));
    sidebarResizer.setAttribute("aria-valuenow", String(effective));
    const visibleWidth = canResize() ? effective : 0;
    if (notify && renderedWidth !== visibleWidth) onWidthChange();
    renderedWidth = visibleWidth;
  }

  function storeWidth(width) {
    preference = width;
    if (width === null) storageRemoveItem(STORAGE_KEY);
    else storageSetItem(STORAGE_KEY, String(width));
  }

  function endDrag(commit) {
    if (!drag) return;
    const { pointerId, preview } = drag;
    drag = null;
    body.classList.remove("sidebar-resizing");
    sidebarResizer.removeAttribute("data-dragging");
    try {
      if (sidebarResizer.hasPointerCapture?.(pointerId)) sidebarResizer.releasePointerCapture(pointerId);
    } catch (_) {}
    if (commit && preview !== null && effectiveWidth(preview) !== effectiveWidth()) {
      storeWidth(effectiveWidth(preview));
    }
  }

  function onMediaChange() {
    if (!isDesktop()) endDrag(false);
    applyWidth();
  }

  function on(target, type, listener, capture = false) {
    target.addEventListener(type, listener, capture);
    listeners.push(() => target.removeEventListener(type, listener, capture));
  }

  sidebarResizer.setAttribute("aria-valuemin", String(MIN_WIDTH));
  on(sidebarResizer, "pointerdown", (event) => {
    if (drag || !canResize() || !event.isPrimary || event.button !== 0 || event.pointerType === "touch") return;
    event.preventDefault();
    try { sidebarResizer.setPointerCapture?.(event.pointerId); } catch (_) {}
    drag = { pointerId: event.pointerId, startX: event.clientX, startWidth: effectiveWidth(), preview: null };
    body.classList.add("sidebar-resizing");
    sidebarResizer.setAttribute("data-dragging", "true");
  });
  on(windowTarget, "pointermove", (event) => {
    if (!drag || event.pointerId !== drag.pointerId) return;
    const width = clampWidth(drag.startWidth + event.clientX - drag.startX, windowTarget.innerWidth);
    if (width === (drag.preview ?? effectiveWidth())) return;
    drag.preview = width;
    applyWidth();
  });
  function finishPointer(event) {
    if (!drag || event.pointerId !== drag.pointerId) return;
    endDrag(event.type === "pointerup");
    applyWidth();
  }
  on(windowTarget, "pointerup", finishPointer);
  on(windowTarget, "pointercancel", finishPointer);
  on(sidebarResizer, "lostpointercapture", finishPointer);
  on(windowTarget, "blur", () => {
    if (!drag) return;
    endDrag(false);
    applyWidth();
  });
  on(windowTarget, "resize", () => {
    if (!isDesktop()) endDrag(false);
    applyWidth();
  });
  if (typeof mediaQuery?.addEventListener === "function") on(mediaQuery, "change", onMediaChange);
  on(documentTarget, "keydown", (event) => {
    if (event.key !== "Escape" || !drag) return;
    event.preventDefault();
    event.stopPropagation();
    endDrag(false);
    applyWidth();
  }, true);
  on(sidebarResizer, "keydown", (event) => {
    if (!canResize() || drag) return;
    const width = nextWidthForKey(event.key, effectiveWidth(), windowTarget.innerWidth, event.shiftKey);
    if (width === undefined) return;
    event.preventDefault();
    event.stopPropagation();
    if (width !== effectiveWidth()) storeWidth(width);
    applyWidth();
  });
  on(sidebarResizer, "dblclick", (event) => {
    if (!canResize()) return;
    event.preventDefault();
    endDrag(false);
    storeWidth(null);
    applyWidth();
  });
  const unsubscribeCollapsed = subscribeSidebarCollapsed((collapsed) => {
    if (collapsed) endDrag(false);
    applyWidth();
  });
  applyWidth(preference !== null && canResize());

  function dispose() {
    for (const remove of listeners.splice(0)) remove();
    unsubscribeCollapsed();
    endDrag(false);
    root.style.removeProperty("--sidebar-user-w");
  }
  return Object.freeze({ dispose });
}

export { maxWidth, clampWidth, parseStoredWidth, nextWidthForKey, createSidebarResizeController };
