import * as CodoxearImageZoom from "./app_image_zoom.js";

/**
 * Image viewer: one full-viewport, input-adaptive surface for inspecting an
 * image at its own pixels.
 *
 * Ownership. This module owns the viewer end to end: its element, what it
 * renders, its pointer/keyboard interaction, the history entry that lets the
 * back gesture close it, and the affordance on the thumbnails that open it
 * (focusable, announced as a button). The arithmetic lives in
 * `app_image_zoom.js`; this controller measures the DOM and applies the result.
 * The composition supplies gallery roots, the shared modal policy (an open
 * viewer isolates the app like any other modal), and the file-viewer/download
 * seams.
 *
 * Galleries. A gallery is the set of images rendered under one root, in DOM
 * order: the selected session's transcript, or the file viewer (its image
 * surface or the images of its markdown preview). An image wrapped in a link
 * keeps the link's behavior and is not part of any gallery.
 *
 * Geometry. Fit and pan limits are computed against the stage area the chrome
 * leaves free, re-measured from the rendered chrome boxes, so the same code
 * serves the desktop zoom pill and the phone bottom bar. With the chrome
 * hidden (immersive) the whole stage is the area.
 *
 * History. Opening pushes one entry; closing through the UI pops exactly that
 * entry, and a pop that arrives while open closes the viewer. Nothing here
 * navigates.
 */

const CHROME_GAP_PX = 12;
const KEY_PAN_STEP_PX = 80;
const DOUBLE_TAP_MS = 300;
const DOUBLE_TAP_RADIUS_PX = 40;
const READOUT_MS = 1100;
const NOTICE_MS = 2600;
const OPEN_MORPH_MS = 200;
const CLOSE_MORPH_MS = 170;

function requireFunction(value, name) {
  if (typeof value !== "function") throw new TypeError(`image viewer dependency missing: ${name}`);
  return value;
}

function requireNode(value, name) {
  if (!value || typeof value.addEventListener !== "function" || typeof value.querySelectorAll !== "function") {
    throw new TypeError(`image viewer dependency missing: ${name}`);
  }
  return value;
}

function baseName(path) {
  const clean = String(path || "").split(/[?#]/)[0].replace(/[/\\]+$/, "");
  return clean.split(/[/\\]/).pop() || "";
}

/** A reference the app cannot read as a local file (and must not download cross-origin). */
function isRemoteReference(reference) {
  return /^(?:[a-z][a-z0-9+.-]*:|\/\/)/i.test(String(reference || "").trim());
}

function createImageViewerController(options = {}) {
  if (!options || typeof options !== "object") throw new TypeError("image viewer dependency missing: options");
  const documentTarget = options.documentTarget;
  if (!documentTarget || typeof documentTarget.createElement !== "function") throw new TypeError("image viewer dependency missing: documentTarget");
  const windowTarget = options.windowTarget;
  if (!windowTarget || typeof windowTarget.setTimeout !== "function") throw new TypeError("image viewer dependency missing: windowTarget");
  const root = options.root;
  if (!root || typeof root.appendChild !== "function") throw new TypeError("image viewer dependency missing: root");
  const el = requireFunction(options.el, "el");
  const iconSvg = requireFunction(options.iconSvg, "iconSvg");
  const addAppEvent = requireFunction(options.addAppEvent, "addAppEvent");
  const transcript = requireNode(options.transcript, "transcript");
  const fileViewer = requireNode(options.fileViewer, "fileViewer");
  const sessionState = options.sessionState;
  if (!sessionState || typeof sessionState.subscribe !== "function") throw new TypeError("image viewer dependency missing: sessionState");
  const prepareModalOpen = requireFunction(options.prepareModalOpen, "prepareModalOpen");
  const afterModalVisibilityChanged = requireFunction(options.afterModalVisibilityChanged, "afterModalVisibilityChanged");
  const prefersReducedMotion = requireFunction(options.prefersReducedMotion, "prefersReducedMotion");
  const enterHintMode = requireFunction(options.enterHintMode, "enterHintMode");
  const exitHintMode = requireFunction(options.exitHintMode, "exitHintMode");
  const hintModeActive = requireFunction(options.hintModeActive, "hintModeActive");
  const handleHintKeydown = requireFunction(options.handleHintKeydown, "handleHintKeydown");
  const openFile = requireFunction(options.openFile, "openFile");
  const downloadImage = requireFunction(options.downloadImage, "downloadImage");

  // The transcript gallery can name its images' files (a reference relative to
  // the session), so it alone offers "Open file". A file-viewer image is
  // already open in the file viewer.
  const sources = [
    { root: transcript, selector: ".md img", canOpenFile: true },
    { root: fileViewer, selector: ".fileImage, .md img", canOpenFile: false },
  ];

  // --- element ----------------------------------------------------------
  function iconButton(className, icon, label) {
    return el("button", { type: "button", class: className, "aria-label": label, title: label, html: iconSvg(icon) });
  }

  const backdrop = el("div", { class: "imageViewerBackdrop" });
  const image = el("img", { class: "imageViewerImage", alt: "", draggable: "false" });
  const status = el("div", { class: "imageViewerStatus", role: "status" });
  const nameLabel = el("span", { class: "imageViewerName" });
  const countLabel = el("span", { class: "imageViewerCount" });
  const closeButton = iconButton("icon-btn imageViewerClose", "x", "Close image viewer");
  const openFileButton = el("button", { type: "button", class: "imageViewerAction", title: "Open in file viewer", html: `${iconSvg("file")}<span>Open file</span>` });
  const downloadButton = el("button", { type: "button", class: "imageViewerAction", title: "Download image", html: `${iconSvg("download")}<span>Download</span>` });
  const actions = el("div", { class: "imageViewerActions" }, [openFileButton, downloadButton]);
  const topBar = el("div", { class: "imageViewerTop" }, [nameLabel, countLabel, actions, closeButton]);
  const previousButton = iconButton("icon-btn", "chevronLeft", "Previous image");
  const nextButton = iconButton("icon-btn", "chevronRight", "Next image");
  const previousNav = el("div", { class: "imageViewerNav imageViewerPrevious" }, [previousButton]);
  const nextNav = el("div", { class: "imageViewerNav imageViewerNext" }, [nextButton]);
  const zoomOutButton = iconButton("icon-btn", "minus", "Zoom out");
  const percentButton = el("button", { type: "button", class: "imageViewerPercent", title: "Toggle fit and actual size" });
  const zoomInButton = iconButton("icon-btn", "plus", "Zoom in");
  const fitButton = el("button", { type: "button", class: "imageViewerStop", text: "Fit", title: "Fit to window", "aria-pressed": "false" });
  const actualButton = el("button", { type: "button", class: "imageViewerStop", text: "1:1", title: "Actual size", "aria-label": "Actual size", "aria-pressed": "false" });
  const zoomBar = el("div", { class: "imageViewerZoom", role: "group", "aria-label": "Zoom" }, [
    zoomOutButton,
    percentButton,
    zoomInButton,
    el("span", { class: "imageViewerDivider", "aria-hidden": "true" }),
    fitButton,
    actualButton,
  ]);
  const readout = el("div", { class: "imageViewerReadout", "aria-hidden": "true" });
  const stage = el("div", {
    class: "imageViewer",
    id: "imageViewer",
    role: "dialog",
    "aria-modal": "true",
    "aria-label": "Image viewer",
    tabindex: "-1",
  }, [backdrop, image, status, topBar, previousNav, nextNav, zoomBar, readout]);
  stage.style.display = "none";
  root.appendChild(stage);
  const chromeNodes = [topBar, previousNav, nextNav, zoomBar];
  const controls = [openFileButton, downloadButton, closeButton, previousButton, nextButton, zoomOutButton, percentButton, zoomInButton, fitButton, actualButton];

  // --- state ------------------------------------------------------------
  let open = false;
  let source = sources[0];
  let entries = [];
  let index = 0;
  let opener = null;
  let natural = null;
  let view = { scale: 1, x: 0, y: 0 };
  let fit = 1;
  let chromeVisible = true;
  let drag = { x: 0, y: 0 };
  let loadToken = 0;
  let ownsHistoryEntry = false;
  let selfPops = 0;
  const pointers = new Map();
  let gesture = null;
  let pinch = null;
  let lastTap = null;
  let lastPointerType = "mouse";
  let tapTimer = 0;
  let readoutTimer = 0;
  let ghost = null;
  let ghostTimer = 0;
  let stampScheduled = false;

  function now() {
    const clock = windowTarget.performance;
    return clock && typeof clock.now === "function" ? clock.now() : Date.now();
  }

  // --- galleries ----------------------------------------------------------
  function isGalleryImage(node, from) {
    if (!node || typeof node.matches !== "function" || !node.matches(from.selector)) return false;
    if (typeof node.closest === "function" && node.closest("a")) return false;
    // The file viewer keeps its image surface in the DOM while showing other
    // kinds; only a rendered node is something the reader can open.
    return typeof node.getClientRects !== "function" || node.getClientRects().length > 0;
  }

  function galleryImages(from) {
    return Array.from(from.root.querySelectorAll(from.selector)).filter((node) => isGalleryImage(node, from));
  }

  function imageUrl(node) {
    return String(node.currentSrc || node.src || (node.dataset && node.dataset.codoxearImageSrc) || "");
  }

  /**
   * A gallery entry. A markdown image carries the reference it was written
   * with (`data-codoxear-image-original-src`); the file viewer's image surface
   * has none and names its file in `alt`.
   */
  function describe(node) {
    const url = imageUrl(node);
    const reference = String((node.dataset && node.dataset.codoxearImageOriginalSrc) || "").trim();
    const alt = String(node.getAttribute("alt") || "").trim();
    const path = reference || (isFileSurface(node) ? alt : "");
    return {
      node,
      url,
      path,
      name: baseName(path) || alt || "image",
      remote: isRemoteReference(reference),
    };
  }

  function isFileSurface(node) {
    return Boolean(node.classList && node.classList.contains("fileImage"));
  }

  /**
   * The thumbnails are the viewer's entry points, so the viewer writes their
   * affordance: focusable, announced as a button, named after the file.
   */
  function stampThumbnails() {
    stampScheduled = false;
    for (const from of sources) {
      for (const node of Array.from(from.root.querySelectorAll(from.selector))) {
        if (typeof node.closest === "function" && node.closest("a")) continue;
        const label = `View image ${describe(node).name}`;
        if (node.getAttribute("role") !== "button") node.setAttribute("role", "button");
        if (node.getAttribute("tabindex") !== "0") node.setAttribute("tabindex", "0");
        if (node.getAttribute("aria-label") !== label) node.setAttribute("aria-label", label);
      }
    }
  }

  function scheduleStamp() {
    if (stampScheduled) return;
    stampScheduled = true;
    windowTarget.setTimeout(stampThumbnails, 0);
  }

  // --- geometry -----------------------------------------------------------
  function stageBox() {
    return stage.getBoundingClientRect();
  }

  function renderedBox(node) {
    if (node.hidden) return null;
    const box = node.getBoundingClientRect();
    return box.width > 0 && box.height > 0 ? box : null;
  }

  /**
   * What the chrome takes from each side of the stage, read from the rendered
   * boxes. The action buttons count toward the bottom only when they are
   * docked there (coarse pointers); inline in the top bar they are already
   * inside the top inset.
   */
  function chromeInsets(box) {
    const insets = { top: 0, right: 0, bottom: 0, left: 0 };
    if (!chromeVisible) return insets;
    const top = renderedBox(topBar);
    if (top) insets.top = top.bottom - box.top + CHROME_GAP_PX;
    for (const node of [zoomBar, actions]) {
      const bar = renderedBox(node);
      if (!bar || (top && bar.top < top.bottom)) continue;
      insets.bottom = Math.max(insets.bottom, box.bottom - bar.top + CHROME_GAP_PX);
    }
    const previous = renderedBox(previousNav);
    if (previous) insets.left = previous.right - box.left + CHROME_GAP_PX;
    const next = renderedBox(nextNav);
    if (next) insets.right = box.right - next.left + CHROME_GAP_PX;
    return insets;
  }

  function contentArea() {
    const box = stageBox();
    return CodoxearImageZoom.contentArea({ width: box.width, height: box.height }, chromeInsets(box));
  }

  function stagePoint(event) {
    const box = stageBox();
    return { x: event.clientX - box.left, y: event.clientY - box.top };
  }

  function imageRect(target = view) {
    const box = stageBox();
    return {
      left: box.left + target.x,
      top: box.top + target.y,
      width: natural.width * target.scale,
      height: natural.height * target.scale,
    };
  }

  // --- render -------------------------------------------------------------
  function render() {
    const entry = entries[index] || null;
    const many = entries.length > 1;
    nameLabel.textContent = entry ? entry.name : "";
    nameLabel.title = entry ? entry.path || entry.name : "";
    countLabel.textContent = many ? `${index + 1} / ${entries.length}` : "";
    countLabel.hidden = !many;
    previousNav.hidden = !many;
    nextNav.hidden = !many;
    openFileButton.hidden = !(entry && source.canOpenFile && !entry.remote);
    downloadButton.hidden = !(entry && !entry.remote);
    actions.hidden = openFileButton.hidden && downloadButton.hidden;
    stage.dataset.chrome = chromeVisible ? "visible" : "immersive";
    // A drag-down dismiss fades the stage toward the transcript underneath;
    // the chrome fades with it, the image stays opaque under the finger.
    const fade = String(1 - CodoxearImageZoom.dismissProgress(drag.y, stageBox().height));
    backdrop.style.opacity = fade;
    stage.style.setProperty("--image-viewer-chrome-opacity", fade);
    if (!natural) return;
    const label = CodoxearImageZoom.percentLabel(view.scale);
    image.style.width = `${natural.width}px`;
    image.style.height = `${natural.height}px`;
    image.style.transform = `translate(${view.x + drag.x}px, ${view.y + drag.y}px) scale(${view.scale})`;
    image.style.imageRendering = CodoxearImageZoom.imageRendering(view.scale);
    percentButton.textContent = label;
    percentButton.setAttribute("aria-label", `Zoom ${label}. Toggle fit and actual size`);
    readout.textContent = label;
    fitButton.setAttribute("aria-pressed", String(CodoxearImageZoom.isAtFit(view.scale, fit)));
    actualButton.setAttribute("aria-pressed", String(Math.abs(view.scale - 1) <= CodoxearImageZoom.FIT_EPSILON));
    stage.dataset.zoomed = String(!CodoxearImageZoom.isAtFit(view.scale, fit));
  }

  function setStatus(state, text = "") {
    stage.dataset.status = state;
    status.textContent = text;
  }

  function flashReadout(text, durationMs = READOUT_MS) {
    if (text) readout.textContent = text;
    readout.dataset.visible = "true";
    windowTarget.clearTimeout(readoutTimer);
    readoutTimer = windowTarget.setTimeout(() => {
      readout.dataset.visible = "false";
    }, durationMs);
  }

  /** A message from an action the viewer started (a failed download), shown on the viewer itself. */
  function notify(message) {
    if (open && message) flashReadout(String(message), NOTICE_MS);
  }

  // --- zoom ---------------------------------------------------------------
  function atFit() {
    return CodoxearImageZoom.isAtFit(view.scale, fit);
  }

  function zoomTo(scale, anchor = null, { announce = false } = {}) {
    if (!natural) return;
    const area = contentArea();
    view = CodoxearImageZoom.zoomAbout(view, scale, anchor || CodoxearImageZoom.areaCenter(area), natural, area, fit);
    render();
    if (announce) flashReadout("");
  }

  function panBy(dx, dy) {
    if (!natural) return;
    view = CodoxearImageZoom.panBy(view, dx, dy, natural, contentArea());
    render();
  }

  /** Re-measure after the area changed (resize, chrome toggle): Fit stays Fit, a zoom keeps its scale. */
  function relayout() {
    if (!open || !natural) return;
    const area = contentArea();
    const wasAtFit = atFit();
    fit = CodoxearImageZoom.fitScale(natural, area);
    view = wasAtFit
      ? CodoxearImageZoom.fitView(natural, area)
      : CodoxearImageZoom.constrain({ scale: CodoxearImageZoom.clampScale(view.scale, fit), x: view.x, y: view.y }, natural, area);
    render();
  }

  function setChromeVisible(visible) {
    if (chromeVisible === visible) return;
    chromeVisible = visible;
    stage.dataset.chrome = visible ? "visible" : "immersive";
    relayout();
  }

  // --- morph --------------------------------------------------------------
  function transformCss(rect) {
    const box = stageBox();
    const t = CodoxearImageZoom.rectTransform({ left: rect.left - box.left, top: rect.top - box.top, width: rect.width, height: rect.height }, natural);
    return `translate(${t.x}px, ${t.y}px) scale(${t.scaleX}, ${t.scaleY})`;
  }

  function rectOnScreen(rect) {
    const box = stageBox();
    return rect && rect.width > 0 && rect.height > 0 && rect.bottom > box.top && rect.top < box.bottom && rect.right > box.left && rect.left < box.right;
  }

  function canAnimate(node) {
    return typeof node.animate === "function" && !prefersReducedMotion();
  }

  /** Grow out of the thumbnail the reader clicked. */
  function morphOpen(fromRect) {
    if (!natural || !canAnimate(image) || !rectOnScreen(fromRect)) return;
    image.animate([{ transform: transformCss(fromRect) }, { transform: image.style.transform }], { duration: OPEN_MORPH_MS, easing: "ease-out" });
  }

  function removeGhost() {
    windowTarget.clearTimeout(ghostTimer);
    if (ghost && typeof ghost.remove === "function") ghost.remove();
    ghost = null;
  }

  /**
   * Shrink back into the thumbnail. The stage itself is already gone — its
   * open state must end synchronously so focus and modal isolation are exact —
   * so the motion plays on a decoration that owns nothing.
   */
  function morphClose(fromRect, toRect, url) {
    removeGhost();
    if (!natural || !rectOnScreen(toRect)) return;
    const node = el("img", { class: "imageViewerGhost", alt: "", "aria-hidden": "true", draggable: "false" });
    if (!canAnimate(node)) return;
    node.src = url;
    node.style.width = `${natural.width}px`;
    node.style.height = `${natural.height}px`;
    const from = CodoxearImageZoom.rectTransform(fromRect, natural);
    const to = CodoxearImageZoom.rectTransform(toRect, natural);
    node.style.transform = `translate(${from.x}px, ${from.y}px) scale(${from.scaleX}, ${from.scaleY})`;
    root.appendChild(node);
    ghost = node;
    node.animate(
      [
        { transform: node.style.transform, opacity: 1 },
        { transform: `translate(${to.x}px, ${to.y}px) scale(${to.scaleX}, ${to.scaleY})`, opacity: 0.6 },
      ],
      { duration: CLOSE_MORPH_MS, easing: "ease-in", fill: "forwards" },
    );
    ghostTimer = windowTarget.setTimeout(removeGhost, CLOSE_MORPH_MS);
  }

  // --- image --------------------------------------------------------------
  function present(size, morphFrom = null) {
    natural = size;
    const area = contentArea();
    fit = CodoxearImageZoom.fitScale(natural, area);
    view = CodoxearImageZoom.fitView(natural, area);
    drag = { x: 0, y: 0 };
    setStatus("ready");
    render();
    if (morphFrom) morphOpen(morphFrom);
  }

  /**
   * Show `entries[index]`. A thumbnail that is already decoded lends its
   * dimensions so the image is laid out (and can morph) at once; one still
   * loading opens on the status line and is laid out when its bytes arrive.
   */
  function show({ morph = false } = {}) {
    const entry = entries[index];
    const token = ++loadToken;
    const thumbnail = entry.node;
    const morphFrom = morph && typeof thumbnail.getBoundingClientRect === "function" ? thumbnail.getBoundingClientRect() : null;
    natural = null;
    drag = { x: 0, y: 0 };
    image.style.transform = "";
    image.alt = String(thumbnail.getAttribute("alt") || entry.name);
    setStatus("loading", "Loading image…");
    render();
    image.onload = () => {
      if (token !== loadToken) return;
      const size = { width: image.naturalWidth, height: image.naturalHeight };
      if (!(size.width > 0 && size.height > 0)) {
        setStatus("error", "Unable to load image");
        return;
      }
      if (!natural || natural.width !== size.width || natural.height !== size.height) present(size);
    };
    image.onerror = () => {
      if (token !== loadToken) return;
      natural = null;
      setStatus("error", "Unable to load image");
    };
    if (!entry.url) {
      setStatus("error", "Unable to load image");
      return;
    }
    image.src = entry.url;
    if (thumbnail.complete && thumbnail.naturalWidth > 0 && thumbnail.naturalHeight > 0) {
      present({ width: thumbnail.naturalWidth, height: thumbnail.naturalHeight }, morphFrom);
    }
  }

  // --- open / close ---------------------------------------------------------
  function resetGestures() {
    pointers.clear();
    gesture = null;
    pinch = null;
    lastTap = null;
    windowTarget.clearTimeout(tapTimer);
  }

  function openAt(from, node) {
    const nodes = galleryImages(from);
    const at = nodes.indexOf(node);
    if (at < 0) return false;
    if (!open) {
      prepareModalOpen();
      open = true;
      opener = node;
      chromeVisible = true;
      resetGestures();
      removeGhost();
      stage.style.display = "block";
      afterModalVisibilityChanged();
      try {
        windowTarget.history.pushState({ codoxearImageViewer: true }, "");
        ownsHistoryEntry = true;
      } catch (_error) {
        ownsHistoryEntry = false;
      }
      stage.focus({ preventScroll: true });
    }
    source = from;
    entries = nodes.map(describe);
    index = at;
    show({ morph: true });
    return true;
  }

  /**
   * `reason`: "ui" (default) pops the history entry this open pushed;
   * "history" means the browser already popped it; "detach" leaves history
   * alone because the entry may no longer be ours to pop (a session switch
   * rewrites the current entry's hash).
   */
  function close(reason = "ui") {
    if (!open) return false;
    const entry = entries[index] || null;
    const fromRect = natural ? imageRect({ scale: view.scale, x: view.x + drag.x, y: view.y + drag.y }) : null;
    const toRect = entry && entry.node.isConnected && typeof entry.node.getBoundingClientRect === "function" ? entry.node.getBoundingClientRect() : null;
    const focusTarget = opener;
    open = false;
    opener = null;
    loadToken += 1;
    resetGestures();
    windowTarget.clearTimeout(readoutTimer);
    readout.dataset.visible = "false";
    if (hintModeActive()) exitHintMode();
    stage.style.display = "none";
    afterModalVisibilityChanged();
    // Focus goes back to the image that opened the viewer. The app is no
    // longer inert at this point, so the focus call lands.
    if (focusTarget && focusTarget.isConnected && typeof focusTarget.focus === "function") {
      try {
        focusTarget.focus({ preventScroll: true });
      } catch (_error) {
        // A node that cannot take focus leaves focus where the browser put it.
      }
    }
    if (reason === "ui" && fromRect && toRect) morphClose(fromRect, toRect, entry.url);
    image.onload = null;
    image.onerror = null;
    image.removeAttribute("src");
    image.style.transform = "";
    natural = null;
    entries = [];
    index = 0;
    drag = { x: 0, y: 0 };
    backdrop.style.opacity = "";
    stage.style.removeProperty("--image-viewer-chrome-opacity");
    setStatus("");
    const owned = ownsHistoryEntry;
    ownsHistoryEntry = false;
    if (owned && reason === "ui") {
      // The entry is popped asynchronously; the resulting popstate is ours.
      selfPops += 1;
      windowTarget.history.back();
    }
    return true;
  }

  function step(delta) {
    if (!open) return false;
    // Re-read the gallery: the transcript may have grown or re-rendered while
    // the viewer was open. The current image is found by node, then by URL.
    const current = entries[index];
    const nodes = galleryImages(source);
    if (nodes.length < 2) return false;
    let at = current ? nodes.indexOf(current.node) : -1;
    if (at < 0 && current) at = nodes.findIndex((node) => imageUrl(node) === current.url);
    // The current image left the transcript: its successor now sits at its
    // old index, so "next" is that slot and "previous" the one before it.
    if (at < 0) at = Math.min(index, nodes.length) - (delta > 0 ? 1 : 0);
    entries = nodes.map(describe);
    index = (at + delta + nodes.length) % nodes.length;
    show();
    return true;
  }

  // --- pointer gestures -----------------------------------------------------
  function pointInsideImage(point) {
    if (!natural) return false;
    return point.x >= view.x && point.x <= view.x + natural.width * view.scale
      && point.y >= view.y && point.y <= view.y + natural.height * view.scale;
  }

  function beginDrag(pointerId, point, pointerType) {
    gesture = {
      pointerId,
      pointerType,
      start: point,
      startedAt: now(),
      startView: view,
      area: contentArea(),
      fitDrag: atFit(),
      intent: "",
    };
  }

  function beginPinch() {
    const [first, second] = Array.from(pointers.values());
    const span = CodoxearImageZoom.touchSpan(first, second);
    gesture = null;
    drag = { x: 0, y: 0 };
    windowTarget.clearTimeout(tapTimer);
    lastTap = null;
    pinch = { view, distance: span.distance, midpoint: span.midpoint, area: contentArea() };
  }

  function onPointerDown(event) {
    if (!open || event.button > 0) return;
    // The chrome is not stage: a press on a bar (or between its buttons)
    // neither pans the image nor counts as a click on the empty stage.
    if (chromeNodes.some((node) => node.contains(event.target))) return;
    lastPointerType = event.pointerType || "mouse";
    const point = stagePoint(event);
    pointers.set(event.pointerId, point);
    if (lastPointerType === "mouse" && typeof stage.setPointerCapture === "function") {
      try {
        stage.setPointerCapture(event.pointerId);
      } catch (_error) {
        // Without capture a drag simply ends at the window edge.
      }
    }
    if (pointers.size === 1) beginDrag(event.pointerId, point, lastPointerType);
    else if (pointers.size === 2 && natural) beginPinch();
    if (lastPointerType === "mouse") event.preventDefault();
  }

  function onPointerMove(event) {
    if (!pointers.has(event.pointerId)) return;
    const point = stagePoint(event);
    pointers.set(event.pointerId, point);
    if (pinch) {
      if (pointers.size < 2) return;
      const [first, second] = Array.from(pointers.values());
      view = CodoxearImageZoom.pinchView(pinch, CodoxearImageZoom.touchSpan(first, second), natural, pinch.area, fit);
      render();
      flashReadout("");
      return;
    }
    if (!gesture || gesture.pointerId !== event.pointerId || !natural) return;
    const dx = point.x - gesture.start.x;
    const dy = point.y - gesture.start.y;
    if (!gesture.intent) {
      const intent = CodoxearImageZoom.fitDragIntent(dx, dy);
      if (!intent) return;
      // Zoomed: every drag pans. At Fit a finger dismisses or swipes; a mouse
      // has nothing to drag there.
      gesture.intent = !gesture.fitDrag ? "pan" : gesture.pointerType === "touch" ? intent : "none";
      stage.dataset.dragging = gesture.intent === "pan" ? "true" : "false";
    }
    if (gesture.intent === "pan") {
      const moved = { scale: gesture.startView.scale, x: gesture.startView.x + dx, y: gesture.startView.y + dy };
      view = gesture.pointerType === "touch"
        ? CodoxearImageZoom.rubberBand(moved, natural, gesture.area)
        : CodoxearImageZoom.constrain(moved, natural, gesture.area);
    } else if (gesture.intent === "dismiss") {
      drag = { x: 0, y: Math.max(0, dy) };
    } else if (gesture.intent === "swipe" && entries.length > 1) {
      drag = { x: dx, y: 0 };
    }
    render();
  }

  function settle() {
    drag = { x: 0, y: 0 };
    if (natural) view = CodoxearImageZoom.constrain(view, natural, contentArea());
    stage.dataset.dragging = "false";
    render();
  }

  function onTap(point, pointerType) {
    if (pointerType !== "touch") {
      // A click on the empty stage at Fit closes; on the image it does nothing
      // (a double-click there zooms).
      if (atFit() && !pointInsideImage(point)) close();
      return;
    }
    const time = now();
    const double = lastTap && time - lastTap.time < DOUBLE_TAP_MS
      && Math.hypot(point.x - lastTap.point.x, point.y - lastTap.point.y) < DOUBLE_TAP_RADIUS_PX;
    windowTarget.clearTimeout(tapTimer);
    if (double) {
      lastTap = null;
      zoomTo(CodoxearImageZoom.toggleScale(view.scale, fit, { touch: true }), point, { announce: true });
      return;
    }
    lastTap = { time, point };
    // A single tap toggles the chrome, once it can no longer become a double tap.
    tapTimer = windowTarget.setTimeout(() => {
      lastTap = null;
      if (open) setChromeVisible(!chromeVisible);
    }, DOUBLE_TAP_MS);
  }

  function onPointerEnd(event) {
    if (!pointers.has(event.pointerId)) return;
    const point = stagePoint(event);
    pointers.delete(event.pointerId);
    if (pinch) {
      // A pinch ends with its first lifted finger; the one still down must
      // not turn into a pan or a tap of its own.
      if (pointers.size === 0) {
        pinch = null;
        settle();
      }
      return;
    }
    const ended = gesture;
    if (!ended || ended.pointerId !== event.pointerId) return;
    gesture = null;
    if (event.type === "pointercancel") {
      settle();
      return;
    }
    if (!ended.intent) {
      onTap(point, ended.pointerType);
      return;
    }
    const dx = point.x - ended.start.x;
    const dy = point.y - ended.start.y;
    const release = CodoxearImageZoom.fitDragRelease(ended.intent, {
      dx,
      dy,
      elapsedMs: now() - ended.startedAt,
      viewportHeight: stageBox().height,
    });
    if (release === "dismiss") {
      close();
      return;
    }
    if (release === "next" || release === "previous") {
      drag = { x: 0, y: 0 };
      if (!step(release === "next" ? 1 : -1)) settle();
      return;
    }
    settle();
  }

  function onDoubleClick(event) {
    // Touch double-taps are recognised from pointer events above; this is the
    // mouse's double-click, which must not also toggle for a finger.
    if (!open || !natural || lastPointerType === "touch") return;
    if (chromeNodes.some((node) => node.contains(event.target))) return;
    event.preventDefault();
    zoomTo(CodoxearImageZoom.toggleScale(view.scale, fit), stagePoint(event));
  }

  function onWheel(event) {
    if (!open) return;
    // The stage owns the wheel: ctrl/⌘+wheel (and a trackpad pinch, which
    // arrives as ctrl+wheel) must zoom the image, never the page.
    event.preventDefault();
    if (!natural) return;
    if (event.ctrlKey || event.metaKey) zoomTo(view.scale * CodoxearImageZoom.wheelZoomFactor(event.deltaY), stagePoint(event));
    else if (!atFit()) panBy(-event.deltaX, -event.deltaY);
  }

  // --- keyboard -------------------------------------------------------------
  function visibleControls() {
    return controls.filter((control) => !control.disabled && renderedBox(control));
  }

  function moveFocus(backward) {
    const list = visibleControls();
    if (!list.length) return;
    const at = list.indexOf(documentTarget.activeElement);
    const next = at < 0 ? (backward ? list.length - 1 : 0) : (at + (backward ? -1 : 1) + list.length) % list.length;
    list[next].focus({ preventScroll: true });
  }

  const PAN_KEYS = Object.freeze({
    ArrowLeft: [1, 0], h: [1, 0],
    ArrowRight: [-1, 0], l: [-1, 0],
    ArrowUp: [0, 1], k: [0, 1],
    ArrowDown: [0, -1], j: [0, -1],
  });

  /** Returns true when the key was a viewer command (and its default must not run). */
  function runKey(event) {
    const key = event.key;
    if (key === "Tab") {
      moveFocus(event.shiftKey);
      return true;
    }
    if (event.ctrlKey || event.metaKey || event.altKey) return false;
    // A single Escape never exits a modal dialog (app-wide policy): consume it
    // so no app shortcut behind the viewer sees it, and leave the viewer open.
    if (key === "Escape") return true;
    if (key === "f") {
      enterHintMode();
      return true;
    }
    if (key === "+" || key === "=") return zoomTo(CodoxearImageZoom.stepScale(view.scale, 1)), true;
    if (key === "-" || key === "_") return zoomTo(CodoxearImageZoom.stepScale(view.scale, -1)), true;
    if (key === "0") return zoomTo(fit), true;
    if (key === "1") return zoomTo(1), true;
    if ((key === "ArrowLeft" || key === "ArrowRight") && atFit()) {
      step(key === "ArrowRight" ? 1 : -1);
      return true;
    }
    if (PAN_KEYS[key]) {
      panBy(PAN_KEYS[key][0] * KEY_PAN_STEP_PX, PAN_KEYS[key][1] * KEY_PAN_STEP_PX);
      return true;
    }
    return false;
  }

  /**
   * While the viewer is open it is the only keyboard surface: this capture
   * listener is registered ahead of every other document shortcut handler and
   * ends the event there, so Escape reaches nothing else (it leaves hint mode
   * first, then is consumed without closing) and no transcript shortcut fires
   * behind it. A key that is not a viewer command keeps its browser default
   * (Enter/Space on a focused button, ⌘R). Once hint mode is labelling the
   * viewer's buttons the keys are its labels, handed to it directly — letting
   * the event travel on would also hand a non-label key to the app's
   * shortcuts.
   */
  function onKeydown(event) {
    if (!open) return;
    event.stopImmediatePropagation();
    if (event.isComposing) return;
    if (hintModeActive()) handleHintKeydown(event);
    else if (runKey(event)) event.preventDefault();
  }

  // --- thumbnails -----------------------------------------------------------
  function thumbnailFor(event, from) {
    const target = event.target;
    if (!target || typeof target.closest !== "function") return null;
    const node = target.closest("img");
    return node && from.root.contains(node) && isGalleryImage(node, from) ? node : null;
  }

  for (const from of sources) {
    addAppEvent(from.root, "click", (event) => {
      if (event.defaultPrevented || event.button > 0) return;
      const node = thumbnailFor(event, from);
      if (!node) return;
      event.preventDefault();
      openAt(from, node);
    });
    addAppEvent(from.root, "keydown", (event) => {
      if (event.defaultPrevented || event.isComposing || (event.key !== "Enter" && event.key !== " ")) return;
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      const node = thumbnailFor(event, from);
      if (!node || event.target !== node) return;
      event.preventDefault();
      openAt(from, node);
    });
  }

  addAppEvent(documentTarget, "keydown", onKeydown, true);
  addAppEvent(stage, "pointerdown", onPointerDown);
  addAppEvent(stage, "pointermove", onPointerMove);
  addAppEvent(stage, "pointerup", onPointerEnd);
  addAppEvent(stage, "pointercancel", onPointerEnd);
  addAppEvent(stage, "dblclick", onDoubleClick);
  addAppEvent(stage, "wheel", onWheel, { passive: false });
  // WebKit's own pinch gesture would zoom the page under the stage.
  addAppEvent(stage, "gesturestart", (event) => event.preventDefault());
  addAppEvent(closeButton, "click", () => close());
  addAppEvent(previousButton, "click", () => step(-1));
  addAppEvent(nextButton, "click", () => step(1));
  addAppEvent(zoomOutButton, "click", () => zoomTo(CodoxearImageZoom.stepScale(view.scale, -1)));
  addAppEvent(zoomInButton, "click", () => zoomTo(CodoxearImageZoom.stepScale(view.scale, 1)));
  addAppEvent(percentButton, "click", () => zoomTo(CodoxearImageZoom.toggleScale(view.scale, fit)));
  addAppEvent(fitButton, "click", () => zoomTo(fit));
  addAppEvent(actualButton, "click", () => zoomTo(1));
  addAppEvent(openFileButton, "click", () => {
    const entry = entries[index];
    if (!entry) return;
    // Closing first returns focus to the thumbnail, which the file viewer then
    // records as its own return target.
    close();
    openFile(entry.path);
  });
  addAppEvent(downloadButton, "click", () => {
    const entry = entries[index];
    if (entry) downloadImage(entry.url, entry.name);
  });
  addAppEvent(windowTarget, "resize", relayout);
  addAppEvent(windowTarget, "popstate", () => {
    if (selfPops > 0) {
      selfPops -= 1;
      return;
    }
    close("history");
  });

  // A gallery belongs to the session that rendered it.
  const unsubscribeSelected = sessionState.subscribe("selected", () => close("detach"));

  const Observer = windowTarget.MutationObserver;
  const observer = typeof Observer === "function" ? new Observer(scheduleStamp) : null;
  if (observer) for (const from of sources) observer.observe(from.root, { childList: true, subtree: true });
  stampThumbnails();

  function dispose() {
    close("detach");
    unsubscribeSelected();
    if (observer) observer.disconnect();
    windowTarget.clearTimeout(readoutTimer);
    removeGhost();
    if (typeof stage.remove === "function") stage.remove();
  }

  return Object.freeze({
    element: stage,
    isOpen: () => open,
    close: () => close(),
    notify,
    stampThumbnails,
    dispose,
  });
}

export { createImageViewerController, baseName, isRemoteReference };
