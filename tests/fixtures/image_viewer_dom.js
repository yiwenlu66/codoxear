/**
 * Fake-DOM harness for `app_image_viewer.js` behavioral tests.
 *
 * The controller only ever touches a small DOM surface (elements, events,
 * geometry, focus, history, timers). This harness implements exactly that
 * surface so the real module runs in Node's VM unchanged, and every test case
 * drives it the way the browser would.
 *
 * Usage: node image_viewer_dom.js <suite.json> <static-dir>
 * The suite is `{suite: [{name, prelude, steps}]}`; `steps` is JavaScript run
 * with `api`, `doc`, `win`, `nodes`, `controller`, `last` in scope. Each step
 * returns nothing; the case's result is the value of the final expression in
 * `steps[steps.length - 1]` (so a case ends with `return ...`).
 */
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const MODULE_DIR = path.resolve(process.argv[3]);
const HARNESS_SOURCE = path.join(MODULE_DIR, "app_image_viewer.js");
const ZOOM_SOURCE = path.join(MODULE_DIR, "app_image_zoom.js");

function createFakeDom() {
  let nextId = 1;
  const allNodes = [];

  class FakeEventTarget {
    constructor() {
      this.listeners = new Map();
    }
    addEventListener(type, handler, options = {}) {
      if (typeof handler !== "function") return;
      const capture = Boolean(options && typeof options === "object" ? options.capture : options);
      const list = this.listeners.get(type) || [];
      if (list.some((entry) => entry.handler === handler && entry.capture === capture)) return;
      list.push({ handler, capture });
      this.listeners.set(type, list);
    }
    removeEventListener(type, handler, options = {}) {
      const capture = Boolean(options && typeof options === "object" ? options.capture : options);
      const list = this.listeners.get(type) || [];
      this.listeners.set(type, list.filter((entry) => !(entry.handler === handler && entry.capture === capture)));
    }
    fireOwn(type, event) {
      for (const entry of [...(this.listeners.get(type) || [])]) {
        if (event && event.immediateStopped) return;
        if (!entry.capture) entry.handler(event);
      }
    }
    fireCapture(type, event) {
      for (const entry of [...(this.listeners.get(type) || [])]) {
        if (event && event.immediateStopped) return;
        if (entry.capture) entry.handler(event);
      }
    }
  }

  class FakeElement extends FakeEventTarget {
    constructor(tag, attributes = {}) {
      super();
      this.tagName = String(tag || "div").toUpperCase();
      this.attrs = {};
      this.dataset = {};
      this.style = {
        display: "",
        setProperty: (name, value) => { this.style[name] = String(value); },
        removeProperty: (name) => { delete this.style[name]; },
      };
      this.classList = { contains: (name) => String(this.className || "").split(/\s+/).includes(name) };
      this.children = [];
      this.parentNode = null;
      this.textContent = "";
      this.hidden = false;
      this.disabled = false;
      this.tabIndex = -1;
      this.rect = { left: 0, top: 0, width: 0, height: 0 };
      this.isConnected = false;
      this.id = `fake-${nextId++}`;
      this.className = "";
      for (const [name, value] of Object.entries(attributes)) this.setAttribute(name, value);
      allNodes.push(this);
    }
    get innerHTML() {
      return this._innerHTML === undefined ? "" : this._innerHTML;
    }
    set innerHTML(value) {
      this._innerHTML = String(value);
    }
    get src() {
      return this.attrs.src || "";
    }
    set src(value) {
      this.attrs.src = String(value);
      if (String(value) === "") delete this.attrs.src;
    }
    get complete() {
      return this._complete === true;
    }
    set complete(value) {
      this._complete = Boolean(value);
    }
    get naturalWidth() {
      return Number(this._naturalWidth) || 0;
    }
    set naturalWidth(value) {
      this._naturalWidth = Number(value) || 0;
    }
    get naturalHeight() {
      return Number(this._naturalHeight) || 0;
    }
    set naturalHeight(value) {
      this._naturalHeight = Number(value) || 0;
    }
    append(...nodes) {
      for (const node of nodes) this.appendChild(node);
    }
    appendChild(node) {
      if (node.parentNode) node.parentNode.removeChild(node);
      node.parentNode = this;
      node.isConnected = true;
      this.children.push(node);
      return node;
    }
    removeChild(node) {
      this.children = this.children.filter((child) => child !== node);
      node.parentNode = null;
      node.isConnected = false;
      return node;
    }
    remove() {
      if (this.parentNode) this.parentNode.removeChild(this);
      this.isConnected = false;
    }
    setAttribute(name, value) {
      const text = String(value);
      this.attrs[name] = text;
      if (name === "class") this.className = text;
      if (name === "id") this.id = text;
      if (name === "tabindex") this.tabIndex = Number(text);
      if (name === "hidden") this.hidden = true;
      if (name.startsWith("data-")) this.dataset[name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = text;
    }
    getAttribute(name) {
      if (name === "class") return this.className || null;
      return Object.prototype.hasOwnProperty.call(this.attrs, name) ? this.attrs[name] : null;
    }
    hasAttribute(name) {
      return name === "class" ? Boolean(this.className) : Object.prototype.hasOwnProperty.call(this.attrs, name);
    }
    removeAttribute(name) {
      delete this.attrs[name];
      if (name === "src") {
        this._complete = false;
        this._naturalWidth = 0;
        this._naturalHeight = 0;
      }
      if (name === "tabindex") this.tabIndex = -1;
    }
    contains(node) {
      let current = node;
      while (current) {
        if (current === this) return true;
        current = current.parentNode;
      }
      return false;
    }
    matches(selector) {
      // Supports comma lists and descendant combinators — the two forms the
      // viewer and the app use for gallery selection.
      return selector.split(",").map((part) => part.trim()).filter(Boolean).some((part) => {
        const chain = part.split(/\s+/).filter(Boolean);
        if (this.matchesOne(chain[chain.length - 1]) === false) return false;
        let ancestor = this.parentNode;
        for (let i = chain.length - 2; i >= 0; i -= 1) {
          while (ancestor && !ancestor.matchesOne(chain[i])) ancestor = ancestor.parentNode;
          if (!ancestor) return false;
          ancestor = ancestor.parentNode;
        }
        return true;
      });
    }
    matchesOne(selector) {
      if (!selector) return false;
      if (/^[a-z0-9]+$/i.test(selector)) return this.tagName === selector.toUpperCase();
      if (/^\.[\w-]+$/.test(selector)) return this.classList.contains(selector.slice(1));
      if (selector.startsWith(".")) return this.classList.contains(selector.slice(1));
      if (selector.startsWith("#")) return this.id === selector.slice(1);
      if (selector.startsWith("[")) {
        const match = /^\[([^\]=]+)(?:=['"]?([^'"]*)['"]?)?\]$/.exec(selector);
        if (!match) return false;
        return this.hasAttribute(match[1]) && (match[2] === undefined || this.getAttribute(match[1]) === match[2]);
      }
      const attrMatch = /^([a-z0-9]*)\[([^\]=]+)\]$/i.exec(selector);
      if (attrMatch) {
        return (attrMatch[1] ? this.tagName === attrMatch[1].toUpperCase() : true) && this.hasAttribute(attrMatch[2]);
      }
      const classTag = /^([a-z0-9]+)\.([\w-]+)$/i.exec(selector);
      if (classTag) return this.tagName === classTag[1].toUpperCase() && this.classList.contains(classTag[2]);
      return false;
    }
    closest(selector) {
      let current = this;
      while (current && current.matches) {
        if (current.matches(selector)) return current;
        current = current.parentNode;
      }
      return null;
    }
    querySelectorAll(selector) {
      const out = [];
      const walk = (node) => {
        for (const child of node.children) {
          if (child.matches && child.matches(selector)) out.push(child);
          walk(child);
        }
      };
      walk(this);
      return out;
    }
    querySelector(selector) {
      return this.querySelectorAll(selector)[0] || null;
    }
    getClientRects() {
      return this.rect.width > 0 && this.rect.height > 0 ? [{ ...this.rect }] : [];
    }
    getBoundingClientRect() {
      return { left: this.rect.left, top: this.rect.top, width: this.rect.width, height: this.rect.height, right: this.rect.left + this.rect.width, bottom: this.rect.top + this.rect.height };
    }
    setPointerCapture() {}
    releasePointerCapture() {}
    focus() {
      this.focused = true;
      doc.activeElement = this;
    }
  }

  const body = new FakeElement("body");
  body.isConnected = true;
  const doc = new FakeEventTarget();
  doc.body = body;
  doc.documentElement = new FakeElement("html");
  doc.createElement = (tag) => new FakeElement(tag);
  doc.baseURI = "http://localhost/";
  doc.activeElement = null;
  doc.defaultView = null;

  const win = new FakeEventTarget();
  const clock = { now: 0 };
  win.performance = { now: () => clock.now };
  const pending = [];
  win.setTimeout = (fn, delay) => {
    const handle = { fn, delay: delay || 0, at: clock.now + (delay || 0), cancelled: false };
    pending.push(handle);
    return handle;
  };
  win.clearTimeout = (handle) => {
    if (handle && typeof handle === "object") handle.cancelled = true;
  };
  win.history = {
    entries: [],
    pushState(state) {
      this.entries.push(state);
    },
    back() {
      const state = this.entries.pop();
      win.fireOwn("popstate", { type: "popstate", state });
    },
    replaceState() {},
  };
  win.matchMedia = () => ({ matches: false });
  win.MutationObserver = class {
    constructor(callback) { this.callback = callback; }
    observe() {}
    disconnect() {}
  };
  win.innerWidth = 1440;
  win.innerHeight = 900;
  win.URL = URL;
  win.Blob = class {};
  doc.defaultView = win;

  return { FakeElement, allNodes, doc, win, clock, pending };
}

const sandbox = { window: {}, console, URL, Math, Number, Object, Array, JSON, Promise, Map, Set, String, Boolean, Error, TypeError, Symbol, Date, parseInt, parseFloat, isNaN, Infinity, NaN, RegExp, ArrayBuffer, Uint8Array };
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
const zoomSource = fs.readFileSync(ZOOM_SOURCE, "utf8").replace(/^export\s*\{[\s\S]*?\};?\s*$/m, "");
const viewerSource = fs.readFileSync(HARNESS_SOURCE, "utf8")
  .replace(/^import\s+\*\s+as\s+CodoxearImageZoom\s+from\s+["'][^"']+["'];?\s*$/m, "const CodoxearImageZoom = window.CodoxearImageZoom;")
  .replace(/^export\s*\{[\s\S]*?\};?\s*$/m, "");
vm.runInContext(zoomSource + "\nwindow.CodoxearImageZoom = { contentArea, fitScale, fitView, constrain, zoomAbout, panBy, rubberBand, pinchView, touchSpan, stepScale, toggleScale, isAtFit, clampScale, dismissProgress, imageRendering, percentLabel, areaCenter, fitDragIntent, fitDragRelease, wheelZoomFactor, rectTransform, clamp, FIT_EPSILON };\n", sandbox);
vm.runInContext(viewerSource + "\nwindow.createImageViewerController = createImageViewerController;\n", sandbox);
const createImageViewerController = sandbox.createImageViewerController;

/**
 * One case, one world: a fresh fake DOM, window, clock and history per case,
 * so a viewer left open by one case can never swallow another case's events.
 */
function runIsolatedCase(definition) {
  const harness = createFakeDom();
  const { FakeElement, doc, win, clock, pending } = harness;

  function el(tag, attributes = {}, children = []) {
    const node = doc.createElement(tag);
    for (const [name, value] of Object.entries(attributes)) {
      if (name === "text") node.textContent = String(value);
      else if (name === "html") node.innerHTML = String(value);
      else node.setAttribute(name, value);
    }
    for (const child of children) node.appendChild(child);
    return node;
  }


  function makeStageRect(width, height) {
    return { left: 0, top: 0, width, height, right: width, bottom: height };
  }

  function buildHarness({ width = 1440, height = 900, coarse = false } = {}) {
    const root = el("div", { id: "app" });
    const transcript = el("div", { id: "chatInner" });
    const fileViewer = el("div", { id: "fileViewer" });
    root.append(transcript, fileViewer);
    doc.body.append(root);
    const appEvents = [];
    const addAppEvent = (target, type, handler, options) => {
      target.addEventListener(type, handler, options);
      appEvents.push({ target, type, handler, options });
    };
    const modalCalls = { prepare: 0, changed: 0 };
    const hints = { entered: 0, exited: 0, active: false, handled: [] };
    const opened = [];
    const downloads = [];
    const sessionState = (() => {
      let selected = "session-a";
      const subscribers = new Set();
      return {
        get: () => selected,
        subscribe(field, callback) { subscribers.add(callback); return () => subscribers.delete(callback); },
        select(next) {
          if (next === selected) return;
          selected = next;
          for (const callback of [...subscribers]) callback(next);
        },
      };
    })();
    const controller = createImageViewerController({
      documentTarget: doc,
      windowTarget: win,
      root,
      el,
      iconSvg: (name) => `<svg data-icon="${name}"></svg>`,
      addAppEvent,
      transcript,
      fileViewer,
      sessionState,
      prepareModalOpen: () => { modalCalls.prepare += 1; },
      afterModalVisibilityChanged: () => { modalCalls.changed += 1; },
      prefersReducedMotion: () => false,
      enterHintMode: () => { hints.entered += 1; },
      exitHintMode: () => { hints.exited += 1; },
      hintModeActive: () => hints.active,
      handleHintKeydown: (event) => { hints.handled.push(event.key); },
      openFile: (path) => { opened.push(path); },
      downloadImage: (url, name) => { downloads.push({ url, name }); },
      setToast: () => {},
    });
    const stage = root.querySelector("#imageViewer");
    // A displayed element has a layout box whether or not it is visible, so the
    // stage reports its metrics from construction on.
    stage.rect = makeStageRect(width, height);
    // Chrome boxes the way the browser renders them at these metrics: the top
    // bar spans the width, the zoom pill and the edge chevrons float.
    const top = stage.querySelector(".imageViewerTop");
    top.rect = { left: 0, top: 0, width, height: 56 };
    const zoom = stage.querySelector(".imageViewerZoom");
    zoom.rect = { left: width / 2 - 120, top: height - 64, width: 240, height: 40, point: true };
    const previous = stage.querySelector(".imageViewerPrevious");
    previous.rect = { left: 12, top: height / 2 - 16, width: 32, height: 32 };
    const next = stage.querySelector(".imageViewerNext");
    next.rect = { left: width - 44, top: height / 2 - 16, width: 32, height: 32 };
    const actions = stage.querySelector(".imageViewerActions");
    actions.rect = coarse
      ? { left: 0, top: height - 70, width, height: 70 }
      : { left: width - 300, top: 12, width: 240, height: 32 };
    if (coarse) {
      zoom.rect = { left: 0, top: 0, width: 0, height: 0 };
      previous.rect = { left: 0, top: 0, width: 0, height: 0 };
      next.rect = { left: 0, top: 0, width: 0, height: 0 };
      stage.querySelector(".imageViewerZoom").hidden = true;
    }
    // Every control the reader can see has a layout box; the coarse layout
    // renders neither the zoom pill nor the chevrons.
    for (const button of stage.querySelectorAll("button")) {
      const floating = button.closest(".imageViewerZoom") || button.closest(".imageViewerNav");
      button.rect = coarse && floating ? { left: 0, top: 0, width: 0, height: 0 } : { left: 0, top: 0, width: 32, height: 32 };
    }
    return { root, transcript, fileViewer, stage, controller, appEvents, modalCalls, hints, opened, downloads, sessionState };
  }

  function addTranscriptImage(harness, { name, url, width, height, linked = false, complete = true, reference = "" }) {
    const message = el("div", { class: "msg assistant" });
    const md = el("div", { class: "md" });
    const node = el("img", { alt: name, src: url });
    node.dataset.codoxearImageOriginalSrc = reference || `./${name}`;
    node.naturalWidth = width;
    node.naturalHeight = height;
    node.complete = complete;
    node.rect = { left: 40, top: 200, width: 200, height: 120 };
    node._complete = complete;
    if (linked) {
      const link = el("a", { href: "#link" });
      link.appendChild(node);
      md.appendChild(link);
    } else {
      md.appendChild(node);
    }
    message.appendChild(md);
    harness.transcript.appendChild(message);
    return node;
  }

  function event(type, init = {}) {
    return {
      type,
      target: init.target || null,
      key: init.key,
      clientX: init.clientX || 0,
      clientY: init.clientY || 0,
      pointerId: init.pointerId || 1,
      pointerType: init.pointerType || "mouse",
      button: init.button === undefined ? 0 : init.button,
      ctrlKey: Boolean(init.ctrlKey),
      metaKey: Boolean(init.metaKey),
      altKey: false,
      shiftKey: Boolean(init.shiftKey),
      deltaY: init.deltaY || 0,
      deltaX: init.deltaX || 0,
      isComposing: false,
      defaultPrevented: false,
      preventDefault() { this.defaultPrevented = true; },
      stopPropagation() { this.stopped = true; },
      stopImmediatePropagation() { this.stopped = true; this.immediateStopped = true; },
    };
  }

  /**
   * Dispatch through the capture-then-bubble path, honouring both
   * `stopPropagation` and `stopImmediatePropagation` so the controller's
   * "the viewer owns the keyboard" contract is really tested.
   */
  function dispatch(target, type, init = {}) {
    const evt = event(type, { ...init, target });
    evt.eventPhaseCapture = true;
    doc.fireCapture(type, evt);
    if (evt.stopped) return evt;
    let current = target;
    while (current && !evt.stopped) {
      current.fireOwn(type, evt);
      current = current.parentNode;
    }
    if (!evt.stopped) doc.fireOwn(type, evt);
    return evt;
  }

  function press(key, init = {}) {
    return dispatch(doc.body, "keydown", { key, ...init });
  }

  function advance(ms) {
    clock.now += ms;
    const due = pending.filter((handle) => !handle.cancelled && handle.at <= clock.now);
    for (const handle of due) {
      handle.cancelled = true;
      handle.fn();
    }
  }

  function runCase(definition) {
    const harness = buildHarness(definition.harness || {});
    const images = {};
    const { transcript, fileViewer, stage, controller, modalCalls, hints, opened, downloads, sessionState, root } = harness;
    for (const spec of definition.images || []) images[spec.key] = addTranscriptImage(harness, spec);
    const api = { el, doc, win, clock, dispatch, press, advance, images, transcript, fileViewer, stage, controller, modalCalls, hints, opened, downloads, sessionState, root, addTranscriptImage, buildHarness };
    const scope = { api, ...api, ...images };
    const names = Object.keys(scope);
    const run = (body) => new Function(...names, body)(...names.map((name) => scope[name]));
    // Prelude and steps share one function body: a step declares what a later
    // step needs, exactly as the browser's own event sequence spans them.
    const body = ["controller.stampThumbnails();", definition.prelude].filter(Boolean).concat(definition.steps).join("\n");
    const value = run(body);
    return { value, stage, controller };
  }
  return runCase(definition);
}


const suite = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const results = [];
for (const definition of suite.suite) {
  try {
    const outcome = runIsolatedCase(definition);
    const value = typeof outcome.value === "function" ? outcome.value() : outcome.value;
    results.push({ name: definition.name, ok: true, value });
  } catch (error) {
    results.push({ name: definition.name, ok: false, error: String(error && error.stack ? error.stack : error) });
  }
}
process.stdout.write(JSON.stringify(results));
