// Restate control: the topbar button and the Alt+R shortcut.
//
// The action itself lives in the message flow (it owns send, journals, and the
// gates); this module owns exactly the affordance — the button's enabled state
// follows session selection, and the shortcut fires wherever the reader is
// (the composer included, because an Alt chord inserts no text) except when a
// modal owns the keyboard.
function requireFunction(value, name) {
  if (typeof value !== "function") throw new TypeError(`restate control dependency missing: ${name}`);
  return value;
}

function requireNode(value, name) {
  if (!value || typeof value !== "object" || typeof value.addEventListener !== "function") {
    throw new TypeError(`restate control dependency missing: ${name}`);
  }
  return value;
}

function createRestateController(options = {}) {
  if (!options || typeof options !== "object") throw new TypeError("restate control dependency missing: options");
  const button = requireNode(options.button, "button");
  const sessionState = options.sessionState;
  if (!sessionState || typeof sessionState.get !== "function" || typeof sessionState.subscribe !== "function") {
    throw new TypeError("restate control dependency missing: sessionState");
  }
  const documentTarget = requireNode(options.documentTarget, "documentTarget");
  const restate = requireFunction(options.restate, "restate");
  const addAppEvent = requireFunction(options.addAppEvent, "addAppEvent");
  const isModalOpen = requireFunction(options.isModalOpen, "isModalOpen");

  function sync() {
    const selected = sessionState.get("selected");
    button.disabled = !selected;
    const label = selected ? "Restate my last request \u2014 results, not activity (Alt+R)" : "Select a session to restate";
    button.title = label;
    button.setAttribute("aria-label", selected ? "Restate my last request" : "Select a session to restate");
  }

  addAppEvent(button, "click", (event) => {
    event.preventDefault();
    void restate();
  });

  addAppEvent(documentTarget, "keydown", (event) => {
    if (!event || event.defaultPrevented || event.isComposing) return;
    if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const key = String(event.key || "").toLowerCase();
    if (key !== "r") return;
    if (isModalOpen()) return;
    event.preventDefault();
    void restate();
  }, true);

  const unsubscribe = sessionState.subscribe("selected", sync);
  sync();

  return Object.freeze({
    sync,
    dispose() {
      unsubscribe();
    },
  });
}

export { createRestateController };
