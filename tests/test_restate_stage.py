"""Behavioral tests for the staged restate block and its composer chip.

The action no longer sends: it stages a block that the next send composes. Two
things must hold, and both are exercised here from the real modules:

  - the send contract (`prepareOutgoing` -> confirm/recover) consumes the block
    exactly once, survives an undelivered verdict, and never consumes a block
    that replaced the submitted one;
  - the chip appears, disappears, and restores on Undo — the affordance the
    reader sees in the composer tray.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

APP_CSS = Path(__file__).resolve().parents[1] / "codoxear" / "static" / "app.css"

from frontend_module_loader import module_path

RESTATE = module_path("app_restate.js")
PROMPT = module_path("app_restate_prompt.js")

HARNESS = r"""
function makeDoc() {
  function make(tag) {
    const classes = new Set();
    const el = {
      tag: tag || "div",
      dataset: {},
      attributes: {},
      children: [],
      parentNode: null,
      listeners: {},
      hidden: false,
      disabled: false,
      title: "",
      textContent: "",
      innerHTML: "",
      appendChild(child) { this.children.push(child); child.parentNode = this; return child; },
      append(...items) { items.forEach((item) => this.appendChild(item)); },
      remove() {
        if (!this.parentNode) return;
        this.parentNode.children = this.parentNode.children.filter((item) => item !== this);
        this.parentNode = null;
      },
      setAttribute(name, value) { this.attributes[name] = String(value); },
      getAttribute(name) { return Object.prototype.hasOwnProperty.call(this.attributes, name) ? this.attributes[name] : null; },
      removeAttribute(name) { delete this.attributes[name]; },
      addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); },
      removeEventListener() {},
      classList: {
        add(...names) { names.forEach((name) => classes.add(name)); },
        remove(...names) { names.forEach((name) => classes.delete(name)); },
        contains(name) { return classes.has(name); },
        toggle(name, force) {
          const next = force === undefined ? !classes.has(name) : Boolean(force);
          if (next) classes.add(name); else classes.delete(name);
        },
      },
    };
    Object.defineProperty(el, "className", {
      get() { return Array.from(classes).join(" "); },
      set(value) { classes.clear(); String(value).split(/\s+/).filter(Boolean).forEach((name) => classes.add(name)); },
    });
    return el;
  }
  const documentTarget = make("document");
  documentTarget.createElement = (tag) => make(tag);
  return documentTarget;
}

function makeState(selected) {
  const values = { selected };
  const subscribers = {};
  return {
    values,
    get(key) { return values[key]; },
    set(key, value) { values[key] = value; },
    subscribe(key, fn) { (subscribers[key] = subscribers[key] || []).push(fn); return () => { subscribers[key] = subscribers[key].filter((item) => item !== fn); }; },
    emit(key) { (subscribers[key] || []).forEach((fn) => fn()); },
  };
}

const restate = ctx.window.CodoxearRestate;
const out = {};

// 1. Store only gives an outgoing message once something is staged.
{
  const store = restate.createRestateStore();
  out.emptyStore = {
    outgoing: store.prepareOutgoing("s1", "typed"),
    get: store.get("s1"),
    size: store.size(),
  };
  store.stage("s1", { requestText: "why is the tail slow?" });
  out.afterStage = {
    stored: Boolean(store.get("s1")),
    size: store.size(),
    otherSession: store.get("s2"),
    text: store.prepareOutgoing("s1", "answer faster").text,
  };
}

// 2. Confirm consumes the block exactly once; recover restores it.
{
  const store = restate.createRestateStore();
  store.stage("s1", { requestText: "the request" });
  const first = store.prepareOutgoing("s1", "my instruction");
  first.confirm();
  const afterConfirm = { size: store.size(), outgoing: store.prepareOutgoing("s1", "again") };
  first.recover();
  const afterRecover = { size: store.size(), text: store.prepareOutgoing("s1", "retry").text };
  out.consumeAndRecover = { afterConfirm, afterRecover };
}

// 3. A block refreshed between compose and confirm is not consumed by the
//    stale confirmation (the entry identity is what confirm checks).
{
  const store = restate.createRestateStore();
  store.stage("s1", { requestText: "old request" });
  const stale = store.prepareOutgoing("s1", "x");
  store.stage("s1", { requestText: "new request" });
  stale.confirm();
  out.refreshedBlock = {
    size: store.size(),
    text: store.prepareOutgoing("s1", "y").text.includes("new request"),
  };
}

// 4. Clearing is announced to subscribers, and restore puts it back.
{
  const store = restate.createRestateStore();
  const seen = [];
  store.subscribe(() => seen.push(store.size()));
  const entry = store.stage("s1", { requestText: "r" });
  store.clear("s1");
  store.restore("s1", entry);
  out.notifications = seen;
}

// 5. The chip: hidden until staging, then labelled, then removed with Undo.
{
  const documentTarget = makeDoc();
  const stagedTray = documentTarget.createElement("div");
  const button = documentTarget.createElement("button");
  const state = makeState("s1");
  const toasts = [];
  const appEvents = [];
  const store = restate.createRestateStore();
  const apiCalls = [];
  const apiOptions = [];
  let apiResponse = { message: { text: "the last thing I asked", ts: 5 } };
  let focused = 0;
  const controller = restate.createRestateController({
    button,
    store,
    sessionState: state,
    documentTarget,
    stagedTray,
    api: async (url, options) => { apiCalls.push(url); apiOptions.push(options); return apiResponse; },
    setToast: (text) => toasts.push(text),
    showToastAction: (text, action, fn) => { toasts.push(text + "|" + action); out.undo = fn; },
    focusComposer: () => { focused += 1; },
    addAppEvent: (target, type, handler, capture) => { appEvents.push({ target, type, handler, capture }); return handler; },
    isModalOpen: () => false,
    handleAppAuthLoss: () => { toasts.push("auth lost"); },
    iconHtml: "<svg></svg>",
  });
  const pill = stagedTray.children[0];
  const beforeStage = { hidden: pill.hidden, disabled: button.disabled, active: button.classList.contains("active") };

  const clickHandler = appEvents.find((e) => e.type === "click" && e.target === button).handler;
  clickHandler({ preventDefault() {} });
  await new Promise((resolve) => setTimeout(resolve, 0));

  const afterStage = {
    hidden: pill.hidden,
    active: button.classList.contains("active"),
    text: pill.children[0].children[1].textContent,
    title: pill.title,
    focused,
    url: apiCalls[0],
    timeoutMs: apiOptions[0] && apiOptions[0].timeoutMs,
    staged: Boolean(store.get("s1")),
  };

  const removeButton = pill.children[1];
  const removeHandler = appEvents.find((e) => e.type === "click" && e.target === removeButton).handler;
  removeHandler({ preventDefault() {}, stopPropagation() {} });
  const afterDiscard = { hidden: pill.hidden, size: store.size(), toast: toasts[toasts.length - 1] };
  out.undo();
  const afterUndo = { hidden: pill.hidden, size: store.size() };

  // The empty-answer path keeps the chip hidden and names the reason.
  apiResponse = { message: null };
  clickHandler({ preventDefault() {} });
  await new Promise((resolve) => setTimeout(resolve, 0));

  out.chip = {
    beforeStage,
    afterStage,
    afterDiscard,
    afterUndo,
    emptyToast: toasts[toasts.length - 1],
    pillCount: stagedTray.children.length,
    controller,
  };
  controller.dispose();
}

// 6. Alt+R stages from anywhere, but not while a modal owns the keyboard.
{
  const documentTarget = makeDoc();
  const stagedTray = documentTarget.createElement("div");
  const button = documentTarget.createElement("button");
  const state = makeState("s1");
  const appEvents = [];
  const store = restate.createRestateStore();
  let modalOpen = false;
  const controller = restate.createRestateController({
    button,
    store,
    sessionState: state,
    documentTarget,
    stagedTray,
    api: async () => ({ message: { text: "request" } }),
    setToast: () => {},
    showToastAction: () => {},
    focusComposer: () => {},
    addAppEvent: (target, type, handler, capture) => { appEvents.push({ target, type, handler, capture }); return handler; },
    isModalOpen: () => modalOpen,
    handleAppAuthLoss: () => {},
    iconHtml: "",
  });
  const keydown = appEvents.find((e) => e.type === "keydown" && e.target === documentTarget);
  let prevented = 0;
  const fire = () => keydown.handler({ altKey: true, key: "r", preventDefault() { prevented += 1; }, defaultPrevented: false, isComposing: false });
  modalOpen = true;
  fire();
  const whileModal = { staged: Boolean(store.get("s1")), prevented };
  modalOpen = false;
  fire();
  await new Promise((resolve) => setTimeout(resolve, 0));
  out.shortcut = { whileModal, afterClose: Boolean(store.get("s1")), capture: keydown.capture };
  controller.dispose();
}

console.log(JSON.stringify(out));
"""


def _run() -> dict:
    restate_source = RESTATE.read_text(encoding="utf-8")
    prompt_source = PROMPT.read_text(encoding="utf-8")
    js = (
        "const vm = require('vm');\n"
        "const ctx = { window: {}, console, Date, URL, encodeURIComponent, setTimeout };\n"
        "vm.createContext(ctx);\n"
        "vm.runInContext(" + json.dumps(prompt_source) + ", ctx);\n"
        "vm.runInContext(" + json.dumps(restate_source) + ", ctx);\n"
        "(async () => {\n"
        + HARNESS
        + "\n})().catch((error) => { console.error(error); process.exit(1); });\n"
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".js", encoding="utf-8") as script:
        script.write(js)
        script.flush()
        proc = subprocess.run(["node", script.name], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return json.loads(proc.stdout)


def test_nothing_is_composed_until_a_request_is_staged() -> None:
    out = _run()["emptyStore"]
    assert out["outgoing"] is None
    assert out["get"] is None
    assert out["size"] == 0


def test_a_staged_request_becomes_a_block_above_the_draft() -> None:
    out = _run()["afterStage"]
    assert out["stored"] is True
    assert out["size"] == 1
    assert out["otherSession"] is None
    assert out["text"].startswith("\u21ba Restating my last request")
    assert "> why is the tail slow?" in out["text"]
    assert out["text"].endswith("\n---\n\nanswer faster")


def test_confirm_consumes_the_block_and_recover_brings_it_back() -> None:
    out = _run()["consumeAndRecover"]
    assert out["afterConfirm"]["size"] == 0
    assert out["afterConfirm"]["outgoing"] is None
    assert out["afterRecover"]["size"] == 1
    assert "> the request" in out["afterRecover"]["text"]


def test_a_refreshed_block_is_not_consumed_by_a_stale_confirmation() -> None:
    out = _run()["refreshedBlock"]
    assert out["size"] == 1
    assert out["text"] is True


def test_staging_and_discarding_notify_subscribers() -> None:
    assert _run()["notifications"] == [1, 0, 1]


def test_the_composer_chip_appears_stages_and_restores_on_undo() -> None:
    out = _run()["chip"]
    assert out["beforeStage"]["hidden"] is True
    assert out["beforeStage"]["active"] is False
    assert out["afterStage"]["hidden"] is False
    assert out["afterStage"]["active"] is True
    assert out["afterStage"]["text"] == "Restate last request"
    assert "the last thing I asked" in out["afterStage"]["title"]
    assert out["afterStage"]["focused"] == 1
    assert "/messages/last-user?skip_prefix=" in out["afterStage"]["url"]
    # The answer feeds a send, so the tap is bounded: an unreachable server must
    # fail visibly instead of leaving the composer waiting or staging an
    # unconfirmed quotation.
    assert isinstance(out["afterStage"]["timeoutMs"], int)
    assert 0 < out["afterStage"]["timeoutMs"] <= 30000
    assert out["afterStage"]["staged"] is True
    assert out["afterDiscard"]["hidden"] is True
    assert out["afterDiscard"]["size"] == 0
    assert out["afterDiscard"]["toast"].startswith("Restate block discarded|Undo")
    assert out["afterUndo"]["hidden"] is False
    assert out["afterUndo"]["size"] == 1
    assert out["emptyToast"] == "No earlier request in this session to restate."
    # The chip is created once: discard/undo never appends a second pill.
    assert out["pillCount"] == 1


def test_alt_r_stages_unless_a_modal_owns_the_keyboard() -> None:
    out = _run()["shortcut"]
    assert out["whileModal"] == {"staged": False, "prevented": 0}
    assert out["afterClose"] is True
    assert out["capture"] is True


def test_the_chip_hidden_attribute_wins_over_its_chip_display_rule():
    """A discarded block must leave no chip painted.

    The chip carries the tray's ``hidden`` state, and the class rule that makes a
    chip a flex row would otherwise outrank the UA ``[hidden]`` rule — a stale
    restate chip reappeared as soon as any other chip made the tray visible.
    """
    from css_tokens import all_rules, declarations, parse_stylesheet, selector_text

    rules = all_rules(parse_stylesheet(APP_CSS))
    display = {}
    for rule in rules:
        selector = selector_text(rule)
        if "stagedAttachmentChip" in selector and "hidden" in selector:
            display[selector] = declarations(rule).get("display")
        if selector == ".stagedAttachmentChip":
            display[selector] = declarations(rule).get("display")

    assert display.get(".stagedAttachmentChip[hidden]") == "none"
    assert display.get(".stagedAttachmentChip") == "inline-flex"
