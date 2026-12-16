"""Behavioral tests for the commentary view controller.

Executes the real module in Node against a small DOM double: the controller's
whole contract is "which rows are visible, which stubs exist, and what the mode
is", so the fixture is the transcript's row list.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from frontend_module_loader import module_path

ROOT = Path(__file__).resolve().parents[1]
MODULE = module_path("app_commentary_view.js")


HARNESS = r"""
const doc = (() => {
  function make(tag) {
    const classes = new Set();
    const el = {
      tag: tag || "div",
      dataset: {},
      attributes: {},
      children: [],
      parentNode: null,
      listeners: {},
      appendChild(child) { this.children.push(child); child.parentNode = this; return child; },
      insertBefore(child, before) {
        const index = this.children.indexOf(before);
        this.children.splice(index < 0 ? this.children.length : index, 0, child);
        child.parentNode = this;
        return child;
      },
      remove() {
        if (!this.parentNode) return;
        this.parentNode.children = this.parentNode.children.filter((item) => item !== this);
        this.parentNode = null;
      },
      contains(candidate) {
        if (candidate === this) return true;
        return this.children.some((child) => child.contains(candidate));
      },
      setAttribute(name, value) { this.attributes[name] = String(value); },
      getAttribute(name) { return Object.prototype.hasOwnProperty.call(this.attributes, name) ? this.attributes[name] : null; },
      removeAttribute(name) { delete this.attributes[name]; },
      addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); },
      removeEventListener() {},
      closest(selector) {
        const name = selector.replace(/^\./, "");
        let current = this;
        while (current) {
          if (current.classList && current.classList.contains(name)) return current;
          current = current.parentNode;
        }
        return null;
      },
      querySelectorAll(selector) { return walk(this, selector); },
      querySelector(selector) { return walk(this, selector)[0] || null; },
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
    let ownText = "";
    Object.defineProperty(el, "textContent", {
      get() { return ownText + this.children.map((child) => child.textContent).join(""); },
      set(value) { ownText = String(value); this.children = []; },
    });
    Object.defineProperty(el, "className", {
      get() { return Array.from(classes).join(" "); },
      set(value) { classes.clear(); String(value).split(/\s+/).filter(Boolean).forEach((name) => classes.add(name)); },
    });
    return el;
  }
  function matchesChain(el, parts) {
    if (!el.classList || !el.classList.contains(parts[parts.length - 1])) return false;
    const remaining = parts.slice(0, -1);
    let current = el.parentNode;
    while (remaining.length && current) {
      if (current.classList && current.classList.contains(remaining[remaining.length - 1])) remaining.pop();
      current = current.parentNode;
    }
    return remaining.length === 0;
  }
  function walk(root, selector) {
    const parts = String(selector).trim().split(/\s+/).map((part) => part.replace(/^\./, ""));
    const found = [];
    (function visit(node) {
      for (const child of node.children) {
        if (matchesChain(child, parts)) found.push(child);
        visit(child);
      }
    })(root);
    return found;
  }
  const documentTarget = make("document");
  documentTarget.documentElement = make("html");
  documentTarget.createElement = (tag) => make(tag);
  documentTarget.appendChild = (child) => { documentTarget.children.push(child); child.parentNode = documentTarget; return child; };
  return documentTarget;
})();

function makeState(initial) {
  const values = Object.assign({ turnOpen: false, selected: "s1" }, initial || {});
  const subscribers = {};
  return {
    values,
    get(key) { return values[key]; },
    set(key, value) { values[key] = value; },
    subscribe(key, fn) { (subscribers[key] = subscribers[key] || []).push(fn); return () => { subscribers[key] = subscribers[key].filter((item) => item !== fn); }; },
    emit(key) { (subscribers[key] || []).forEach((fn) => fn()); },
  };
}

function msgRow(options) {
  const row = doc.createElement("div");
  row.className = "msg-row " + options.role;
  row.dataset.role = options.role;
  if (options.ts) row.dataset.ts = String(options.ts);
  if (options.kind === "intercom") {
    row.dataset.kind = "intercom";
    row.dataset.commentary = "1";
    const text = doc.createElement("div");
    text.className = "intercom-text";
    text.textContent = options.text || "";
    row.appendChild(text);
    return row;
  }
  if (options.messageClass) {
    row.dataset.messageClass = options.messageClass;
    if (options.messageClass === "commentary") row.dataset.commentary = "1";
  }
  const shell = doc.createElement("div");
  shell.className = "msg-shell " + options.role;
  const bubble = doc.createElement("div");
  bubble.className = "msg " + options.role;
  const md = doc.createElement("div");
  md.className = "md";
  md.textContent = options.text || "";
  bubble.appendChild(md);
  shell.appendChild(bubble);
  row.appendChild(shell);
  return row;
}

function stubs(root) {
  return root.querySelectorAll(".commentary-stub").map((stub) => ({
    count: Number(stub.dataset.count),
    text: stub.textContent,
    label: stub.getAttribute("aria-label"),
    live: stub.children.some((child) => child.className === "stubLive"),
  }));
}

function hiddenRows(root) {
  return root.querySelectorAll(".msg-row").filter((row) => row.getAttribute("data-commentary-hidden") === "1").length;
}

function build(options) {
  const state = makeState(options.state);
  const root = doc.createElement("div");
  root.className = "chatInner";
  const rows = [];
  for (const spec of options.rows) {
    const row = msgRow(spec);
    root.appendChild(row);
    rows.push(row);
  }
  const button = doc.createElement("button");
  button.className = "icon-btn";
  let mode = options.storedMode || null;
  const storage = {
    get: () => mode,
    set: (_key, value) => { mode = value; },
  };
  const commitListeners = [];
  const appEvents = [];
  const controller = ctx.window.CodoxearCommentaryView.createCommentaryViewController({
    root,
    documentTarget: doc,
    sessionState: state,
    button,
    time24: (date) => {
      const hours = String(date.getHours()).padStart(2, "0");
      const minutes = String(date.getMinutes()).padStart(2, "0");
      return hours + ":" + minutes;
    },
    storageGetItem: storage.get,
    storageSetItem: storage.set,
    subscribeTranscriptCommit: (fn) => { commitListeners.push(fn); return () => {}; },
    addAppEvent: (target, type, handler, capture) => { appEvents.push({ target, type, handler, capture }); return handler; },
    isModalOpen: () => false,
  });
  return { controller, root, rows, button, state, storage, commitListeners, appEvents, mode: () => mode };
}

const out = {};

// 1. Hidden by default: the run collapses before anything is clicked.
{
  const f = build({ rows: [
    { role: "user", text: "do the thing" },
    { role: "assistant", messageClass: "commentary", text: "first note", ts: 1000 },
    { role: "assistant", messageClass: "commentary", text: "second note", ts: 1060 },
    { role: "assistant", messageClass: "final_response", text: "the answer", ts: 1120 },
  ] });
  out.defaultHidden = {
    mode: f.controller.mode(),
    attribute: doc.documentElement.dataset.commentary,
    stubs: stubs(f.root),
    hidden: hiddenRows(f.root),
    pressed: f.button.getAttribute("aria-pressed"),
    answerVisible: f.rows[3].getAttribute("data-commentary-hidden") !== "1",
  };

  // 2. Toggling shows every row and persists the choice.
  f.controller.toggle();
  out.shownAfterToggle = {
    mode: f.controller.mode(),
    persisted: f.mode(),
    attribute: doc.documentElement.dataset.commentary,
    stubs: stubs(f.root).length,
    hidden: hiddenRows(f.root),
    pressed: f.button.getAttribute("aria-pressed"),
  };

  // 3. Hiding again, then expanding one run shows exactly that run.
  f.controller.setMode("hidden");
  const stub = f.root.querySelectorAll(".commentary-stub")[0];
  const rootClick = f.appEvents.find((e) => e.type === "click" && e.target === f.root);
  rootClick.handler({ target: stub, preventDefault() {}, });
  out.expandedRun = { stubs: stubs(f.root), hidden: hiddenRows(f.root) };

  // 4. Turning commentary back on restores every row.
  f.controller.setMode("shown");
  out.restored = { stubs: stubs(f.root).length, hidden: hiddenRows(f.root) };
}

// 5. A turn that ends without a final answer must not stay collapsed.
{
  const f = build({ state: { turnOpen: true }, rows: [
    { role: "user", text: "go" },
    { role: "assistant", messageClass: "commentary", text: "working on it", ts: 1000 },
  ] });
  f.controller.setMode("hidden");
  out.openTurn = { stubs: stubs(f.root), hidden: hiddenRows(f.root) };
  // The turn closes with no answer of its own (the answer was the commentary).
  f.state.set("turnOpen", false);
  f.state.emit("turnOpen");
  out.closedTurnWithoutAnswer = { stubs: stubs(f.root).length, hidden: hiddenRows(f.root) };
}

// 6. A closed turn that does have an answer stays hidden; so does an older turn.
{
  const f = build({ rows: [
    { role: "user", text: "one" },
    { role: "assistant", messageClass: "commentary", text: "note a", ts: 1000 },
    { role: "assistant", messageClass: "final_response", text: "answer a", ts: 1010 },
    { role: "user", text: "two" },
    { role: "assistant", messageClass: "commentary", text: "note b", ts: 1020 },
    { role: "assistant", messageClass: "final_response", text: "answer b", ts: 1030 },
  ] });
  f.controller.setMode("hidden");
  out.twoClosedTurns = { stubs: stubs(f.root), hidden: hiddenRows(f.root) };
}

// 7. A search hit inside hidden commentary reveals its run.
{
  const f = build({ rows: [
    { role: "user", text: "q" },
    { role: "assistant", messageClass: "commentary", text: "needle lives here", ts: 1000 },
    { role: "assistant", messageClass: "final_response", text: "answer", ts: 1010 },
  ] });
  f.controller.setMode("hidden");
  const before = hiddenRows(f.root);
  f.rows[1].classList.add("chat-search-hit");
  f.controller.reconcile();
  out.searchReveal = { before, after: hiddenRows(f.root), stubs: stubs(f.root).length };
}

// 8. A stored hidden preference is honored at construction.
{
  const f = build({ storedMode: "hidden", rows: [
    { role: "user", text: "q" },
    { role: "assistant", messageClass: "commentary", text: "note", ts: 1000 },
    { role: "assistant", messageClass: "final_response", text: "answer", ts: 1010 },
  ] });
  out.storedHidden = { mode: f.controller.mode(), hidden: hiddenRows(f.root), stubs: stubs(f.root).length };
}

// Intercom forms a separate, hideable run even without a final answer.
{
  const f = build({ state: { turnOpen: false }, rows: [
    { role: "assistant", messageClass: "commentary", text: "note", ts: 1000 },
    { role: "system", kind: "intercom", text: "first", ts: 1010 },
    { role: "system", kind: "intercom", text: "second", ts: 1020 },
  ] });
  out.intercom = { hidden: hiddenRows(f.root), stubs: stubs(f.root) };
}

// 9. The button is unavailable until a session is selected.
{
  const f = build({ state: { selected: null }, rows: [] });
  const atStart = f.button.disabled;
  f.state.set("selected", "s1");
  f.state.emit("selected");
  out.availability = { atStart, afterSelect: f.button.disabled };
}

console.log(JSON.stringify(out));
"""


def _run() -> dict:
    source = MODULE.read_text(encoding="utf-8")
    js = (
        "const vm = require('vm');\n"
        "const ctx = { window: {}, console, Date, URL, encodeURIComponent };\n"
        "vm.createContext(ctx);\n"
        "vm.runInContext(" + json.dumps(source) + ", ctx);\n"
        + HARNESS
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".js", encoding="utf-8") as script:
        script.write(js)
        script.flush()
        proc = subprocess.run(["node", script.name], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return json.loads(proc.stdout)


def test_hidden_by_default_collapses_the_run_and_keeps_the_answer() -> None:
    out = _run()["defaultHidden"]
    assert out["mode"] == "hidden"
    assert out["attribute"] == "hidden"
    assert out["pressed"] == "false"
    assert out["answerVisible"] is True
    assert out["hidden"] == 2
    assert len(out["stubs"]) == 1
    stub = out["stubs"][0]
    assert stub["count"] == 2
    assert "2 commentary" in stub["text"]
    assert "second note" in stub["text"]
    assert "show" in stub["label"]
    assert stub["live"] is False


def test_toggling_shows_every_row_and_persists_the_choice() -> None:
    out = _run()["shownAfterToggle"]
    assert out["mode"] == "shown"
    assert out["persisted"] == "shown"
    assert out["attribute"] == "shown"
    assert out["stubs"] == 0
    assert out["hidden"] == 0
    assert out["pressed"] == "true"


def test_expanding_one_run_reveals_only_that_run() -> None:
    out = _run()["expandedRun"]
    # The single run expanded: rows visible, but the stub stays as the closer.
    assert out["hidden"] == 0
    assert len(out["stubs"]) == 1


def test_switching_back_to_shown_restores_every_row() -> None:
    out = _run()["restored"]
    assert out["stubs"] == 0
    assert out["hidden"] == 0


def test_open_turn_is_hidden_with_a_live_stub() -> None:
    out = _run()
    assert out["openTurn"]["hidden"] == 1
    assert out["openTurn"]["stubs"][0]["live"] is True


def test_a_turn_that_closes_without_an_answer_reveals_its_run() -> None:
    out = _run()["closedTurnWithoutAnswer"]
    assert out["stubs"] == 0
    assert out["hidden"] == 0


def test_closed_turns_with_answers_collapse_per_turn() -> None:
    out = _run()["twoClosedTurns"]
    assert out["hidden"] == 2
    assert len(out["stubs"]) == 2
    assert [stub["count"] for stub in out["stubs"]] == [1, 1]


def test_a_search_hit_reveals_its_hidden_run() -> None:
    out = _run()["searchReveal"]
    assert out["before"] == 1
    assert out["after"] == 0
    # The stub stays as the run's control, now in its expanded state.
    assert out["stubs"] == 1


def test_stored_hidden_preference_applies_at_construction() -> None:
    out = _run()["storedHidden"]
    assert out["mode"] == "hidden"
    assert out["hidden"] == 1
    assert out["stubs"] == 1


def test_intercom_has_its_own_stub_even_without_an_answer() -> None:
    out = _run()["intercom"]
    assert out["hidden"] == 2
    assert len(out["stubs"]) == 1
    assert "2 intercom" in out["stubs"][0]["text"]
    assert "second" in out["stubs"][0]["text"]


def test_button_follows_selection() -> None:
    out = _run()["availability"]
    assert out["atStart"] is True
    assert out["afterSelect"] is False
