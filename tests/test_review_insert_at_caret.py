"""Behavioral coverage for moving review comments into the composer draft.

"Edit as text" inserts the formatted comment block at the composer caret instead
of appending it to the draft, so a draft the user already shaped keeps its
structure. These tests execute the shipped composer controller in a Node VM
against a textarea that models value + selection, and the shipped review tray
against stubbed DOM nodes.
"""
from __future__ import annotations

from frontend_module_loader import module_path

import json
import subprocess
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODAL_SOURCE = (module_path("app_modal.js")).read_text(encoding="utf-8")
SESSION_HELPERS_SOURCE = (module_path("app_session_helpers.js")).read_text(encoding="utf-8")
SESSION_STATE_SOURCE = (module_path("app_session_state.js")).read_text(encoding="utf-8")
SESSION_CATALOG_SOURCE = (module_path("app_session_catalog.js")).read_text(encoding="utf-8")
COMPOSER_SOURCE = (module_path("app_composer.js")).read_text(encoding="utf-8")

BLOCK = "comments/questions on previous responses:\n\n> Full jitter\n\ncomment: Why?\n"


def run_node(script: str, timeout: int = 20) -> str:
    completed = subprocess.run(
        ["node", "-"], check=True, input=script, capture_output=True, text=True, timeout=timeout
    )
    return completed.stdout


def composer_scenarios() -> dict:
    script = "(async () => {\n" + textwrap.dedent(
        f"""
        const vm = require("vm");
        const ctx = {{
          HTMLElement: function HTMLElement() {{}},
          Event: function Event(type, options) {{ this.type = type; this.options = options; }},
          console,
          document: {{ activeElement: null, querySelector: () => null, documentElement: {{}}, body: {{}} }},
          window: {{ innerWidth: 1200, innerHeight: 800, addEventListener() {{}}, removeEventListener() {{}} }},
        }};
        vm.createContext(ctx);
        vm.runInContext({json.dumps(MODAL_SOURCE)}, ctx, {{ filename: "app_modal.js" }});
        vm.runInContext({json.dumps(SESSION_HELPERS_SOURCE)}, ctx, {{ filename: "app_session_helpers.js" }});
        vm.runInContext({json.dumps(SESSION_STATE_SOURCE)}, ctx, {{ filename: "app_session_state.js" }});
        vm.runInContext({json.dumps(SESSION_CATALOG_SOURCE)}, ctx, {{ filename: "app_session_catalog.js" }});
        vm.runInContext({json.dumps(COMPOSER_SOURCE)}, ctx, {{ filename: "app_composer.js" }});

        const noop = () => {{}};

        function node(extra = {{}}) {{
          const listeners = new Map();
          const classes = new Set();
          return {{
            style: {{}}, value: "", textContent: "", title: "", disabled: false,
            scrollHeight: 32, children: [], attrs: {{}},
            classList: {{
              toggle(name, enabled = null) {{
                const on = enabled === null ? !classes.has(name) : Boolean(enabled);
                if (on) classes.add(name); else classes.delete(name);
                return on;
              }},
              add(name) {{ classes.add(name); }},
              remove(name) {{ classes.delete(name); }},
              contains(name) {{ return classes.has(name); }},
            }},
            addEventListener(type, handler) {{ listeners.set(type, handler); }},
            removeEventListener(type) {{ listeners.delete(type); }},
            emit(type, event = {{}}) {{ return listeners.get(type)?.(event); }},
            setAttribute(name, value) {{ this.attrs[name] = String(value); }},
            getAttribute(name) {{ return Object.prototype.hasOwnProperty.call(this.attrs, name) ? this.attrs[name] : null; }},
            removeAttribute(name) {{ delete this.attrs[name]; }},
            appendChild(child) {{ this.children.push(child); return child; }},
            focus() {{}}, blur() {{}},
            getBoundingClientRect() {{ return {{ top: 0, left: 0, right: 40, bottom: 20, width: 40, height: 20 }}; }},
            ...extra,
          }};
        }}

        function textareaNode() {{
          const el = node();
          el.value = "";
          el.selectionStart = 0;
          el.selectionEnd = 0;
          el.setSelectionRange = function (start, end) {{
            this.selectionStart = start;
            this.selectionEnd = end;
          }};
          return el;
        }}

        const stored = new Map();
        const composerHarness = () => {{
          const textarea = textareaNode();
          const sessionState = ctx.window.CodoxearSessionState.createSessionState({{ consoleError: noop }});
          sessionState.set("selected", "sid");
          const sessionCatalog = ctx.window.CodoxearSessionCatalog.createSessionCatalog({{ consoleError: noop }});
          sessionCatalog.set("latestSessions", [{{ session_id: "sid", launch_state: "ready" }}]);
          const controller = ctx.window.CodoxearComposer.createComposerController({{
            form: node(), textarea, msgPh: node(), sendBtn: node(),
            sendChoice: node(), sendChoiceBackdrop: node(), sendChoiceNowBtn: node(),
            sendChoiceLaterBtn: node(), sendChoiceCancelBtn: node(),
            sessionCatalog, sessionLaunchFailed: () => false, sessionState,
            getStagedAttachments: () => [], api: async () => ({{}}), setToast: noop,
            setPollFastUntilMs: noop, kickPoll: noop,
            sendText: async () => true, enqueueComposerText: async () => true,
            prepareModalOpen: noop, afterModalVisibilityChanged: noop, restoreModalFocus: noop,
            storageGetItem: (key) => stored.has(key) ? stored.get(key) : null,
            storageSetItem: (key, value) => {{ stored.set(key, value); }},
            storageRemoveItem: (key) => {{ stored.delete(key); }},
            requestFrame: (callback) => callback(),
            getComputedStyle: () => ({{ minHeight: "32px" }}),
            activeElement: () => null, isHTMLElement: () => false,
          }});
          return {{ controller, textarea }};
        }};

        const block = {json.dumps(BLOCK)};
        const cases = {{}};

        // An empty draft receives the block alone, and the caret ends after it
        // rather than on a trailing blank line.
        const empty = composerHarness();
        cases.empty = {{
          value: empty.controller.insertComposerText("sid", block),
          caret: empty.textarea.selectionStart,
          end: empty.textarea.selectionEnd,
          textareaValue: empty.textarea.value,
        }};

        // A caret at the start of a non-empty draft puts the block first and
        // keeps the draft a paragraph below it.
        const leading = composerHarness();
        leading.textarea.value = "Please also cap the jitter.";
        leading.textarea.setSelectionRange(0, 0);
        cases.leading = {{
          value: leading.controller.insertComposerText("sid", block),
          caret: leading.textarea.selectionStart,
        }};

        // A caret in the middle of a line splits the draft, and the caret stays
        // adjacent to the text that followed it.
        const middle = composerHarness();
        middle.textarea.value = "ALPHA BETA";
        middle.textarea.setSelectionRange(6, 6);
        cases.middle = {{
          value: middle.controller.insertComposerText("sid", block),
          caret: middle.textarea.selectionStart,
        }};

        // A selection is replaced by the block; nothing is duplicated.
        const selected = composerHarness();
        selected.textarea.value = "DROP THIS keep this";
        selected.textarea.setSelectionRange(0, 10);
        cases.selected = {{
          value: selected.controller.insertComposerText("sid", block),
          caret: selected.textarea.selectionStart,
        }};

        // A caret at the start of an empty line needs only the one newline it
        // is missing to make the paragraph break.
        const lineStart = composerHarness();
        lineStart.textarea.value = "TOP\\nBOTTOM";
        lineStart.textarea.setSelectionRange(4, 4);
        cases.lineStart = {{
          value: lineStart.controller.insertComposerText("sid", block),
        }};

        // A caret past the end of the draft (a stale offset) appends instead of
        // throwing.
        const stale = composerHarness();
        stale.textarea.value = "tail";
        stale.textarea.setSelectionRange(999, 999);
        cases.stale = {{
          value: stale.controller.insertComposerText("sid", block),
        }};

        // The inserted draft is persisted as the session's draft, so a reload
        // keeps exactly what the composer shows.
        const persisted = composerHarness();
        persisted.controller.insertComposerText("sid", block);
        cases.persisted = {{
          draft: stored.get("codexweb.draft.sid") ?? null,
          keys: [...stored.keys()],
        }};

        // Without a session there is nothing to insert into.
        const noSession = composerHarness();
        cases.noSession = {{
          value: noSession.controller.insertComposerText(null, block),
          textareaValue: noSession.textarea.value,
        }};

        process.stdout.write(JSON.stringify(cases));
        """
    ) + "\n})().catch((error) => { console.error(error); process.exit(1); });\n"
    return json.loads(run_node(script))


def test_edit_as_text_inserts_the_block_at_the_caret_without_appending() -> None:
    cases = composer_scenarios()

    # Empty draft: the block alone, trimmed of its trailing newline, caret after it.
    assert cases["empty"]["textareaValue"] == BLOCK.rstrip("\n")
    assert cases["empty"]["caret"] == len(BLOCK.rstrip("\n"))
    assert cases["empty"]["end"] == len(BLOCK.rstrip("\n"))

    # Caret at the top of a draft: block first, one blank line, then the draft.
    assert cases["leading"]["value"] == BLOCK.rstrip("\n") + "\n\nPlease also cap the jitter."
    assert cases["leading"]["caret"] == len(BLOCK.rstrip("\n"))

    # Caret mid-line: nothing is appended at the end, the draft continues below.
    assert cases["middle"]["value"] == "ALPHA \n\n" + BLOCK.rstrip("\n") + "\n\nBETA"
    assert cases["middle"]["caret"] == len("ALPHA \n\n") + len(BLOCK.rstrip("\n"))

    # A selection is replaced, never concatenated.
    assert cases["selected"]["value"] == BLOCK.rstrip("\n") + "\n\nkeep this"
    assert cases["selected"]["caret"] == len(BLOCK.rstrip("\n"))

    # A caret already at a fresh line only needs the missing newline.
    assert cases["lineStart"]["value"] == "TOP\n\n" + BLOCK.rstrip("\n") + "\n\nBOTTOM"

    # A stale offset cannot throw and cannot lose the block.
    assert cases["stale"]["value"] == "tail\n\n" + BLOCK.rstrip("\n")


def test_edit_as_text_persists_the_resulting_draft_and_refuses_without_a_session() -> None:
    cases = composer_scenarios()

    assert any("sid" in key for key in cases["persisted"]["keys"])
    assert cases["persisted"]["draft"] == BLOCK.rstrip("\n")
    assert cases["noSession"] == {"value": None, "textareaValue": ""}


TRAY_SCENARIOS = r"""
import { createReviewTrayController } from './app_review_tray.js';
import { createReviewCommentsStore } from './app_review_comments_store.js';

// Minimal DOM: the tray builds and discards real nodes, so the stub carries
// exactly the surfaces it touches (children, listeners, classList, inline
// style, boxes) plus a click dispatcher.
function makeNode(tag = 'div') {
  const listeners = new Map();
  const classes = new Set();
  const node = {
    tagName: String(tag).toUpperCase(), parentNode: null,
    children: [], attrs: {}, style: {}, textContent: '', className: '', id: '',
    hidden: false, focused: false, offsetWidth: 260, offsetHeight: 200,
    classList: {
      toggle(name, on) { if (on) classes.add(name); else classes.delete(name); },
      add(name) { classes.add(name); },
      remove(name) { classes.delete(name); },
      contains(name) { return classes.has(name); },
    },
    setAttribute(name, value) { this.attrs[name] = String(value); },
    getAttribute(name) { return Object.prototype.hasOwnProperty.call(this.attrs, name) ? this.attrs[name] : null; },
    appendChild(child) { child.parentNode = node; node.children.push(child); return child; },
    append(...items) { for (const item of items) node.appendChild(item); },
    remove() {
      const parent = node.parentNode;
      if (!parent) return;
      const at = parent.children.indexOf(node);
      if (at >= 0) parent.children.splice(at, 1);
      node.parentNode = null;
    },
    addEventListener(type, handler) { listeners.set(type, handler); },
    removeEventListener(type) { listeners.delete(type); },
    dispatch(type, event = {}) { listeners.get(type)?.({ target: node, ...event }); },
    click() { node.onclick?.(); node.dispatch('click'); },
    focus() { node.focused = true; },
    getBoundingClientRect() { return { top: 0, left: 0, right: 60, bottom: 24, width: 60, height: 24 }; },
    closest() { return null; },
    querySelector() { return null; },
    get lastElementChild() { return node.children[node.children.length - 1] || null; },
    set innerHTML(_value) { node.children = [makeNode('span')]; },
    get innerHTML() { return ''; },
  };
  return node;
}

function find(node, predicate) {
  if (predicate(node)) return node;
  for (const child of node.children) {
    const hit = find(child, predicate);
    if (hit) return hit;
  }
  return null;
}

const documentStub = {
  body: makeNode('body'),
  createElement: (tag) => makeNode(tag),
  addEventListener() {},
  removeEventListener() {},
};
globalThis.document = documentStub;

const sessionState = { get: () => 'sid', subscribe: () => () => {} };
const DRAFTS = [
  { sessionId: 'sid', source: 'transcript', quote: 'Full jitter', comment: 'Why?', anchor: {passages: [{timestamp: 1}]} },
  { sessionId: 'sid', source: 'file', path: '/tmp/a.md', quote: 'await sleep(delay);', comment: 'Cap this.', anchor: {line: 17} },
];

// Build one tray over the real store, the way application composition does,
// with the composer replaced by the insert seam the tray must call.
function build({ composerChangedAfterInsert = false } = {}) {
  const store = createReviewCommentsStore({ storageGetItem: () => null, storageSetItem: () => {} });
  for (const draft of DRAFTS) store.add(draft);
  const seen = { inserts: [], drafts: [], undos: [], toasts: [], focused: 0, cleared: [], restored: [] };
  let composerText = 'ALPHA BETA';
  const seams = {
    insertComposerText: (sessionId, text) => {
      seen.inserts.push([sessionId, text]);
      // The composer owns caret placement; this stand-in reports the value it
      // produced, which is what Undo must compare the live draft against.
      const inserted = text.trimEnd();
      composerText = composerChangedAfterInsert ? inserted + ' edited afterwards' : inserted;
      return inserted;
    },
    setComposerDraft: (sessionId, text) => {
      seen.drafts.push([sessionId, text]);
      composerText = text;
    },
  };
  const trayStore = {
    get: (sessionId) => store.get(sessionId),
    subscribe: (fn) => store.subscribe(fn),
    remove: (id) => store.remove(id),
    clear: (sessionId) => { seen.cleared.push(store.get(sessionId).map((item) => item.id)); return store.clear(sessionId); },
    restoreItems: (items) => { seen.restored.push(items.map((item) => item.id)); return store.restoreItems(items); },
  };
  const tray = createReviewTrayController({
    stagedTray: makeNode('div'),
    showToastAction: (message, label, action) => { seen.undos.push({ message, label, action }); },
    store: trayStore,
    sessionState,
    setComposerDraft: seams.setComposerDraft,
    insertComposerText: seams.insertComposerText,
    getComposerText: () => composerText,
    focusComposer: () => { seen.focused += 1; },
    setToast: (message) => seen.toasts.push(message),
    confirmAction: async () => true,
    jumpToItem: async () => true,
    prepareInsert: async () => true,
    addAppEvent: () => {},
    documentTarget: documentStub,
    windowTarget: { innerWidth: 1200, innerHeight: 900 },
  });
  return { tray, store, seen, composer: () => composerText };
}

// insertComments awaits prepareInsert; drain microtasks so the assertion does
// not depend on a wall-clock timer turn.
const settled = () => Promise.resolve().then(() => Promise.resolve()).then(() => Promise.resolve());
const previousText = 'ALPHA BETA';

// 1. "Edit as text" hands the formatted block to the insert seam (the composer
//    places it at the caret) and clears the drafts without replacing the draft.
const first = build();
first.tray.open();
const panel = documentStub.body.children[documentStub.body.children.length - 1];
assert.ok(panel, 'review panel did not open');
const insertButton = find(panel, (node) => node.textContent === 'Edit as text');
assert.ok(insertButton, 'review panel has no Edit as text button');
insertButton.click();
await settled();
assert.deepEqual(first.seen.inserts.map(([sessionId]) => sessionId), ['sid']);
const block = first.seen.inserts[0][1];
assert.ok(block.startsWith('comments/questions on previous responses:'), block);
assert.ok(block.includes('> Full jitter'), block);
assert.ok(block.includes('comments/questions on /tmp/a.md:'), block);
assert.equal(block.endsWith('\n'), true, 'tray passes the formatter output verbatim');
assert.deepEqual(first.seen.drafts, [], 'insert must not replace the composer draft');
assert.equal(first.seen.cleared.length, 1);
const clearedIds = first.seen.cleared[0];
assert.equal(clearedIds.length, 2);
assert.notEqual(clearedIds[0], clearedIds[1]);
assert.equal(first.store.get('sid').length, 0);
assert.equal(first.seen.focused, 1);
assert.equal(first.seen.undos.length, 1);
assert.equal(first.seen.undos[0].message, 'Comments moved to composer');

// Undo restores the previous draft and the comments it consumed.
first.seen.undos[0].action();
assert.deepEqual(first.seen.drafts, [['sid', previousText]]);
assert.deepEqual(first.seen.restored, [clearedIds]);
assert.equal(first.store.get('sid').length, 2);
assert.deepEqual(first.seen.toasts, []);

// 2. A composer that changed after the insert is never clobbered by Undo: the
//    comments stay where they were moved to.
const second = build({ composerChangedAfterInsert: true });
second.tray.open();
const secondPanel = documentStub.body.children[documentStub.body.children.length - 1];
find(secondPanel, (node) => node.textContent === 'Edit as text').click();
await settled();
second.seen.undos[0].action();
assert.deepEqual(second.seen.drafts, []);
assert.deepEqual(second.seen.restored, []);
assert.deepEqual(second.seen.toasts, ['Composer changed; comments remain in its text']);
assert.equal(second.store.get('sid').length, 0);
"""


def test_edit_as_text_inserts_at_the_caret_and_undo_restores_the_draft() -> None:
    from test_review_comments import run_review_vm

    run_review_vm(TRAY_SCENARIOS)
