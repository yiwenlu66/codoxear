"""Execute the path runtime and composer's DOM interactions in a Node VM."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from frontend_module_loader import module_path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [module_path(name).read_text(encoding="utf-8") for name in (
    "app_file_helpers.js", "app_path_completion.js", "app_session_state.js",
    "app_session_catalog.js", "app_composer.js",
)]

HARNESS = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const timers = new Map();
let nextTimer = 0;
const schedule = (callback, delay) => { timers.set(++nextTimer, { callback, delay }); return nextTimer; };
const cancel = (id) => timers.delete(id);
const ctx = { window: {}, console, AbortController, setTimeout: schedule, clearTimeout: cancel };
vm.createContext(ctx);
for (const source of SOURCES) vm.runInContext(source, ctx);
const plain = (value) => JSON.parse(JSON.stringify(value));
async function flush() {
  const scheduled = [...timers.values()]; timers.clear();
  for (const { callback, delay } of scheduled) { assert.equal(delay, 120); await callback(); }
}
function node() {
  const listeners = new Map();
  const attributes = new Map();
  const classes = new Set();
  let text = '';
  return {
    style: {}, value: '', title: '', disabled: false, scrollHeight: 32,
    selectionStart: 0, selectionEnd: 0, children: [], className: '',
    classList: { toggle(name, on) { if (on) classes.add(name); else classes.delete(name); } },
    addEventListener(type, callback) { listeners.set(type, callback); },
    removeEventListener(type) { listeners.delete(type); },
    emit(type, event = {}) { return listeners.get(type)?.(event); },
    listenerCount() { return listeners.size; },
    setAttribute(key, value) { attributes.set(key, String(value)); },
    getAttribute(key) { return attributes.get(key); },
    removeAttribute(key) { attributes.delete(key); },
    set innerHTML(value) { text = ''; this.children = []; },
    get textContent() { return text + this.children.map((child) => child.textContent).join(''); },
    set textContent(value) { text = value; this.children = []; },
    appendChild(child) { this.children.push(child); return child; },
    setSelectionRange(start, end) { this.selectionStart = start; this.selectionEnd = end; },
    focus() { ctx.document.activeElement = this; },
    blur() { ctx.document.activeElement = null; },
    scrollIntoView() {},
  };
}
ctx.document = {
  activeElement: null,
  createElement: () => node(),
  createTextNode: (text) => ({ textContent: text }),
};
const noop = () => {};
const listing = (entries, dir = '/work') => ({ ok: true, entries, dir, truncated: false });
const peer = (overrides = {}) => ({
  id: '11111111-1111-4111-8111-111111111111', short_id: '1111aaaa', name: 'alpha',
  label: 'alpha', completion: 'alpha', completion_kind: 'name', cwd: '/work', same_cwd: true,
  model: 'provider/model', status: 'idle', ...overrides,
});
const mentionListing = ({ entries = [], peers = [], peersStatus = 'ok', peersTruncated = false, dir = '/work', truncated = false } = {}) => ({
  ok: true, entries, dir, truncated, peers, peers_status: peersStatus, peers_truncated: peersTruncated,
});
const directory = { name: 'src space', completion: './src space/', is_dir: true };
const file = { name: 'read me.md', completion: './src space/read me.md', is_dir: false };
function harness(respond = () => listing([directory])) {
  const textarea = node(), modelPicker = node(), form = node();
  const storage = new Map(), edited = [], requests = [], sent = [], queued = [];
  const sessionState = ctx.window.CodoxearSessionState.createSessionState({ consoleError: noop });
  sessionState.set('selected', 'sid');
  const sessionCatalog = ctx.window.CodoxearSessionCatalog.createSessionCatalog({ consoleError: noop });
  sessionCatalog.set('latestSessions', [{ session_id: 'sid', agent_backend: 'pi', slash_commands: [{ name: 'help', description: 'Help' }] }]);
  const controller = ctx.window.CodoxearComposer.createComposerController({
    form, textarea, modelPicker, msgPh: node(), sendBtn: node(), sendChoice: node(),
    sendChoiceBackdrop: node(), sendChoiceNowBtn: node(), sendChoiceLaterBtn: node(), sendChoiceCancelBtn: node(),
    sessionState, sessionCatalog, sessionLaunchFailed: () => false, getStagedAttachments: () => [],
    api: async (url, options) => { requests.push({ url, options }); return respond(url); },
    setToast: noop, setPollFastUntilMs: noop, kickPoll: noop,
    sendText: async (text) => { sent.push(text); return true; }, enqueueComposerText: async (text) => { queued.push(text); return true; },
    prepareModalOpen: noop, afterModalVisibilityChanged: noop, restoreModalFocus: noop,
    storageGetItem: (key) => storage.get(key), storageSetItem: (key, value) => storage.set(key, value),
    storageRemoveItem: (key) => storage.delete(key), onDraftEdited: (value) => edited.push(value),
    getComputedStyle: () => ({ minHeight: '32px' }), requestFrame: (callback) => callback(),
  });
  const type = async (value, caret = value.length) => {
    textarea.value = value; textarea.setSelectionRange(caret, caret); textarea.focus();
    textarea.emit('input'); await flush();
  };
  const key = (key, extra = {}) => {
    const event = { key, prevented: false, preventDefault() { this.prevented = true; }, stopPropagation() {}, ...extra };
    textarea.emit('keydown', event); textarea.emit('keyup', event); return event;
  };
  const options = () => modelPicker.children.filter((child) => child.getAttribute('role') === 'option');
  const open = () => modelPicker.style.display === 'block';
  return { textarea, modelPicker, controller, sessionState, storage, edited, requests, sent, queued, type, key, options, open };
}
"""


def run_js(body: str) -> None:
    script = "const SOURCES = " + json.dumps(SOURCES) + ";\n" + HARNESS
    script += "\n(async () => {\n" + body + "\n})().catch((error) => { console.error(error); process.exit(1); });"
    # The complete VM program can exceed Linux's per-argument limit even when
    # total argv fits ARG_MAX. Keep every source and assertion; stream via stdin.
    result = subprocess.run(["node", "-"], input=script, cwd=ROOT, text=True, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(("value", "caret", "expected"), [
    ("./", 2, {"start": 0, "end": 2, "token": "./"}),
    ("/", 1, None),
    ("/tmp", 4, None),
    ("read /tmp", 9, {"start": 5, "end": 9, "token": "/tmp"}),
    ("https://x", 9, None),
    ("a/b", 3, None),
    ("see ./file.txt end", 8, {"start": 4, "end": 14, "token": "./file.txt"}),
    ("../x", 4, {"start": 0, "end": 4, "token": "../x"}),
    ("~/x", 3, {"start": 0, "end": 3, "token": "~/x"}),
    ("a\t./b\nc", 5, {"start": 2, "end": 5, "token": "./b"}),
    ("a ./b ", 6, None),
    ("a\n/tmp", 6, {"start": 2, "end": 6, "token": "/tmp"}),
    # A mention anchors at its own `@`, including in CJK prose with no spaces.
    ("@", 1, {"start": 0, "end": 1, "token": "@"}),
    ("@", 0, {"start": 0, "end": 1, "token": "@"}),
    ("see @sr end", 7, {"start": 4, "end": 7, "token": "@sr"}),
    ("看看@sr", 5, {"start": 2, "end": 5, "token": "@sr"}),
    ("看看@sr 后", 5, {"start": 2, "end": 5, "token": "@sr"}),
    ("@~/x", 5, {"start": 0, "end": 5, "token": "@~/x"}),
    ("@src/x", 6, {"start": 0, "end": 6, "token": "@src/x"}),
    # An email local part before the `@` keeps the token inert.
    ("foo@bar", 7, None),
    ("a@b/c.txt", 9, None),
])
def test_path_token_trigger_matrix(value: str, caret: int, expected: dict | None) -> None:
    run_js(f"assert.deepEqual(plain(ctx.window.CodoxearPathCompletion.pathTokenAt({json.dumps(value)}, {caret})), {json.dumps(expected)});")


def test_runtime_anchors_spaces_debounces_aborts_and_drops_stale_responses() -> None:
    run_js(r"""
    const calls = [], changes = [];
    const runtime = ctx.window.CodoxearPathCompletion.createPathCompletionRuntime({
      api: (url, options) => new Promise((resolve) => calls.push({ url, options, resolve })),
      onChange: (state) => changes.push(plain(state)),
    });
    runtime.sync('read ./s', 8, 'sid');
    runtime.sync('read ./sr', 9, 'sid');
    assert.equal(timers.size, 1);
    assert.equal(runtime.snapshot().loading, true);
    let task = [...timers.values()][0].callback(); timers.clear();
    assert.match(calls[0].url, /path=.%2Fsr&limit=50$/);
    runtime.sync('read ./src space/', 17, 'sid');
    assert.equal(calls[0].options.signal.aborted, true);
    calls[0].resolve(listing([{ name: 'stale' }])); await task;
    assert.equal(changes.length, 0);
    task = [...timers.values()][0].callback(); timers.clear();
    calls[1].resolve({ ...listing([file], '/work/src space'), truncated: true }); await task;
    assert.equal(runtime.snapshot().entries[0].name, 'read me.md');
    assert.equal(runtime.snapshot().truncated, true);
    assert.equal(runtime.snapshot().start, 5);
    assert.equal(runtime.snapshot().token, './src space/');
    runtime.sync('read ./src space/', 17, 'sid');
    assert.equal(timers.size, 0);
    assert.equal(runtime.sync('read ./src space/', 17, 'other'), null);
    assert.equal(runtime.snapshot().open, false);
    runtime.sync('./x', 3, 'sid');
    assert.equal(runtime.sync('./x\nnext', 8, 'sid'), null);
    runtime.sync('read ./x', 8, 'sid');
    assert.equal(runtime.sync('read ./x', 4, 'sid'), null);
    runtime.sync('./x', 3, 'sid'); runtime.close();
    assert.equal(timers.size, 0);
    """)


def test_mention_completion_keeps_the_at_prefix_and_drills(tmp_path: Path) -> None:
    run_js(r"""
    const mentionDir = { name: 'src space', completion: 'src space/', is_dir: true };
    const mentionFile = { name: 'read me.md', completion: 'src space/read me.md', is_dir: false };
    const h = harness((url) => url.includes('src%20space%2F') ? listing([mentionFile], '/work/src space') : listing([mentionDir], '/work'));
    await h.type('@');
    assert.equal(h.open(), true);
    assert.match(h.requests[0].url, /file\/complete\?path=&limit=50&mention=1$/);
    assert.equal(h.modelPicker.getAttribute('aria-label'), 'Available files and intercom targets');
    assert.equal(h.modelPicker.children[0].textContent, '/work');
    assert.equal(h.options()[0].textContent, 'src space/');

    await h.type('@sr');
    assert.match(h.requests[1].url, /file\/complete\?path=sr&limit=50&mention=1$/);
    const marks = h.options()[0].children.filter((child) => child.className === 'fileMenuMatch');
    assert.equal(marks.map((child) => child.textContent).join(''), 'sr');

    h.key('Enter');
    assert.equal(h.textarea.value, '@src space/');
    await flush();
    assert.match(h.requests[2].url, /path=src%20space%2F&limit=50&mention=1$/);
    assert.equal(h.options()[0].textContent, 'read me.md');

    h.key('Enter');
    assert.equal(h.textarea.value, '@src space/read me.md');
    assert.equal(h.textarea.selectionStart, 21);
    assert.equal(h.open(), false);
    assert.equal(h.storage.get('codexweb.draft.sid'), h.textarea.value);
    assert.equal(h.edited.at(-1), h.textarea.value);
    h.controller.dispose();
    """)


def test_mention_in_cjk_prose_and_email_nontrigger() -> None:
    run_js(r"""
    const h = harness((url) => listing([{ name: 'README.md', completion: 'README.md', is_dir: false }]));
    await h.type('看看@re');
    assert.equal(h.open(), true);
    assert.match(h.requests[0].url, /path=re&limit=50&mention=1$/);
    h.key('Enter');
    assert.equal(h.textarea.value, '看看@README.md');
    assert.equal(h.open(), false);

    await h.type('foo@bar');
    assert.equal(h.open(), false);
    assert.equal(h.requests.length, 1);
    await h.type('mail@bar.com');
    assert.equal(h.open(), false);
    assert.equal(h.requests.length, 1);
    h.controller.dispose();
    """)


def test_no_match_mention_does_not_swallow_enter() -> None:
    run_js(r"""
    const h = harness(() => listing([]));
    await h.type('mail @zzz');
    assert.equal(h.open(), true);
    assert.equal(h.modelPicker.children.map((child) => child.textContent).join('|'), '/work|No matches');
    assert.equal(h.key('Enter').prevented, false);
    assert.equal(h.key('Tab').prevented, false);
    assert.equal(h.textarea.value, 'mail @zzz');
    h.key('Escape');
    assert.equal(h.open(), false);
    h.controller.dispose();
    """)


def test_typed_whitespace_ends_anchored_path_session() -> None:
    run_js(r"""
    const h = harness(() => listing([{ name: 'src', completion: './src/', is_dir: true }]));
    await h.type('./sr');
    assert.equal(h.open(), true);
    await h.type('./sr ');
    assert.equal(h.open(), false);
    assert.equal(h.requests.length, 1);
    await h.type('./sr more words');
    assert.equal(h.open(), false);
    assert.equal(h.requests.length, 1);
    await h.type('./sr more words ./re');
    assert.equal(h.open(), true);
    assert.match(h.requests[1].url, /path=.%2Fre&limit=50$/);
    h.controller.dispose();
    """)


def test_directory_then_file_acceptance_preserves_focus_saves_and_highlights() -> None:
    run_js(r"""
    const h = harness((url) => listing(url.includes('space%2F') ? [file] : [directory], '/work'));
    await h.type('read ./sr suffix', 9);
    assert.equal(h.open(), true);
    assert.equal(h.modelPicker.children[0].textContent, '/work');
    const option = h.options()[0];
    assert.equal(option.textContent, 'src space/');
    assert.equal(option.id, 'path-picker-option-0');
    assert.equal(h.textarea.getAttribute('aria-activedescendant'), option.id);
    assert.equal(option.children.filter((child) => child.className === 'fileMenuMatch').map((child) => child.textContent).join(''), 'sr');
    const pointer = { prevented: false, preventDefault() { this.prevented = true; } };
    option.onpointerdown(pointer); assert.equal(pointer.prevented, true);
    option.onclick();
    assert.equal(h.textarea.value, 'read ./src space/ suffix');
    assert.equal(h.textarea.selectionStart, 17);
    assert.equal(h.textarea.selectionEnd, 17);
    assert.equal(h.open(), true);
    assert.equal(ctx.document.activeElement, h.textarea);
    await flush();
    assert.match(h.requests[1].url, /path=.%2Fsrc%20space%2F&limit=50$/);
    h.key('Enter');
    assert.equal(h.textarea.value, 'read ./src space/read me.md suffix');
    assert.equal(h.textarea.selectionStart, 27);
    assert.equal(h.open(), false);
    assert.equal(h.storage.get('codexweb.draft.sid'), h.textarea.value);
    assert.equal(h.edited.at(-1), h.textarea.value);
    assert.equal(ctx.document.activeElement, h.textarea);
    assert.equal(h.textarea.getAttribute('role'), undefined);
    assert.deepEqual(h.sent, []);
    h.controller.dispose();
    assert.equal(h.textarea.listenerCount(), 0);
    """)


def test_tab_escape_caret_movement_and_programmatic_draft_dismissal() -> None:
    run_js(r"""
    const h = harness(() => listing([{ name: 'file', completion: './file', is_dir: false }]));
    await h.type('./fi');
    assert.equal(h.key('Tab', { isComposing: true }).prevented, false);
    assert.equal(h.open(), true);
    assert.equal(h.key('Tab').prevented, true);
    assert.equal(h.textarea.value, './file');
    assert.equal(h.open(), false);
    await h.type('read ./fi');
    h.key('Escape'); assert.equal(h.open(), false);
    await h.type('read ./fi');
    h.textarea.setSelectionRange(3, 3); h.textarea.emit('keyup', { key: 'ArrowLeft' });
    assert.equal(h.open(), false);
    await h.type('read ./fi');
    h.textarea.setSelectionRange(3, 3); h.textarea.emit('click');
    assert.equal(h.open(), false);
    await h.type('./fi');
    h.storage.set('codexweb.draft.other', './other'); h.controller.loadSessionDraft('other');
    assert.equal(h.textarea.value, './other'); assert.equal(h.open(), false);
    await h.type('./fi'); h.controller.setDraftFromServer('sid', 'server draft');
    assert.equal(h.open(), false);
    await h.type('./fi'); h.controller.clearComposer({ blur: false });
    assert.equal(h.open(), false);
    await h.type('./fi'); h.sessionState.set('selected', 'other');
    assert.equal(h.open(), false);
    h.controller.dispose();
    """)


def test_empty_failure_and_slash_command_exclusion() -> None:
    run_js(r"""
    const h = harness(() => { throw new Error('network failure'); });
    await h.type('./missing');
    assert.equal(h.open(), true);
    assert.equal(h.modelPicker.children[0].textContent, 'No matches');
    assert.equal(h.options().length, 0);
    h.key('ArrowDown'); h.key('Enter'); h.key('Tab');
    assert.equal(h.textarea.value, './missing');
    await h.type('/help');
    assert.equal(h.requests.length, 1);
    assert.equal(h.options()[0].id, 'command-picker-option-0');
    assert.equal(h.key('Tab').prevented, false);
    await h.type('https://x'); assert.equal(h.open(), false);
    await h.type('a/b'); assert.equal(h.open(), false);
    h.sessionState.set('selected', null);
    await h.type('./fi'); assert.equal(h.open(), false);
    h.controller.dispose();
    """)


def test_keyboard_navigation_skips_directory_header_and_replaces_whole_token() -> None:
    run_js(r"""
    const h = harness(() => listing([
      { name: 'one', completion: './one', is_dir: false },
      { name: 'two', completion: './two', is_dir: false },
    ]));
    await h.type('see ./original end', 8);
    h.key('ArrowDown');
    assert.equal(h.textarea.getAttribute('aria-activedescendant'), 'path-picker-option-1');
    assert.equal(h.modelPicker.children[0].getAttribute('aria-selected'), undefined);
    h.key('Enter', { isComposing: true }); assert.equal(h.open(), true);
    h.key('Enter');
    assert.equal(h.textarea.value, 'see ./two end');
    assert.equal(h.textarea.selectionStart, 9);
    assert.equal(h.open(), false);
    h.controller.dispose();
    """)


def test_mention_opt_in_request_and_atomic_peer_snapshot() -> None:
    run_js(r"""
    const calls = [], changes = [];
    const runtime = ctx.window.CodoxearPathCompletion.createPathCompletionRuntime({
      api: (url, options) => new Promise((resolve) => calls.push({ url, options, resolve })),
      onChange: (state) => changes.push(plain(state)),
    });
    runtime.sync('@al', 3, 'sid');
    let task = [...timers.values()][0].callback(); timers.clear();
    assert.equal(calls[0].url, '/api/sessions/sid/file/complete?path=al&limit=50&mention=1');
    calls[0].resolve(mentionListing({
      entries: [{ name: 'alpha.txt', completion: 'alpha.txt', is_dir: false }],
      peers: [peer({ completion: 'alpha' })],
      peersStatus: 'ok',
      peersTruncated: true,
    }));
    await task;
    // One snapshot update carries both groups: no second writer, no torn state.
    assert.equal(changes.length, 1);
    assert.equal(changes[0].mention, true);
    assert.equal(changes[0].query, 'al');
    assert.equal(changes[0].entries[0].completion, '@alpha.txt');
    assert.equal(changes[0].peers[0].completion, '@alpha');
    assert.equal(changes[0].peers[0].is_dir, false);
    assert.equal(changes[0].peersStatus, 'ok');
    assert.equal(changes[0].peersTruncated, true);
    assert.equal(plain(runtime.snapshot()).peers[0].completion, '@alpha');

    runtime.close();
    runtime.sync('read ./x', 8, 'sid');
    task = [...timers.values()][0].callback(); timers.clear();
    assert.equal(calls[1].url, '/api/sessions/sid/file/complete?path=.%2Fx&limit=50');
    assert.equal(calls[1].url.includes('mention='), false);
    calls[1].resolve({ ...listing([{ name: 'x.txt', completion: 'x.txt', is_dir: false }]), peers: [peer()], peers_status: 'ok', peers_truncated: false });
    await task;
    assert.equal(changes.length, 2);
    assert.equal(changes[1].mention, false);
    assert.deepEqual(changes[1].peers, []);
    assert.equal(changes[1].peersStatus, '');
    assert.equal(changes[1].entries[0].completion, 'x.txt');
    """)


def test_path_triggers_never_opt_into_or_render_peers() -> None:
    run_js(r"""
    for (const [value, caret] of [['./sr', 4], ['../sr', 5], ['~/sr', 4], ['see /sr', 7]]) {
      const h = harness(() => ({ ...listing([directory]), peers: [peer()], peers_status: 'ok', peers_truncated: false }));
      await h.type(value, caret);
      assert.equal(h.requests.length, 1);
      assert.equal(h.requests[0].url.includes('mention='), false);
      assert.match(h.requests[0].url, /limit=50$/);
      assert.equal(h.modelPicker.getAttribute('aria-label'), 'Available paths');
      assert.equal(h.options().length, 1);
      assert.equal(h.options()[0].getAttribute('data-picker-kind'), 'file');
      assert.equal(h.modelPicker.children.some((child) => child.getAttribute('data-picker-kind') === 'peer-group'), false);
      h.controller.dispose();
    }
    """)


def test_mixed_groups_render_distinct_peers_with_safe_text_nodes() -> None:
    run_js(r"""
    const fullId = '22222222-2222-4222-8222-222222222222';
    const h = harness(() => mentionListing({
      entries: [{ name: 'alpha.txt', completion: 'alpha.txt', is_dir: false }],
      peers: [
        peer({ id: '11111111-1111-4111-8111-111111111111', short_id: 'abc1234', name: '<b>alpha</b>', label: '<b>alpha</b>', completion: '<b>alpha</b>' }),
        peer({ id: fullId, short_id: 'def5678', name: null, label: fullId, completion: fullId, completion_kind: 'id', cwd: '/other', same_cwd: false }),
      ],
    }));
    await h.type('@al');
    assert.match(h.requests[0].url, /file\/complete\?path=al&limit=50&mention=1$/);
    assert.equal(h.modelPicker.getAttribute('aria-label'), 'Available files and intercom targets');
    assert.deepEqual(
      h.modelPicker.children.map((child) => child.getAttribute('data-picker-kind')),
      ['file-group', 'file', 'peer-group', 'peer', 'peer'],
    );
    assert.equal(h.modelPicker.children[0].textContent, '/work');
    assert.equal(h.modelPicker.children[2].textContent, 'Intercom');
    const options = h.options();
    assert.equal(options.length, 3);
    assert.equal(options[0].id, 'path-picker-option-0');
    assert.equal(options[1].id, 'path-picker-option-1');
    assert.equal(options[2].id, 'path-picker-option-2');
    assert.equal(options[0].getAttribute('data-picker-kind'), 'file');
    assert.equal(options[1].getAttribute('data-picker-kind'), 'peer');
    assert.equal(options[2].getAttribute('data-picker-kind'), 'peer');
    assert.equal(h.textarea.getAttribute('aria-activedescendant'), options[0].id);
    assert.equal(options[0].textContent, 'alpha.txt');
    assert.equal(options[0].children.filter((child) => child.className === 'fileMenuMatch').map((child) => child.textContent).join(''), 'al');

    // The peer name is literal text, never parsed markup.
    const label = options[1].children.find((child) => child.className === 'modelPickerOptionLabel');
    const meta = options[1].children.find((child) => child.className === 'modelPickerOptionMeta');
    assert.equal(label.textContent, '<b>alpha</b>');
    assert.equal(label.children.every((child) => !child.className || child.className === 'fileMenuMatch'), true);
    assert.equal(label.children.filter((child) => child.className === 'fileMenuMatch').map((child) => child.textContent).join(''), 'al');
    assert.equal(meta.textContent, 'Intercom · abc1234');
    assert.equal(meta.children.length, 0);
    assert.equal(options[1].title, '<b>alpha</b> · 11111111-1111-4111-8111-111111111111 · /work · provider/model');
    const idLabel = options[2].children.find((child) => child.className === 'modelPickerOptionLabel');
    const idMeta = options[2].children.find((child) => child.className === 'modelPickerOptionMeta');
    assert.equal(idLabel.textContent, fullId);
    assert.equal(idMeta.textContent, `Intercom · @${fullId}`);
    assert.equal(options[2].textContent.includes(`@${fullId}`), true);
    assert.equal(options[2].title, `${fullId} · /other · provider/model`);
    assert.deepEqual(h.sent, []);
    assert.deepEqual(h.queued, []);
    h.controller.dispose();
    """)


def test_peer_acceptance_inserts_exact_name_and_full_id_without_sending() -> None:
    run_js(r"""
    const nameRun = harness(() => mentionListing({ peers: [peer({ completion: 'alpha' })] }));
    await nameRun.type('see @al end', 7);
    assert.equal(nameRun.options().length, 1);
    assert.equal(nameRun.options()[0].children.find((child) => child.className === 'modelPickerOptionMeta').textContent, 'Intercom · 1111aaaa');
    assert.equal(nameRun.key('Enter').prevented, true);
    assert.equal(nameRun.textarea.value, 'see @alpha end');
    assert.equal(nameRun.textarea.selectionStart, 10);
    assert.equal(nameRun.textarea.selectionEnd, 10);
    assert.equal(nameRun.open(), false);
    assert.equal(nameRun.storage.get('codexweb.draft.sid'), 'see @alpha end');
    assert.equal(nameRun.edited.at(-1), 'see @alpha end');
    assert.equal(ctx.document.activeElement, nameRun.textarea);
    assert.equal(nameRun.textarea.getAttribute('role'), undefined);
    assert.equal(nameRun.textarea.getAttribute('aria-expanded'), undefined);
    assert.deepEqual(nameRun.sent, []);
    assert.deepEqual(nameRun.queued, []);
    assert.equal(nameRun.requests.length, 1);
    assert.match(nameRun.requests[0].url, /file\/complete\?path=al&limit=50&mention=1$/);
    nameRun.controller.dispose();

    const fullId = '33333333-3333-4333-8333-333333333333';
    const idRun = harness(() => mentionListing({
      peers: [peer({ id: fullId, short_id: '3333ffff', name: 'alpha', label: 'alpha', completion: fullId, completion_kind: 'id' })],
    }));
    await idRun.type('see @al end', 7);
    const idOption = idRun.options()[0];
    const idLabel = idOption.children.find((child) => child.className === 'modelPickerOptionLabel');
    const idMeta = idOption.children.find((child) => child.className === 'modelPickerOptionMeta');
    assert.equal(idLabel.textContent, 'alpha');
    assert.equal(idLabel.children.filter((child) => child.className === 'fileMenuMatch').map((child) => child.textContent).join(''), 'al');
    assert.equal(idMeta.textContent, `Intercom · @${fullId}`);
    assert.equal(idOption.textContent.includes(`@${fullId}`), true);
    assert.equal(idRun.key('Enter').prevented, true);
    assert.equal(idRun.textarea.value, `see @${fullId} end`);
    assert.equal(idRun.textarea.selectionStart, 4 + 1 + fullId.length);
    assert.equal(idRun.open(), false);
    assert.equal(idRun.textarea.value.includes('3333ffff'), false);
    assert.deepEqual(idRun.sent, []);
    assert.deepEqual(idRun.queued, []);
    idRun.controller.dispose();
    """)


def test_peer_keyboard_pointer_and_directory_homonym_acceptance() -> None:
    run_js(r"""
    const dirEntry = { name: 'alpha', completion: 'alpha/', is_dir: true };
    const p1 = peer({ completion: 'alpha', name: 'alpha', label: 'alpha' });
    const p2 = peer({ id: '44444444-4444-4444-8444-444444444444', short_id: '4444bbbb', name: 'beta', label: 'beta', completion: 'beta' });
    const h = harness((url) => url.includes('alpha%2F')
      ? mentionListing({ entries: [], peers: [], dir: '/work/alpha' })
      : mentionListing({ entries: [dirEntry], peers: [p1, p2], dir: '/work' }));
    await h.type('@');
    assert.equal(h.options().length, 3);
    assert.deepEqual(h.options().map((option) => option.getAttribute('data-picker-kind')), ['file', 'peer', 'peer']);
    assert.equal(h.options()[0].textContent, 'alpha/');
    assert.equal(h.textarea.getAttribute('aria-activedescendant'), 'path-picker-option-0');
    // Peers remain reachable with the arrow keys despite the file row first.
    h.key('ArrowDown');
    assert.equal(h.textarea.getAttribute('aria-activedescendant'), 'path-picker-option-1');
    h.key('ArrowDown');
    assert.equal(h.textarea.getAttribute('aria-activedescendant'), 'path-picker-option-2');
    h.key('Enter');
    assert.equal(h.textarea.value, '@beta');
    assert.equal(h.open(), false);
    assert.deepEqual(h.sent, []);
    assert.deepEqual(h.queued, []);

    // Explicit homonym check: Enter on `@alpha` drills the directory.
    await h.type('@');
    assert.equal(h.textarea.getAttribute('aria-activedescendant'), 'path-picker-option-0');
    assert.equal(h.key('Enter').prevented, true);
    assert.equal(h.textarea.value, '@alpha/');
    assert.equal(h.open(), true);
    await flush();
    assert.match(h.requests.at(-1).url, /file\/complete\?path=alpha%2F&limit=50&mention=1$/);
    h.key('Escape');
    assert.equal(h.open(), false);

    // A peer homonym of a directory is still terminal when chosen by pointer.
    await h.type('@');
    const peerOption = h.options().find((option) => option.getAttribute('data-picker-kind') === 'peer');
    const pointer = { prevented: false, preventDefault() { this.prevented = true; } };
    peerOption.onpointerdown(pointer);
    assert.equal(pointer.prevented, true);
    peerOption.onclick();
    assert.equal(h.textarea.value, '@alpha');
    assert.equal(h.textarea.selectionStart, 6);
    assert.equal(h.open(), false);
    assert.equal(ctx.document.activeElement, h.textarea);
    assert.equal(h.storage.get('codexweb.draft.sid'), '@alpha');
    assert.equal(h.edited.at(-1), '@alpha');
    assert.deepEqual(h.sent, []);
    assert.deepEqual(h.queued, []);

    // Tab accepts the focused peer through the same path-picker contract.
    await h.type('@');
    h.key('ArrowDown');
    assert.equal(h.key('Tab').prevented, true);
    assert.equal(h.textarea.value, '@alpha');
    assert.equal(h.open(), false);
    h.controller.dispose();
    """)


def test_full_mention_query_highlights_peers_while_files_use_fragment() -> None:
    run_js(r"""
    const h = harness(() => mentionListing({
      entries: [{ name: 'al.txt', completion: 'al.txt', is_dir: false }],
      peers: [peer({ name: 'org/alpha', label: 'org/alpha', completion: 'org/alpha', completion_kind: 'name' })],
    }));
    await h.type('@org/al');
    assert.match(h.requests[0].url, /file\/complete\?path=org%2Fal&limit=50&mention=1$/);
    const fileOption = h.options()[0];
    const fileMarks = fileOption.children.filter((child) => child.className === 'fileMenuMatch');
    assert.equal(fileMarks.map((child) => child.textContent).join(''), 'al');
    const peerOption = h.options()[1];
    const peerLabel = peerOption.children.find((child) => child.className === 'modelPickerOptionLabel');
    const peerMarks = peerLabel.children.filter((child) => child.className === 'fileMenuMatch');
    assert.deepEqual(peerMarks.map((child) => child.textContent), ['org/al']);
    // The file row stays the default accept; the peer is reachable by arrow.
    h.key('ArrowDown');
    assert.equal(h.textarea.getAttribute('aria-activedescendant'), 'path-picker-option-1');
    h.key('Enter');
    assert.equal(h.textarea.value, '@org/alpha');
    assert.equal(h.open(), false);
    h.controller.dispose();
    """)


def test_empty_failed_and_unavailable_peers_leave_file_behavior_intact() -> None:
    run_js(r"""
    const h = harness(() => mentionListing({
      entries: [{ name: 'read me.md', completion: 'read me.md', is_dir: false }],
      peers: [],
      peersStatus: 'unavailable',
    }));
    await h.type('@re');
    assert.equal(h.modelPicker.getAttribute('aria-label'), 'Available files and intercom targets');
    assert.deepEqual(h.modelPicker.children.map((child) => child.getAttribute('data-picker-kind')), ['file-group', 'file', 'peer-status']);
    assert.equal(h.modelPicker.children[0].textContent, '/work');
    assert.equal(h.modelPicker.children[2].textContent, 'Intercom unavailable');
    assert.equal(h.options().length, 1);
    assert.equal(h.options()[0].textContent, 'read me.md');
    assert.equal(h.textarea.getAttribute('aria-activedescendant'), 'path-picker-option-0');
    h.key('ArrowDown');
    assert.equal(h.textarea.getAttribute('aria-activedescendant'), 'path-picker-option-0');
    assert.equal(h.key('Enter').prevented, true);
    assert.equal(h.textarea.value, '@read me.md');
    assert.equal(h.open(), false);
    h.controller.dispose();

    const errored = harness(() => mentionListing({
      entries: [{ name: 'file.txt', completion: 'file.txt', is_dir: false }],
      peers: [],
      peersStatus: 'error',
    }));
    await errored.type('@fi');
    const errorStatus = errored.modelPicker.children.find((child) => child.getAttribute('data-picker-kind') === 'peer-status');
    assert.equal(errorStatus.textContent, 'Intercom error');
    assert.equal(errorStatus.className, 'pickerEmpty');
    assert.equal(errorStatus.getAttribute('role'), undefined);
    assert.equal(errored.options().length, 1);
    assert.equal(errored.key('Enter').prevented, true);
    assert.equal(errored.textarea.value, '@file.txt');
    assert.equal(errored.open(), false);
    errored.controller.dispose();

    const peersOnly = harness(() => mentionListing({ entries: [], peers: [peer()], peersStatus: 'ok', dir: '/work' }));
    await peersOnly.type('@al');
    assert.equal(peersOnly.open(), true);
    assert.deepEqual(peersOnly.modelPicker.children.map((child) => child.getAttribute('data-picker-kind')), ['peer-group', 'peer']);
    assert.equal(peersOnly.modelPicker.children.some((child) => child.textContent === 'No matches'), false);
    peersOnly.key('Enter');
    assert.equal(peersOnly.textarea.value, '@alpha');
    assert.equal(peersOnly.open(), false);
    peersOnly.controller.dispose();

    const timedOut = harness(() => mentionListing({ entries: [], peers: [], peersStatus: 'timeout' }));
    await timedOut.type('@zz');
    assert.equal(timedOut.open(), true);
    assert.equal(timedOut.modelPicker.children.find((child) => child.textContent === 'No matches').getAttribute('data-picker-kind'), undefined);
    const timeoutStatus = timedOut.modelPicker.children.find((child) => child.getAttribute('data-picker-kind') === 'peer-status');
    assert.equal(timeoutStatus.textContent, 'Intercom timed out');
    assert.equal(timedOut.modelPicker.children.some((child) => child.getAttribute('data-picker-kind') === 'peer-group'), false);
    assert.equal(timedOut.options().length, 0);
    assert.equal(timedOut.key('Enter').prevented, false);
    assert.equal(timedOut.key('Tab').prevented, false);
    timedOut.key('ArrowDown');
    assert.equal(timedOut.textarea.value, '@zz');
    timedOut.controller.dispose();

    const failed = harness(() => { throw new Error('network failure'); });
    await failed.type('@zz');
    assert.equal(failed.open(), true);
    assert.equal(failed.modelPicker.children.map((child) => child.textContent).join('|'), 'No matches');
    assert.equal(failed.key('Enter').prevented, false);
    assert.equal(failed.textarea.value, '@zz');
    failed.controller.dispose();
    """)


def test_stale_mention_response_and_session_switch_do_not_leak_peers() -> None:
    run_js(r"""
    const calls = [], changes = [];
    const runtime = ctx.window.CodoxearPathCompletion.createPathCompletionRuntime({
      api: (url, options) => new Promise((resolve) => calls.push({ url, options, resolve })),
      onChange: (state) => changes.push(plain(state)),
    });
    runtime.sync('@al', 3, 'sid');
    let task = [...timers.values()][0].callback(); timers.clear();
    runtime.sync('@alp', 4, 'sid');
    assert.equal(calls[0].options.signal.aborted, true);
    calls[0].resolve(mentionListing({ peers: [peer({ label: 'stale', completion: 'stale' })] }));
    await task;
    assert.equal(changes.length, 0);
    task = [...timers.values()][0].callback(); timers.clear();
    assert.match(calls[1].url, /path=alp&limit=50&mention=1$/);
    calls[1].resolve(mentionListing({
      entries: [{ name: 'alpine.txt', completion: 'alpine.txt', is_dir: false }],
      peers: [peer({ label: 'fresh', completion: 'fresh' })],
    }));
    await task;
    assert.equal(changes.length, 1);
    assert.equal(changes[0].peers.length, 1);
    assert.equal(changes[0].peers[0].label, 'fresh');
    assert.equal(changes[0].peers[0].completion, '@fresh');
    assert.equal(changes[0].entries[0].completion, '@alpine.txt');
    assert.equal(changes[0].query, 'alp');
    assert.equal(runtime.sync('@alp', 4, 'other'), null);
    assert.equal(runtime.snapshot().open, false);
    assert.equal(plain(runtime.snapshot().peers).length, 0);
    assert.equal(runtime.snapshot().query, '');

    const h = harness(() => mentionListing({ peers: [peer()], entries: [{ name: 'alpha.txt', completion: 'alpha.txt', is_dir: false }] }));
    await h.type('@al');
    assert.equal(h.open(), true);
    assert.equal(h.options().length, 2);
    h.sessionState.set('selected', 'other');
    assert.equal(h.open(), false);
    assert.equal(h.modelPicker.children.length, 0);
    h.sessionState.set('selected', 'sid');
    assert.equal(h.open(), false);
    assert.equal(h.modelPicker.children.length, 0);
    await h.type('@al');
    assert.match(h.requests.at(-1).url, /^\/api\/sessions\/sid\/file\/complete\?path=al&limit=50&mention=1$/);
    assert.equal(h.open(), true);
    assert.deepEqual(h.options().map((option) => option.getAttribute('data-picker-kind')), ['file', 'peer']);
    h.controller.dispose();
    """)


def test_exact_directory_homonym_enter_and_fuzzy_query_keep_files_first() -> None:
    run_js(r"""
    const dirTests = { name: 'tests', completion: 'tests/', is_dir: true };
    const h = harness((url) => {
      if (url.includes('path=tests%2F')) {
        return mentionListing({ entries: [{ name: 'unit.test.js', completion: 'tests/unit.test.js', is_dir: false }], peers: [], dir: '/work/tests' });
      }
      if (url.includes('path=tst')) {
        return mentionListing({
          entries: [dirTests],
          peers: [peer({ id: '99999999-9999-4999-8999-999999999999', short_id: '9999cccc', name: 'tester', label: 'tester', completion: 'tester' })],
          dir: '/work',
        });
      }
      return mentionListing({
        entries: [dirTests],
        peers: [peer({ name: 'tests', label: 'tests', completion: 'tests' })],
        dir: '/work',
      });
    });
    // Exact directory+peer homonym: the pre-existing directory accept wins.
    await h.type('@tests');
    assert.deepEqual(h.options().map((option) => option.getAttribute('data-picker-kind')), ['file', 'peer']);
    assert.equal(h.options()[0].textContent, 'tests/');
    assert.equal(h.options()[1].getAttribute('data-picker-kind'), 'peer');
    assert.equal(h.textarea.getAttribute('aria-activedescendant'), 'path-picker-option-0');
    assert.equal(h.key('Enter').prevented, true);
    assert.equal(h.textarea.value, '@tests/');
    assert.equal(h.open(), true);
    await flush();
    assert.match(h.requests.at(-1).url, /file\/complete\?path=tests%2F&limit=50&mention=1$/);
    assert.equal(h.options()[0].textContent, 'unit.test.js');
    h.key('Enter');
    assert.equal(h.textarea.value, '@tests/unit.test.js');
    assert.equal(h.open(), false);

    // Fuzzy query: the file row is still first and Enter still drills it.
    await h.type('@tst');
    assert.deepEqual(h.options().map((option) => option.getAttribute('data-picker-kind')), ['file', 'peer']);
    assert.equal(h.options()[0].textContent, 'tests/');
    assert.equal(h.key('Enter').prevented, true);
    assert.equal(h.textarea.value, '@tests/');
    assert.equal(h.open(), true);
    await flush();
    assert.match(h.requests.at(-1).url, /file\/complete\?path=tests%2F&limit=50&mention=1$/);
    h.key('Escape');
    assert.equal(h.open(), false);

    // The peer on that same fuzzy result stays reachable with the arrow keys.
    await h.type('@tst');
    h.key('ArrowDown');
    assert.equal(h.textarea.getAttribute('aria-activedescendant'), 'path-picker-option-1');
    h.key('Enter');
    assert.equal(h.textarea.value, '@tester');
    assert.equal(h.open(), false);
    assert.deepEqual(h.sent, []);
    assert.deepEqual(h.queued, []);
    h.controller.dispose();
    """)


def test_id_kind_rows_expose_exact_full_destination_in_visible_text() -> None:
    run_js(r"""
    const ids = [
      '55555555-5555-4555-8555-555555555555',
      '66666666-6666-4666-8666-666666666666',
      '77777777-7777-4777-8777-777777777777',
      '88888888-8888-4888-8888-888888888888',
    ];
    const h = harness(() => mentionListing({
      peers: [
        peer({ id: ids[0], short_id: 'aaaa111', name: 'alpha', label: 'alpha', completion: ids[0], completion_kind: 'id' }),
        peer({ id: ids[1], short_id: 'bbbb222', name: 'alpha', label: 'alpha', completion: ids[1], completion_kind: 'id' }),
        peer({ id: ids[2], short_id: 'cccc333', name: 'my agent', label: 'my agent', completion: ids[2], completion_kind: 'id' }),
        peer({ id: ids[3], short_id: 'dddd444', name: null, label: 'dddd444', completion: ids[3], completion_kind: 'id' }),
      ],
    }));
    await h.type('@a');
    const options = h.options();
    assert.equal(options.length, 4);
    const metas = options.map((option) => option.children.find((child) => child.className === 'modelPickerOptionMeta').textContent);
    assert.deepEqual(metas, ids.map((id) => `Intercom · @${id}`));
    for (let index = 0; index < options.length; index += 1) {
      // The full inserted destination is visible row text, not tooltip-only.
      assert.equal(options[index].textContent.includes(`@${ids[index]}`), true);
    }
    assert.notEqual(options[0].textContent, options[1].textContent);
    assert.equal(options[0].children.find((child) => child.className === 'modelPickerOptionLabel').textContent, 'alpha');
    assert.equal(options[1].children.find((child) => child.className === 'modelPickerOptionLabel').textContent, 'alpha');
    assert.equal(options[2].children.find((child) => child.className === 'modelPickerOptionLabel').textContent, 'my agent');
    const spacedLabel = options[2].children.find((child) => child.className === 'modelPickerOptionLabel');
    assert.equal(spacedLabel.children.filter((child) => child.className === 'fileMenuMatch').length > 0, true);
    assert.equal(options[3].children.find((child) => child.className === 'modelPickerOptionLabel').textContent, 'dddd444');
    assert.equal(h.key('Enter').prevented, true);
    assert.equal(h.textarea.value, `@${ids[0]}`);
    assert.equal(h.open(), false);

    // A spaced-name id row inserts the exact full broker ID as well.
    await h.type('@a');
    h.options()[2].onclick();
    assert.equal(h.textarea.value, `@${ids[2]}`);
    assert.equal(h.open(), false);
    assert.deepEqual(h.sent, []);
    assert.deepEqual(h.queued, []);
    h.controller.dispose();
    """)
