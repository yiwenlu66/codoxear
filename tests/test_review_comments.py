"""Run the actual review ESM modules in an isolated Node VM."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "codoxear" / "static"


def run_review_vm(body: str) -> None:
    harness = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const context = vm.createContext({ setTimeout, clearTimeout });
const modules = new Map();
function moduleAt(file) {
  if (!modules.has(file)) modules.set(file, new vm.SourceTextModule(fs.readFileSync(file, 'utf8'), { identifier: file, context }));
  return modules.get(file);
}
const entry = new vm.SourceTextModule(process.argv[1], {identifier: path.join(process.cwd(), 'review-test.js'), context});
context.assert = assert;
(async () => {
  await entry.link((specifier, parent) => moduleAt(path.resolve(path.dirname(parent.identifier), specifier)));
  await entry.evaluate();
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    process = subprocess.run(
        ["node", "--experimental-vm-modules", "-e", harness, body],
        cwd=STATIC, capture_output=True, text=True, timeout=10,
    )
    assert process.returncode == 0, process.stderr


def test_review_store_prunes_only_deleted_session_and_undo_preserves_other_drafts():
    run_review_vm(r"""
import { createReviewCommentsStore } from './app_review_comments_store.js';
let persisted;
const storage = { storageGetItem: () => persisted, storageSetItem: (key, value) => { persisted = value; } };
const store = createReviewCommentsStore(storage);
const marks = [];
const unsubscribe = store.subscribe(state => marks.push(state.count));
const first = store.add({sessionId: 'a', quote: 'first'});
const other = store.add({sessionId: 'b', quote: 'another session'});
const second = store.add({sessionId: 'a', quote: 'second'});
assert.equal(first.order, 1);
assert.equal(other.order, 1);
assert.equal(second.order, 2);
store.update(second.id, { comment: 'edited' });
assert.equal(store.get('a')[1].comment, 'edited');
assert.equal(store.remove(first.id), true);
assert.equal(store.get('a')[0].order, 1);
const drafts = store.get('a');
assert.equal(store.clear('a'), 1);
assert.equal(store.clear('missing'), 0);
assert.deepEqual(store.get('b').map(item => item.id), [other.id]);
const later = store.add({sessionId: 'b', quote: 'new draft while undo is available'});
store.restoreItems(drafts);
store.restoreItems(drafts);
assert.deepEqual(createReviewCommentsStore(storage).get('a').map(item => item.id), [second.id]);
assert.deepEqual(createReviewCommentsStore(storage).get('b').map(item => item.id), [other.id, later.id]);
const final = store.add({sessionId: 'b', quote: 'not a reused id'});
assert.notEqual(final.id, second.id);
assert.equal(marks.at(-1), 4);
assert.deepEqual(marks, [1, 2, 3, 3, 2, 1, 2, 3, 3, 4]);
unsubscribe();
""")


def test_review_formatter_groups_absolute_paths_and_sorts_by_transcript_and_file_position():
    run_review_vm(r"""
import { formatReviewComments } from './app_review_format.js';
import { elementReviewQuote } from './app_review_file_anchor.js';
const table = elementReviewQuote({tagName: 'TABLE', rows: [
  { cells: [{ innerText: 'Name' }, { innerText: 'p95' }] },
  { cells: [{ innerText: 'SFO | LAX' }, { innerText: '45 ms' }] },
]});
const attrs = {'alt': '"map"', 'src': '/display', 'data-codoxear-image-original-src': './map.svg'};
const picture = elementReviewQuote({tagName: 'IMG', getAttribute: name => attrs[name]});
const items = [
  { source: 'file', path: '/tmp/a.md', kind: 'markdown', quote: table, anchor: {selector: '#numbers', line: 12, endLine: 14}, comment: 'numbers?', order: 1 },
  { source: 'file', path: '/tmp/z.docx', kind: 'office', quote: 'third page', anchor: {page: 3}, order: 2 },
  { source: 'transcript', kind: 'message', quote: 'second reply', anchor: {passages: [{timestamp: 20, startOffset: 1}]}, order: 3 },
  { source: 'file', path: '/tmp/a.md', kind: 'markdown', quote: picture, anchor: {line: 3}, order: 4 },
  { source: 'file', path: '/tmp/z.docx', kind: 'office', quote: 'first page', anchor: {page: 1}, order: 5 },
  { source: 'transcript', kind: 'message', quote: 'first reply\n\nnext paragraph', anchor: {passages: [{timestamp: 5, startOffset: 50}]}, comment: 'why?', order: 6 },
  { source: 'file', path: '/tmp/b.pdf', kind: 'pdf', quote: 'last file', anchor: {page: 2}, order: 7 },
];
assert.equal(formatReviewComments(items.reverse()), [
  'comments/questions on previous responses:', '',
  '> first reply', '>', '> next paragraph', '', 'comment: why?', '',
  '> second reply', '',
  'comments/questions on /tmp/a.md:', '',
  '(line 3)', '> [image alt="\\"map\\"" src="./map.svg"]', '',
  '(element: #numbers) (lines 12–14)', '> | Name | p95 |', '> | --- | --- |', '> | SFO \\| LAX | 45 ms |', '', 'comment: numbers?', '',
  'comments/questions on /tmp/z.docx:', '',
  '(page 1 of converted preview)', '> first page', '',
  '(page 3 of converted preview)', '> third page', '',
  'comments/questions on /tmp/b.pdf:', '',
  '(page 2)', '> last file', '',
].join('\n'));
""")


def test_send_puts_the_comment_block_before_the_typed_instruction():
    run_review_vm(r"""
import { composeOutgoing, formatReviewComments } from './app_review_format.js';
const drafts = [
  { id: 'c1', sessionId: 's', source: 'transcript', quote: 'Full jitter', comment: 'Why?', anchor: {passages: [{timestamp: 1, startOffset: 0}]}, order: 1 },
  { id: 'c2', sessionId: 's', source: 'file', path: '/tmp/a.md', quote: 'await sleep(delay);', comment: '', anchor: {line: 17}, order: 2 },
];
const block = formatReviewComments(drafts);
// A comment-only send is the block itself: no rule, nothing to separate.
assert.equal(composeOutgoing('', drafts), block);
assert.equal(composeOutgoing('   \n', drafts), block);
// A send with a composer draft leads with the quoted material and its
// question, then a horizontal rule, then the instruction.
const sent = composeOutgoing('  Please also cap the delay.\n\n', drafts);
assert.equal(sent, `${block}\n---\n\nPlease also cap the delay.`);
// The rule stands alone between a blank line on each side, after the whole block.
const rule = sent.indexOf('\n---\n\n');
assert.equal(rule, block.length);
assert.equal(sent.slice(0, block.length), block);
assert.equal(sent.slice(block.length - 1, block.length + 1), '\n\n');
// Without drafts the typed text is untouched, and a slash command never gains a block.
assert.equal(composeOutgoing('just text\n', []), 'just text\n');
assert.equal(composeOutgoing('/reload', drafts), '/reload');
""")


def test_review_transcript_cross_message_capture_uses_tex_and_excludes_ui():
    run_review_vm(r"""
import { captureTranscriptReview } from './app_review_selection.js';
import { projectReviewText, resolveQuoteAnchor, reviewRanges } from './app_review_anchor.js';
const doc = { createRange: () => ({ setStart(node, offset) { this.from = [node, offset]; }, setEnd(node, offset) { this.to = [node, offset]; }, selectNode(node) { this.atomic = node; } }) };
function txt(nodeValue) { return { nodeType: 3, nodeValue, ownerDocument: doc }; }
function el(kind, children, properties = {}) {
  return { nodeType: 1, ownerDocument: doc, childNodes: children,
    matches: list => list.split(',').some(selector => selector.trim() === kind),
    querySelector: selector => properties[selector] || null };
}
const note = txt('skip prefix Start ');
const tex = el('.katex', [txt('duplicated glyphs')], { 'annotation[encoding="application/x-tex"]': { textContent: '\\frac{1}{2}' } });
const copy = el('button', [txt('Copy')]);
const first = el('.md', [note, tex, copy, txt(' end')]);
const tail = txt('Second paragraph trailing text');
const second = el('.md', [el('p', [tail])]);
const row = (md, id, cursor, ts) => ({ dataset: {messageId: id, historyCursor: cursor, ts}, querySelector: selector => selector === '.md' ? md : null });
const rows = [row(first, 'm1', 'a', '12'), row(second, 'm3', 'b', '14')];
const root = { querySelectorAll(selector) {
  assert.equal(selector, '.msg-row[data-role="assistant"][data-message-id]');
  // The actual adapter restricts traversal to assistant bodies, so the
  // intervening user prompt and timestamp are never traversed.
  return rows;
} };
const range = { startContainer: note, startOffset: 12, endContainer: tail, endOffset: 16, intersectsNode: () => true };
const selection = {rangeCount: 1, isCollapsed: false, getRangeAt: () => range };
const draft = captureTranscriptReview(root, selection);
assert.equal(draft.quote, 'Start \\frac{1}{2} end\n\nSecond paragraph');
assert.deepEqual(draft.passages.map(passage => [passage.messageId, passage.historyCursor, passage.timestamp]), [['m1', 'a', 12], ['m3', 'b', 14]]);
assert.equal(draft.ranges[1].atomic, tex);
const updated = el('.md', [txt('new introduction and skip prefix Start '), tex, copy, txt(' end')]);
const projection = projectReviewText(updated);
const hit = resolveQuoteAnchor(projection.text, draft.passages[0]);
assert.equal(projection.text.slice(hit.start, hit.end), 'Start \\frac{1}{2} end');
assert.equal(reviewRanges(projection, hit)[1].atomic, tex);
assert.equal(resolveQuoteAnchor('Different reply with no original quote', draft.passages[0]), null);
""")


def test_review_quote_reanchors_duplicate_text_using_context_and_source_locations_are_not_guessed():
    run_review_vm(r"""
import { makeQuoteAnchor, resolveQuoteAnchor } from './app_review_anchor.js';
import { locateReviewSource, sourceLines } from './app_review_file_anchor.js';
const before = 'alpha\nquoted\nnearby';
const after = 'quoted\nnew line\n' + before;
const anchor = makeQuoteAnchor(before, 6, 12);
const hit = resolveQuoteAnchor(after, anchor);
assert.equal(hit.start, after.lastIndexOf('quoted'));
assert.equal(locateReviewSource(after, 'quoted').line, undefined);
assert.equal(locateReviewSource(after, 'alpha\nquoted').line, 3);
assert.equal(locateReviewSource(after, 'alpha\nquoted').endLine, 4);
assert.equal(sourceLines('one\ntwo\n', 4, 8).endLine, 2);
""")


def test_compose_outgoing_and_acknowledge_only_submitted_comment_versions():
    run_review_vm(r"""
import { composeOutgoing } from './app_review_format.js';
import { createReviewCommentsStore } from './app_review_comments_store.js';
const store = createReviewCommentsStore({storageGetItem: () => null, storageSetItem: () => {}});
const initial = store.add({sessionId: 'demo', quote: 'Full jitter', comment: 'Why?'});
const block = 'comments/questions on previous responses:\n\n> Full jitter\n\ncomment: Why?\n';
assert.equal(composeOutgoing('', [initial]), block);
assert.equal(composeOutgoing('  \n', [initial]), block);
assert.equal(composeOutgoing('hi\n  ', [initial]), `${block}\n---\n\nhi`);
assert.equal(composeOutgoing('  /reload', [initial]), '  /reload');
assert.equal(composeOutgoing('just text\n', []), 'just text\n');
const slash = store.prepareOutgoing('demo', '/reload');
slash.confirm();
assert.equal(store.get('demo').length, 1);
const success = store.prepareOutgoing('demo', 'hi');
assert.equal(success.text, `${block}\n---\n\nhi`);
assert.equal(store.get('demo').length, 1);
const newItem = store.add({sessionId: 'demo', quote: 'newer note'});
success.confirm();
assert.deepEqual(store.get('demo').map(x => x.id), [newItem.id]);
assert.equal(success.recover(), true);
assert.equal(success.recover(), false);
assert.deepEqual(store.get('demo').map(x => x.id), [initial.id, newItem.id]);
const pending = store.prepareOutgoing('demo', 'next');
store.update(initial.id, {comment: 'A newer question'});
pending.confirm();
assert.deepEqual(store.get('demo').map(x => x.comment), ['A newer question']);
""")


REVIEW_SYNC_FIXTURES = r"""
import { createReviewCommentsStore } from './app_review_comments_store.js';

const REVIEW_KEY = 'codoxear.reviewComments.v1';
const companionKey = sid => `codoxear.reviewComments.${sid}.server_rev`;
const clone = value => JSON.parse(JSON.stringify(value));
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function waitFor(condition, label = 'condition') {
  for (let attempt = 0; attempt < 125; attempt += 1) {
    if (condition()) return;
    await sleep(20);
  }
  throw new Error(`timed out waiting for ${label}`);
}

function makeStorage(seed = null) {
  const values = new Map();
  if (seed) values.set(REVIEW_KEY, JSON.stringify(seed));
  return {
    values,
    storageGetItem: key => values.has(key) ? values.get(key) : null,
    storageSetItem: (key, value) => values.set(key, String(value)),
    storageRemoveItem: key => values.delete(key),
  };
}

function legacySeed(comment, id = 'c1') {
  return { seq: 1, items: [{
    id, sessionId: 's', source: 'transcript', path: null, displayPath: null,
    kind: 'message', anchor: { passages: [{ messageId: 'm1', startOffset: 2 }] },
    quote: 'quoted text', location: null, comment, createdAt: 10, order: 1,
  }] };
}

function makeSessionState() {
  let selected = null;
  const subscribers = new Set();
  return {
    get(field) { assert.equal(field, 'selected'); return selected; },
    select(value) {
      selected = value;
      for (const fn of [...subscribers]) fn(selected, 'selected');
    },
    subscribe(field, fn) {
      assert.equal(field, 'selected');
      subscribers.add(fn);
      return () => subscribers.delete(fn);
    },
  };
}

function makeCatalog(sid = 's') {
  let index = new Map([[sid, { session_id: sid, review_comments_rev: 0 }]]);
  const subscribers = new Set();
  const notify = () => { for (const fn of [...subscribers]) fn(index, 'sessionIndex'); };
  return {
    get(field) { assert.equal(field, 'sessionIndex'); return index; },
    subscribe(field, fn) {
      assert.equal(field, 'sessionIndex');
      subscribers.add(fn);
      return () => subscribers.delete(fn);
    },
    setRev(rev) {
      index = new Map([[sid, { session_id: sid, review_comments_rev: rev }]]);
      notify();
    },
    notify,
  };
}

class FakeReviewServer {
  constructor() {
    this.sessions = new Map();
    this.clock = 1000;
    this.failNextPost = false;
    this.posts = [];
    this.api = (path, init) => this.handle(path, init);
  }

  session(sid) {
    if (!this.sessions.has(sid)) this.sessions.set(sid, { rev: 0, items: [] });
    return this.sessions.get(sid);
  }

  payload(sid) {
    const session = this.session(sid);
    return { ok: true, rev: session.rev, items: clone(session.items) };
  }

  revision(sid) { return this.session(sid).rev; }
  live(sid) { return this.session(sid).items.filter(item => !item.deleted); }
  record(sid, id) { return this.session(sid).items.find(item => item.id === id); }

  seed(sid, records, rev) {
    const session = this.session(sid);
    session.items = clone(records);
    session.rev = rev;
  }

  async handle(path, init = {}) {
    const match = /^\/api\/sessions\/([^/]+)\/review-comments$/.exec(path);
    assert.ok(match, `unexpected review path: ${path}`);
    const sid = decodeURIComponent(match[1]);
    const session = this.session(sid);
    if ((init.method || 'GET') === 'GET') return this.payload(sid);
    assert.equal(init.method, 'POST');
    const ops = clone(init.body.ops);
    this.posts.push({ sid, ops });
    if (this.failNextPost) {
      this.failNextPost = false;
      throw new Error('simulated transport failure');
    }
    assert.ok(Array.isArray(ops));
    for (const op of ops) {
      if (op.op === 'upsert') {
        assert.ok(op.item && op.item.id);
        assert.equal('order' in op.item, false);
        assert.equal('sessionId' in op.item, false);
        const index = session.items.findIndex(item => item.id === op.item.id);
        const record = { ...clone(op.item), updated_ts: ++this.clock, deleted: false };
        if (index === -1) session.items.push(record);
        else session.items[index] = record;
      } else {
        assert.equal(op.op, 'delete');
        const index = session.items.findIndex(item => item.id === op.id);
        const previous = index === -1 ? {
          id: op.id, source: 'transcript', path: null, displayPath: null,
          kind: 'message', anchor: {}, quote: '', location: null, comment: '', createdAt: 0,
        } : session.items[index];
        const tombstone = { ...previous, updated_ts: ++this.clock, deleted: true };
        if (index === -1) session.items.push(tombstone);
        else session.items[index] = tombstone;
      }
    }
    if (ops.length) session.rev = Math.max(++this.clock, session.rev + 1);
    return this.payload(sid);
  }
}

function makeSyncedStore(server, storage, sessionState, sessionCatalog, errors = []) {
  let wall = 1000;
  return createReviewCommentsStore({
    api: server.api,
    sessionCatalog,
    sessionState,
    storageGetItem: storage.storageGetItem,
    storageSetItem: storage.storageSetItem,
    storageRemoveItem: storage.storageRemoveItem,
    now: () => ++wall,
    consoleError: (...args) => errors.push(args),
  });
}

async function ready(state, storage, sid = 's') {
  state.select(sid);
  await waitFor(() => storage.values.has(companionKey(sid)), `${sid} companion`);
}
"""


def test_review_sync_add_update_delete_and_selected_pull_notify():
    run_review_vm(REVIEW_SYNC_FIXTURES + r"""
const server = new FakeReviewServer();
const storageA = makeStorage();
const storageB = makeStorage();
const stateA = makeSessionState();
const stateB = makeSessionState();
const catalogA = makeCatalog();
const catalogB = makeCatalog();
const storeA = makeSyncedStore(server, storageA, stateA, catalogA);
const storeB = makeSyncedStore(server, storageB, stateB, catalogB);
const delivered = [];
storeB.subscribe(() => delivered.push(storeB.get('s').map(item => [item.id, item.comment])));
await ready(stateA, storageA);
await ready(stateB, storageB);

const added = storeA.add({ sessionId: 's', quote: 'remote quote', comment: 'from A', anchor: { line: 4 } });
await waitFor(() => server.live('s').length === 1, 'A add upload');
catalogB.setRev(server.revision('s'));
await waitFor(() => storeB.get('s').length === 1, 'B add pull');
assert.deepEqual(storeB.get('s').map(item => [item.id, item.comment]), [[added.id, 'from A']]);
assert.equal(delivered.at(-1)[0][0], added.id, 'selected pull notifies tray/margin subscribers');

storeA.update(added.id, { comment: 'edited on A' });
await waitFor(() => server.live('s')[0]?.comment === 'edited on A', 'A update upload');
catalogB.setRev(server.revision('s'));
await waitFor(() => storeB.get('s')[0]?.comment === 'edited on A', 'B update pull');
assert.equal(storeB.get('s')[0].id, added.id);

storeA.remove(added.id);
await waitFor(() => server.record('s', added.id)?.deleted === true, 'A delete upload');
catalogB.setRev(server.revision('s'));
await waitFor(() => storeB.get('s').length === 0, 'B delete pull');
const pullsBefore = delivered.length;
stateB.select('s');
await waitFor(() => delivered.length > pullsBefore, 'later B pull');
assert.equal(storeB.get('s').length, 0, 'later pull does not resurrect the tombstone');

const own = storeB.add({ sessionId: 's', quote: 'B local', comment: 'B mutation' });
await waitFor(() => server.live('s').some(item => item.id === own.id), 'B mutation upload');
assert.equal(server.record('s', added.id).deleted, true);
assert.equal(storeB.get('s').some(item => item.id === added.id), false);
assert.deepEqual(server.live('s').map(item => item.id), [own.id]);
""")


def test_review_sync_concurrent_adds_both_survive():
    run_review_vm(REVIEW_SYNC_FIXTURES + r"""
const server = new FakeReviewServer();
const storageA = makeStorage();
const storageB = makeStorage();
const stateA = makeSessionState();
const stateB = makeSessionState();
const catalogA = makeCatalog();
const catalogB = makeCatalog();
const storeA = makeSyncedStore(server, storageA, stateA, catalogA);
const storeB = makeSyncedStore(server, storageB, stateB, catalogB);
await ready(stateA, storageA);
await ready(stateB, storageB);
const a = storeA.add({ sessionId: 's', quote: 'A', comment: 'concurrent A' });
const b = storeB.add({ sessionId: 's', quote: 'B', comment: 'concurrent B' });
await waitFor(() => server.live('s').length === 2, 'both concurrent uploads');
catalogA.setRev(server.revision('s'));
catalogB.setRev(server.revision('s'));
await waitFor(() => storeA.get('s').length === 2 && storeB.get('s').length === 2, 'both stores converge');
assert.deepEqual(new Set(server.live('s').map(item => item.id)), new Set([a.id, b.id]));
assert.deepEqual(new Set(storeA.get('s').map(item => item.comment)), new Set(['concurrent A', 'concurrent B']));
assert.deepEqual(new Set(storeB.get('s').map(item => item.comment)), new Set(['concurrent A', 'concurrent B']));
""")


def test_review_sync_next_pull_recovers_an_upload_lost_before_reload():
    run_review_vm(REVIEW_SYNC_FIXTURES + r"""
const server = new FakeReviewServer();
const storage = makeStorage();
const state = makeSessionState();
const catalog = makeCatalog();
const errors = [];
const store = makeSyncedStore(server, storage, state, catalog, errors);
await ready(state, storage);
server.failNextPost = true;
const orphan = store.add({ sessionId: 's', quote: 'offline', comment: 'survives reload' });
await waitFor(() => errors.length === 1, 'failed first upload');
assert.equal(server.live('s').length, 0);

// A reload loses the in-memory failed op. localStorage and companion 0 remain,
// so the next complete-payload pull must rediscover and re-push the unknown id.
const reloadedState = makeSessionState();
const reloadedCatalog = makeCatalog();
const reloaded = makeSyncedStore(server, storage, reloadedState, reloadedCatalog, []);
await ready(reloadedState, storage);
await waitFor(() => server.live('s').length === 1, 'pull-driven re-push');
assert.equal(server.live('s')[0].id, orphan.id);
assert.equal(server.live('s')[0].comment, 'survives reload');
assert.deepEqual(reloaded.get('s').map(item => item.id), [orphan.id]);
""")


def test_review_sync_failed_push_stays_queued_and_selection_change_retries():
    run_review_vm(REVIEW_SYNC_FIXTURES + r"""
const server = new FakeReviewServer();
const storage = makeStorage();
const state = makeSessionState();
const catalog = makeCatalog();
const errors = [];
const store = makeSyncedStore(server, storage, state, catalog, errors);
await ready(state, storage);
server.failNextPost = true;
const item = store.add({ sessionId: 's', quote: 'retry', comment: 'queued' });
await waitFor(() => errors.length === 1, 'failed push');
assert.equal(server.live('s').length, 0);
assert.deepEqual(store.get('s').map(candidate => candidate.id), [item.id]);
state.select(null);
await waitFor(() => server.live('s').length === 1, 'selection-change retry');
assert.equal(server.live('s')[0].comment, 'queued');
assert.equal(server.live('s')[0].id, item.id);
""")


def test_review_sync_legacy_item_is_reissued_and_pushed_on_first_reconcile():
    run_review_vm(REVIEW_SYNC_FIXTURES + r"""
const server = new FakeReviewServer();
const storage = makeStorage(legacySeed('pre-upgrade comment'));
const state = makeSessionState();
const catalog = makeCatalog();
const store = makeSyncedStore(server, storage, state, catalog);
state.select('s');
await waitFor(() => server.live('s').length === 1, 'legacy first-contact upload');
const migrated = store.get('s')[0];
assert.equal(migrated.comment, 'pre-upgrade comment');
assert.notEqual(migrated.id, 'c1');
assert.equal(server.live('s')[0].id, migrated.id);
assert.ok(storage.values.has(companionKey('s')));
""")


def test_review_sync_legacy_colliding_ids_keep_both_devices_comments():
    run_review_vm(REVIEW_SYNC_FIXTURES + r"""
const server = new FakeReviewServer();
const storageA = makeStorage(legacySeed('comment from A'));
const storageB = makeStorage(legacySeed('comment from B'));
const stateA = makeSessionState();
const stateB = makeSessionState();
const storeA = makeSyncedStore(server, storageA, stateA, makeCatalog());
const storeB = makeSyncedStore(server, storageB, stateB, makeCatalog());
stateA.select('s');
stateB.select('s');
await waitFor(() => server.live('s').length === 2, 'both legacy comments survive');
assert.deepEqual(new Set(server.live('s').map(item => item.comment)), new Set(['comment from A', 'comment from B']));
assert.equal(storeA.get('s').some(item => item.comment === 'comment from A'), true);
assert.equal(storeB.get('s').some(item => item.comment === 'comment from B'), true);
assert.notEqual(storeA.get('s').find(item => item.comment === 'comment from A').id,
  storeB.get('s').find(item => item.comment === 'comment from B').id);
""")


def test_review_sync_legacy_id_matching_server_tombstone_is_dropped():
    run_review_vm(REVIEW_SYNC_FIXTURES + r"""
const server = new FakeReviewServer();
server.seed('s', [{
  id: 'c1', source: 'transcript', path: null, displayPath: null, kind: 'message',
  anchor: {}, quote: 'deleted elsewhere', location: null, comment: 'old', createdAt: 1,
  updated_ts: 99, deleted: true,
}], 9);
const storage = makeStorage(legacySeed('must not be re-issued'));
const state = makeSessionState();
const store = makeSyncedStore(server, storage, state, makeCatalog());
state.select('s');
await waitFor(() => storage.values.get(companionKey('s')) === '9', 'tombstone pull');
assert.deepEqual(store.get('s'), []);
assert.equal(server.session('s').items.length, 1);
assert.equal(server.record('s', 'c1').deleted, true);
assert.equal(server.posts.length, 0, 'a tombstoned legacy id is not re-issued and pushed');
""")


def test_review_ack_value_matching_survives_a_pull_replacing_item_objects():
    run_review_vm(REVIEW_SYNC_FIXTURES + r"""
const server = new FakeReviewServer();
const storage = makeStorage();
const state = makeSessionState();
const catalog = makeCatalog();
const store = makeSyncedStore(server, storage, state, catalog);
await ready(state, storage);
const submitted = store.add({ sessionId: 's', quote: 'send once', comment: 'consume me', anchor: { line: 7 } });
await waitFor(() => server.live('s').length === 1, 'submitted comment upload');
await waitFor(() => Number(storage.values.get(companionKey('s'))) === server.revision('s'), 'push response applied');
const outgoing = store.prepareOutgoing('s', 'instruction');
const extra = store.add({ sessionId: 's', quote: 'not submitted', comment: 'keep me' });
const anchorBeforePull = store.get('s').find(item => item.id === submitted.id).anchor;
let notifications = 0;
store.subscribe(() => { notifications += 1; });
state.select('s');
await waitFor(() => notifications > 0, 'same-set pull');
const anchorAfterPull = store.get('s').find(item => item.id === submitted.id).anchor;
assert.notEqual(anchorAfterPull, anchorBeforePull, 'pull recreated the anchor object');
outgoing.confirm();
assert.deepEqual(store.get('s').map(item => item.id), [extra.id]);
""")
