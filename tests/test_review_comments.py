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
const context = vm.createContext({});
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
