/**
 * Review comments formatter: produces the plain-text block that carries draft
 * comments into a prompt (or into the composer, via the review panel's
 * "Edit as text").
 *
 * Output format:
 *   comments/questions on previous responses:
 *
 *   > assistant text
 *
 *   comment: xxx
 *
 *   comments/questions on /abs/path/to/file:
 *
 *   (lines 12–14)
 *   > file content
 *
 *   comment: xxx
 *
 * Rules:
 * - Previous responses first (transcript order), then files (first-commented order).
 * - Within a file, items are ordered by position.
 * - Every quote line starts with "> "; blank quote lines are ">".
 * - Empty comment → no "comment:" line.
 * - A blank line separates the quote from "comment:"; without it Markdown
 *   lazy continuation folds the comment into the blockquote.
 * - Location line: (line n), (lines a–b), (page n), (element: selector), combinable.
 * - Quotes > 2000 chars: keep head + "…" + tail.
 *
 * Send composition puts the block first, because it carries the subject (the
 * quoted passage and the question about it) and the composer draft is the
 * instruction that acts on it. `---` keeps the quoted material and the
 * instruction from reading as one message.
 */

const MAX_QUOTE_LENGTH = 2000;
const HEAD_TAIL_CHARS = 800;

function quoteLines(text) {
  const s = String(text || "").trimEnd();
  if (!s) return ">";
  return s.split("\n").map((line) => line ? "> " + line : ">").join("\n");
}

function truncateQuote(text) {
  const s = String(text || "");
  if (s.length <= MAX_QUOTE_LENGTH) return s;
  const head = s.slice(0, HEAD_TAIL_CHARS);
  const tail = s.slice(-HEAD_TAIL_CHARS);
  return head + "\n…\n" + tail;
}

function formatEntry(item) {
  const lines = [];
  const location = formatReviewLocation(item);
  if (location) lines.push(location);
  lines.push(quoteLines(truncateQuote(item.quote)));
  if (item.comment) lines.push("", "comment: " + item.comment);
  return lines.join("\n");
}

function formatReviewLocation(item) {
  const { line, endLine, page, selector } = item.anchor || {};
  if (page) return `(page ${page}${item.kind === 'office' ? ' of converted preview' : ''})`;
  const lines = line ? (endLine > line ? `(lines ${line}–${endLine})` : `(line ${line})`) : '';
  if (selector) return [("(element: " + selector + ")"), lines].filter(Boolean).join(' ');
  return lines || (item.location ? `(${item.location})` : '');
}

function firstPassage(item) {
  return item.anchor?.passages?.[0] || item.anchor || {};
}

function comparePosition(a, b, keys) {
  for (const key of keys) {
    const av = a[key] ?? Infinity;
    const bv = b[key] ?? Infinity;
    if (av !== bv) return av - bv;
  }
  return 0;
}

function groupReviewComments(items) {
  const groups = [];
  const transcript = items.filter(it => it.source === "transcript");
  if (transcript.length) groups.push({ path: null, items: transcript.sort((a, b) =>
    comparePosition(firstPassage(a), firstPassage(b), ['timestamp', 'startOffset']) || a.order - b.order) });
  const byFile = new Map();
  for (const item of items.filter(it => it.source === 'file' && it.path).sort((a,b) => a.order - b.order)) {
    if (!byFile.has(item.path)) byFile.set(item.path, []);
    byFile.get(item.path).push(item);
  }
  for (const [path, fileItems] of byFile) {
    const oneSurface = new Set(fileItems.map(item => item.anchor?.surface)).size === 1;
    const allLocated = fileItems.every(item => item.anchor?.line || item.anchor?.page);
    const keys = oneSurface && !allLocated && fileItems.every(item => item.anchor?.startOffset !== undefined)
      ? ['page', 'startOffset'] : ['page', 'line', 'column', 'startOffset'];
    groups.push({ path, items: fileItems.sort((a, b) => comparePosition(a.anchor || {}, b.anchor || {}, keys) || a.order - b.order) });
  }
  return groups;
}

function formatReviewComments(items) {
  if (!Array.isArray(items) || !items.length) return '';
  const groups = groupReviewComments(items);
  return groups.map(group => `comments/questions on ${group.path || 'previous responses'}:\n\n${group.items.map(formatEntry).join('\n\n')}`).join('\n\n') + '\n';
}

function composeOutgoing(typed, drafts) {
  const text = String(typed ?? '');
  if (text.trimStart().startsWith('/')) return text;
  const block = formatReviewComments(drafts);
  if (!block) return text;
  const instruction = text.trim();
  if (!instruction) return block;
  // A blank line before the rule is load-bearing: `---` directly under a text
  // line is a setext heading, so the last comment would render as an <h2> and
  // no rule would appear at all.
  return `${block}\n\n---\n\n${instruction}`;
}

export { composeOutgoing, formatReviewComments, groupReviewComments, formatReviewLocation };
