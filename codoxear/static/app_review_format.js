/**
 * Review comments formatter: produces the plain-text block inserted into the
 * composer.
 *
 * Output format:
 *   comments/questions on previous responses:
 *
 *   > assistant text
 *   comment: xxx
 *
 *   comments/questions on /abs/path/to/file:
 *
 *   (lines 12–14)
 *   > file content
 *   comment: xxx
 *
 * Rules:
 * - Previous responses first (transcript order), then files (first-commented order).
 * - Within a file, items are ordered by position.
 * - Every quote line starts with "> "; blank quote lines are ">".
 * - Empty comment → no "comment:" line.
 * - Location line: (line n), (lines a–b), (page n), (element: selector), combinable.
 * - Quotes > 2000 chars: keep head + "…" + tail.
 */

const MAX_QUOTE_LENGTH = 2000;
const HEAD_TAIL_CHARS = 800;

function quoteLines(text) {
  const s = String(text || "").trimEnd();
  if (!s) return ">";
  return s.split("\n").map((line) => "> " + line).join("\n");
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
  if (item.location) lines.push("(" + item.location + ")");
  lines.push(quoteLines(truncateQuote(item.quote)));
  if (item.comment) lines.push("comment: " + item.comment);
  return lines.join("\n");
}

function formatReviewComments(items) {
  if (!Array.isArray(items) || items.length === 0) return "";

  const groups = [];
  const transcript = items.filter((it) => it.source === "transcript").sort((a, b) => a.order - b.order);
  if (transcript.length) {
    const entries = transcript.map(formatEntry).join("\n\n");
    groups.push("comments/questions on previous responses:\n\n" + entries);
  }

  const files = items.filter((it) => it.source === "file");
  const paths = [...new Set(files.map((it) => it.path))].filter(Boolean);
  for (const path of paths) {
    const fileItems = files.filter((it) => it.path === path).sort((a, b) => a.order - b.order);
    const entries = fileItems.map(formatEntry).join("\n\n");
    groups.push("comments/questions on " + path + ":\n\n" + entries);
  }

  return groups.join("\n\n") + "\n";
}

export { formatReviewComments };
