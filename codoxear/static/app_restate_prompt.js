// The restate prompt: one user message that asks the agent to answer the last
// request again as results instead of activity.
//
// This module is pure (no DOM, no network) so the exact sent text is pinned by
// a test: the wording IS the feature. Two parts, deliberately separate:
//
//  - RESTATE_MARKER, the fixed opening words. It is the transcript's marker and
//    the key the transcript query skips by, so repeating a restate quotes the
//    original request instead of nesting one quote inside another. It is not
//    user-editable for that reason.
//  - RESTATE_INSTRUCTIONS, the rules. They answer the two complaints a long
//    thread creates: process narration (now "commentary") instead of
//    conclusions, and prose only readable by someone who watched the work.
const RESTATE_MARKER = "\u21ba Restating my last request";
const RESTATE_SENTINEL = RESTATE_MARKER + " \u2014 answer with results, not activity.";
// An agent request is usually one paragraph; a pasted document is not a request
// worth quoting whole, and every restate pays its length again.
const RESTATE_MAX_REQUEST_CHARS = 8000;

const RESTATE_INSTRUCTIONS = [
  "Answer it directly:",
  "",
  "- Lead with the conclusion: what is now true, what you produced, or the exact next step.",
  "- Report results, evidence and decisions \u2014 not your process. No play-by-play of what you tried, read, ran or discarded; keep a failure only when the failure is the answer.",
  "- Write it so it stands alone. I have read none of your progress reports: no shorthand labels (\"approach B\", \"the second option\"), no back-references (\"as above\", \"same as before\"), no undefined terms. Say what a thing is and what it does, in words that carry their own meaning.",
  "- Be concise: short on process, not on meaning. No preamble, no restating my question, no closing summary of what you did.",
  "",
  "If you already reached the answer earlier in this thread, state it again here in full rather than pointing back at it.",
].join("\n");

function normalizeRequestText(value) {
  if (typeof value !== "string") return "";
  return value.replace(/\r\n/g, "\n").replace(/[ \t]+$/gm, "").trim();
}

// Every line is quoted, including blank ones (as a bare ">"): an empty line
// would end the blockquote and the request would render as two fragments.
function quoteLines(text) {
  return text
    .split("\n")
    .map((line) => (line.length ? "> " + line : ">"))
    .join("\n");
}

function elidedRequest(text, maxChars) {
  const limit = Number.isFinite(maxChars) && maxChars > 0 ? Math.floor(maxChars) : RESTATE_MAX_REQUEST_CHARS;
  if (text.length <= limit) return { text: text, elided: 0 };
  return { text: text.slice(0, limit).trimEnd(), elided: text.length - limit };
}

function buildRestatePrompt(requestText, options = {}) {
  const normalized = normalizeRequestText(requestText);
  if (!normalized) throw new TypeError("restate prompt needs a request to quote");
  const clipped = elidedRequest(normalized, options && options.maxChars);
  const quoted = clipped.elided
    ? quoteLines(clipped.text) + "\n> \u2026[" + clipped.elided + " characters elided]"
    : quoteLines(clipped.text);
  return RESTATE_SENTINEL + "\n\n" + quoted + "\n\n" + RESTATE_INSTRUCTIONS;
}

// Staged use: the block becomes the subject of the message the reader is
// composing, so the same rule review comments use separates them — the block
// first, an `---` rule, then the typed instruction. A slash command always
// wins, because it is harness input rather than a prompt.
function composeRestateMessage(block, typed) {
  const text = String(typed ?? "");
  if (text.trimStart().startsWith("/")) return text;
  if (!block) return text;
  const instruction = text.trim();
  if (!instruction) return block;
  // A blank line before the rule is load-bearing: `---` directly under a text
  // line is a setext heading, so the block's last line would render as an <h2>
  // and no rule would appear at all.
  return `${block}\n\n---\n\n${instruction}`;
}

function isRestateText(value) {
  if (typeof value !== "string") return false;
  return value.trimStart().startsWith(RESTATE_MARKER);
}

// The transcript query's skip key: the shortest stable prefix, so a block
// written before a wording change is still recognized afterward.
function restateSkipPrefix() {
  return RESTATE_MARKER;
}

export {
  RESTATE_MARKER,
  RESTATE_SENTINEL,
  RESTATE_MAX_REQUEST_CHARS,
  RESTATE_INSTRUCTIONS,
  buildRestatePrompt,
  composeRestateMessage,
  isRestateText,
  restateSkipPrefix,
};
