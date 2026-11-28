// A quote uses the same text projection at capture and at re-resolution.
// Keep a map to DOM nodes without including UI chrome or duplicating KaTeX.
const SKIP = 'button, script, style, template, noscript, [hidden], .msg-copy-btn, .pcLayer';
const BLOCK = 'address, article, blockquote, div, h1, h2, h3, h4, h5, h6, li, p, pre, section, tr';

function projectReviewText(root) {
  let text = "";
  const parts = [];
  function newline() {
    if (text && !text.endsWith("\n")) text += "\n";
  }
  function add(node, value, atomic = false) {
    if (!value) return;
    parts.push({ node, start: text.length, end: text.length + value.length, atomic });
    text += value;
  }
  function visit(node) {
    if (node.nodeType === 3) {
      add(node, node.nodeValue);
      return;
    }
    if (node.nodeType !== 1 || node.matches(SKIP)) return;
    if (node.matches('.katex')) {
      const tex = node.querySelector('annotation[encoding="application/x-tex"]');
      if (tex) {
        add(node, tex.textContent, true);
        return;
      }
    }
    if (node.matches('br')) {
      newline();
      return;
    }
    const block = node !== root && node.matches(BLOCK);
    if (block) newline();
    for (const child of node.childNodes) visit(child);
    if (block) newline();
  }
  visit(root);
  return { text, parts };
}

function makeQuoteAnchor(text, start, end) {
  return {
    startOffset: start,
    endOffset: end,
    exact: text.slice(start, end),
    prefix: text.slice(Math.max(0, start - 32), start),
    suffix: text.slice(end, end + 32),
  };
}

function captureReviewRange(projection, range, { trim = true } = {}) {
  let start = null;
  let end = null;
  for (const part of projection.parts) {
    const { node } = part;
    if (!range.intersectsNode(node)) continue;
    const from = !part.atomic && range.startContainer === node ? range.startOffset : 0;
    const to = !part.atomic && range.endContainer === node ? range.endOffset : part.end - part.start;
    if (from >= to) continue;
    start ??= part.start + from;
    end = part.start + to;
  }
  if (start === null) return null;
  const exact = projection.text.slice(start, end);
  if (!exact.trim()) return null;
  if (!trim) return makeQuoteAnchor(projection.text, start, end);
  return makeQuoteAnchor(projection.text, start + exact.length - exact.trimStart().length, start + exact.trimEnd().length);
}

// Context distinguishes copies of the same quote; position breaks remaining
// ties. Never highlight different text at a stale offset.
function resolveQuoteAnchor(text, anchor, { min = 0, max = text.length } = {}) {
  const { exact = "", prefix = "", suffix = "", startOffset = 0 } = anchor;
  if (!exact) return null;
  let best = null;
  let bestScore = -1;
  let bestDistance = Infinity;
  for (let start = text.indexOf(exact, min); start >= 0 && start <= max; start = text.indexOf(exact, start + 1)) {
    const end = start + exact.length;
    let left = 0;
    while (left < prefix.length && start > left && prefix.at(-1 - left) === text[start - 1 - left]) left++;
    let right = 0;
    while (right < suffix.length && suffix[right] === text[end + right]) right++;
    const score = left + right;
    const distance = Math.abs(start - startOffset);
    if (score > bestScore || (score === bestScore && distance < bestDistance)) {
      best = { start, end };
      bestScore = score;
      bestDistance = distance;
    }
  }
  return best;
}

function reviewRanges(projection, offsets) {
  if (!offsets) return [];
  const { start, end } = offsets;
  const ranges = [];
  for (const part of projection.parts) {
    if (part.end <= start || part.start >= end) continue;
    const range = part.node.ownerDocument.createRange();
    if (part.atomic) range.selectNode(part.node);
    else {
      range.setStart(part.node, Math.max(start - part.start, 0));
      range.setEnd(part.node, Math.min(end, part.end) - part.start);
    }
    ranges.push(range);
  }
  return ranges;
}

function reviewRects(ranges) {
  return ranges.flatMap(range => Array.from(range.getClientRects())).filter(rect => rect.width > 0 && rect.height > 0);
}

function paintReviewHighlights(view, name, ranges) {
  const highlights = view?.CSS?.highlights;
  if (!highlights || typeof view.Highlight !== "function") return;
  if (!ranges.length) highlights.delete(name);
  else {
    const highlight = new view.Highlight();
    for (const range of ranges) highlight.add(range);
    highlights.set(name, highlight);
  }
}

export { projectReviewText, makeQuoteAnchor, captureReviewRange, resolveQuoteAnchor, reviewRanges, reviewRects, paintReviewHighlights };
