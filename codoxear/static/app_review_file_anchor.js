import { makeQuoteAnchor, resolveQuoteAnchor, projectReviewText } from './app_review_anchor.js';

function lineAt(text, offset) {
  return 1 + (text.slice(0, offset).match(/\n/g)?.length || 0);
}

function sourceLines(text, start, end) {
  return { line: lineAt(text, start), endLine: lineAt(text, Math.max(start, end - 1)), column: start - text.slice(0, start).lastIndexOf('\n') };
}

// Rendered selections can span Markdown markup or HTML tags. Use a unique
// source match, or ordered unique boundary fragments; never guess a line when
// repeated source text cannot be distinguished.
function locateReviewSource(raw, exact) {
  if (!raw || !exact) return {};
  const uniqueOffset = (needle, from = 0) => {
    const at = raw.indexOf(needle, from);
    return at >= 0 && raw.indexOf(needle, at + 1) < 0 ? at : -1;
  };
  const start = uniqueOffset(exact);
  if (start >= 0) return sourceLines(raw, start, start + exact.length);
  const lines = exact.split(/\n+/).map(line => line.trim()).filter(Boolean);
  if (lines.length < 2 || lines[0].length < 6 || lines.at(-1).length < 6) return {};
  const first = uniqueOffset(lines[0]);
  const last = first < 0 ? -1 : uniqueOffset(lines.at(-1), first + lines[0].length);
  return last < 0 ? {} : sourceLines(raw, first, last + lines.at(-1).length);
}

function elementReviewQuote(element) {
  switch (element.tagName) {
    case 'IMG': {
      const src = element.getAttribute('data-codoxear-image-original-src') ?? element.getAttribute('src') ?? '';
      return `[image alt=${JSON.stringify(element.getAttribute('alt') || '')} src=${JSON.stringify(src)}]`;
    }
    case 'TABLE': {
      const cell = value => value.trim().replace(/\|/g, '\\|').replace(/\s+/g, ' ');
      const rows = Array.from(element.rows, row => Array.from(row.cells, td => cell(td.innerText ?? td.textContent)));
      if (!rows.length) return '';
      const cols = rows.reduce((count, row) => Math.max(count, row.length), 0);
      if (!cols) return '';
      const rowText = row => `| ${Array.from({ length: cols }, (_, i) => row[i] || '').join(' | ')} |`;
      return [rowText(rows[0]), rowText(Array(cols).fill('---')), ...rows.slice(1).map(rowText)].join('\n');
    }
    case 'PRE': return projectReviewText(element).text.trimEnd();
    default: return (element.innerText || projectReviewText(element).text).trim();
  }
}

function elementReviewSelector(element, root, escapeCss) {
  const path = [];
  let node = element;
  while (node && node !== root) {
    if (node.id) {
      const id = `#${escapeCss(node.id)}`;
      if (root.querySelectorAll(id).length === 1) {
        path.unshift(id);
        return path.join(' > ');
      }
    }
    const tag = escapeCss(node.localName);
    let nth = 1;
    for (let sibling = node.previousElementSibling; sibling; sibling = sibling.previousElementSibling) {
      if (sibling.localName === node.localName) nth++;
    }
    path.unshift(`${tag}:nth-of-type(${nth})`);
    node = node.parentElement;
  }
  return path.length ? `:scope > ${path.join(' > ')}` : '';
}

function locateReviewElementSource(raw, element, root, quote, kind) {
  const tag = element.localName;
  if (kind === 'html' && /^[a-z][\w:-]*$/.test(tag)) {
    const nodes = Array.from(root.querySelectorAll(tag));
    const index = nodes.indexOf(element);
    const tags = Array.from(raw.matchAll(new RegExp(`<${tag}(?=[\\s/>])[^>]*>`, 'gi')));
    // The DOM can synthesize tbody etc.; only use the ordinal when source and
    // document counts agree. For nested same-tag elements only report start.
    if (index >= 0 && nodes.length === tags.length) {
      const opening = tags[index];
      const from = opening.index + opening[0].length;
      const close = new RegExp(`</${tag}\\s*>`, 'i').exec(raw.slice(from));
      const end = close && !element.querySelector(tag) && !['area', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'wbr'].includes(tag)
        ? from + close.index + close[0].length : from;
      return sourceLines(raw, opening.index, end);
    }
  }
  if (tag === 'img') {
    const src = element.getAttribute('data-codoxear-image-original-src') ?? element.getAttribute('src');
    if (src) return locateReviewSource(raw, src);
  }
  if (tag === 'table' && kind === 'markdown') {
    const rows = Array.from(element.rows, row => Array.from(row.cells, td => td.textContent.trim()).find(Boolean));
    if (rows.length > 1 && rows[0] && rows.at(-1)) {
      const first = locateReviewSource(raw, rows[0]);
      const last = locateReviewSource(raw, rows.at(-1));
      if (first.line && last.line >= first.line) return { ...first, endLine: last.line };
    }
  }
  return locateReviewSource(raw, quote);
}

function modelReviewAnchor(model, selection) {
  const value = model.getValue();
  const start = model.getOffsetAt(selection.getStartPosition());
  const end = model.getOffsetAt(selection.getEndPosition());
  return { ...makeQuoteAnchor(value, start, end), ...sourceLines(value, start, end), surface: 'source' };
}

function resolveModelReviewAnchor(model, anchor, value = model.getValue()) {
  const lineCount = model.getLineCount();
  const oldLine = Math.max(1, Math.min(lineCount, anchor.line || 1));
  const min = model.getOffsetAt({ lineNumber: Math.max(1, oldLine - 80), column: 1 });
  const maxLine = Math.min(lineCount, oldLine + 80);
  const max = model.getOffsetAt({ lineNumber: maxLine, column: model.getLineMaxColumn(maxLine) });
  const hit = resolveQuoteAnchor(value, anchor, { min, max });
  if (!hit) return null;
  const start = model.getPositionAt(hit.start);
  const end = model.getPositionAt(hit.end);
  const last = model.getPositionAt(hit.end - 1);
  return {
    range: { startLineNumber: start.lineNumber, startColumn: start.column, endLineNumber: end.lineNumber, endColumn: end.column },
    lastLine: last.lineNumber,
  };
}

export { sourceLines, locateReviewSource, elementReviewQuote, elementReviewSelector, locateReviewElementSource, modelReviewAnchor, resolveModelReviewAnchor };
