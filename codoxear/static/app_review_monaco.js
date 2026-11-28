import { modelReviewAnchor, resolveModelReviewAnchor } from './app_review_file_anchor.js';

function createMonacoReviewAdapter({ editor, documentTarget: doc, refreshSelection, refreshComments, canSelect, edit, remove }) {
  let decorations = [];
  let zones = [];
  const listeners = [
    editor.onDidChangeCursorSelection(() => refreshSelection()),
    editor.onDidChangeModelContent(refreshComments),
  ];

  function readSelection() {
    if (!canSelect()) return null;
    const model = editor.getModel();
    const selection = editor.getSelection();
    if (!model || !selection || selection.isEmpty()) return null;
    const anchor = modelReviewAnchor(model, selection);
    if (!anchor.exact.trim()) return null;
    const point = editor.getScrolledVisiblePosition(selection.getPosition());
    if (!point) return null;
    const box = editor.getDomNode().getBoundingClientRect();
    const left = box.left + point.left;
    const top = box.top + point.top;
    if (top < box.top || top >= box.bottom) return null;
    return {
      anchor, quote: anchor.exact,
      rect: { left, right: left, top, bottom: top + point.height },
      clearSelection: () => editor.setPosition(selection.getPosition()),
    };
  }

  function makeZone(item) {
    const node = doc.createElement('div');
    node.className = 'pcMonacoZone';
    node.dataset.reviewId = item.id;
    
    const head = doc.createElement('div');
    head.className = 'pcCardHead';
    const num = doc.createElement('span');
    num.className = 'pcNum';
    num.textContent = String(item.order);
    const quote = doc.createElement('span');
    quote.className = 'pcQuote';
    quote.textContent = item.quote;
    head.append(num, quote);
    
    const text = doc.createElement('div');
    text.className = 'pcCardText';
    text.textContent = item.comment;
    
    const foot = doc.createElement('div');
    foot.className = 'pcCardFoot';
    const editLink = doc.createElement('button');
    editLink.className = 'pcLink';
    editLink.type = 'button';
    editLink.textContent = 'Edit';
    editLink.onclick = () => edit(item, node.getBoundingClientRect());
    const delLink = doc.createElement('button');
    delLink.className = 'pcLink';
    delLink.type = 'button';
    delLink.textContent = 'Delete';
    delLink.onclick = () => remove(item.id);
    foot.append(editLink, delLink);
    
    node.append(head, text, foot);
    return node;
  }

  function update(items) {
    const model = editor.getModel();
    if (!model) return;
    const text = items.length ? model.getValue() : '';
    const resolved = items.flatMap(item => {
      if (item.anchor.surface !== 'source') return [];
      const hit = resolveModelReviewAnchor(model, item.anchor, text);
      return hit ? [{ item, ...hit }] : [];
    });
    if (Boolean(decorations.length) !== Boolean(resolved.length)) editor.updateOptions({ glyphMargin: Boolean(resolved.length) });
    decorations = editor.deltaDecorations(decorations, resolved.map(({ range, lastLine, item }) => ({
      range, options: { className: 'pcMonacoHighlight', description: 'review comment' },
    })).concat(resolved.map(({ lastLine, item }) => ({
      range: { startLineNumber: lastLine, startColumn: 1, endLineNumber: lastLine, endColumn: 1 },
      options: { glyphMarginClassName: 'pcMonacoGlyph', glyphMarginHoverMessage: { value: `Comment ${item.order}` }, description: 'review comment marker' },
    }))));
    editor.changeViewZones(access => {
      for (const zone of zones) access.removeZone(zone);
      zones = resolved.map(({ lastLine, item }) => {
        const domNode = makeZone(item);
        const measureId = access.addZone({
          afterLineNumber: lastLine, heightInPx: 1, suppressMouseDown: false, domNode,
        });
        requestAnimationFrame(() => {
          const measured = domNode.offsetHeight;
          if (measured > 1) {
            editor.changeViewZones(a => {
              a.removeZone(measureId);
              a.addZone({
                afterLineNumber: lastLine, heightInPx: measured, suppressMouseDown: false, domNode,
              });
            });
          }
        });
        return measureId;
      });
    });
  }

  function jump(item) {
    const model = editor.getModel();
    const hit = model && resolveModelReviewAnchor(model, item.anchor);
    if (!hit) return false;
    editor.revealLineInCenter(hit.range.startLineNumber);
    const zone = Array.from(editor.getDomNode().querySelectorAll('.pcMonacoZone')).find(node => node.dataset.reviewId === item.id);
    zone?.animate([{ opacity: 0.35 }, { opacity: 1 }], 750);
    return true;
  }

  return Object.freeze({ readSelection, update, jump, dispose() {
    for (const listener of listeners) listener.dispose();
    if (decorations.length || zones.length) update([]);
  } });
}

export { createMonacoReviewAdapter };
