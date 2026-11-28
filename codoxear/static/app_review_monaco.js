import { modelReviewAnchor, resolveModelReviewAnchor } from './app_review_file_anchor.js';

function createMonacoReviewAdapter({ editor, documentTarget: doc, refreshSelection, refreshComments, canSelect, edit, remove }) {
  let decorations = [];
  const zones = new Map();
  // Monaco writes a pixel height onto the zone itself; only its child has
  // the natural card height, including wrapped text at the current width.
  const observer = new doc.defaultView.ResizeObserver(entries => {
    editor.changeViewZones(access => {
      for (const { target } of entries) {
        const zone = zones.get(target);
        if (!zone) continue;
        const height = Math.ceil(target.getBoundingClientRect().height);
        if (!height || height === zone.spec.heightInPx) continue;
        zone.spec.heightInPx = height;
        access.layoutZone(zone.id);
      }
    });
  });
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
    
    const card = doc.createElement('div');
    card.className = 'pcMonacoCard';
    card.append(head, text, foot);
    const content = doc.createElement('div');
    content.className = 'pcMonacoContent';
    content.append(card);
    node.append(content);
    return { node, content };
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
      observer.disconnect();
      for (const { id } of zones.values()) access.removeZone(id);
      zones.clear();
      for (const { lastLine, item } of resolved) {
        const { node, content } = makeZone(item);
        const spec = { afterLineNumber: lastLine, heightInPx: 1, suppressMouseDown: false, domNode: node };
        zones.set(content, { id: access.addZone(spec), spec });
        observer.observe(content);
      }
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
    if (decorations.length || zones.size) update([]);
    observer.disconnect();
  } });
}

export { createMonacoReviewAdapter };
