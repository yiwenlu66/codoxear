import * as CodoxearReviewFormat from "./app_review_format.js";

/**
 * Review comments store: per-session drafts persisted in localStorage.
 *
 * A draft references a quoted passage (message text or file content) with an
 * attached comment. Drafts are numbered in insertion order and displayed in
 * transcript or file position order. The store is the single authority for
 * draft identity and ordering.
 *
 * Draft shape:
 *   {
 *     id: string,           // unique identifier
 *     sessionId: string,    // owning session
 *     source: "transcript" | "file",
 *     path: string | null,  // absolute path for file items
 *     displayPath: string | null, // relative path for display
 *     kind: "message" | "text" | "markdown" | "html" | "pdf" | "office",
 *     anchor: object,       // source-specific re-resolution data
 *     quote: string,        // selected text
 *     location: string | null, // formatted location (lines/page/element)
 *     comment: string,      // user comment
 *     createdAt: number,    // timestamp (ms)
 *     order: number         // insertion order (renumbered on change)
 *   }
 */

const STORAGE_KEY = "codoxear.reviewComments.v1";

function createReviewCommentsStore(options = {}) {
  const storageGetItem = typeof options.storageGetItem === "function" ? options.storageGetItem : (k) => localStorage.getItem(k);
  const storageSetItem = typeof options.storageSetItem === "function" ? options.storageSetItem : (k, v) => localStorage.setItem(k, v);

  let items = []; // draft objects
  let seq = 0; // monotonic id counter
  const subscribers = new Set();

  function load() {
    try {
      const raw = storageGetItem(STORAGE_KEY);
      if (!raw) return;
      const data = JSON.parse(raw);
      if (!data || !Array.isArray(data.items)) return;
      items = data.items.filter((it) => it && typeof it === "object" && it.id && it.sessionId);
      seq = Number(data.seq) || 0;
      if (!seq && items.length) seq = items.length;
    } catch (err) {
      items = [];
      seq = 0;
    }
  }

  function persist() {
    try {
      storageSetItem(STORAGE_KEY, JSON.stringify({ items, seq }));
    } catch (err) {
      // localStorage full or unavailable: fail silently
    }
  }

  function notify() {
    for (const fn of subscribers) {
      try {
        fn(snapshot());
      } catch (err) {
        // subscriber error: isolate it
      }
    }
  }

  function renumber() {
    const countBySession = new Map();
    for (const item of items) {
      item.order = (countBySession.get(item.sessionId) || 0) + 1;
      countBySession.set(item.sessionId, item.order);
    }
  }

  function snapshot() {
    return {
      items: items.map((it) => ({ ...it })),
      count: items.length,
    };
  }

  function get(sessionId) {
    if (!sessionId) return [];
    return items.filter((it) => it.sessionId === sessionId).map((it) => ({ ...it }));
  }

  function subscribe(fn) {
    if (typeof fn !== "function") return () => {};
    subscribers.add(fn);
    return () => { subscribers.delete(fn); };
  }

  function add(draft) {
    if (!draft || typeof draft !== "object" || !draft.sessionId) return null;
    const item = {
      id: `c${++seq}`,
      sessionId: String(draft.sessionId),
      source: String(draft.source || "transcript"),
      path: draft.path ? String(draft.path) : null,
      displayPath: draft.displayPath ? String(draft.displayPath) : null,
      kind: String(draft.kind || "message"),
      anchor: draft.anchor || {},
      quote: String(draft.quote || ""),
      location: draft.location ? String(draft.location) : null,
      comment: String(draft.comment || ""),
      createdAt: Date.now(),
      order: items.length + 1,
    };
    items.push(item);
    renumber();
    persist();
    notify();
    return { ...item };
  }

  function update(id, changes) {
    const item = items.find((it) => it.id === id);
    if (!item || !changes || typeof changes !== "object") return null;
    if (changes.comment !== undefined) item.comment = String(changes.comment);
    if (changes.location !== undefined) item.location = changes.location ? String(changes.location) : null;
    if (changes.anchor !== undefined) item.anchor = changes.anchor || {};
    persist();
    notify();
    return { ...item };
  }

  function remove(id) {
    const idx = items.findIndex((it) => it.id === id);
    if (idx === -1) return false;
    items.splice(idx, 1);
    renumber();
    persist();
    notify();
    return true;
  }

  function clear(sessionId) {
    if (!sessionId) return 0;
    const before = items.length;
    items = items.filter((it) => it.sessionId !== sessionId);
    const removed = before - items.length;
    if (removed > 0) {
      renumber();
      persist();
      notify();
    }
    return removed;
  }

  function restoreItems(drafts) {
    const ids = new Set(items.map(item => item.id));
    items.push(...drafts.filter(item => !ids.has(item.id)).map(item => ({ ...item })));
    items.sort((a, b) => Number(a.id.slice(1)) - Number(b.id.slice(1)));
    renumber();
    persist();
    notify();
  }

  // Freeze the submission at dispatch. ACK consumes only versions included
  // in that payload; newer edits and comments still belong to the composer.
  function prepareOutgoing(sessionId, typed) {
    const drafts = String(typed ?? '').trimStart().startsWith('/') ? [] : get(sessionId);
    const versions = new Map(drafts.map(item => [item.id, item]));
    let removed = [];
    return {
      text: CodoxearReviewFormat.composeOutgoing(typed, drafts),
      confirm() {
        removed = items.filter(item => {
          const submitted = versions.get(item.id);
          return submitted && item.comment === submitted.comment && item.anchor === submitted.anchor && item.location === submitted.location;
        });
        if (!removed.length) return;
        const ids = new Set(removed.map(item => item.id));
        items = items.filter(item => !ids.has(item.id));
        renumber();
        persist();
        notify();
      },
      recover() {
        if (!removed.length) return false;
        restoreItems(removed);
        removed = [];
        return true;
      },
    };
  }

  function restoreSnapshot(data) {
    if (!data || !Array.isArray(data.items)) return false;
    items = data.items.map((it) => ({ ...it }));
    seq = Math.max(seq, Number(data.seq) || 0, ...items.map(item => Number(item.id.slice(1)) || 0));
    renumber();
    persist();
    notify();
    return true;
  }

  load();
  renumber();

  return Object.freeze({
    get,
    snapshot,
    subscribe,
    add,
    update,
    remove,
    clear,
    restoreSnapshot,
    restoreItems,
    prepareOutgoing,
  });
}

export { createReviewCommentsStore };
