import * as CodoxearReviewFormat from "./app_review_format.js";

/**
 * Review comments store: per-session drafts persisted in localStorage and,
 * when an API is supplied, synchronized through item-level server ops.
 *
 * A draft references a quoted passage (message text or file content) with an
 * attached comment. Drafts are numbered in canonical `(createdAt, id)` order
 * and displayed in transcript or file position order. The store is the single
 * authority for draft identity, ordering, local persistence, and server merge.
 *
 * Draft shape:
 *   {
 *     id: string,           // globally unique identifier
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
 *     order: number         // canonical order (renumbered on change)
 *   }
 *
 * Server pulls apply one collection merge: (1) omit tombstones and records
 * with a queued delete, (2) prefer local copies with a queued upsert,
 * (3) take the remaining live server records, and (4) append and queue local
 * items whose ids occur nowhere in the server payload. Step 4 builds that
 * payload-id set from live records AND tombstones; this is the tombstone guard
 * that prevents a locally deleted, already-pushed id from being re-added.
 *
 * The first pull for a session (companion rev absent) additionally reconciles
 * legacy per-device ids before merging. Unknown or content-different local ids
 * are re-issued, identical server records are adopted, and tombstone matches
 * are dropped, so two upgraded devices cannot overwrite each other's `c1`.
 * Once a companion exists, including companion 0, this migration never runs.
 */

const STORAGE_KEY = "codoxear.reviewComments.v1";
const COMPANION_PREFIX = "codoxear.reviewComments.";
const DEBOUNCE_MS = 150;

function createReviewCommentsStore(options = {}) {
  const storageGetItem = typeof options.storageGetItem === "function" ? options.storageGetItem : (k) => localStorage.getItem(k);
  const storageSetItem = typeof options.storageSetItem === "function" ? options.storageSetItem : (k, v) => localStorage.setItem(k, v);
  const storageRemoveItem = typeof options.storageRemoveItem === "function" ? options.storageRemoveItem : (k) => localStorage.removeItem(k);
  const api = typeof options.api === "function" ? options.api : null;
  const sessionState = options.sessionState && typeof options.sessionState.get === "function" && typeof options.sessionState.subscribe === "function"
    ? options.sessionState : null;
  const sessionCatalog = options.sessionCatalog && typeof options.sessionCatalog.get === "function" && typeof options.sessionCatalog.subscribe === "function"
    ? options.sessionCatalog : null;
  const now = typeof options.now === "function" ? options.now : Date.now;
  const consoleError = typeof options.consoleError === "function" ? options.consoleError : () => {};
  const setTimeoutFn = typeof globalThis.setTimeout === "function" ? globalThis.setTimeout.bind(globalThis) : null;
  const clearTimeoutFn = typeof globalThis.clearTimeout === "function" ? globalThis.clearTimeout.bind(globalThis) : null;

  let items = []; // draft objects; tombstones exist only in server payloads
  let seq = 0; // persisted id counter, shared with the legacy storage shape
  let lastCreatedAt = 0;
  const subscribers = new Set();
  // Last op for an id wins. Map.set preserves an existing id's position.
  const ops = new Map();
  const pulls = new Map();
  const pushes = new Map();
  const failedSessions = new Set();
  let debounceHandle = null;

  function readNow() {
    const value = Number(now());
    return Number.isFinite(value) ? value : Date.now();
  }

  function observeCreatedAt() {
    for (const item of items) {
      const value = Number(item.createdAt);
      if (Number.isFinite(value) && value > lastCreatedAt) lastCreatedAt = value;
    }
  }

  function nextCreatedAt() {
    lastCreatedAt = Math.max(readNow(), lastCreatedAt + 1);
    return lastCreatedAt;
  }

  function compareCanonical(a, b) {
    const timeDelta = (Number(a.createdAt) || 0) - (Number(b.createdAt) || 0);
    if (timeDelta) return timeDelta;
    const aid = String(a.id);
    const bid = String(b.id);
    return aid < bid ? -1 : aid > bid ? 1 : 0;
  }

  function freshId(createdAt = readNow()) {
    let id;
    do {
      const stamp = Math.max(0, Math.floor(createdAt)).toString(36);
      const counter = (++seq).toString(36);
      const random = Math.random().toString(36).slice(2, 12).padEnd(10, "0");
      id = `c${stamp}${counter}${random}`;
    } while (items.some((item) => item.id === id) || ops.has(id));
    return id;
  }

  function load() {
    try {
      const raw = storageGetItem(STORAGE_KEY);
      if (!raw) return;
      const data = JSON.parse(raw);
      if (!data || !Array.isArray(data.items)) return;
      items = data.items.filter((it) => it && typeof it === "object" && it.id && it.sessionId);
      seq = Number(data.seq) || 0;
      if (!seq && items.length) seq = items.length;
      observeCreatedAt();
    } catch (err) {
      items = [];
      seq = 0;
      lastCreatedAt = 0;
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

  function companionKey(sessionId) {
    return `${COMPANION_PREFIX}${sessionId}.server_rev`;
  }

  function companionRev(sessionId) {
    let raw;
    try {
      raw = storageGetItem(companionKey(sessionId));
    } catch (err) {
      return null;
    }
    if (raw === null || raw === undefined || raw === "") return null;
    const value = Number(raw);
    if (Number.isFinite(value) && value >= 0) return value;
    try {
      storageRemoveItem(companionKey(sessionId));
    } catch (err) {
      // Invalid companion data is treated as first contact even if removal fails.
    }
    return null;
  }

  function writeCompanion(sessionId, rev) {
    try {
      // Zero is a real companion: it records that legacy migration ran against
      // an empty server and must not run again on the next empty pull.
      storageSetItem(companionKey(sessionId), String(Math.max(0, Number(rev) || 0)));
    } catch (err) {
      // A later reconcile retries the companion write.
    }
  }

  function reviewPath(sessionId) {
    return `/api/sessions/${encodeURIComponent(sessionId)}/review-comments`;
  }

  function wireItem(item) {
    return {
      id: item.id,
      source: item.source,
      path: item.path,
      displayPath: item.displayPath,
      kind: item.kind,
      anchor: item.anchor,
      quote: item.quote,
      location: item.location,
      comment: item.comment,
      createdAt: item.createdAt,
    };
  }

  function serverItem(sessionId, record) {
    return {
      id: String(record.id),
      sessionId,
      source: String(record.source || "transcript"),
      path: record.path ? String(record.path) : null,
      displayPath: record.displayPath ? String(record.displayPath) : null,
      kind: String(record.kind || "message"),
      anchor: record.anchor || {},
      quote: String(record.quote || ""),
      location: record.location ? String(record.location) : null,
      comment: String(record.comment || ""),
      createdAt: Number.isFinite(Number(record.createdAt)) ? Number(record.createdAt) : 0,
      order: 0,
    };
  }

  function opId(op) {
    return op.op === "upsert" ? op.item.id : op.id;
  }

  function cancelDebounce() {
    if (debounceHandle === null || !clearTimeoutFn) return;
    clearTimeoutFn(debounceHandle);
    debounceHandle = null;
  }

  function scheduleFlush() {
    if (!api || !ops.size || debounceHandle !== null || !setTimeoutFn) return;
    debounceHandle = setTimeoutFn(() => {
      debounceHandle = null;
      void flushOps();
    }, DEBOUNCE_MS);
  }

  function queueOp(op, schedule = true) {
    if (!api) return;
    ops.set(opId(op), op);
    if (schedule) scheduleFlush();
  }

  function queueUpsert(item, schedule = true) {
    queueOp({ sessionId: item.sessionId, op: "upsert", item: wireItem(item) }, schedule);
  }

  function queueDelete(sessionId, id, schedule = true) {
    queueOp({ sessionId, op: "delete", id }, schedule);
  }

  function hasSessionOps(sessionId) {
    for (const op of ops.values()) if (op.sessionId === sessionId) return true;
    return false;
  }

  function clearSessionOps(sessionId) {
    for (const [id, op] of ops) if (op.sessionId === sessionId) ops.delete(id);
    if (!ops.size) cancelDebounce();
  }

  function sameLegacyContent(local, server) {
    return local.comment === String(server.comment || "")
      && local.quote === String(server.quote || "")
      && local.location === (server.location ? String(server.location) : null)
      && JSON.stringify(local.anchor) === JSON.stringify(server.anchor || {});
  }

  function migrateLegacyLocal(sessionId, records) {
    const serverById = new Map(records.map((record) => [String(record.id), record]));
    const local = items.filter((item) => item.sessionId === sessionId);
    const dropped = new Set();
    for (const item of local) {
      const oldId = item.id;
      const server = serverById.get(oldId);
      if (server && server.deleted) {
        dropped.add(oldId);
        ops.delete(oldId);
        continue;
      }
      if (server && sameLegacyContent(item, server)) {
        // Adopt the server record in the main merge; no local op survives.
        ops.delete(oldId);
        continue;
      }
      item.id = freshId();
      ops.delete(oldId);
      queueUpsert(item, false);
    }
    if (dropped.size) items = items.filter((item) => item.sessionId !== sessionId || !dropped.has(item.id));
  }

  function applyServerState(sessionId, payload) {
    const rev = Math.max(0, Number(payload && payload.rev) || 0);
    const companion = companionRev(sessionId);
    if (companion !== null && rev < companion) return false;
    const records = (Array.isArray(payload && payload.items) ? payload.items : [])
      .filter((record) => record && typeof record === "object" && record.id);

    if (companion === null) migrateLegacyLocal(sessionId, records);

    const local = items.filter((item) => item.sessionId === sessionId);
    const localById = new Map(local.map((item) => [item.id, item]));
    const queuedDeletes = new Set();
    const queuedUpserts = new Set();
    for (const [id, op] of ops) {
      if (op.sessionId !== sessionId) continue;
      if (op.op === "delete") queuedDeletes.add(id);
      else queuedUpserts.add(id);
    }
    // Complete-payload identity, not live-item identity: step 4 must know a
    // tombstone so it cannot append a deleted local id back into the set.
    const serverIds = new Set(records.map((record) => String(record.id)));
    const included = new Set();
    const merged = [];

    // Steps 1–3: local queued upserts win; other live records come from the
    // server. A queued upsert may intentionally win over a server tombstone;
    // the guard is specifically against step-4 resurrection after a delete.
    for (const record of records) {
      const id = String(record.id);
      if (queuedDeletes.has(id)) continue;
      const localItem = localById.get(id);
      if (queuedUpserts.has(id) && localItem) {
        merged.push(localItem);
        included.add(id);
      } else if (!record.deleted) {
        merged.push(serverItem(sessionId, record));
        included.add(id);
      }
    }

    for (const item of local) {
      if (included.has(item.id) || queuedDeletes.has(item.id)) continue;
      if (queuedUpserts.has(item.id)) {
        // Step 2 also covers an upsert absent from the server payload.
        merged.push(item);
        included.add(item.id);
      } else if (!serverIds.has(item.id)) {
        // Step 4: an unknown id is an unsent/lost upload, never a deletion.
        merged.push(item);
        included.add(item.id);
        queueUpsert(item, false);
      }
      // A known tombstone with no local upsert is deliberately omitted.
    }

    items = items.filter((item) => item.sessionId !== sessionId).concat(merged);
    items.sort(compareCanonical);
    observeCreatedAt();
    renumber();
    writeCompanion(sessionId, rev);
    persist();
    notify();
    scheduleFlush();
    return true;
  }

  function reconcileSession(sessionId) {
    if (!api || !sessionId) return Promise.resolve(false);
    if (pulls.has(sessionId)) return pulls.get(sessionId);
    let promise;
    promise = Promise.resolve().then(async () => {
      try {
        const response = await api(reviewPath(sessionId), { method: "GET" });
        applyServerState(sessionId, response);
        failedSessions.delete(sessionId);
        return true;
      } catch (err) {
        // Deleted sessions and offline reads leave the local cache untouched.
        return false;
      } finally {
        if (pulls.get(sessionId) === promise) pulls.delete(sessionId);
      }
    });
    pulls.set(sessionId, promise);
    return promise;
  }

  function hasOpsBeyond(sessionId, sent) {
    const sentById = new Map(sent.map(([id, op]) => [id, op]));
    for (const [id, op] of ops) {
      if (op.sessionId !== sessionId) continue;
      if (!sentById.has(id) || sentById.get(id) !== op) return true;
    }
    return false;
  }

  function flushSession(sessionId) {
    if (!api || !sessionId) return Promise.resolve(false);
    if (pushes.has(sessionId)) return pushes.get(sessionId);
    let promise;
    promise = Promise.resolve().then(async () => {
      let sent = [];
      try {
        if (companionRev(sessionId) === null) {
          // Never let a pre-upgrade id reach POST before first-contact collision
          // reconciliation has run.
          const reconciled = await reconcileSession(sessionId);
          if (!reconciled || companionRev(sessionId) === null) {
            failedSessions.add(sessionId);
            return false;
          }
        }
        sent = [...ops].filter(([, op]) => op.sessionId === sessionId);
        if (!sent.length) {
          failedSessions.delete(sessionId);
          return true;
        }
        const body = {
          ops: sent.map(([, op]) => op.op === "upsert"
            ? { op: "upsert", item: op.item }
            : { op: "delete", id: op.id }),
        };
        try {
          const response = await api(reviewPath(sessionId), { method: "POST", body });
          // Clear exactly the versions sent. A mutation during the request has
          // replaced its Map value and remains queued for the next flush.
          for (const [id, op] of sent) if (ops.get(id) === op) ops.delete(id);
          failedSessions.delete(sessionId);
          applyServerState(sessionId, response);
          return true;
        } catch (err) {
          if (err && err.status === 404) {
            clearSessionOps(sessionId);
            failedSessions.delete(sessionId);
            return false;
          }
          failedSessions.add(sessionId);
          consoleError("review comment upload failed", err);
          return false;
        }
      } finally {
        if (pushes.get(sessionId) === promise) pushes.delete(sessionId);
        if (sent.length && hasOpsBeyond(sessionId, sent)) scheduleFlush();
        if (!ops.size) cancelDebounce();
      }
    });
    pushes.set(sessionId, promise);
    return promise;
  }

  async function flushOps() {
    if (!api || !ops.size) return;
    cancelDebounce();
    const sessionIds = new Set();
    for (const op of ops.values()) sessionIds.add(op.sessionId);
    await Promise.all([...sessionIds].map((sessionId) => flushSession(sessionId)));
  }

  function add(draft) {
    if (!draft || typeof draft !== "object" || !draft.sessionId) return null;
    const createdAt = nextCreatedAt();
    const item = {
      id: freshId(createdAt),
      sessionId: String(draft.sessionId),
      source: String(draft.source || "transcript"),
      path: draft.path ? String(draft.path) : null,
      displayPath: draft.displayPath ? String(draft.displayPath) : null,
      kind: String(draft.kind || "message"),
      anchor: draft.anchor || {},
      quote: String(draft.quote || ""),
      location: draft.location ? String(draft.location) : null,
      comment: String(draft.comment || ""),
      createdAt,
      order: items.length + 1,
    };
    items.push(item);
    renumber();
    queueUpsert(item);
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
    queueUpsert(item);
    persist();
    notify();
    return { ...item };
  }

  function remove(id) {
    const idx = items.findIndex((it) => it.id === id);
    if (idx === -1) return false;
    const [item] = items.splice(idx, 1);
    renumber();
    queueDelete(item.sessionId, id);
    persist();
    notify();
    return true;
  }

  function clear(sessionId) {
    if (!sessionId) return 0;
    const removedItems = items.filter((item) => item.sessionId === sessionId);
    if (!removedItems.length) return 0;
    items = items.filter((item) => item.sessionId !== sessionId);
    renumber();
    for (const item of removedItems) queueDelete(sessionId, item.id, false);
    scheduleFlush();
    persist();
    notify();
    return removedItems.length;
  }

  function restoreItems(drafts) {
    const ids = new Set(items.map(item => item.id));
    const restored = drafts.filter(item => !ids.has(item.id)).map(item => ({ ...item }));
    items.push(...restored);
    items.sort(compareCanonical);
    observeCreatedAt();
    renumber();
    for (const item of restored) queueUpsert(item, false);
    scheduleFlush();
    persist();
    notify();
  }

  function sameSubmittedVersion(item, submitted) {
    return item.comment === submitted.comment
      && item.location === submitted.location
      && item.quote === submitted.quote
      && item.path === submitted.path
      && JSON.stringify(item.anchor) === JSON.stringify(submitted.anchor);
  }

  // Freeze the submission at dispatch. ACK consumes only versions included
  // in that payload; newer edits and comments still belong to the composer.
  // Comparison is by value because a server pull replaces item/anchor objects.
  function prepareOutgoing(sessionId, typed) {
    const drafts = String(typed ?? '').trimStart().startsWith('/') ? [] : get(sessionId);
    const versions = new Map(drafts.map(item => [item.id, item]));
    let removed = [];
    return {
      text: CodoxearReviewFormat.composeOutgoing(typed, drafts),
      confirm() {
        removed = items.filter(item => {
          const submitted = versions.get(item.id);
          return submitted && sameSubmittedVersion(item, submitted);
        });
        if (!removed.length) return;
        const ids = new Set(removed.map(item => item.id));
        items = items.filter(item => !ids.has(item.id));
        renumber();
        for (const item of removed) queueDelete(item.sessionId, item.id, false);
        scheduleFlush();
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
    const legacySeq = items.map((item) => {
      const match = /^c(\d+)$/.exec(String(item.id));
      return match ? Number(match[1]) : 0;
    });
    seq = Math.max(seq, Number(data.seq) || 0, ...legacySeq);
    observeCreatedAt();
    renumber();
    persist();
    notify();
    return true;
  }

  function onSelectedChanged(sessionId) {
    if (!api) return;
    cancelDebounce();
    if (ops.size) void flushOps();
    if (sessionId) void reconcileSession(sessionId);
  }

  function onCatalogChanged() {
    if (!api) return;
    // A catalog generation is a retry boundary for a failed upload, not a new
    // polling loop. Ordinary pending ops keep their normal debounce.
    if (failedSessions.size) void flushOps();
    if (!sessionState || !sessionCatalog) return;
    const sessionId = sessionState.get("selected");
    if (!sessionId) return;
    const row = sessionCatalog.get("sessionIndex").get(sessionId);
    const rowRev = Math.max(0, Number(row && row.review_comments_rev) || 0);
    const companion = companionRev(sessionId);
    if (companion === null || rowRev > companion) void reconcileSession(sessionId);
  }

  load();
  renumber();

  if (api) {
    if (sessionState) sessionState.subscribe("selected", onSelectedChanged);
    if (sessionCatalog) sessionCatalog.subscribe("sessionIndex", onCatalogChanged);
    const selected = sessionState ? sessionState.get("selected") : null;
    if (selected) void reconcileSession(selected);
  }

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
