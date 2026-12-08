#!/usr/bin/env node
/* Real Chromium acceptance; run through docker_unread_badge_verify.py.
 * Read observations use /api/sessions and rendered DOM, never store internals.
 * Pi native logs and broker controls are synthetic; no backend CLI is run.
 */
"use strict";

const assert = require("node:assert/strict");
const { execFile } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

const { UNREAD_BADGE_BASE: base, UNREAD_BADGE_CONTAINER: container,
  UNREAD_BADGE_PASSWORD: password, UNREAD_BADGE_ARTIFACTS: artifacts,
  UNREAD_BADGE_PLAYWRIGHT: playwright } = process.env;
assert.match(base ?? "", /^http:\/\/127\.0\.0\.1:\d+$/);
assert.notEqual(new URL(base).port, "8743");
assert.match(container ?? "", /^[a-f0-9]{64}$/);
const { chromium } = require(playwright);
const sessions = ["alpha", "beta", "gamma", "delta-old"];
const sameSelectedFinal = "Alpha final recovered by clicking the active session.";
const report = { status: "RUNNING", mode: "REAL-UI/transport; synthetic Pi logs and Unix-socket broker",
  visibility: "Document.visibilityState/hidden override + real visibilitychange; no application state injected",
  serviceWorkers: "blocked to ensure direct transport and route interception", outcomes: [], pageerrors: [],
  httpErrors: [], transportFailures: [], blockedOutsideSandbox: [], readRequests: [] };
const pages = [];
const sleep = (ms) => new Promise(resolve => setTimeout(resolve, ms));
const timeout = 15000;
const card = (p, id) => p.locator(`#sessions .session[data-session-id="${id}"]`);
const unread = (p, id) => card(p, id).locator(".badge.unread");
const assistant = (p, text) => p.locator("#chatInner .msg-row.assistant .md").filter({ hasText: text });
const readPath = (id) => `/api/sessions/${id}/read`;
const tailPath = (id) => `/api/sessions/${id}/messages/tail`;
const readCount = (name, id) => report.readRequests.filter(r => r.name === name && r.path === readPath(id)).length;
const atPath = (pathname) => response => new URL(response.url()).pathname === pathname;
const sessionRoute = (id) => url => url.origin === base && url.pathname.startsWith(`/api/sessions/${id}/`);

function writeReport() {
  fs.writeFileSync(path.join(artifacts, "report.json"), JSON.stringify(report, null, 2) + "\n");
}

async function step(name, work) {
  report.current = name;
  console.log(`START ${name}`);
  writeReport();
  const evidence = await work();
  report.outcomes.push({ name, ...evidence });
  console.log(`PASS  ${name}`);
  writeReport();
}

async function eventually(description, read, condition, ms = timeout) {
  const deadline = Date.now() + ms;
  let last;
  do {
    last = await read();
    if (condition(last)) return last;
    await sleep(170);
  } while (Date.now() < deadline);
  assert.fail(`${description}: last observation ${JSON.stringify(last)}`);
}

async function fixture(op, data = {}) {
  const output = await new Promise((resolve, reject) => {
    const child = execFile("docker", ["exec", "-i", container, "python3", "/workspace/unread_badge_broker.py", "control"],
      { timeout: 28000 }, (err, stdout, stderr) => err ? reject(new Error(`${op}: ${stderr || err.message}`)) : resolve(stdout));
    child.stdin.end(JSON.stringify({ op, ...data }));
  });
  return JSON.parse(output);
}

const reply = (id, label, body) => fixture("reply", { id, label, body });
const shot = (p, filename) => p.screenshot({ path: path.join(artifacts, filename), timeout: 4500 });

async function api(context, pathname, data) {
  const response = await context.request.fetch(base + pathname, {
    method: data === undefined ? "GET" : "POST", data, maxRedirects: 0, timeout: 5000,
    headers: { "Cache-Control": "no-cache" },
  });
  const status = response.status();
  const body = await response.text();
  await response.dispose();
  assert.equal(status, 200, `${pathname}: ${status} ${body.slice(0, 800)}`);
  return JSON.parse(body);
}

async function catalog(context) {
  return (await api(context, "/api/sessions")).sessions.map(({ session_id: id, thread_id: thread, unread_count: count,
    log_path, updated_ts, start_ts, final_priority, priority_offset, blocked, snoozed, busy, lost }) =>
    ({ id, thread, count, bound: typeof log_path === "string" && log_path.length > 0,
      updated_ts, start_ts, final_priority, priority_offset, blocked, snoozed, busy, lost }));
}

async function expectCount(observer, id, count) {
  return eventually(`${id} public unread_count = ${count}`, async () => (await catalog(observer.context())).find(row => row.id === id),
    row => row?.count === count && !row.lost);
}

async function firstListing(observer, id, matches) {
  return eventually(`${id} listing for the expected binding`, async () => (await catalog(observer.context())).find(row => row.id === id),
    row => row && !row.lost && matches(row));
}

async function expectBadge(p, id, count) {
  await card(p, id).waitFor({ state: "visible" });
  if (count === 0) {
    await eventually(`${id} badge absent`, () => unread(p, id).count(), n => n === 0);
    return;
  }
  await eventually(`${id} badge strictly numeric (${count})`, () => unread(p, id).allTextContents(), values =>
    values.length === 1 && values[0].trim() === String(count));
  await unread(p, id).waitFor({ state: "visible" });
  const attrs = await unread(p, id).evaluate(node => ({ text: node.textContent.trim(), label: node.getAttribute("aria-label"),
    title: node.getAttribute("title"), hidden: Boolean(node.closest('[aria-hidden="true"]')) }));
  assert(!attrs.hidden, `${id} badge hidden from accessibility tree`);
  assert([attrs.label, attrs.title].some(value => /unread/i.test(value ?? "") && new RegExp(`\\b${count}\\b`).test(value)),
    `${id} badge must expose the count's meaning: ${JSON.stringify(attrs)}`);
  return attrs;
}

async function retainCount(observer, id, expected, ms = 5500) {
  // The negative check spans at least one ordinary live-session/hidden-message
  // poll; a single immediate listing read could predate erroneous ack work.
  const deadline = Date.now() + ms;
  const observations = [];
  do {
    const row = (await catalog(observer.context())).find(r => r.id === id);
    observations.push(row?.count);
    assert.equal(row?.count, expected, `${id} must retain ${expected} while not exposed at live tail`);
    if (Date.now() < deadline) await sleep(375);
  } while (Date.now() < deadline);
  return { observations };
}

async function openContext(browser, name, phone = false) {
  const context = await browser.newContext({ viewport: phone ? { width: 390, height: 844 } : { width: 1280, height: 800 },
    ...(phone ? { isMobile: true, hasTouch: true, deviceScaleFactor: 2 } : {}), serviceWorkers: "block", reducedMotion: "no-preference" });
  context.setDefaultTimeout(timeout);
  // Host Chromium is never permitted to navigate/fetch other services, even
  // if a future fixture accidentally includes an external asset or redirect.
  await context.route("**/*", route => {
    const url = new URL(route.request().url());
    if (url.origin === base) return route.continue();
    report.blockedOutsideSandbox.push({ name, url: url.origin });
    return route.abort("blockedbyclient");
  });
  const page = await context.newPage();
  pages.push({ name, page });
  page.on("pageerror", error => report.pageerrors.push({ name, error: error.stack || error.message }));
  page.on("response", response => {
    const { pathname } = new URL(response.url());
    const status = response.status();
    if (status >= 400 && !(status === 401 && pathname === "/api/me"))
      report.httpErrors.push({ name, status, path: pathname });
  });
  page.on("requestfailed", request => report.transportFailures.push({ name, path: new URL(request.url()).pathname,
    error: request.failure()?.errorText }));
  page.on("request", request => {
    const pathname = new URL(request.url()).pathname;
    if (request.method() === "POST" && /^\/api\/sessions\/[^/]+\/read$/.test(pathname))
      report.readRequests.push({ name, path: pathname, at: Date.now() });
  });
  if (name === "A") {
    await page.addInitScript(() => {
      let hidden = false;
      Object.defineProperties(Document.prototype, {
        visibilityState: { configurable: true, get: () => hidden ? "hidden" : "visible" },
        hidden: { configurable: true, get: () => hidden },
      });
      window.__verifyTabHidden = value => {
        hidden = value;
        document.dispatchEvent(new Event("visibilitychange"));
        return [document.visibilityState, document.hidden];
      };
    });
  }
  return page;
}

async function login(p, id) {
  await p.goto(`${base}/#session=${id}`);
  const response = p.waitForResponse(r => new URL(r.url()).pathname === "/api/login" && r.request().method() === "POST");
  await p.locator("#pw").fill(password);
  await p.locator("#loginBtn").click();
  assert.equal((await response).status(), 200, "login submitted through real form");
  await select(p, id);
}

async function select(p, id) {
  const target = card(p, id);
  await target.waitFor({ state: "attached" });
  if (!await target.evaluate(el => el.classList.contains("active"))) {
    const sidebarClosed = await p.evaluate(() => matchMedia("(max-width: 880px)").matches
      ? !document.body.classList.contains("sidebar-open") : document.body.classList.contains("sidebar-collapsed"));
    if (sidebarClosed) await p.locator("#toggleSidebarBtn").click();
    await target.locator(".titleText").click();
  }
  await p.locator(`#sessions .session.active[data-session-id="${id}"]`).waitFor({ state: "attached" });
}

async function tail(p, text) {
  await assistant(p, text).waitFor({ state: "visible" });
  await p.locator("#jumpBtn").waitFor({ state: "hidden" });
  return p.evaluate(() => {
    const chat = document.querySelector("#chat");
    return { selected: document.querySelector("#sessions .session.active")?.dataset.sessionId,
      bottomGap: chat.scrollHeight - chat.clientHeight - chat.scrollTop };
  });
}

async function inTranscriptViewport(p, text) {
  return assistant(p, text).evaluateAll(nodes => {
    const clip = document.querySelector("#chat").getBoundingClientRect();
    return nodes.some(node => {
      const r = node.getBoundingClientRect();
      return r.height > 0 && r.bottom > clip.top + 1 && r.top < clip.bottom - 1;
    });
  });
}

async function layout(p, id) {
  const geometry = await card(p, id).evaluate(node => {
    const box = el => {
      const { left, right, top, bottom, width, height } = el.getBoundingClientRect();
      return { left, right, top, bottom, width, height };
    };
    const badge = node.querySelector(".badge.unread");
    const state = node.querySelector(".stateDot");
    const bounds = box(badge);
    const hit = document.elementFromPoint(bounds.left + bounds.width / 2, bounds.top + bounds.height / 2);
    return { view: [innerWidth, innerHeight], coarse: matchMedia("(pointer: coarse)").matches,
      hoverNone: matchMedia("(hover: none)").matches, pageOverflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      card: box(node), dot: box(state), badge: bounds, title: box(node.querySelector(".sessionTitleRow")),
      badges: box(node.querySelector(".sessionBadges")), badgeHit: hit === badge || badge.contains(hit),
      busy: state.classList.contains("busy"), busyAnimation: getComputedStyle(state).animationName };
  });
  assert(geometry.pageOverflow <= 1, JSON.stringify(geometry));
  assert(geometry.card.left >= 0 && geometry.card.right <= geometry.view[0] + 1, JSON.stringify(geometry));
  assert(geometry.badge.width > 0 && geometry.badge.height > 0 && geometry.badgeHit, JSON.stringify(geometry));
  assert(geometry.badge.left >= geometry.card.left - 1 && geometry.badge.right <= geometry.card.right + 1, JSON.stringify(geometry));
  assert(geometry.title.right <= geometry.badge.left + 1 && geometry.dot.right <= geometry.badge.left + 1, JSON.stringify(geometry));
  assert(geometry.busy && geometry.busyAnimation !== "none", JSON.stringify(geometry));
  return geometry;
}

const group = r => r.blocked ? 1 : r.snoozed ? 2 : 0;
const priority = r => [r.id, group(r), r.final_priority, r.priority_offset, r.updated_ts, r.start_ts];
const rank = (a, b) => group(a) - group(b) || b.final_priority - a.final_priority || b.updated_ts - a.updated_ts
  || b.start_ts - a.start_ts || a.id.localeCompare(b.id);

async function order(p, observer) {
  const rows = await catalog(observer.context());
  assert(rows.every(r => Number.isFinite(r.final_priority) && Number.isFinite(r.updated_ts) && Number.isFinite(r.start_ts)));
  const expected = [...rows].sort(rank).map(r => r.id);
  assert.deepEqual(rows.map(r => r.id), expected, "public sorting remains group/priority/recency, not unread-first");
  const sidebar = await eventually("catalog order/group projection in sidebar", () => p.locator("#sessions").evaluate(root => {
    let group = "";
    return Array.from(root.children).flatMap(node => {
      if (node.dataset.sessionGroup) group = node.dataset.sessionGroup;
      return node.dataset.sessionId ? [[node.dataset.sessionId, group]] : [];
    });
  }), cards => JSON.stringify(cards) === JSON.stringify(rows.map(r => [r.id, ["now", "waiting", "later"][group(r)]])));
  return { sorted: rows.map(priority), sidebar };
}

function signal() {
  let resolve;
  const promise = new Promise(r => { resolve = r; });
  return { promise, resolve };
}

async function within(promise, description, ms = timeout) {
  let timer;
  try {
    return await Promise.race([promise, new Promise((_, reject) => { timer = setTimeout(() => reject(new Error(description)), ms); })]);
  } finally { clearTimeout(timer); }
}

async function race(p, observer) {
  // A is on beta when armed. Only alpha's transport on A is manipulated;
  // B is an independent polling observer. An actual browser-generated POST
  // is delayed before forwarding, not forged or fulfilled from a stub.
  const seen = signal();
  const post = signal();
  const live = signal();
  let held = 0;
  let gated = 0;
  const id = "alpha";
  const matcher = url => url.origin === base && url.pathname.startsWith(`/api/sessions/${id}/`);
  const routeHandler = async route => {
    const pathname = new URL(route.request().url()).pathname;
    if (pathname === readPath(id) && route.request().method() === "POST") {
      if (++held === 1) seen.resolve();
      await post.promise;
    } else if (pathname === `/api/sessions/${id}/live`) {
      // SSE could already be streaming when a gate on response is set up;
      // abort it from the beginning of this selection and park the fallback
      // live HTTP request(s). The initial real messages/tail is not gated.
      return route.abort("aborted");
    } else if (pathname === `/api/sessions/${id}/messages/live`) {
      gated += 1;
      await live.promise;
    }
    await route.continue().catch(error => {
      if (!/closed|already handled/i.test(error.message)) throw error;
    });
  };
  await p.route(matcher, routeHandler);
  try {
    await reply(id, "Race first rendered final.");
    await expectCount(observer, id, 1);
    await select(p, id);
    const first = await tail(p, "Race first rendered final.");
    await within(seen.promise, `the visible tail never generated POST ${readPath(id)}`);
    assert(await inTranscriptViewport(p, "Race first rendered final."));
    await reply(id, "Race second server-only final.");
    await expectCount(observer, id, 2);
    await expectBadge(observer, id, 2);
    assert.equal(await assistant(p, "Race second server-only final.").count(), 0);
    const response = p.waitForResponse(r => new URL(r.url()).pathname === readPath(id) && r.request().method() === "POST");
    post.resolve();
    const actual = await response;
    assert(actual.ok(), `held POST returned ${actual.status()}`);
    const remaining = await expectCount(observer, id, 1);
    await expectBadge(observer, id, 1);
    assert.equal(await assistant(p, "Race second server-only final.").count(), 0);
    assert(gated > 0, "HTTP fallback reached the network gate");
    await shot(observer, "race-server-only-unread.png");
    live.resolve();
    await p.unroute(matcher, routeHandler);
    await tail(p, "Race second server-only final.");
    await expectCount(observer, id, 0);
    await expectBadge(observer, id, 0);
    return { first, publicCounts: [1, 2, remaining.count, 0], heldPosts: held, gatedReads: gated, postStatus: actual.status() };
  } finally {
    post.resolve();
    live.resolve();
    await p.unroute(matcher, routeHandler);
  }
}

async function holdRenderedRead(p, id, label) {
  const request = signal();
  const forward = signal();
  const matcher = url => url.origin === base && url.pathname === readPath(id);
  const handler = async route => {
    if (route.request().method() !== "POST") return route.continue();
    // Read the DOM at interception, while the actual browser POST has not
    // reached the server. Never synthesize an ack, cursor, or render event.
    const mounted = await assistant(p, label).count();
    request.resolve(mounted);
    await forward.promise;
    if (mounted !== 1) return route.abort("aborted");
    await route.continue();
  };
  await p.route(matcher, handler);
  return {
    async verify(observer) {
      assert.equal(await within(request.promise, `no read POST generated for rendered ${label}`), 1,
        `real read POST began before '${label}' entered #chatInner`);
      assert.equal((await catalog(observer.context())).find(row => row.id === id)?.count, 1,
        "count must still be unread before the POST is forwarded");
      const response = p.waitForResponse(atPath(readPath(id)));
      forward.resolve();
      const status = (await response).status();
      assert.equal(status, 200);
      await expectCount(observer, id, 0);
      await expectBadge(observer, id, 0);
      return { mountedAtIntercept: true, countWhileHeld: 1, postStatus: status, clearedCount: 0 };
    },
    async close() {
      forward.resolve();
      await p.unroute(matcher, handler);
    },
  };
}

async function sameSelectedReload(p, observer) {
  const id = "alpha";
  const oldLabel = "Race second server-only final.";
  const label = sameSelectedFinal;
  // Leave once to discard the current EventSource, then block alpha's delta
  // paths from the first re-selection. Do not block its normal tail snapshot.
  await select(p, "beta");
  const matcher = sessionRoute(id);
  const dropOldLive = signal();
  let clicked = false;
  let sawClickedTail = false;
  let suppressedLive = 0;
  const handler = async route => {
    const pathname = new URL(route.request().url()).pathname;
    if (pathname === tailPath(id) && clicked) {
      sawClickedTail = true;
      dropOldLive.resolve();
    }
    if (!sawClickedTail && (pathname === `/api/sessions/${id}/live` || pathname === `/api/sessions/${id}/messages/live`)) {
      suppressedLive += 1;
      // Park polls so they do not push the app into a transport-down state.
      // SSE must fail to activate that fallback; post-reload SSE is real.
      if (pathname.endsWith("/messages/live")) await dropOldLive.promise;
      return route.abort("aborted");
    }
    await route.continue();
  };
  await p.route(matcher, handler);
  let read;
  try {
    await select(p, id);
    await tail(p, oldLabel);
    await eventually("selected alpha live path intercepted", async () => suppressedLive, n => n > 0);
    await reply(id, label);
    await expectCount(observer, id, 1);
    await expectBadge(p, id, 1);
    assert.equal(await assistant(p, label).count(), 0);
    read = await holdRenderedRead(p, id, label);
    const reloaded = p.waitForResponse(atPath(tailPath(id)));
    clicked = true;
    // Unlike select(), click even when .active: this is the preserve path.
    await card(p, id).locator(".titleText").click();
    const response = await reloaded;
    assert.equal(response.status(), 200);
    const snapshot = await response.json();
    assert(snapshot.events.some(event => event.role === "assistant" && event.text === label),
      "the real same-selected tail response must include the unrendered final");
    const ack = await read.verify(observer);
    await tail(p, label);
    return { oldLabel, final: label, suppressedLive, tailStatus: response.status(), ack };
  } finally {
    if (read) await read.close();
    dropOldLive.resolve();
    await p.unroute(matcher, handler);
  }
}

async function detachedJump(p, observer) {
  const id = "beta";
  const oldLabel = "Beta historical answer 25.";
  const previousTail = "Beta post-switch completion.";
  const label = "Beta final delivered while a detached window is open.";
  const prefix = `/api/sessions/${id}`;
  const history = signal();
  const stopHistory = signal();
  const jumpRequest = signal();
  const releaseTail = signal();
  const matcher = sessionRoute(id);
  let loadOlder = false;
  let olderRequests = 0;
  let holdJump = false;
  const handler = async route => {
    const pathname = new URL(route.request().url()).pathname;
    // Use real HTTP polling to prove the final reached browser transport
    // while the detached DOM was mounted.
    if (pathname === `${prefix}/live`) return route.abort("aborted");
    if (loadOlder && pathname === `${prefix}/messages/history`) {
      olderRequests += 1;
      history.resolve();
      await stopHistory.promise;
      // Scrolling to the search hit may have already cancelled the route.
      return route.abort("aborted").catch(error => {
        if (!/closed|already handled/i.test(error.message)) throw error;
      });
    }
    if (holdJump && pathname === tailPath(id)) {
      jumpRequest.resolve();
      await releaseTail.promise;
    }
    await route.continue();
  };
  await p.route(matcher, handler);
  let read;
  try {
    await p.emulateMedia({ reducedMotion: "reduce" });
    await select(p, id);
    await tail(p, previousTail);
    assert.equal(await assistant(p, oldLabel).count(), 0, "old target must be outside the normal tail DOM");
    await p.locator("#chatSearchBtn").click();
    await p.locator("#chatSearchInput").fill(oldLabel);
    const windowLoaded = p.waitForResponse(atPath(`${prefix}/messages/window`));
    // A scroll event when the detached window first mounts can auto-load the
    // remaining older rows and remove the button. Gate from materialization.
    loadOlder = true;
    await p.locator("#chatSearchNextBtn").click();
    const windowResponse = await windowLoaded;
    assert.equal(windowResponse.status(), 200);
    const windowData = await windowResponse.json();
    assert(windowData.has_older && windowData.has_newer, "search target must have history on both sides of its detached window");
    await assistant(p, oldLabel).waitFor({ state: "attached" });
    assert.equal(await assistant(p, previousTail).count(), 0, "history window must replace the live tail DOM");
    await p.locator("#chatSearchCloseBtn").click();
    await p.locator("#jumpBtn").waitFor();

    // The search focus can cancel an auto-prepend started at mount. Move to
    // the top like a reader, then use the button if scrolling did not load.
    const chat = await p.locator("#chat").boundingBox();
    await p.mouse.move(chat.x + chat.width / 2, chat.y + chat.height / 2);
    await p.mouse.wheel(0, -20000);
    await p.waitForFunction(() => document.getElementById("chat").scrollTop <= 1);
    const older = p.locator("#olderBtn");
    if (await older.isEnabled()) {
      // click may race scroll-triggered loading; the disabled button proves
      // the intended transition in that case.
      await older.click({ timeout: 1000 }).catch(async error => {
        if (await older.isEnabled()) throw error;
      });
    }
    await within(history.promise, "no older page request from detached DOM");
    assert.equal(await older.innerText(), "Loading...");
    const before = readCount("A", id);
    // Observe the real delta; the browser may receive it before the API
    // count becomes visible to the other context, so attach before append.
    const deltaArrived = signal();
    const observeDelta = async response => {
      if (!atPath(`${prefix}/messages/live`)(response) || response.status() !== 200) return;
      const data = await response.json().catch(() => null);
      if (data?.events?.some(event => event.role === "assistant" && event.text === label)) deltaArrived.resolve();
    };
    p.on("response", observeDelta);
    try {
      await reply(id, label);
      await expectCount(observer, id, 1);
      await within(deltaArrived.promise, "the real live poll did not deliver the detached final");
    } finally {
      p.off("response", observeDelta);
    }
    await expectBadge(observer, id, 1);
    assert.equal(await older.innerText(), "Loading...", "older load was held across live delivery");

    async function stillDetached() {
      assert.equal(await assistant(p, oldLabel).count(), 1);
      assert.equal(await assistant(p, label).count(), 0);
      assert.equal(readCount("A", id), before, "no read POST while the old detached DOM is mounted");
    }

    await stillDetached();
    holdJump = true;
    await p.locator("#jumpBtn").click();
    await within(jumpRequest.promise, "Jump did not request messages/tail");
    const held = await retainCount(observer, id, 1, 1500);
    await stillDetached();
    await shot(p, "detached-jump-tail-held.png");
    read = await holdRenderedRead(p, id, label);
    // Guard the precise gate interval, including the screenshot and route setup.
    await stillDetached();
    const successful = p.waitForResponse(atPath(tailPath(id)));
    releaseTail.resolve();
    assert.equal((await successful).status(), 200);
    const ack = await read.verify(observer);
    await tail(p, label);
    assert.equal(await assistant(p, oldLabel).count(), 0);
    return { windowStatus: windowResponse.status(), olderRequests, realLiveDeltaWhileDetached: true, held, ack };
  } finally {
    await p.emulateMedia({ reducedMotion: "no-preference" });
    if (read) await read.close();
    stopHistory.resolve();
    releaseTail.resolve();
    await p.unroute(matcher, handler);
  }
}

async function main(browser) {
  const a = await openContext(browser, "A");
  const b = await openContext(browser, "B");
  const phone = await openContext(browser, "phone", true);
  await step("historical baseline zero in independent browsers", async () => {
    await Promise.all([login(a, "alpha"), login(b, "delta-old"), login(phone, "alpha")]);
    await tail(a, "alpha historical answer.");
    await tail(b, "delta-old historical answer.");
    // Beta and gamma have historical completed replies but were never selected.
    const rows = await catalog(b.context());
    assert.deepEqual(rows.map(r => r.id).sort(), [...sessions].sort());
    assert(rows.every(r => r.count === 0), JSON.stringify(rows));
    for (const id of sessions) await Promise.all([expectBadge(a, id, 0), expectBadge(b, id, 0)]);
    return { rows, initialOrder: await order(a, b) };
  });

  await step("post-introduction first completion counts even before discovery or first bind", async () => {
    const unseen = await catalog(b.context());
    assert(!unseen.some(r => r.id === "fresh-done" || r.id === "fresh-unbound"));

    // There is no discoverable socket or sidecar until the first final is
    // already on disk. Do not retry until the count changes: the first API
    // row that shows this binding must already count the one completion.
    const firstLabel = "First completion before session discovery.";
    const first = await fixture("fresh", { id: "fresh-done", label: firstLabel });
    const discovered = await firstListing(b, first.id, row => row.thread === first.thread && row.bound === true);
    assert.equal(discovered.count, 1, "first listing of an already-completed new session must be unread");
    const discoveredBadge = await expectBadge(b, first.id, 1);
    await select(a, first.id);
    await tail(a, firstLabel);
    await expectCount(b, first.id, 0);
    await expectBadge(b, first.id, 0);

    const later = await fixture("fresh", { id: "fresh-unbound" });
    const unbound = await firstListing(b, later.id, row => row.bound === false);
    assert.equal(unbound.count, 0, "unbound session has no completed reply");
    await expectBadge(b, later.id, 0);
    const laterLabel = "First completion with an initially unbound session.";
    await fixture("bind-first", { id: later.id, label: laterLabel });
    const bound = await firstListing(b, later.id, row => row.thread === later.thread && row.bound === true);
    assert.equal(bound.count, 1, "the first final at log binding must be unread");
    const boundBadge = await expectBadge(b, later.id, 1);
    await select(a, later.id);
    await tail(a, laterLabel);
    await expectCount(b, later.id, 0);
    await expectBadge(b, later.id, 0);
    await select(a, "alpha");
    await tail(a, "alpha historical answer.");
    return { discovered, discoveredBadge, unbound, bound, boundBadge };
  });

  await step("tools, commentary, internal delivery and idle alone are not completed replies", async () => {
    await fixture("busy", { id: "beta", value: true });
    await fixture("tools", { id: "beta" });
    await card(b, "beta").locator(".stateDot.busy").waitFor();
    const tools = await retainCount(b, "beta", 0, 1000);
    await fixture("internal", { id: "beta" });
    await fixture("busy", { id: "beta", value: false });
    await card(b, "beta").locator(".stateDot.idle").waitFor();
    const internalAndIdle = await retainCount(b, "beta", 0, 1000);
    await expectBadge(b, "beta", 0);
    return { tools, internalAndIdle };
  });

  await step("unselected finals count 1 then 2; busy and unread coexist at both widths", async () => {
    await reply("beta", "Beta completed answer one.");
    await expectCount(b, "beta", 1);
    const one = await expectBadge(a, "beta", 1);
    await reply("beta", "Beta completed answer two.");
    await expectCount(b, "beta", 2);
    const two = await expectBadge(a, "beta", 2);
    await fixture("busy", { id: "beta", value: true, turn: true });
    await card(a, "beta").locator(".stateDot.busy").waitFor();
    await a.mouse.move(1000, 70); // do not measure while desktop hover actions cover card text
    const desktop = await layout(a, "beta");
    assert(!desktop.coarse && !desktop.hoverNone);
    await shot(a, "desktop-busy-unread.png");
    if (!await phone.locator("body").evaluate(el => el.classList.contains("sidebar-open"))) await phone.locator("#toggleSidebarBtn").click();
    await expectBadge(phone, "beta", 2);
    await card(phone, "beta").locator(".stateDot.busy").waitFor();
    await card(phone, "beta").locator(".sessionSwipe").waitFor();
    await eventually("fully open phone drawer hit-tested in viewport", () => unread(phone, "beta").evaluate(node => {
      const sidebar = node.closest(".sidebar").getBoundingClientRect();
      const b = node.getBoundingClientRect();
      return Math.abs(sidebar.left) < 0.5 && document.elementFromPoint((b.left + b.right) / 2, (b.top + b.bottom) / 2) === node;
    }), Boolean);
    const mobile = await layout(phone, "beta");
    assert.deepEqual(mobile.view, [390, 844]);
    assert(mobile.coarse && mobile.hoverNone, JSON.stringify(mobile));
    await shot(phone, "phone-busy-unread.png");
    await fixture("busy", { id: "beta", value: false, turn: true });
    return { one, two, desktop, mobile, orderWithOutput: await order(a, b) };
  });

  await step("mobile drawer covers a selected live transcript until dismissed", async () => {
    const id = "alpha";
    const label = "Alpha final under the phone sidebar drawer.";
    await select(a, "fresh-done"); // only the phone can acknowledge alpha
    await phone.locator('#sessions .session.active[data-session-id="alpha"]').waitFor({ state: "attached" });
    const backdrop = phone.locator("#backdrop");
    await backdrop.waitFor();
    const before = readCount("phone", id);
    await reply(id, label);
    await expectCount(b, id, 1);
    await assistant(phone, label).waitFor({ state: "attached" });
    await expectBadge(phone, id, 1);
    const covered = await retainCount(b, id, 1);
    assert.equal(readCount("phone", id), before);
    await shot(phone, "phone-drawer-covered.png");
    // At 390px the drawer is full-width. Widen within the mobile breakpoint
    // to expose its real scrim without changing selection or fetching a tail.
    await phone.setViewportSize({ width: 600, height: 844 });
    await backdrop.waitFor();
    assert.equal((await catalog(b.context())).find(row => row.id === id)?.count, 1);
    assert.equal(readCount("phone", id), before);
    await backdrop.tap({ position: { x: 580, y: 425 } });
    await backdrop.waitFor({ state: "hidden" });
    const rendered = await tail(phone, label);
    await expectCount(b, id, 0);
    await expectBadge(b, id, 0);
    await phone.context().close();
    await select(a, id);
    await tail(a, label);
    return { covered, rendered };
  });

  await step("hidden selected live tail retains unread; foreground commit clears in both browsers", async () => {
    await tail(a, "alpha historical answer.");
    assert.deepEqual(await a.evaluate(() => window.__verifyTabHidden(true)), ["hidden", true]);
    const before = report.readRequests.length;
    await reply("alpha", "Hidden alpha completion.");
    await expectCount(b, "alpha", 1);
    await expectBadge(b, "alpha", 1);
    const hidden = await retainCount(b, "alpha", 1);
    assert(!report.readRequests.slice(before).some(r => r.name === "A" && r.path === readPath("alpha")));
    await shot(b, "hidden-selected-observer.png");
    const beforeAck = await order(b, b);
    assert.deepEqual(await a.evaluate(() => window.__verifyTabHidden(false)), ["visible", false]);
    const rendered = await tail(a, "Hidden alpha completion.");
    await expectCount(b, "alpha", 0);
    await Promise.all([expectBadge(a, "alpha", 0), expectBadge(b, "alpha", 0)]);
    const afterAck = await order(b, b);
    // Recency may advance independently while the clock ticks; assert stable
    // base inputs, user priority offset and order during this ack-only span.
    assert.deepEqual(afterAck.sorted.map(([id, g, , offset, updated, start]) => [id, g, offset, updated, start]),
      beforeAck.sorted.map(([id, g, , offset, updated, start]) => [id, g, offset, updated, start]));
    for (let i = 0; i < afterAck.sorted.length; i++) {
      assert(Math.abs(afterAck.sorted[i][2] - beforeAck.sorted[i][2]) <= 0.005,
        "acknowledgment must not change priority apart from clock decay");
    }
    return { hidden, rendered, beforeAck, afterAck };
  });

  await step("a switch acknowledges the restored reading position; later output waits for the bottom", async () => {
    await select(a, "beta");
    await tail(a, "Beta completed answer two.");
    await expectCount(b, "beta", 0);
    await expectBadge(b, "beta", 0);
    const chat = await a.locator("#chat").boundingBox();
    await a.mouse.move(chat.x + chat.width / 2, chat.y + chat.height / 2);
    await a.mouse.wheel(0, -3000);
    await a.locator("#jumpBtn").waitFor();
    const anchor = await eventually("historical assistant row intersecting chat", () => a.evaluate(() => {
      const clip = document.querySelector("#chat").getBoundingClientRect();
      return [...document.querySelectorAll("#chatInner .msg-row.assistant .md")].find(node => {
        const bounds = node.getBoundingClientRect();
        return node.textContent.startsWith("Beta historical answer") && bounds.bottom > clip.top + 10 && bounds.top < clip.bottom - 10;
      })?.querySelector("p")?.textContent;
    }), Boolean);
    await select(a, "alpha");
    await tail(a, "Hidden alpha completion.");
    await reply("beta", "Beta switch-acknowledged completion.");
    await expectCount(b, "beta", 1);
    await expectBadge(a, "beta", 1);
    const beforeSwitch = readCount("A", "beta");
    // The switch acknowledges the tail it installed even though the restored
    // anchor, not the live tail, is what the reader is looking at.
    await select(a, "beta");
    await eventually("anchor restored into viewport", () => inTranscriptViewport(a, anchor), Boolean);
    await a.locator("#jumpBtn").waitFor();
    assert(!await inTranscriptViewport(a, "Beta switch-acknowledged completion."));
    await expectCount(b, "beta", 0);
    await expectBadge(a, "beta", 0);
    await expectBadge(b, "beta", 0);
    const switchPosts = readCount("A", "beta") - beforeSwitch;
    assert(switchPosts >= 1, "the switch must acknowledge the restored session");
    await shot(a, "switch-acknowledged-anchor.png");
    // The permit is spent with that tail: output arriving afterwards is unread
    // again until the reader reaches it.
    const beforeLater = readCount("A", "beta");
    await reply("beta", "Beta post-switch completion.");
    await expectCount(b, "beta", 1);
    await expectBadge(a, "beta", 1);
    const retained = await retainCount(b, "beta", 1, 3000);
    assert.equal(readCount("A", "beta"), beforeLater, "a spent switch permit must not acknowledge later output");
    await shot(a, "post-switch-unread.png");
    await a.locator("#jumpBtn").click();
    const rendered = await tail(a, "Beta post-switch completion.");
    await expectCount(b, "beta", 0);
    await Promise.all([expectBadge(a, "beta", 0), expectBadge(b, "beta", 0)]);
    return { anchor, switchPosts, retained, rendered };
  });

  await step("both image and file viewer occlusions keep live output unread", async () => {
    await select(a, "alpha");
    await reply("alpha", "Alpha reply with a fixture image.", "\n\n![Fixture image](./fixture.png)");
    await tail(a, "Alpha reply with a fixture image.");
    await expectCount(b, "alpha", 0);
    const thumb = a.locator('#chatInner img[alt="Fixture image"]');
    await thumb.waitFor();
    await eventually("fixture thumbnail loaded", () => thumb.evaluate(img => img.complete && img.naturalWidth > 0), Boolean);
    await thumb.click();
    await a.locator("#imageViewer").waitFor();
    await reply("alpha", "Image-covered alpha completion.");
    await expectCount(b, "alpha", 1);
    await assistant(a, "Image-covered alpha completion.").waitFor({ state: "attached" });
    const image = await retainCount(b, "alpha", 1);
    await expectBadge(b, "alpha", 1);
    await shot(a, "image-viewer-covered.png");
    await a.getByRole("button", { name: "Close image viewer" }).click();
    await a.locator("#imageViewer").waitFor({ state: "hidden" });
    await tail(a, "Image-covered alpha completion.");
    await expectCount(b, "alpha", 0);
    await expectBadge(b, "alpha", 0);

    await thumb.click();
    await a.locator('#imageViewer button[title="Open in file viewer"]').click();
    await a.locator("#imageViewer").waitFor({ state: "hidden" });
    await a.locator("#fileViewer").waitFor();
    await a.locator("#fileImage").waitFor();
    await reply("alpha", "File-covered alpha completion.");
    await expectCount(b, "alpha", 1);
    await assistant(a, "File-covered alpha completion.").waitFor({ state: "attached" });
    const file = await retainCount(b, "alpha", 1);
    await expectBadge(b, "alpha", 1);
    await shot(a, "file-viewer-covered.png");
    await a.locator("#fileCloseBtn").click();
    await a.locator("#fileViewer").waitFor({ state: "hidden" });
    await tail(a, "File-covered alpha completion.");
    await expectCount(b, "alpha", 0);
    await expectBadge(b, "alpha", 0);
    return { image, file };
  });

  await select(a, "beta");
  await tail(a, "Beta post-switch completion.");
  await step("held read request acknowledges rendered horizon, not newer server-only reply", () => race(a, b));
  await step("clicking the selected card renders its fresh tail before read", () => sameSelectedReload(a, b));
  await step("detached Jump retains unread until a fresh tail renders", () => detachedJump(a, b));
  await select(a, "alpha");
  await tail(a, sameSelectedFinal);

  await step("no unread-derived grouping; read and unread survive reload and restart", async () => {
    // Deliberate ordering control: a snoozed unread row must stay in Later
    // behind all read Now rows, even though the new output is more recent.
    await api(b.context(), "/api/sessions/gamma/snooze", { indefinite: true });
    await reply("gamma", "Gamma restart-pending completion.");
    await expectCount(b, "gamma", 1);
    await expectBadge(b, "gamma", 1);
    const before = await order(b, b);
    assert.deepEqual(before.sidebar.at(-1), ["gamma", "later"]);
    await a.reload();
    await tail(a, sameSelectedFinal);
    await expectBadge(a, "gamma", 1);
    for (const id of ["alpha", "beta"]) await expectBadge(a, id, 0);
    const restarted = await fixture("restart");
    assert.notEqual(restarted.old_pid, restarted.new_pid);
    await Promise.all([a.reload(), b.reload()]);
    await tail(a, sameSelectedFinal);
    const after = await catalog(b.context());
    assert.deepEqual(Object.fromEntries(after.map(r => [r.id, r.count])), {
      alpha: 0, beta: 0, gamma: 1, "delta-old": 0, "fresh-done": 0, "fresh-unbound": 0,
    });
    await Promise.all([expectBadge(a, "gamma", 1), expectBadge(b, "gamma", 1)]);
    return { before, restarted, after };
  });

  await step("terminal /new isolates old unread and counts the first final before discovery", async () => {
    // Start with two old unread, so reusing the old badge and adding both
    // histories are each distinguishable from one new unread completion.
    await reply("gamma", "Second gamma completion on the old transcript.");
    const old = await expectCount(b, "gamma", 2);
    await expectBadge(b, "gamma", 2);
    const label = "First gamma replacement completion.";
    const changed = await fixture("new", { id: "gamma", label });
    assert.notEqual(changed.thread, old.thread);
    const fresh = await firstListing(b, changed.id, row => row.thread === changed.thread && row.bound === true);
    assert.equal(fresh.count, 1, "the first listing of the replacement must exclude old unread and include its first final");
    const badge = await expectBadge(b, "gamma", 1);
    await select(a, "gamma");
    await tail(a, label);
    assert.equal(await assistant(a, "Gamma restart-pending completion.").count(), 0);
    assert.equal(await assistant(a, "Second gamma completion on the old transcript.").count(), 0);
    await expectCount(b, "gamma", 0);
    await expectBadge(b, "gamma", 0);
    return { old, fresh, badge, replacementCounts: [2, 1, 0] };
  });

  await step("resume with new registry id preserves same-transcript watermark", async () => {
    // B initially used delta; move it away before appending. First consume
    // one *new* final so remap must preserve read as well as pending output.
    await select(b, "beta");
    await select(a, "delta-old");
    await tail(a, "delta-old historical answer.");
    await reply("delta-old", "Delta acknowledged before remap.");
    await tail(a, "Delta acknowledged before remap.");
    await expectCount(b, "delta-old", 0);
    await select(a, "alpha");
    await reply("delta-old", "Delta unread before remap one.");
    await reply("delta-old", "Delta unread before remap two.");
    const old = await expectCount(b, "delta-old", 2);
    await expectBadge(b, "delta-old", 2);
    await api(b.context(), "/api/sessions/snapshot", {});
    await fixture("resume", { id: "delta-old", replacement: "delta-new" });
    const replacement = await eventually("replacement id discovered and old id gone", () => catalog(b.context()),
      rows => !rows.some(r => r.id === "delta-old") && rows.some(r => r.id === "delta-new"));
    await api(b.context(), "/api/sessions/snapshot", {});
    const resumed = await expectCount(b, "delta-new", 2);
    assert.equal(resumed.thread, old.thread);
    assert(replacement.find(r => r.id === "delta-new").start_ts > old.start_ts);
    await expectBadge(b, "delta-new", 2);
    await select(a, "delta-new");
    await tail(a, "Delta unread before remap two.");
    await expectCount(b, "delta-new", 0);
    await expectBadge(b, "delta-new", 0);
    return { old, resumed, afterReview: 0 };
  });

  await step("no page errors, unexpected HTTP failures, or outside-origin requests", async () => {
    assert.deepEqual(report.pageerrors, []);
    assert.deepEqual(report.httpErrors, []);
    assert.deepEqual(report.blockedOutsideSandbox, []);
    return { pageerrors: 0, httpErrors: 0, blockedOutsideSandbox: 0, observedReadRequests: report.readRequests.length };
  });
}

(async () => {
  let browser;
  try {
    browser = await chromium.launch({ headless: true, args: ["--no-sandbox", "--no-proxy-server"] });
    await main(browser);
    report.status = "PASS";
    console.log("PASS: unread completed-reply Docker REAL-UI acceptance (Pi-shaped fixture transport)");
  } catch (error) {
    report.status = "FAIL";
    report.error = error.stack || String(error);
    console.error(report.error);
    await Promise.all(pages.filter(({ page }) => !page.isClosed()).map(async ({ name, page }) => {
      await shot(page, `failure-${name}.png`).catch(() => {});
      const state = await page.evaluate(() => ({
        selected: document.querySelector("#sessions .session.active")?.dataset.sessionId,
        visibility: document.visibilityState,
        cards: [...document.querySelectorAll("#sessions .session")].map(card => ({ id: card.dataset.sessionId,
          badge: card.querySelector(".badge.unread")?.textContent, card: card.innerText })),
        recentAssistant: [...document.querySelectorAll("#chatInner .msg-row.assistant .md")].slice(-4).map(row => row.textContent),
      })).catch(error => ({ error: error.message }));
      fs.writeFileSync(path.join(artifacts, `failure-${name}.json`), JSON.stringify(state, null, 2) + "\n");
    }));
    process.exitCode = 1;
  } finally {
    writeReport();
    if (browser) await browser.close();
  }
})();
