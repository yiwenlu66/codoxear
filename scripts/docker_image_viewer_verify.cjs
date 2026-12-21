#!/usr/bin/env node
/**
 * Browser driver for scripts/docker_image_viewer_verify.py.
 *
 * Every interaction is real input — mouse, keyboard, ctrl+wheel, and raw CDP
 * touch points for the phone pass — and every assertion reads what the page
 * rendered (bounding boxes, computed style, focus, history), never the
 * viewer's internals. Screenshots are written next to report.json.
 */
"use strict";
const fs = require("fs");
const path = require("path");

const BASE = process.env.CODOXEAR_VERIFY_BASE;
const PASSWORD = process.env.CODOXEAR_VERIFY_PASSWORD;
const ARTIFACTS = process.env.CODOXEAR_VERIFY_ARTIFACTS;
const PLAYWRIGHT = process.env.CODOXEAR_VERIFY_PLAYWRIGHT;
if (!BASE || !PASSWORD || !ARTIFACTS || !PLAYWRIGHT) throw new Error("driver environment incomplete");
if (/:8743(\/|$)/.test(BASE)) throw new Error("refusing the live deployment port");
const { chromium } = require(PLAYWRIGHT);

const report = { desktop: {}, phone: {} };
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function check(condition, message, detail) {
  if (!condition) throw new Error(`${message}${detail === undefined ? "" : `: ${JSON.stringify(detail)}`}`);
}
function near(actual, expected, tolerance, message) {
  check(Math.abs(actual - expected) <= tolerance, message, { actual, expected, tolerance });
}

/** What the viewer currently renders, read from the DOM alone. */
const VIEWER_STATE = `(() => {
  const stage = document.querySelector('#imageViewer');
  const q = (selector) => stage.querySelector(selector);
  const box = (node) => { const r = node.getBoundingClientRect(); return { left: r.left, top: r.top, right: r.right, bottom: r.bottom, width: r.width, height: r.height }; };
  const rendered = (node) => (node && node.getClientRects().length > 0 ? box(node) : null);
  const image = q('.imageViewerImage');
  const open = getComputedStyle(stage).display !== 'none';
  const active = document.activeElement;
  return {
    open,
    status: stage.dataset.status || '',
    // The open morph animates the transform; geometry is only final after it.
    animating: typeof image.getAnimations === 'function' && image.getAnimations().length > 0,
    chrome: stage.dataset.chrome || '',
    name: q('.imageViewerName').textContent,
    path: q('.imageViewerName').title,
    count: q('.imageViewerCount').textContent,
    percent: q('.imageViewerPercent').textContent,
    image: open ? box(image) : null,
    natural: { width: image.naturalWidth, height: image.naturalHeight },
    scale: image.naturalWidth ? image.getBoundingClientRect().width / image.naturalWidth : 0,
    rendering: getComputedStyle(image).imageRendering,
    top: rendered(q('.imageViewerTop')),
    zoom: rendered(q('.imageViewerZoom')),
    previous: rendered(q('.imageViewerPrevious')),
    next: rendered(q('.imageViewerNext')),
    actions: rendered(q('.imageViewerActions')),
    close: rendered(q('.imageViewerClose')),
    closeButtons: [...stage.querySelectorAll('button')].filter((b) => /close/i.test(b.getAttribute('aria-label') || '') && b.getClientRects().length > 0).length,
    openFileShown: !!rendered(q('.imageViewerActions button:nth-of-type(1)')),
    downloadShown: !!rendered(q('.imageViewerActions button:nth-of-type(2)')),
    readout: { text: q('.imageViewerReadout').textContent, opacity: Number(getComputedStyle(q('.imageViewerReadout')).opacity) },
    backdropOpacity: Number(getComputedStyle(q('.imageViewerBackdrop')).opacity),
    stageBackground: getComputedStyle(q('.imageViewerBackdrop')).backgroundColor,
    themeBackground: getComputedStyle(document.documentElement).getPropertyValue('--bg').trim(),
    inert: !!document.querySelector('[inert]'),
    focus: active ? { tag: active.tagName, id: active.id, alt: active.getAttribute('alt'), inViewer: stage.contains(active) } : null,
    historyState: history.state && history.state.codoxearImageViewer === true,
    historyLength: history.length,
    viewport: { width: innerWidth, height: innerHeight, pageScale: window.visualViewport ? window.visualViewport.scale : 1 },
    hints: [...document.querySelectorAll('.codoxear-hint-badge')].map((badge) => ({ label: badge.textContent, left: parseFloat(badge.style.left), top: parseFloat(badge.style.top) })),
  };
})()`;

const THUMBNAILS = `[...document.querySelectorAll('#chatInner .md img')].map((img) => {
  const r = img.getBoundingClientRect();
  return { alt: img.alt, linked: !!img.closest('a'), role: img.getAttribute('role'), tabindex: img.getAttribute('tabindex'), label: img.getAttribute('aria-label'),
    cursor: getComputedStyle(img).cursor, width: r.width, height: r.height, left: r.left, top: r.top, natural: img.naturalWidth, complete: img.complete };
})`;

async function state(page) {
  return page.evaluate(VIEWER_STATE);
}

async function waitFor(page, predicate, message, timeoutMs = 5000) {
  const deadline = Date.now() + timeoutMs;
  let last;
  for (;;) {
    last = await state(page);
    if (predicate(last)) return last;
    if (Date.now() > deadline) throw new Error(`timed out: ${message}: ${JSON.stringify(last)}`);
    await sleep(40);
  }
}
const ready = (page, extra = () => true, message = "viewer ready") =>
  waitFor(page, (s) => s.open && s.status === "ready" && !s.animating && s.image.width > 0 && extra(s), message);
const closed = (page, message = "viewer closed") => waitFor(page, (s) => !s.open, message);

/** The image must sit inside the area the chrome leaves free. */
function assertBetweenChrome(s, label) {
  const eps = 0.75;
  if (s.top) check(s.image.top >= s.top.bottom - eps, `${label}: image under the top bar`, { image: s.image, top: s.top });
  const bottomBar = s.zoom || (s.actions && s.actions.top > s.viewport.height / 2 ? s.actions : null);
  if (bottomBar) check(s.image.bottom <= bottomBar.top + eps, `${label}: image under the bottom chrome`, { image: s.image, bottomBar });
  if (s.previous) check(s.image.left >= s.previous.right - eps, `${label}: image under the previous button`, { image: s.image, previous: s.previous });
  if (s.next) check(s.image.right <= s.next.left + eps, `${label}: image under the next button`, { image: s.image, next: s.next });
}

function imagePoint(s, x, y) {
  return { x: (x - s.image.left) / s.scale, y: (y - s.image.top) / s.scale };
}

async function login(page, { phone = false } = {}) {
  await page.goto(BASE);
  await page.fill("#pw", PASSWORD);
  await page.click("#loginBtn");
  await page.waitForSelector("#sessions .session");
  await selectSession(page, "images", { phone });
}

async function selectSession(page, sessionId, { phone = false } = {}) {
  const card = `#sessions .session[data-session-id="${sessionId}"]`;
  if (phone && !(await page.evaluate(() => document.body.classList.contains("sidebar-open")))) await page.click("#toggleSidebarBtn");
  await page.click(card);
  if (sessionId !== "images") return;
  await page.waitForFunction(() => document.querySelectorAll("#chatInner .md img").length === 4
    && [...document.querySelectorAll("#chatInner .md img")].every((img) => img.getAttribute("src") && (img.closest("a") || img.getAttribute("role") === "button")));
  // Lazy images decode as they scroll into view; bring each one in once.
  await page.evaluate(async () => {
    for (const img of document.querySelectorAll("#chatInner .md img")) {
      img.scrollIntoView({ block: "center" });
      if (!(img.complete && img.naturalWidth)) await new Promise((resolve) => { img.addEventListener("load", resolve, { once: true }); img.addEventListener("error", resolve, { once: true }); });
    }
    document.querySelector("#chatInner .md img").scrollIntoView({ block: "center" });
  });
  await sleep(250);
}

const shot = (page, name) => page.screenshot({ path: path.join(ARTIFACTS, name) });
const thumb = (alt) => `#chatInner .md img[alt="${alt}"]`;

async function setTheme(page, family, mode, { phone = false } = {}) {
  await page.evaluate(([f, m]) => {
    localStorage.setItem("codoxear.ui.theme.family", f);
    localStorage.setItem("codoxear.ui.theme.mode", m);
  }, [family, mode]);
  await page.reload();
  await page.waitForSelector("#sessions .session");
  await selectSession(page, "images", { phone });
  const applied = await page.evaluate(() => [document.documentElement.dataset.theme, document.documentElement.dataset.mode]);
  check(applied[0] === family && applied[1] === mode, "theme applied", applied);
}

// ---------------------------------------------------------------------------
async function desktop(browser) {
  const out = report.desktop;
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1, acceptDownloads: true });
  const page = await context.newPage();
  const errors = [];
  const failedResponses = [];
  page.on("pageerror", (error) => errors.push(String(error)));
  page.on("response", (response) => { if (response.status() >= 400) failedResponses.push(`${response.status()} ${response.request().method()} ${new URL(response.url()).pathname}`); });
  try {
    await login(page);
    check(await page.evaluate(() => matchMedia("(pointer: fine)").matches), "desktop context is fine-pointer");

    // Thumbnails are the entry points: focusable buttons, zoom-in cursor, and
    // the 120px mark is not enlarged by the transcript either.
    const thumbs = await page.evaluate(THUMBNAILS);
    out.thumbnails = thumbs;
    const plain = thumbs.filter((t) => !t.linked);
    check(plain.length === 3, "three gallery thumbnails", thumbs);
    for (const t of plain) check(t.role === "button" && t.tabindex === "0" && t.cursor === "zoom-in" && /^View image /.test(t.label), "thumbnail affordance", t);
    check(plain[0].label === "View image app-screenshot.png", "thumbnail named after its file", plain[0]);
    const linked = thumbs.find((t) => t.linked);
    check(linked && linked.role === null && linked.cursor !== "zoom-in", "a linked image keeps link behavior", linked);
    near(plain[2].width, 120, 1, "small transcript image keeps its natural width");
    await shot(page, "desktop-01-transcript.png");

    // --- click-open ------------------------------------------------------
    const historyBefore = await page.evaluate(() => history.length);
    await page.click(thumb("Interface capture"));
    let s = await ready(page);
    out.fit = s;
    check(s.name === "app-screenshot.png" && s.count === "1 / 3", "opens the clicked image", s);
    check(s.path === "./shots/app-screenshot.png", "tooltip carries the full reference", s.path);
    check(s.natural.width === 1800 && s.natural.height === 1200, "natural size", s.natural);
    assertBetweenChrome(s, "fit");
    check(s.top && s.zoom && s.previous && s.next, "desktop chrome is rendered", s);
    check(s.closeButtons === 1, "exactly one close button", s.closeButtons);
    check(s.inert, "the app is isolated behind the viewer");
    check(s.focus && s.focus.inViewer, "focus moved into the viewer", s.focus);
    check(s.historyState && s.historyLength === historyBefore + 1, "one history entry pushed", s);
    check(s.backdropOpacity === 1, "opaque stage (no dimmed scrim)", s.backdropOpacity);
    const bg = await page.evaluate(() => { const probe = document.createElement("div"); probe.style.background = "var(--bg)"; document.body.append(probe); const v = getComputedStyle(probe).backgroundColor; probe.remove(); return v; });
    check(s.stageBackground === bg, "stage is the theme background", { stage: s.stageBackground, bg });
    // Fit is the largest scale that fits the free area: one axis is flush.
    const free = { top: s.top.bottom + 12, bottom: s.zoom.top - 12, left: s.previous.right + 12, right: s.next.left - 12 };
    near(s.scale, Math.min(1, (free.right - free.left) / 1800, (free.bottom - free.top) / 1200), 0.002, "fit scale is computed against the chrome-free area");
    check(s.percent === `${Math.round(s.scale * 100)}%`, "readout is natural-pixel percent", s.percent);
    await sleep(260); // open morph
    await shot(page, "desktop-02-fit.png");

    // --- keyboard: gallery + zoom -----------------------------------------
    await page.keyboard.press("ArrowRight");
    s = await ready(page, (v) => v.count === "2 / 3", "next image");
    check(s.name === "latency.png" && s.scale === 1, "second image at natural size (it fits)", s);
    assertBetweenChrome(s, "plot");
    await shot(page, "desktop-03-next-image.png");
    await page.keyboard.press("ArrowLeft");
    s = await ready(page, (v) => v.count === "1 / 3", "previous image");
    const fitScale = s.scale;
    await page.keyboard.press("1");
    s = await ready(page, (v) => v.percent === "100%", "1 = actual size");
    near(s.image.width, 1800, 0.5, "100% draws one image pixel per CSS pixel");
    check(s.rendering === "auto", "smooth rendering at 100%", s.rendering);
    await shot(page, "desktop-04-actual-size.png");
    await page.keyboard.press("0");
    s = await ready(page, (v) => Math.abs(v.scale - fitScale) < 1e-6, "0 = fit");
    await page.keyboard.press("=");
    s = await ready(page, (v) => Math.abs(v.scale - fitScale * 1.5) < 1e-3, "+ steps by 1.5");
    await page.keyboard.press("-");
    s = await ready(page, (v) => Math.abs(v.scale - fitScale) < 1e-6, "- steps back");
    await page.keyboard.press("-");
    s = await state(page);
    near(s.scale, fitScale, 1e-6, "zoom never goes below fit");

    // --- zoom pill ---------------------------------------------------------
    await page.click('#imageViewer button[aria-label="Zoom in"]');
    s = await ready(page, (v) => Math.abs(v.scale - fitScale * 1.5) < 1e-3, "zoom-in button");
    await page.click('#imageViewer button[aria-label="Actual size"]');
    s = await ready(page, (v) => v.percent === "100%", "1:1 button");
    await page.click('#imageViewer button[aria-label="Zoom out"]');
    s = await ready(page, (v) => Math.abs(v.scale - 1 / 1.5) < 1e-3, "zoom-out button");
    await page.click("#imageViewer .imageViewerStop");
    s = await ready(page, (v) => Math.abs(v.scale - fitScale) < 1e-6, "Fit button");
    await page.click("#imageViewer .imageViewerPercent");
    s = await ready(page, (v) => v.percent === "100%", "readout toggles to 1:1");
    await page.click("#imageViewer .imageViewerPercent");
    s = await ready(page, (v) => Math.abs(v.scale - fitScale) < 1e-6, "readout toggles back to fit");

    // --- ctrl+wheel zooms about the cursor; the page itself never zooms -----
    const cursor = { x: 900, y: 380 };
    await page.mouse.move(cursor.x, cursor.y);
    const before = await state(page);
    const anchor = imagePoint(before, cursor.x, cursor.y);
    await page.keyboard.down("Control");
    for (let i = 0; i < 4; i += 1) await page.mouse.wheel(0, -100);
    await page.keyboard.up("Control");
    s = await ready(page, (v) => v.scale > before.scale * 1.5, "ctrl+wheel zooms in");
    const after = imagePoint(s, cursor.x, cursor.y);
    near(after.x, anchor.x, 1, "ctrl+wheel keeps the image point under the cursor (x)");
    near(after.y, anchor.y, 1, "ctrl+wheel keeps the image point under the cursor (y)");
    check(s.viewport.pageScale === 1 && s.viewport.width === 1440, "the page did not zoom", s.viewport);
    out.ctrlWheel = { from: before.scale, to: s.scale, anchor, after };
    // Plain wheel pans while zoomed.
    await page.mouse.wheel(0, 60);
    const pannedByWheel = await waitFor(page, (v) => Math.abs(v.image.top - (s.image.top - 60)) < 1, "plain wheel pans");
    near(pannedByWheel.scale, s.scale, 1e-6, "plain wheel does not zoom");

    // --- drag pans; edges stop at the chrome-free area ----------------------
    // From Fit, so the 100% view is centered and has room to pan both ways.
    await page.keyboard.press("0");
    await page.keyboard.press("1");
    s = await ready(page, (v) => v.percent === "100%", "back to 100%");
    await page.mouse.move(700, 450);
    await page.mouse.down();
    await page.mouse.move(600, 380, { steps: 5 });
    const dragging = await state(page);
    near(dragging.image.left, s.image.left - 100, 1, "drag pans with the pointer (x)");
    near(dragging.image.top, s.image.top - 70, 1, "drag pans with the pointer (y)");
    check((await page.evaluate(() => getComputedStyle(document.querySelector("#imageViewer")).cursor)) === "grabbing", "grabbing cursor while dragging");
    await page.mouse.move(3000, 3000, { steps: 4 });
    await page.mouse.up();
    s = await state(page);
    near(s.image.left, free.left, 1, "left edge can be brought out from under the chevron, no further");
    near(s.image.top, free.top, 1, "top edge can be brought out from under the top bar, no further");
    await page.mouse.move(700, 450);
    await page.mouse.down();
    await page.mouse.move(-3000, -3000, { steps: 4 });
    await page.mouse.up();
    s = await state(page);
    near(s.image.right, free.right, 1, "right edge stops at the chevron side of the free area");
    near(s.image.bottom, free.bottom, 1, "bottom edge stops above the zoom pill");
    check(s.open, "a drag while zoomed never closes the viewer");

    // --- 400%: pixelated ----------------------------------------------------
    for (let i = 0; i < 4; i += 1) await page.keyboard.press("=");
    s = await ready(page, (v) => v.scale > 4, "zoomed past 400%");
    check(s.rendering === "pixelated", "pixelated rendering above 200%", s.rendering);
    for (let i = 0; i < 6; i += 1) await page.keyboard.press("=");
    s = await state(page);
    near(s.scale, 8, 1e-6, "zoom stops at max(8, 4 x fit)");
    check(s.percent === "800%", "readout at the ceiling", s.percent);
    await shot(page, "desktop-05-max-zoom-pixelated.png");
    await page.keyboard.press("0");

    // --- app shortcuts stay behind the viewer --------------------------------
    const scrollBefore = await page.evaluate(() => document.querySelector("#chat").scrollTop);
    for (const key of ["j", "k", "d", "u", "G", "D", "N", "i", "/"]) await page.keyboard.press(key);
    await sleep(350);
    const behind = await page.evaluate(() => ({
      scrollTop: document.querySelector("#chat").scrollTop,
      confirm: getComputedStyle(document.querySelector("#appConfirm")).display,
      search: (() => { const bar = document.querySelector(".chatSearchBar"); return bar ? getComputedStyle(bar).display : "none"; })(),
      composerFocused: document.activeElement && document.activeElement.tagName === "TEXTAREA",
      sessions: document.querySelectorAll("#sessions .session").length,
      newSession: (() => { const v = document.querySelector("#newSessionViewer"); return v ? getComputedStyle(v).display : "none"; })(),
    }));
    out.shortcutsBehind = { scrollBefore, ...behind };
    check(behind.scrollTop === scrollBefore, "j/k/d/u/G did not scroll the transcript", behind);
    check(behind.confirm === "none", "D did not open the delete confirmation", behind);
    check(behind.search === "none", "/ did not open transcript search", behind);
    check(!behind.composerFocused, "i did not focus the composer", behind);
    check(behind.sessions === 2 && behind.newSession === "none", "N did not start a session", behind);
    s = await ready(page);
    check(s.open && s.count === "1 / 3", "viewer unaffected by app shortcuts", s);

    // --- hint mode covers the viewer's buttons ------------------------------
    await page.keyboard.press("f");
    s = await waitFor(page, (v) => v.hints.length > 0, "hint mode shows badges");
    out.hints = s.hints;
    check(s.hints.length === 10, "one hint per viewer control (2 actions, close, prev/next, 5 zoom)", s.hints);
    const hintAt = (box) => s.hints.find((h) => Math.abs(h.left - box.left) < 14 && Math.abs(h.top - box.top) < 14);
    const nextButton = await page.evaluate(() => { const r = document.querySelector('#imageViewer button[aria-label="Next image"]').getBoundingClientRect(); return { left: r.left, top: r.top }; });
    const nextHint = hintAt(nextButton);
    check(nextHint, "the next button has a hint", { nextButton, hints: s.hints });
    await shot(page, "desktop-06-hint-mode.png");
    await page.keyboard.press(nextHint.label);
    s = await ready(page, (v) => v.count === "2 / 3" && v.hints.length === 0, "hint letter activates the next button");
    await page.keyboard.press("f");
    await waitFor(page, (v) => v.hints.length > 0, "hint mode again");
    await page.keyboard.press("Escape");
    s = await waitFor(page, (v) => v.hints.length === 0, "Escape leaves hint mode");
    check(s.open, "Escape in hint mode does not also close the viewer");

    // --- prev/next buttons ---------------------------------------------------
    await page.click('#imageViewer button[aria-label="Next image"]');
    s = await ready(page, (v) => v.count === "3 / 3", "next button");
    check(s.name === "mark.png", "third image", s.name);
    near(s.image.width, 120, 0.5, "the 120px image opens at 120px: never upscaled");
    check(s.percent === "100%" && s.scale === 1, "small image opens at 100%", s);
    await shot(page, "desktop-07-small-image.png");
    await page.click('#imageViewer button[aria-label="Next image"]');
    s = await ready(page, (v) => v.count === "1 / 3", "next wraps");
    await page.click('#imageViewer button[aria-label="Previous image"]');
    s = await ready(page, (v) => v.count === "3 / 3", "previous wraps");
    await page.click('#imageViewer button[aria-label="Previous image"]');
    s = await ready(page, (v) => v.count === "2 / 3", "previous button");

    // --- a single Escape never exits the modal; the close button does -------
    await page.keyboard.press("Escape");
    await sleep(180);
    s = await state(page);
    check(s.open, "a single Escape leaves the image viewer open", { open: s.open, status: s.status });
    out.afterEscape = { focus: s.focus, historyLength: s.historyLength };
    await page.click("#imageViewer .imageViewerClose");
    s = await closed(page);
    await sleep(120);
    s = await state(page);
    check(s.focus && s.focus.tag === "IMG" && s.focus.alt === "Interface capture", "focus returns to the clicked image", s.focus);
    check(!s.inert, "the app is interactive again");
    check(!s.historyState, "the pushed history entry was popped", s);
    check(/#session=images$|\/$/.test(page.url()) || page.url().startsWith(BASE), "still on the app", page.url());
    await sleep(260);
    check((await page.evaluate(() => document.querySelectorAll(".imageViewerGhost").length)) === 0, "the close morph leaves nothing behind");

    // --- Enter on a focused thumbnail opens ----------------------------------
    await page.keyboard.press("Enter");
    s = await ready(page, (v) => v.count === "1 / 3", "Enter opens the focused thumbnail");
    check(s.historyLength === historyBefore + 1, "reopening reuses the history slot (no growth)", { length: s.historyLength, historyBefore });

    // --- browser back closes; the app stays loaded ---------------------------
    await page.goBack();
    s = await closed(page, "back closes the viewer");
    check((await page.evaluate(() => document.querySelectorAll("#chatInner .md img").length)) === 4, "back did not leave or blank the app");
    check(!s.historyState, "history is on the app entry");
    await sleep(120);
    s = await state(page);
    check(s.focus && s.focus.alt === "Interface capture", "focus returns after a back-close", s.focus);
    for (let i = 0; i < 3; i += 1) {
      await page.click(thumb("Latency plot"));
      await ready(page, (v) => v.count === "2 / 3", "reopen");
      await page.click("#imageViewer .imageViewerClose");
      await closed(page);
      await sleep(80);
    }
    s = await state(page);
    check(s.historyLength === historyBefore + 1, "repeated open/close never grows history", { length: s.historyLength, historyBefore });

    // --- double-click toggles at the cursor; click on empty stage closes -----
    await page.click(thumb("Interface capture"));
    s = await ready(page, (v) => v.count === "1 / 3");
    await sleep(260);
    const dbl = { x: s.image.left + s.image.width * 0.75, y: s.image.top + s.image.height * 0.3 };
    const dblAnchor = imagePoint(s, dbl.x, dbl.y);
    await page.mouse.dblclick(dbl.x, dbl.y);
    s = await ready(page, (v) => v.percent === "100%", "double-click zooms to 1:1");
    const dblAfter = imagePoint(s, dbl.x, dbl.y);
    near(dblAfter.x, dblAnchor.x, 1.5, "double-click anchors at the cursor (x)");
    near(dblAfter.y, dblAnchor.y, 1.5, "double-click anchors at the cursor (y)");
    await page.mouse.dblclick(dbl.x, dbl.y);
    s = await ready(page, (v) => Math.abs(v.scale - fitScale) < 1e-6, "double-click returns to fit");
    // A single click on the image does not close.
    await page.mouse.click(s.image.left + 40, s.image.top + 40);
    await sleep(120);
    check((await state(page)).open, "a click on the image does not close");
    // Empty stage at Fit closes — chosen over a transcript thumbnail, so a
    // leaked click would reopen the viewer.
    await page.keyboard.press("ArrowLeft");
    s = await ready(page, (v) => v.count === "3 / 3", "small image");
    const under = (await page.evaluate(THUMBNAILS)).find((t) => t.alt === "Interface capture");
    const target = { x: under.left + 30, y: Math.max(s.top.bottom + 30, under.top + 30) };
    check(target.y < under.top + under.height && (target.x < s.image.left || target.y < s.image.top), "probe point is empty stage over a thumbnail", { target, under, image: s.image });
    await page.mouse.click(target.x, target.y);
    await closed(page, "click on empty stage closes at fit");
    await sleep(300);
    check(!(await state(page)).open, "the closing click does not fall through to the transcript");

    // --- session switch closes ------------------------------------------------
    await page.click(thumb("Latency plot"));
    await ready(page);
    await page.evaluate(() => { location.hash = "#session=other"; });
    await closed(page, "session switch closes the viewer");
    await page.waitForFunction(() => document.querySelectorAll("#chatInner .md img").length === 0);
    check(!(await state(page)).inert, "app interactive after the switch");
    await selectSession(page, "images");

    // --- download: page-owned name --------------------------------------------
    await page.click(thumb("Latency plot"));
    s = await ready(page, (v) => v.name === "latency.png");
    check(s.openFileShown && s.downloadShown, "local image offers Open file and Download", s);
    const [download] = await Promise.all([page.waitForEvent("download"), page.click('#imageViewer button[title="Download image"]')]);
    out.download = { name: download.suggestedFilename(), url: download.url() };
    check(download.suggestedFilename() === "latency.png", "download is named after the file", out.download);
    const saved = path.join(ARTIFACTS, "downloaded-latency.png");
    await download.saveAs(saved);
    check(fs.statSync(saved).size > 1000 && fs.readFileSync(saved).subarray(1, 4).toString() === "PNG", "downloaded bytes are the image");
    check((await state(page)).open, "download leaves the viewer open (no navigation)");

    // --- Open file -> file viewer -> its image opens the same viewer ----------
    await page.click('#imageViewer button[title="Open in file viewer"]');
    await closed(page, "Open file closes the viewer");
    await page.waitForFunction(() => getComputedStyle(document.querySelector("#fileViewer")).display === "flex"
      && getComputedStyle(document.querySelector("#fileImage")).display !== "none" && document.querySelector("#fileImage").naturalWidth > 0);
    const fileImage = await page.evaluate(() => { const img = document.querySelector("#fileImage"); return { src: img.currentSrc, role: img.getAttribute("role"), cursor: getComputedStyle(img).cursor, natural: img.naturalWidth, label: img.getAttribute("aria-label") }; });
    out.fileViewerImage = fileImage;
    check(/latency\.png/.test(decodeURIComponent(fileImage.src)) && fileImage.natural === 1100, "file viewer shows the image's file", fileImage);
    check(fileImage.role === "button" && fileImage.cursor === "zoom-in" && fileImage.label === "View image latency.png", "file viewer image is an entry point", fileImage);
    await shot(page, "desktop-08-file-viewer.png");
    await page.click("#fileImage");
    s = await ready(page);
    check(s.name === "latency.png" && s.count === "" && !s.previous && !s.next, "single-image gallery: no counter, no chevrons", s);
    check(!s.openFileShown && s.downloadShown, "already in the file viewer: only Download", s);
    check(s.natural.width === 1100, "same image", s.natural);
    const onTop = await page.evaluate(() => document.querySelector("#imageViewer").contains(document.elementFromPoint(innerWidth / 2, innerHeight / 2)));
    check(onTop, "the viewer is above the file viewer");
    // With no chevrons the free area is the full width.
    near(s.image.left + s.image.width / 2, 720, 1, "centered in the full-width free area");
    await sleep(260);
    await shot(page, "desktop-09-file-viewer-image-open.png");
    await page.keyboard.press("f");
    s = await waitFor(page, (v) => v.hints.length > 0, "hint mode over the file viewer");
    check(s.hints.length === 7, "hints label the viewer in front (download, close, 5 zoom), not the file viewer behind", s.hints);
    await page.keyboard.press("Escape");
    await page.keyboard.press("Escape");
    await sleep(180);
    s = await state(page);
    check(s.open && s.hints.length === 0, "Escape leaves hint mode, then leaves the viewer open", { open: s.open, hints: s.hints.length });
    await page.click("#imageViewer .imageViewerClose");
    await closed(page, "the close button closes the image viewer");
    const fileStill = await page.evaluate(() => ({ display: getComputedStyle(document.querySelector("#fileViewer")).display, focus: document.activeElement && document.activeElement.id }));
    check(fileStill.display === "flex", "the file viewer stays open underneath", fileStill);
    await sleep(120);
    check((await page.evaluate(() => document.activeElement && document.activeElement.id)) === "fileImage", "focus returns to the file viewer's image");
    await page.click("#fileCloseBtn");
    await page.waitForFunction(() => getComputedStyle(document.querySelector("#fileViewer")).display === "none");

    // --- themes ---------------------------------------------------------------
    for (const [family, mode] of [["slate", "dark"], ["paper", "dark"], ["paper", "light"], ["clay", "dark"]]) {
      await setTheme(page, family, mode);
      await page.click(thumb("Interface capture"));
      s = await ready(page);
      assertBetweenChrome(s, `${family}-${mode}`);
      check(s.closeButtons === 1, `${family}-${mode}: one close button`, s.closeButtons);
      const themeBg = await page.evaluate(() => { const probe = document.createElement("div"); probe.style.background = "var(--bg)"; document.body.append(probe); const v = getComputedStyle(probe).backgroundColor; probe.remove(); return v; });
      check(s.stageBackground === themeBg, `${family}-${mode}: stage is the theme background`, { stage: s.stageBackground, themeBg });
      const navFill = await page.evaluate(() => getComputedStyle(document.querySelector("#imageViewer .imageViewerNav .icon-btn")).backgroundColor);
      check(!/rgba\(0, 0, 0, 0\)|transparent/.test(navFill), `${family}-${mode}: floating chevrons are opaque`, navFill);
      await sleep(260);
      await shot(page, `desktop-10-${family}-${mode}-fit.png`);
      if (family === "slate") {
        await page.mouse.move(900, 400);
        await page.keyboard.down("Control");
        for (let i = 0; i < 3; i += 1) await page.mouse.wheel(0, -100);
        await page.keyboard.up("Control");
        await sleep(150);
        await shot(page, "desktop-11-slate-dark-zoomed.png");
      }
      await page.click("#imageViewer .imageViewerClose");
      await closed(page);
    }
    await setTheme(page, "clay", "light");

    check(errors.length === 0, "no uncaught page errors on desktop", errors);
    out.errors = errors;
    out.failedResponses = failedResponses;
    check(failedResponses.every((entry) => !/\/file\//.test(entry)), "no file/image request failed", failedResponses);
    out.pass = true;
  } catch (error) {
    await shot(page, "failure-desktop.png").catch(() => {});
    out.errors = errors;
    throw error;
  } finally {
    await context.close();
  }
}

// ---------------------------------------------------------------------------
async function phone(browser) {
  const out = report.phone;
  const context = await browser.newContext({
    viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true,
    userAgent: "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Mobile Safari/537.36",
  });
  const page = await context.newPage();
  const errors = [];
  const failedResponses = [];
  page.on("pageerror", (error) => errors.push(String(error)));
  page.on("response", (response) => { if (response.status() >= 400) failedResponses.push(`${response.status()} ${response.request().method()} ${new URL(response.url()).pathname}`); });
  const cdp = await context.newCDPSession(page);
  const point = (id, x, y) => ({ id, x, y, radiusX: 6, radiusY: 6, force: 1 });
  const touch = (type, points) => cdp.send("Input.dispatchTouchEvent", { type, touchPoints: points });
  const tap = async (x, y) => { await touch("touchStart", [point(1, x, y)]); await sleep(30); await touch("touchEnd", []); };
  const doubleTap = async (x, y) => { await tap(x, y); await sleep(90); await tap(x, y); };
  const drag = async (from, to, { steps = 8, stepMs = 16, release = true } = {}) => {
    await touch("touchStart", [point(1, from.x, from.y)]);
    for (let i = 1; i <= steps; i += 1) {
      await touch("touchMove", [point(1, from.x + ((to.x - from.x) * i) / steps, from.y + ((to.y - from.y) * i) / steps)]);
      await sleep(stepMs);
    }
    if (release) await touch("touchEnd", []);
  };
  // The transcript follows its live tail, so a thumbnail is brought into view
  // in the same breath as the tap that targets it.
  const tapThumbnail = async (alt) => {
    const box = await page.evaluate((selector) => {
      const img = document.querySelector(selector);
      img.scrollIntoView({ block: "center" });
      const r = img.getBoundingClientRect();
      return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
    }, thumb(alt));
    await tap(box.x, box.y);
  };
  try {
    await login(page, { phone: true });
    check(await page.evaluate(() => matchMedia("(pointer: coarse)").matches), "phone context is coarse-pointer");
    await shot(page, "phone-01-transcript.png");

    // --- tap opens; phone chrome ----------------------------------------------
    const historyBefore = await page.evaluate(() => history.length);
    await tapThumbnail("Interface capture");
    let s = await ready(page);
    out.fit = s;
    check(s.count === "1 / 3" && s.name === "app-screenshot.png", "tap opens the tapped image", s);
    check(!s.zoom && !s.previous && !s.next, "no zoom pill or chevrons on touch", s);
    check(s.actions && s.actions.bottom >= 843 && s.actions.width === 390, "file actions dock to the bottom", s.actions);
    check(s.top && s.close && s.close.left < 60, "close leads the top bar", s.close);
    check(s.closeButtons === 1, "exactly one close button", s.closeButtons);
    check(s.close.width >= 32 && s.close.height >= 32, "close button size", s.close);
    const actionHeights = await page.evaluate(() => [...document.querySelectorAll("#imageViewer .imageViewerAction")].map((b) => b.getBoundingClientRect().height));
    check(actionHeights.every((h) => h >= 44), "docked actions are 44px targets", actionHeights);
    assertBetweenChrome(s, "phone fit");
    near(s.scale, 390 / 1800, 0.001, "phone fit is width-limited");
    const freeTop = s.top.bottom + 12;
    const freeBottom = s.actions.top - 12;
    near(s.image.top + s.image.height / 2, (freeTop + freeBottom) / 2, 1, "centered between the bars");
    check((await page.evaluate(() => getComputedStyle(document.querySelector("#imageViewer")).touchAction)) === "none", "stage owns touch gestures");
    await sleep(260);
    await shot(page, "phone-02-fit.png");
    const fitScale = s.scale;
    const fitBox = s.image;

    // --- real two-finger pinch about the fingers --------------------------------
    const a0 = { x: 150, y: s.image.top + s.image.height / 2 };
    const b0 = { x: 250, y: s.image.top + s.image.height / 2 };
    const mid = { x: 200, y: a0.y };
    const anchor = imagePoint(s, mid.x, mid.y);
    await touch("touchStart", [point(1, a0.x, a0.y)]);
    await touch("touchStart", [point(1, a0.x, a0.y), point(2, b0.x, b0.y)]);
    for (let i = 1; i <= 10; i += 1) {
      await touch("touchMove", [point(1, a0.x - 10 * i, a0.y), point(2, b0.x + 10 * i, b0.y)]);
      await sleep(16);
    }
    s = await waitFor(page, (v) => v.scale > fitScale * 2.9, "pinch zooms");
    near(s.scale, fitScale * 3, fitScale * 0.05, "scale follows the finger distance ratio (100px -> 300px)");
    const pinched = imagePoint(s, mid.x, mid.y);
    near(pinched.x, anchor.x, 2 / s.scale + 1, "pinch keeps the image point under the fingers (x)");
    check(s.readout.opacity > 0.5 && s.readout.text === s.percent, "transient % readout while pinching", s.readout);
    check(s.viewport.pageScale === 1, "the page itself did not pinch-zoom", s.viewport);
    out.pinch = { from: fitScale, to: s.scale, anchor, pinched, readout: s.readout };
    await shot(page, "phone-03-pinch.png");
    await touch("touchEnd", []);
    await sleep(120);
    s = await state(page);
    check(s.open && s.chrome === "visible", "ending a pinch neither closes nor toggles chrome", s);
    near(s.scale, fitScale * 3, fitScale * 0.05, "scale holds after the fingers lift");
    await sleep(1300);
    check((await state(page)).readout.opacity < 0.1, "the readout fades");

    // --- one-finger pan while zoomed --------------------------------------------
    const beforePan = await state(page);
    await drag({ x: 200, y: 420 }, { x: 120, y: 420 });
    s = await state(page);
    near(s.image.left, Math.max(beforePan.image.left - 80, 390 - beforePan.image.width), 1.5, "one finger pans the zoomed image");
    check(s.open, "panning never dismisses");
    // Past the edge: rubber-bands during the drag, settles on release.
    await drag({ x: 60, y: 420 }, { x: 380, y: 420 }, { steps: 10 });
    await drag({ x: 60, y: 420 }, { x: 380, y: 420 }, { steps: 10, release: false });
    const over = await state(page);
    check(over.image.left > 0.5, "over-drag rubber-bands past the edge", over.image);
    await touch("touchEnd", []);
    s = await waitFor(page, (v) => Math.abs(v.image.left) < 0.5, "release settles on the edge");

    // --- double tap toggles ------------------------------------------------------
    await doubleTap(200, 420);
    s = await ready(page, (v) => Math.abs(v.scale - fitScale) < 1e-6, "double tap returns to fit");
    near(s.image.top, fitBox.top, 0.5, "fit view restored");
    const tapPoint = { x: 300, y: s.image.top + s.image.height * 0.3 };
    const tapAnchor = imagePoint(s, tapPoint.x, tapPoint.y);
    await doubleTap(tapPoint.x, tapPoint.y);
    s = await ready(page, (v) => v.scale > fitScale * 2, "double tap zooms in");
    near(s.scale, Math.max(1, 2.5 * fitScale), 1e-6, "double tap target is max(1:1, 2.5 x fit)");
    near(imagePoint(s, tapPoint.x, tapPoint.y).x, tapAnchor.x, 2, "double tap anchors at the tap point");
    check(s.chrome === "visible", "a double tap does not toggle the chrome", s.chrome);
    await shot(page, "phone-04-double-tap-actual-size.png");
    await doubleTap(tapPoint.x, tapPoint.y);
    s = await ready(page, (v) => Math.abs(v.scale - fitScale) < 1e-6, "double tap back to fit");
    await sleep(450);
    check((await state(page)).chrome === "visible", "double tap left the chrome alone");

    // --- single tap: immersive refits to the full viewport ------------------------
    await tap(200, 700);
    s = await waitFor(page, (v) => v.chrome === "immersive", "single tap hides the chrome");
    const chromeOpacity = await page.evaluate(() => getComputedStyle(document.querySelector("#imageViewer .imageViewerTop")).opacity);
    await sleep(260);
    s = await state(page);
    near(s.image.top + s.image.height / 2, 422, 1, "immersive centers in the full viewport");
    check(s.open, "single tap does not close");
    await shot(page, "phone-05-immersive.png");
    check(Number(await page.evaluate(() => getComputedStyle(document.querySelector("#imageViewer .imageViewerTop")).opacity)) === 0, "chrome fully hidden", chromeOpacity);
    await tap(200, 700);
    s = await waitFor(page, (v) => v.chrome === "visible", "tap brings the chrome back");
    await sleep(260);
    near((await state(page)).image.top, fitBox.top, 0.5, "chrome back: refit between the bars");

    // --- swipe at fit: next / previous ---------------------------------------------
    await drag({ x: 320, y: 420 }, { x: 120, y: 424 }, { steps: 6 });
    s = await ready(page, (v) => v.count === "2 / 3", "swipe left goes to the next image");
    check(s.name === "latency.png", "next image", s.name);
    assertBetweenChrome(s, "phone plot");
    await drag({ x: 320, y: 420 }, { x: 120, y: 424 }, { steps: 6 });
    s = await ready(page, (v) => v.count === "3 / 3", "swipe left again");
    near(s.image.width, 120, 0.5, "small image is not upscaled on the phone either");
    await shot(page, "phone-06-small-image.png");
    await drag({ x: 100, y: 420 }, { x: 300, y: 424 }, { steps: 6 });
    s = await ready(page, (v) => v.count === "2 / 3", "swipe right goes back");
    await drag({ x: 100, y: 420 }, { x: 300, y: 424 }, { steps: 6 });
    s = await ready(page, (v) => v.count === "1 / 3", "swipe right again");

    // --- drag down: follows the finger, fades the stage, then dismisses -----------
    await drag({ x: 200, y: 330 }, { x: 204, y: 380 }, { steps: 5, stepMs: 60 });
    await sleep(100);
    s = await state(page);
    check(s.open && Math.abs(s.image.top - fitBox.top) < 0.5 && s.backdropOpacity === 1, "a short slow drag snaps back", s);
    await drag({ x: 200, y: 300 }, { x: 204, y: 480 }, { steps: 9, stepMs: 20, release: false });
    s = await state(page);
    near(s.image.top, fitBox.top + 180, 1.5, "the image follows the finger");
    near(s.backdropOpacity, 1 - 180 / 844, 0.02, "the stage fades with the drag");
    await sleep(220);
    near(Number(await page.evaluate(() => getComputedStyle(document.querySelector("#imageViewer .imageViewerTop")).opacity)), 1 - 180 / 844, 0.02, "the chrome fades with the stage");
    check(Number(await page.evaluate(() => getComputedStyle(document.querySelector("#imageViewer .imageViewerImage")).opacity)) === 1, "the image itself stays opaque");
    out.dragDismiss = { imageTop: s.image.top, backdropOpacity: s.backdropOpacity };
    await shot(page, "phone-07-drag-dismiss.png");
    await touch("touchMove", [point(1, 204, 560)]);
    await sleep(30);
    await touch("touchEnd", []);
    s = await closed(page, "drag down past a quarter dismisses");
    await sleep(350);
    s = await state(page);
    check(!s.open && !s.inert && !s.historyState, "dismissed cleanly: app interactive, history popped", s);
    check(s.historyLength === historyBefore + 1, "one history slot used", { length: s.historyLength, historyBefore });
    check((await page.evaluate(() => document.querySelectorAll(".imageViewerGhost").length)) === 0, "no leftover morph layer");

    // --- back gesture closes --------------------------------------------------------
    await tapThumbnail("Interface capture");
    await ready(page);
    await page.goBack();
    await closed(page, "back closes on the phone");
    check((await page.evaluate(() => document.querySelectorAll("#chatInner .md img").length)) === 4, "back kept the app");

    // --- dark phone -------------------------------------------------------------------
    await setTheme(page, "clay", "dark", { phone: true });
    await tapThumbnail("Interface capture");
    s = await ready(page);
    assertBetweenChrome(s, "phone clay dark");
    await sleep(260);
    await shot(page, "phone-08-clay-dark-fit.png");
    await page.goBack();
    await closed(page);

    check(errors.length === 0, "no uncaught page errors on the phone", errors);
    out.errors = errors;
    out.failedResponses = failedResponses;
    check(failedResponses.every((entry) => !/\/file\//.test(entry)), "no file/image request failed", failedResponses);
    out.pass = true;
  } catch (error) {
    await shot(page, "failure-phone.png").catch(() => {});
    out.errors = errors;
    throw error;
  } finally {
    await context.close();
  }
}

(async () => {
  const launch = { headless: true, args: ["--no-sandbox"] };
  if (process.env.CODOXEAR_VERIFY_CHROMIUM) launch.executablePath = process.env.CODOXEAR_VERIFY_CHROMIUM;
  const browser = await chromium.launch(launch);
  let failure = null;
  try {
    await desktop(browser);
    console.log("desktop: PASS");
    await phone(browser);
    console.log("phone: PASS");
  } catch (error) {
    failure = error;
  } finally {
    await browser.close();
    report.pass = !failure;
    if (failure) report.failure = String(failure && failure.stack ? failure.stack : failure);
    fs.writeFileSync(path.join(ARTIFACTS, "report.json"), `${JSON.stringify(report, null, 2)}\n`);
  }
  if (failure) {
    console.error(failure && failure.stack ? failure.stack : failure);
    process.exit(1);
  }
})();
