#!/usr/bin/env node
/**
 * Real-Chromium E2E driver for scripts/docker_rest_mode_verify.sh.
 *
 * Drives desktop (1280x800, fine pointer) and phone (390x844, coarse pointer)
 * Chromium contexts against a Dockerized codoxear.server + real Pi broker +
 * local streaming provider across a live rest window:
 *   pre-window -> boundary lock -> offline reload -> online recovery ->
 *   emergency unlock countdown + reason -> unlocked banner -> one-tap rearm ->
 *   reload durability -> window end auto-reopen -> sidebar carries no card.
 */
"use strict";

const fs = require("fs");
const path = require("path");
const { execFileSync } = require("child_process");

const BASE = process.env.CODOXEAR_VERIFY_BASE;
const PASSWORD = process.env.CODOXEAR_VERIFY_PASSWORD;
const CONTAINER = process.env.CODOXEAR_VERIFY_CONTAINER;
const DOCKER_CMD = (process.env.CODOXEAR_VERIFY_DOCKER || "docker").split(/\s+/).filter(Boolean);
const ARTIFACTS = process.env.CODOXEAR_VERIFY_ARTIFACTS;
const SCREENSHOTS = process.env.CODOXEAR_VERIFY_SCREENSHOTS;
const PLAYWRIGHT = process.env.CODOXEAR_VERIFY_PLAYWRIGHT;
const WINDOW_JSON = process.env.CODOXEAR_VERIFY_WINDOW_JSON;
const COMMIT = process.env.CODOXEAR_VERIFY_COMMIT || "unknown";

if (!BASE || !PASSWORD || !CONTAINER || !ARTIFACTS || !SCREENSHOTS || !PLAYWRIGHT || !WINDOW_JSON) {
  throw new Error("driver environment incomplete");
}
if (/:8743(\/|$)/.test(BASE)) {
  throw new Error("refusing live deployment port 8743");
}

const { chromium } = require(PLAYWRIGHT);

const CANARY_SESSION_NAME = "NightWatchSession";
const CANARY_WARMUP = "CANARY_SECRET_TRANSCRIPT_TEXT_7741";
const CANARY_OVERNIGHT = "OVERNIGHT_TURN_DONE_8821";
const UNLOCK_REASON = "Emergency production deploy";

const T0 = Date.now();
const winInfo = JSON.parse(fs.readFileSync(WINDOW_JSON, "utf8"));
const report = {
  commit: COMMIT,
  base: BASE,
  window: winInfo,
  steps: {},
  screenshots: [],
};

function log(msg) {
  const dt = ((Date.now() - T0) / 1000).toFixed(2).padStart(6);
  console.log(`[${dt}s] ${msg}`);
}

function writeReport() {
  report.elapsed_s = Number(((Date.now() - T0) / 1000).toFixed(2));
  fs.writeFileSync(path.join(ARTIFACTS, "report.json"), JSON.stringify(report, null, 2) + "\n");
}

function check(cond, msg, detail) {
  if (!cond) {
    throw new Error(`${msg}${detail === undefined ? "" : `: ${JSON.stringify(detail)}`}`);
  }
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function waitFor(fn, label, timeoutMs = 30000, intervalMs = 250) {
  const deadline = Date.now() + timeoutMs;
  let lastVal;
  let lastErr;
  while (Date.now() < deadline) {
    try {
      lastVal = await fn();
      if (lastVal) return lastVal;
      lastErr = null;
    } catch (err) {
      lastErr = err;
    }
    await sleep(intervalMs);
  }
  const extra = lastErr ? `lastErr=${lastErr.message}` : `lastVal=${JSON.stringify(lastVal)}`;
  throw new Error(`Timed out waiting for ${label} (${extra})`);
}

function dockerExec(shellCmd) {
  const bin = DOCKER_CMD[0];
  const prefix = DOCKER_CMD.slice(1);
  return execFileSync(bin, [...prefix, "exec", CONTAINER, "sh", "-lc", shellCmd], {
    encoding: "utf8",
    timeout: 30000,
  });
}

async function httpReq(method, urlPath, { cookie = "", body = undefined } = {}) {
  const headers = {};
  if (cookie) headers["Cookie"] = cookie;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const res = await fetch(BASE + urlPath, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await res.text();
  let json = null;
  try {
    json = JSON.parse(text);
  } catch (_) {}
  const setCookie = res.headers.get("set-cookie") || "";
  return { status: res.status, text, json, setCookie };
}

async function saveShot(page, filename) {
  const full = path.join(SCREENSHOTS, filename);
  await page.screenshot({ path: full });
  report.screenshots.push(full);
  log(`screenshot: ${full}`);
  return full;
}

async function loginPage(page) {
  await page.goto(BASE + "/", { waitUntil: "domcontentloaded" });
  await page.waitForSelector("#pw", { timeout: 20000 });
  await page.fill("#pw", PASSWORD);
  await page.click("#loginBtn");
  await page.waitForSelector(".app .topbar", { timeout: 20000 });
  await waitFor(
    () => page.evaluate(() => Boolean(navigator.serviceWorker && navigator.serviceWorker.controller)),
    "service worker controller",
    20000,
  );
  // Warm API caches cleanly now that the SW controls the page.
  await page.evaluate(async () => {
    await fetch("/api/me", { credentials: "same-origin" });
    await fetch("/api/sessions", { credentials: "same-origin" });
  });
}

async function checkNoLeaks(page, label) {
  const dump = await page.evaluate(() => ({
    text: document.body ? document.body.innerText : "",
    html: document.documentElement ? document.documentElement.innerHTML : "",
  }));
  for (const secret of [CANARY_WARMUP, CANARY_OVERNIGHT, CANARY_SESSION_NAME]) {
    check(!dump.text.includes(secret), `${label}: leaked "${secret}" in body.innerText`);
    check(!dump.html.includes(secret), `${label}: leaked "${secret}" in documentElement.innerHTML`);
  }
}

async function checkLayout(page, label) {
  const geom = await page.evaluate(() => ({
    innerWidth: window.innerWidth,
    scrollWidth: document.documentElement.scrollWidth,
    coarse: window.matchMedia("(pointer: coarse)").matches,
  }));
  check(
    geom.scrollWidth <= geom.innerWidth + 1,
    `${label}: horizontal overflow`,
    geom,
  );
  return geom;
}

async function setContextOffline(ctx, cdpList, offline) {
  await ctx.setOffline(offline);
  for (const cdp of cdpList) {
    await cdp.send("Network.emulateNetworkConditions", {
      offline,
      latency: 0,
      downloadThroughput: offline ? 0 : -1,
      uploadThroughput: offline ? 0 : -1,
    });
  }
}

async function main() {
  log(`Rest window: ${winInfo.window} (start_ts=${winInfo.start_ts}, end_ts=${winInfo.end_ts}, now=${Math.floor(Date.now() / 1000)})`);

  // Authenticate a host-side HTTP cookie for direct API assertions.
  const loginRes = await httpReq("POST", "/api/login", { body: { password: PASSWORD } });
  check(loginRes.status === 200 && loginRes.setCookie, "host API login failed", loginRes);
  const authCookie = loginRes.setCookie.split(";")[0];

  const restInitial = await httpReq("GET", "/api/rest", { cookie: authCookie });
  check(restInitial.status === 200 && restInitial.json && restInitial.json.enabled === true, "GET /api/rest failed", restInitial);
  check(restInitial.json.phase === "wind_down", "expected initial phase wind_down", restInitial.json);
  report.steps.step1_config = {
    pass: true,
    window: restInitial.json.window,
    warn_minutes: restInitial.json.warn_minutes,
    unlock_delay_seconds: restInitial.json.unlock_delay_seconds,
    initial_phase: restInitial.json.phase,
  };
  log(`Step 1 OK: phase=${restInitial.json.phase}, window=${restInitial.json.window}`);

  // Wait for the real Pi broker session to appear and rename it to CANARY_SESSION_NAME.
  const sessionRow = await waitFor(async () => {
    const res = await httpReq("GET", "/api/sessions", { cookie: authCookie });
    if (res.status !== 200) return null;
    return (res.json.sessions || []).find((s) => s.agent_backend === "pi" && !s.external) || null;
  }, "Pi broker session discovery", 45000, 500);
  const sessionId = sessionRow.session_id;
  const brokerPid = sessionRow.broker_pid;
  const piPid = sessionRow.codex_pid || sessionRow.pid;
  log(`Discovered Pi session ${sessionId} (broker_pid=${brokerPid}, pi_pid=${piPid})`);

  const renameRes = await httpReq("POST", `/api/sessions/${encodeURIComponent(sessionId)}/rename`, {
    cookie: authCookie,
    body: { name: CANARY_SESSION_NAME },
  });
  check(renameRes.status === 200, "session rename failed", renameRes);

  const browser = await chromium.launch({ headless: true });
  try {
    const desktopCtx = await browser.newContext({
      viewport: { width: 1280, height: 800 },
      hasTouch: false,
    });
    const phoneCtx = await browser.newContext({
      viewport: { width: 390, height: 844 },
      hasTouch: true,
      isMobile: true,
      deviceScaleFactor: 2,
    });
    // A second desktop context that goes offline BEFORE the rest boundary to
    // also exercise the stale-cached /api/me offline boot path.
    const preOfflineCtx = await browser.newContext({
      viewport: { width: 1280, height: 800 },
      hasTouch: false,
    });

    const desktopPage = await desktopCtx.newPage();
    const phonePage = await phoneCtx.newPage();
    const preOfflinePage = await preOfflineCtx.newPage();

    // The overnight summary card is gone from the sidebar, so no page may ever
    // ask the server for a digest.
    const digestRequests = [];
    for (const page of [desktopPage, phonePage, preOfflinePage]) {
      page.on("request", (request) => {
        if (request.url().includes("/api/rest/digest")) digestRequests.push(request.url());
      });
    }

    const desktopCdp = await desktopCtx.newCDPSession(desktopPage);
    const phoneCdp = await phoneCtx.newCDPSession(phonePage);
    const preOfflineCdp = await preOfflineCtx.newCDPSession(preOfflinePage);

    // ------------------------------------------------------------------
    // Step 2: Pre-window urgent banner, SW transcript cache, live turn
    // ------------------------------------------------------------------
    log("Step 2: Logging in desktop, phone, and pre-offline contexts...");
    await Promise.all([loginPage(desktopPage), loginPage(phonePage), loginPage(preOfflinePage)]);

    const phoneCoarse = await phonePage.evaluate(() => window.matchMedia("(pointer: coarse)").matches);
    check(phoneCoarse === true, "phone context must match (pointer: coarse)");

    // Select the session on desktop & send WARMUP so transcript is populated and cached.
    await desktopPage.waitForSelector("#sessions .session", { timeout: 20000 });
    await desktopPage.click("#sessions .session");
    await desktopPage.waitForSelector("#msg", { timeout: 15000 });
    // Give Pi a moment to finish initial TUI setup before sending first prompt.
    await sleep(2500);
    await desktopPage.fill("#msg", "WARMUP: confirm ready");
    await desktopPage.click("#sendBtn");

    await waitFor(
      () => desktopPage.evaluate((canary) => {
        const el = document.querySelector("#chatInner");
        return Boolean(el && el.innerText.includes(canary));
      }, CANARY_WARMUP),
      "warmup assistant reply in desktop transcript",
      45000,
      500,
    );
    log("Warmup transcript reply rendered on desktop");

    // Open the session on phone and pre-offline contexts too so their SW caches the transcript.
    await preOfflinePage.waitForSelector("#sessions .session", { timeout: 15000 });
    await preOfflinePage.click("#sessions .session");
    await waitFor(
      () => preOfflinePage.evaluate((canary) => {
        const el = document.querySelector("#chatInner");
        return Boolean(el && el.innerText.includes(canary));
      }, CANARY_WARMUP),
      "warmup transcript on preOfflinePage",
      20000,
      400,
    );

    await phonePage.click("#toggleSidebarBtn");
    await phonePage.waitForSelector("#sessions .session", { timeout: 15000 });
    await phonePage.click("#sessions .session");
    await waitFor(
      () => phonePage.evaluate((canary) => {
        const el = document.querySelector("#chatInner");
        return Boolean(el && el.innerText.includes(canary));
      }, CANARY_WARMUP),
      "warmup transcript on phonePage",
      20000,
      400,
    );

    // Verify SW codoxear-api-v1 cached /api/me, /api/sessions, and session messages.
    const cachedKeys = await desktopPage.evaluate(async () => {
      const cache = await caches.open("codoxear-api-v1");
      return (await cache.keys()).map((r) => new URL(r.url).pathname);
    });
    log(`SW cached API paths before window: ${JSON.stringify(cachedKeys)}`);
    check(cachedKeys.some((p) => p === "/api/me"), "SW must cache /api/me before window", cachedKeys);
    check(cachedKeys.some((p) => p.startsWith("/api/sessions")), "SW must cache /api/sessions before window", cachedKeys);
    check(cachedKeys.some((p) => p.includes("/messages")), "SW must cache session transcript before window", cachedKeys);

    // Assert urgent wind-down banner on both desktop and phone.
    for (const [name, page] of [["desktop", desktopPage], ["phone", phonePage]]) {
      const banner = await waitFor(() => page.evaluate(() => {
        const el = document.querySelector(".restBanner");
        const topbar = document.querySelector(".topbar");
        if (!el || el.hidden || !topbar) return null;
        const r = el.getBoundingClientRect();
        const tr = topbar.getBoundingClientRect();
        return { kind: el.dataset.kind, text: el.textContent.trim(), width: r.width, height: r.height, top: r.top, topbarTop: tr.top, topbarBottom: tr.bottom };
      }), `urgent banner on ${name}`, 15000);
      check(banner.kind === "urgent", `expected urgent banner on ${name}`, banner);
      check(/Rest in \d+ min — send your last instruction/.test(banner.text), `unexpected urgent banner text on ${name}`, banner);
      check(banner.top >= banner.topbarBottom - 1, `restBanner must sit below .topbar on ${name}`, banner);
      await checkLayout(page, `urgent-banner-${name}`);
    }

    await saveShot(desktopPage, "01-urgent-banner-desktop.png");
    await saveShot(phonePage, "01-urgent-banner-phone.png");

    // Put preOfflineCtx offline BEFORE the boundary while its SW cache is full.
    await setContextOffline(preOfflineCtx, [preOfflineCdp], true);

    // Wait until ~12s before start_ts, then start an agent turn that crosses the boundary.
    const waitToSendMs = Math.max(0, (winInfo.start_ts - 12) * 1000 - Date.now());
    if (waitToSendMs > 0) {
      log(`Waiting ${(waitToSendMs / 1000).toFixed(1)}s before sending cross-boundary turn...`);
      await sleep(waitToSendMs);
    }
    const nowBeforeCross = Date.now() / 1000;
    check(nowBeforeCross < winInfo.start_ts, "already past rest window start before sending cross-boundary turn", {
      now: nowBeforeCross,
      start_ts: winInfo.start_ts,
    });
    await desktopPage.fill("#msg", "CROSS_BOUNDARY: keep working past rest start");
    await desktopPage.click("#sendBtn");

    // Confirm local provider received the cross-boundary request before or right at start.
    await waitFor(() => {
      const txt = dockerExec("cat /home/tester/local_provider.log 2>/dev/null || true");
      return txt.includes('"cross_started"') ? txt : null;
    }, "provider cross_started event", 20000, 300);

    report.steps.step2_pre_window = {
      pass: true,
      cached_api_paths: cachedKeys,
      cross_turn_sent_at: Number(nowBeforeCross.toFixed(2)),
    };
    log("Step 2 OK: urgent banner verified, SW cached transcript, cross-boundary turn running");

    // ------------------------------------------------------------------
    // Step 3: At boundary without reload -> rest screen, 423, empty digest, agent alive
    // ------------------------------------------------------------------
    const waitBoundaryMs = Math.max(0, winInfo.start_ts * 1000 - Date.now());
    if (waitBoundaryMs > 0) {
      log(`Waiting ${(waitBoundaryMs / 1000).toFixed(1)}s for rest boundary (${winInfo.window})...`);
      await sleep(waitBoundaryMs);
    }

    for (const [name, page] of [["desktop", desktopPage], ["phone", phonePage]]) {
      const restUi = await waitFor(() => page.evaluate(() => {
        const screen = document.querySelector(".restScreen");
        if (!screen) return null;
        const h1 = screen.querySelector("h1")?.textContent?.trim() || "";
        const p = screen.querySelector("p")?.textContent?.trim() || "";
        const btn = screen.querySelector(".restControls button")?.textContent?.trim() || "";
        return { h1, p, btn };
      }), `automatic rest screen on ${name} without reload`, 20000, 300);
      check(/^Resting until \d{2}:\d{2}$/.test(restUi.h1), `unexpected rest heading on ${name}`, restUi);
      check(restUi.p.includes("agents keep running"), `unexpected rest description on ${name}`, restUi);
      check(restUi.btn === "Emergency unlock", `expected Emergency unlock button on ${name}`, restUi);
      await checkNoLeaks(page, `step3-rest-${name}`);
      await checkLayout(page, `step3-rest-${name}`);
    }

    await saveShot(desktopPage, "02-rest-screen-desktop.png");
    await saveShot(phonePage, "02-rest-screen-phone.png");

    // Authenticated API gate -> 423 {error: "rest"}.
    const gatedSessions = await httpReq("GET", "/api/sessions", { cookie: authCookie });
    check(
      gatedSessions.status === 423 && gatedSessions.json?.error === "rest" && gatedSessions.json?.rest?.phase === "closed",
      "GET /api/sessions must return 423 {error:'rest'} during rest",
      gatedSessions,
    );

    // /api/rest/digest must return empty sessions/ledger while closed.
    const closedDigest = await httpReq("GET", "/api/rest/digest", { cookie: authCookie });
    check(
      closedDigest.status === 200 &&
        closedDigest.json?.show === false &&
        Array.isArray(closedDigest.json?.sessions) &&
        closedDigest.json.sessions.length === 0 &&
        Array.isArray(closedDigest.json?.ledger) &&
        closedDigest.json.ledger.length === 0,
      "GET /api/rest/digest must return empty sessions/ledger while closed",
      closedDigest,
    );

    // Verify broker and Pi processes are still alive and log progresses past start_ts.
    const pidCheck = dockerExec(`kill -0 ${brokerPid} && kill -0 ${piPid} && echo ALIVE`).trim();
    check(pidCheck === "ALIVE", "broker/Pi process died during rest window", { brokerPid, piPid, pidCheck });

    const overnightLogInfo = await waitFor(() => {
      const out = dockerExec(
        `python3 -c 'import glob, os, json
files = glob.glob("/home/tester/.pi/agent/sessions/**/*.jsonl", recursive=True)
for f in files:
    txt = open(f, encoding="utf-8", errors="replace").read()
    if "${CANARY_OVERNIGHT}" in txt:
        st = os.stat(f)
        print(json.dumps({"file": f, "size": st.st_size, "mtime": st.st_mtime}))
        break'`,
      ).trim();
      return out ? JSON.parse(out) : null;
    }, "Pi session log progressing with overnight turn completion", 30000, 500);
    check(
      overnightLogInfo.mtime >= winInfo.start_ts,
      "Pi session log mtime must be >= window start_ts",
      { overnightLogInfo, start_ts: winInfo.start_ts },
    );

    report.steps.step3_boundary = {
      pass: true,
      sessions_status: gatedSessions.status,
      digest_closed: closedDigest.json,
      pids_alive: { brokerPid, piPid },
      overnight_log: overnightLogInfo,
    };
    log(`Step 3 OK: auto-locked without reload, 423 verified, digest empty, Pi log progressed (${overnightLogInfo.size} bytes)`);

    // ------------------------------------------------------------------
    // Step 4: Offline in the window (CDP offline + reload)
    // ------------------------------------------------------------------
    log("Step 4: Testing offline reload during rest window...");
    await setContextOffline(desktopCtx, [desktopCdp], true);
    await setContextOffline(phoneCtx, [phoneCdp], true);

    // Test BOTH:
    // (a) preOfflinePage (went offline BEFORE boundary with full SW API cache)
    // (b) desktopPage & phonePage (went offline AFTER online lock)
    await Promise.all([
      preOfflinePage.reload({ waitUntil: "domcontentloaded" }),
      desktopPage.reload({ waitUntil: "domcontentloaded" }),
      phonePage.reload({ waitUntil: "domcontentloaded" }),
    ]);

    for (const [name, page] of [
      ["preOffline-desktop", preOfflinePage],
      ["desktop", desktopPage],
      ["phone", phonePage],
    ]) {
      const offlineUi = await waitFor(() => page.evaluate(() => {
        const screen = document.querySelector(".restScreen");
        const offlineNote = screen?.querySelector(".restOffline")?.textContent?.trim() || "";
        const unlockBtn = screen?.querySelector(".restControls button");
        const bodySnippet = (document.body?.innerText || "").slice(0, 200);
        if (!screen || !offlineNote) return null;
        return {
          h1: screen.querySelector("h1")?.textContent?.trim() || "",
          offlineNote,
          hasUnlockBtn: Boolean(unlockBtn),
          bodySnippet,
        };
      }), `offline rest screen on ${name}`, 15000, 300);
      check(offlineUi.offlineNote === "Reconnect to unlock.", `unexpected offline text on ${name}`, offlineUi);
      check(!offlineUi.hasUnlockBtn, `offline rest screen must not render unlock button on ${name}`, offlineUi);
      await checkNoLeaks(page, `step4-offline-${name}`);
      await checkLayout(page, `step4-offline-${name}`);

      // Verify API cache has no leaked transcript/session entries.
      const remainingApiKeys = await page.evaluate(async () => {
        const names = await caches.keys();
        if (!names.includes("codoxear-api-v1")) return [];
        const c = await caches.open("codoxear-api-v1");
        return (await c.keys()).map((r) => new URL(r.url).pathname);
      });
      check(
        !remainingApiKeys.some((p) => p.startsWith("/api/sessions")),
        `codoxear-api-v1 still holds session/transcript entries on ${name}`,
        remainingApiKeys,
      );
    }

    await saveShot(desktopPage, "07-offline-rest-desktop.png");
    await saveShot(phonePage, "07-offline-rest-phone.png");

    report.steps.step4_offline = { pass: true };
    log("Step 4 OK: offline rest screen rendered on all contexts, zero cache/DOM leaks");
    await preOfflineCtx.close();

    // ------------------------------------------------------------------
    // Step 5: Back online -> countdown -> short reason rejected -> unlock -> rearm -> durable reload
    // ------------------------------------------------------------------
    log("Step 5: Going back online and verifying emergency unlock flow...");
    await setContextOffline(desktopCtx, [desktopCdp], false);
    await setContextOffline(phoneCtx, [phoneCdp], false);

    // Offline rest screen should recover automatically on its 5s recheck without reload.
    for (const [name, page] of [["desktop", desktopPage], ["phone", phonePage]]) {
      await waitFor(() => page.evaluate(() => {
        const btn = document.querySelector(".restScreen .restControls button");
        return btn && btn.textContent.trim() === "Emergency unlock" && !btn.disabled;
      }), `online rest screen recovery on ${name}`, 20000, 300);
    }

    // Request emergency unlock on desktop.
    await desktopPage.click(".restScreen .restControls button");
    const countdownText = await waitFor(() => desktopPage.evaluate(() => {
      const btn = document.querySelector(".restScreen .restControls button");
      if (!btn || !btn.disabled) return null;
      const t = btn.textContent.trim();
      return /^Unlock available in \d+:\d{2}$/.test(t) ? t : null;
    }), "disabled countdown button on desktop", 10000, 200);
    log(`Countdown active on desktop: "${countdownText}"`);

    // On phone, click Emergency unlock (idempotent server endpoint!) so phone displays the same countdown.
    await phonePage.click(".restScreen .restControls button");
    await waitFor(() => phonePage.evaluate(() => {
      const btn = document.querySelector(".restScreen .restControls button");
      return Boolean(btn && btn.disabled && /^Unlock available in \d+:\d{2}$/.test(btn.textContent.trim()));
    }), "disabled countdown button on phone", 10000, 200);

    await checkLayout(desktopPage, "step5-countdown-desktop");
    await checkLayout(phonePage, "step5-countdown-phone");
    await saveShot(desktopPage, "03-countdown-desktop.png");
    await saveShot(phonePage, "03-countdown-phone.png");

    // Wait for the 10-second delay to elapse and reason input to appear.
    for (const [name, page] of [["desktop", desktopPage], ["phone", phonePage]]) {
      await waitFor(() => page.evaluate(() => {
        const input = document.querySelector(".restScreen input.restReason");
        const btn = document.querySelector(".restScreen .restControls button.primary");
        return Boolean(input && btn);
      }), `reason input on ${name}`, 20000, 250);
    }

    // Short reason must be rejected both client-side and server-side.
    await desktopPage.fill("input.restReason", "ab");
    const shortDisabled = await desktopPage.evaluate(() => document.querySelector(".restControls button.primary").disabled);
    check(shortDisabled === true, "Unlock button must remain disabled for short (<3 char) reason");

    const shortApiRes = await httpReq("POST", "/api/rest/unlock", {
      cookie: authCookie,
      body: { reason: "ab" },
    });
    check(
      shortApiRes.status === 409 && shortApiRes.json?.error === "reason_required",
      "POST /api/rest/unlock must reject short reason with 409 reason_required",
      shortApiRes,
    );

    // Enter valid reason on both desktop and phone for screenshots.
    await desktopPage.fill("input.restReason", UNLOCK_REASON);
    await phonePage.fill("input.restReason", UNLOCK_REASON);
    const validEnabled = await desktopPage.evaluate(() => !document.querySelector(".restControls button.primary").disabled);
    check(validEnabled === true, "Unlock button must enable for valid reason");

    await checkLayout(desktopPage, "step5-reason-desktop");
    await checkLayout(phonePage, "step5-reason-phone");
    const phoneReasonStyle = await phonePage.evaluate(() => {
      const input = document.querySelector("input.restReason");
      const err = document.querySelector(".restError");
      return {
        fontSize: parseFloat(getComputedStyle(input).fontSize),
        emptyErrDisplay: getComputedStyle(err).display,
      };
    });
    check(phoneReasonStyle.fontSize >= 16, "phone restReason input must be >= 16px to prevent iOS auto-zoom", phoneReasonStyle);
    check(phoneReasonStyle.emptyErrDisplay === "none", "empty .restError must be hidden", phoneReasonStyle);
    await saveShot(desktopPage, "04-reason-entry-desktop.png");
    await saveShot(phonePage, "04-reason-entry-phone.png");

    // Click Unlock on desktop -> app renders with unlocked banner.
    await desktopPage.click(".restControls button.primary");
    const desktopUnlocked = await waitFor(() => desktopPage.evaluate(() => {
      const app = document.querySelector(".app .topbar");
      const banner = document.querySelector(".restBanner");
      if (!app || !banner || banner.hidden) return null;
      return {
        kind: banner.dataset.kind,
        text: banner.querySelector("span")?.textContent?.trim() || "",
        btn: banner.querySelector("button")?.textContent?.trim() || "",
      };
    }), "unlocked app + banner on desktop", 20000, 300);
    check(desktopUnlocked.kind === "unlocked", "expected unlocked banner kind", desktopUnlocked);
    check(desktopUnlocked.text.includes(UNLOCK_REASON), "unlocked banner must include reason", desktopUnlocked);
    check(desktopUnlocked.btn === "Back to rest", "unlocked banner must include Back to rest button", desktopUnlocked);

    // Reload phone so it enters the unlocked app as well and shows the unlocked banner.
    await phonePage.reload({ waitUntil: "domcontentloaded" });
    await waitFor(() => phonePage.evaluate(() => {
      const banner = document.querySelector(".restBanner");
      return Boolean(document.querySelector(".app .topbar") && banner && !banner.hidden && banner.dataset.kind === "unlocked");
    }), "unlocked app + banner on phone", 20000, 300);

    await checkLayout(desktopPage, "step5-unlocked-desktop");
    await checkLayout(phonePage, "step5-unlocked-phone");
    const phoneRearmGeom = await phonePage.evaluate(() => {
      const banner = document.querySelector(".restBanner");
      const btn = banner?.querySelector("button");
      const topbar = document.querySelector(".topbar");
      const br = banner.getBoundingClientRect();
      const btr = btn.getBoundingClientRect();
      const tr = topbar.getBoundingClientRect();
      return { bannerTop: br.top, topbarBottom: tr.bottom, btnHeight: btr.height, btnWidth: btr.width };
    });
    check(phoneRearmGeom.bannerTop >= phoneRearmGeom.topbarBottom - 1, "unlocked banner must sit below .topbar on phone", phoneRearmGeom);
    check(phoneRearmGeom.btnHeight >= 44 && phoneRearmGeom.btnHeight <= 60, "Back to rest button should stay single-line >=44px on phone", phoneRearmGeom);
    await saveShot(desktopPage, "05-unlocked-banner-desktop.png");
    await saveShot(phonePage, "05-unlocked-banner-phone.png");

    // One tap on "Back to rest" -> returns to rest screen immediately, no confirmation modal.
    await desktopPage.click(".restBanner button");
    await waitFor(() => desktopPage.evaluate(() => Boolean(document.querySelector(".restScreen"))), "return to rest screen on desktop", 15000, 200);
    const modalCount = await desktopPage.evaluate(() => document.querySelectorAll(".confirmModal:not([hidden])").length);
    check(modalCount === 0, "Back to rest must not open a confirmation modal");

    // Reload desktop online -> closed state must be durable!
    await desktopPage.reload({ waitUntil: "domcontentloaded" });
    await waitFor(() => desktopPage.evaluate(() => {
      const s = document.querySelector(".restScreen");
      const btn = s?.querySelector(".restControls button");
      return Boolean(s && btn && btn.textContent.trim() === "Emergency unlock");
    }), "durable rest screen after reload", 20000, 300);

    // Bring phone back to rest screen too (it should lock on next 423 or reload).
    await phonePage.reload({ waitUntil: "domcontentloaded" });
    await waitFor(() => phonePage.evaluate(() => Boolean(document.querySelector(".restScreen"))), "rest screen on phone after rearm", 20000, 300);

    report.steps.step5_unlock_rearm = {
      pass: true,
      countdown_seen: countdownText,
      short_reason_409: shortApiRes.json?.error,
      unlocked_banner: desktopUnlocked,
    };
    log("Step 5 OK: countdown, short-reason rejection, unlock banner, one-tap rearm, reload durability all verified");

    // ------------------------------------------------------------------
    // Step 6: After window ends -> auto-reopen, card-free sidebar, session still live
    // ------------------------------------------------------------------
    const waitEndMs = Math.max(0, winInfo.end_ts * 1000 - Date.now());
    if (waitEndMs > 0) {
      log(`Waiting ${(waitEndMs / 1000).toFixed(1)}s for rest window to end (end_ts=${winInfo.end_ts})...`);
      await sleep(waitEndMs);
    }

    // Without reloading, both desktop and phone must reopen the app by themselves!
    for (const [name, page] of [["desktop", desktopPage], ["phone", phonePage]]) {
      await waitFor(() => page.evaluate(() => Boolean(document.querySelector(".app .topbar") && !document.querySelector(".restScreen"))), `automatic reopen after window end on ${name}`, 25000, 300);
    }
    log("Both desktop and phone reopened the app automatically after window end");

    // The sidebar after reopen is the session list and nothing else. The
    // "Overnight: …" summary card that used to sit above #sessions is gone; the
    // lead host stays in the DOM (it carries the disabled-instance setup notice)
    // but must stay hidden and empty on a configured instance, and no page may
    // request a digest.
    const leadState = await desktopPage.evaluate(() => {
      const sessions = document.getElementById("sessions");
      const lead = document.querySelector(".restNoticeLead");
      return {
        leadHidden: lead ? lead.hidden : null,
        leadChildren: lead ? lead.children.length : null,
        leadBeforeSessions: Boolean(lead && sessions && lead.parentNode === sessions.parentNode && lead.nextElementSibling === sessions),
        cards: document.querySelectorAll(".restNotice, .restOffNotice").length,
        digestCards: document.querySelectorAll(".restDigest, .restDigestLead, .restDigestToggle").length,
        sessionRows: sessions ? sessions.querySelectorAll(".session").length : 0,
      };
    });
    check(leadState.digestCards === 0, "no overnight card may exist after reopen", leadState);
    check(leadState.cards === 0, "no card may sit above the session list after reopen", leadState);
    check(leadState.leadHidden !== false, "the sidebar lead host must stay hidden on a configured instance", leadState);
    check(leadState.leadChildren === 0, "the sidebar lead host must hold no card", leadState);
    check(leadState.leadBeforeSessions, "the hidden lead host must still sit immediately before #sessions", leadState);
    check(leadState.sessionRows > 0, "the session list must render after reopen", leadState);
    await desktopPage.waitForSelector("#sessions .session", { timeout: 20000 });
    await checkLayout(desktopPage, "step6-sidebar-desktop");
    await saveShot(desktopPage, "06-reopened-sidebar-desktop.png");

    // The reopened app is still live: the overnight session still selects and renders.
    await desktopPage.click("#sessions .session");
    await waitFor(
      () => desktopPage.evaluate((canary) => {
        const el = document.querySelector("#chatInner");
        const active = document.querySelector("#sessions .session.active");
        return Boolean(el && el.innerText.includes(canary) && active);
      }, CANARY_OVERNIGHT),
      "selecting the overnight session after reopen",
      20000,
      300,
    );
    log("Selecting the sidebar row after reopen rendered the overnight reply");

    // Phone: open the drawer and verify the same card-free list in the viewport
    // the phone actually uses (a closed drawer keeps the DOM, so the screenshot
    // has to show the surface, not just its nodes).
    if (!await phonePage.evaluate(() => document.body.classList.contains("sidebar-open"))) {
      await phonePage.click("#toggleSidebarBtn");
    }
    await waitFor(
      () => phonePage.evaluate(() => {
        const lead = document.querySelector(".restNoticeLead");
        const drawer = document.querySelector(".sidebar");
        return Boolean(lead && drawer && Math.abs(drawer.getBoundingClientRect().left) < 1
          && document.querySelectorAll("#sessions .session").length > 0);
      }),
      "phone sidebar after reopen",
      15000,
      300,
    );
    const phoneLeadState = await phonePage.evaluate(() => {
      const lead = document.querySelector(".restNoticeLead");
      return {
        leadHidden: lead ? lead.hidden : null,
        leadChildren: lead ? lead.children.length : null,
        cards: document.querySelectorAll(".restNotice, .restOffNotice").length,
        digestCards: document.querySelectorAll(".restDigestLead, .restDigestToggle").length,
      };
    });
    check(phoneLeadState.digestCards === 0, "no overnight card in the phone sidebar", phoneLeadState);
    check(phoneLeadState.cards === 0 && phoneLeadState.leadChildren === 0, "phone sidebar lead host must hold no card", phoneLeadState);
    await checkLayout(phonePage, "step6-sidebar-phone");
    await saveShot(phonePage, "06-reopened-sidebar-phone.png");

    // A reload cannot resurrect it either.
    await desktopPage.reload({ waitUntil: "domcontentloaded" });
    await desktopPage.waitForSelector(".app .topbar", { timeout: 20000 });
    await sleep(1500);
    const afterReload = await desktopPage.evaluate(() => {
      const lead = document.querySelector(".restNoticeLead");
      return {
        leadHidden: lead ? lead.hidden : null,
        leadChildren: lead ? lead.children.length : null,
        cards: document.querySelectorAll(".restNotice, .restOffNotice").length,
        digestCards: document.querySelectorAll(".restDigestLead, .restDigestToggle").length,
      };
    });
    check(afterReload.digestCards === 0, "no overnight card after reload", afterReload);
    check(afterReload.cards === 0 && afterReload.leadChildren === 0, "no sidebar card after reload", afterReload);
    check(digestRequests.length === 0, "the client must never request /api/rest/digest", digestRequests);

    report.steps.step6_post_window = {
      pass: true,
      sidebar_lead: leadState,
      phone_sidebar_lead: phoneLeadState,
      sidebar_after_reload: afterReload,
      digest_requests: digestRequests,
    };
    log("Step 6 OK: auto-reopen, card-free sidebar, overnight session still selectable, no digest request");

    await desktopCtx.close();
    await phoneCtx.close();
  } finally {
    await browser.close();
  }

  writeReport();
  log(`PASS: Rest mode E2E verified on commit ${COMMIT}. Screenshots in ${SCREENSHOTS}`);
}

main().catch((err) => {
  report.error = err.stack || err.message || String(err);
  writeReport();
  console.error("E2E FAILURE:", err.stack || err.message || err);
  process.exit(1);
});
