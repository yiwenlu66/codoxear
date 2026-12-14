#!/usr/bin/env node
// Browser assertions for docker_rest_discovery_verify.sh. All changes to themes
// and visibility go through real controls; no application state is mocked.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require(process.env.CODOXEAR_VERIFY_PLAYWRIGHT);
const artifacts = process.env.CODOXEAR_VERIFY_ARTIFACTS;
const password = process.env.CODOXEAR_VERIFY_PASSWORD;
const copy = "Rest mode is off. Set CODOXEAR_REST_WINDOW=default in .env and restart to lock this app overnight while your agents keep running.";
const report = { commit: process.env.CODOXEAR_VERIFY_COMMIT, cases: [], screenshots: [] };
let browser;
let activePage;
function writeReport() { fs.writeFileSync(path.join(artifacts, "report.json"), JSON.stringify(report, null, 2) + "\n"); }
async function shot(page, name) {
  const file = path.join(artifacts, name + ".png");
  await page.screenshot({ path: file }); report.screenshots.push(file);
}
async function sidebar(page, phone) {
  if (!phone) return;
  if (!await page.evaluate(() => document.body.classList.contains("sidebar-open"))) await page.click("#toggleSidebarBtn");
  // A click commits intent before the drawer's 140ms transform has settled.
  // Measure the surface only after it has actually reached the viewport.
  await page.waitForFunction(() => Math.abs(document.querySelector(".sidebar").getBoundingClientRect().left) < 0.1);
}
async function layout(page, selector) {
  return page.locator(selector).evaluate(el => {
    const r = el.getBoundingClientRect();
    return { width: r.width, left: r.left, right: r.right, top: r.top, bottom: r.bottom, scrollWidth: el.scrollWidth, clientWidth: el.clientWidth,
      viewport: innerWidth, viewportHeight: innerHeight, pageWidth: document.documentElement.scrollWidth, color: getComputedStyle(el).color, background: getComputedStyle(el).backgroundColor };
  });
}
function fits(g, label) {
  assert.ok(g.left >= -1 && g.right <= g.viewport + 1 && g.top >= -1 && g.bottom <= g.viewportHeight + 1 && g.scrollWidth <= g.clientWidth + 1 && g.pageWidth <= g.viewport + 1, `${label}: ${JSON.stringify(g)}`);
}
async function main() {
  browser = await chromium.launch({ headless: true });
  const digestRequests = [];
  for (const enabled of [false, true]) {
    const base = enabled ? process.env.CODOXEAR_VERIFY_DEFAULT_BASE : process.env.CODOXEAR_VERIFY_OFF_BASE;
    assert.ok(base && !/:8743(?:\/|$)/.test(base), "refusing missing/live base URL");
    for (const phone of [false, true]) {
      const label = `${enabled ? "default" : "off"}-${phone ? "phone" : "desktop"}`;
      const context = await browser.newContext({ viewport: phone ? { width: 390, height: 844 } : { width: 1280, height: 800 }, hasTouch: phone, isMobile: phone, deviceScaleFactor: phone ? 2 : 1 });
      const page = activePage = await context.newPage();
      const errors = []; page.on("pageerror", e => errors.push(e.message));
      page.on("request", r => { if (r.url().includes("/api/rest/digest")) digestRequests.push(r.url()); });
      await page.goto(base, { waitUntil: "domcontentloaded" });
      await page.fill("#pw", password); await page.click("#loginBtn");
      await page.waitForSelector(".app .topbar");
      const rest = await page.evaluate(async () => (await fetch("/api/rest", { cache: "no-store" })).json());
      assert.equal(rest.enabled, enabled);
      if (enabled) { assert.equal(rest.window, "00:00-07:00"); assert.equal(rest.phase, "open"); }
      assert.equal(await page.evaluate(() => matchMedia("(pointer: coarse)").matches), phone);
      await sidebar(page, phone);
      await page.waitForSelector(".restNoticeLead", { state: "attached" });
      if (!enabled) {
        await page.waitForSelector(".restOffNotice");
        assert.equal(await page.locator(".restOffNoticeText").textContent(), copy);
        assert.equal(await page.evaluate(() => {
          const lead = document.querySelector(".restNoticeLead"), sessions = document.getElementById("sessions");
          return lead.parentNode === sessions.parentNode && lead.nextElementSibling === sessions && !sessions.contains(lead) && !document.querySelector("dialog[open]");
        }), true, "notice is a non-modal session-list lead");
      } else {
        // A configured instance shows the session list and nothing above it.
        assert.equal(await page.locator(".restOffNotice").count(), 0);
        assert.deepEqual(await page.evaluate(() => {
          const lead = document.querySelector(".restNoticeLead");
          return { hidden: lead.hidden, children: lead.children.length };
        }), { hidden: true, children: 0 }, "configured instance has no sidebar card");
      }
      const entry = { label, rest, themes: [] }; report.cases.push(entry);
      for (const family of ["clay", "slate", "paper"]) {
        for (const mode of ["light", "dark"]) {
          await page.click("#settingsBtnSide");
          await page.locator(`button[data-theme-family="${family}"]`).click();
          await page.locator(`button[data-theme-mode="${mode}"]`).click();
          await page.waitForFunction(([family, mode]) => document.documentElement.dataset.theme === family && document.documentElement.dataset.mode === mode && document.querySelector("#codoxearThemeLink")?.sheet, [family, mode]);
          const section = page.locator("#restSettingsSection");
          await section.scrollIntoViewIfNeeded();
          await page.waitForFunction(() => !document.querySelector("#restSettingsSection .fieldHint").textContent.includes("Loading"));
          assert.equal(await section.locator("h3").textContent(), "Rest mode");
          assert.equal(await section.locator("input,button,select,textarea").count(), 0, "rest configuration is read-only");
          assert.equal(await section.locator(".fieldLabel").textContent(), enabled ? "Rest mode: 00:00-07:00" : "Not configured");
          const detail = await section.locator(".fieldHint").textContent();
          if (enabled) { assert.match(detail, /Warn 30 min before/); assert.match(detail, /Unlock delay 180 s/); }
          else assert.equal(detail, copy);
          const settingsGeometry = await layout(page, "#restSettingsSection"); fits(settingsGeometry, `${label}-${family}-${mode} Settings`);
          const bodyGeometry = await layout(page, "#settingsViewer .formBody"); fits(bodyGeometry, `${label}-${family}-${mode} dialog scroll body`);
          await shot(page, `${label}-${family}-${mode}-settings`);
          await page.click("#settingsCloseBtn");
          await sidebar(page, phone);
          let noticeGeometry = null;
          if (!enabled) {
            noticeGeometry = await layout(page, ".restOffNotice"); fits(noticeGeometry, `${label}-${family}-${mode} notice`);
            const dismiss = await page.getByRole("button", { name: "Dismiss rest mode notice", exact: true }).boundingBox();
            assert.ok(dismiss.width >= 44 && dismiss.height >= 44, "dismiss target is at least 44px");
            await shot(page, `${label}-${family}-${mode}-notice`);
          } else assert.equal(await page.locator(".restOffNotice").count(), 0);
          entry.themes.push({ family, mode, settingsGeometry, noticeGeometry });
        }
      }
      if (!enabled) {
        await page.getByRole("button", { name: "Dismiss rest mode notice", exact: true }).click();
        assert.equal(await page.locator(".restOffNotice").count(), 0);
        assert.equal(await page.evaluate(() => localStorage.getItem("codoxear.restNoticeDismissed.v1")), "1");
      }
      await page.reload({ waitUntil: "domcontentloaded" }); await page.waitForSelector(".app .topbar");
      await sidebar(page, phone);
      await page.waitForSelector(".restNoticeLead", { state: "attached" });
      assert.equal(await page.locator(".restOffNotice").count(), 0, "no notice after dismiss/reload or configured boot");
      assert.equal(await page.evaluate(() => {
        const lead = document.querySelector(".restNoticeLead");
        return lead.hidden === true && lead.children.length === 0;
      }), true, "no card above the session list after reload");
      assert.deepEqual(digestRequests, [], "the client never requests a rest digest");
      // The read-only documentation remains discoverable after dismissal.
      await page.click("#settingsBtnSide"); await page.locator("#restSettingsSection").scrollIntoViewIfNeeded();
      await page.waitForFunction(() => !document.querySelector("#restSettingsSection .fieldHint").textContent.includes("Loading"));
      assert.equal(await page.locator("#restSettingsSection .fieldLabel").textContent(), enabled ? "Rest mode: 00:00-07:00" : "Not configured");
      assert.deepEqual(errors, [], "no browser runtime errors");
      entry.dismissReload = true; entry.browserErrors = errors;
      console.log(`PASS ${label}: ${entry.themes.length} themes, read-only Settings, ${enabled ? "no notice" : "notice + dismiss/reload"}`);
      await context.close(); activePage = null;
    }
  }
  report.pass = true; writeReport(); await browser.close();
  console.log("PASS rest discovery: 24 theme/viewport/state combinations; 2 real Docker server configurations");
}
main().catch(async e => {
  report.error = e.stack || String(e);
  if (activePage) await shot(activePage, "failure").catch(() => {});
  writeReport(); console.error(e); if (browser) await browser.close(); process.exitCode = 1;
});
