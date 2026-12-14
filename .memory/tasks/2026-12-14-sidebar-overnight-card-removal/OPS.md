# OPS — sidebar overnight card removal (append-only)

## 2026-12-14 ~15:50 CST — identification

- `grep -rn -i overnight` over the repo: the only client surface labelled
  "Overnight" is `digestSummary()` in `codoxear/static/app_rest.js`
  (`Overnight: N sessions active · M waiting on you · K unlocks`), rendered into
  a lead host inserted immediately before `#sessions` (`mount()`).
- Deployment check (read-only, no live-server request):
  `grep -n REST /home/yiwen/codoxear/.env` → `CODOXEAR_REST_WINDOW=00:00-07:00`
  → `/api/rest` reports `enabled: true`, so the *disabled-instance setup notice*
  (`state.enabled === false`) can never be the card the user sees.
- `~/.local/share/codoxear/rest_mode.json` → `dismissed: [1797004800,
  1797091200, 1797177600]` = 2026-12-12/13/14 window starts (verified with
  `python3 datetime.fromtimestamp`), i.e. the user dismissed this card on three
  consecutive mornings. Identification closed: the digest card is the target.

## 2026-12-14 ~16:05 CST — source change

Files: `codoxear/static/app_rest.js` (digest fetch/render/dismiss/summary,
`selectSession` dep removed; `renderDigest` → `renderNotice`),
`codoxear/static/app.js` (dep no longer passed),
`codoxear/static/app.css` (`.restDigest*` rules dropped; `.restNoticeLead`,
`.restNotice`, `.restNoticeHead`, `.restNoticeDismiss` added),
`tests/test_rest_client.py`, `scripts/docker_rest_discovery_verify.cjs`,
`scripts/docker_rest_mode_verify.{cjs,sh}`, `AGENTS.md`, `README.md`.
Server (`codoxear/rest_mode.py`, routes, ledger) untouched by decision.

## 2026-12-14 ~16:20 CST — unit + first Docker pass

- `python3 -m pytest tests/test_rest_client.py tests/test_rest_mode.py
  tests/test_rest_routes.py -q` → **85 passed** (29.4 s).
- `scripts/docker_rest_discovery_verify.sh` (commit 15a721f9 + rebuilt bundle in
  its build context, ports 19685/19686) → exit 0:
  - `PASS off-desktop: 6 themes, read-only Settings, notice + dismiss/reload`
  - `PASS off-phone: 6 themes, …`
  - `PASS default-desktop: 6 themes, read-only Settings, no notice`
  - `PASS default-phone: 6 themes, …`
  - `PASS rest discovery: 24 theme/viewport/state combinations; 2 real Docker
    server configurations`
  - Artifacts: `/tmp/codoxear-rest-discovery-results.VwCe1J`,
    log `/tmp/rest-discovery.log`.
  This run also asserted the new behavior: a configured instance's
  `.restNoticeLead` is `hidden` with 0 children, and no page requested
  `/api/rest/digest` (page-level `request` listener, `assert.deepEqual([])`).

Prediction recorded before the E2E: the mode verifier's step-6 assertions flip
from "digest card + expand + select + dismiss" to "no card, no digest request,
session still selectable"; nothing else in the seven steps should change.

## 2026-12-14 ~16:25 CST — commit

- `85606426 Remove the overnight digest card above the sidebar session list`
  (includes the rebuilt `codoxear/static/dist/app.bundle.js`; pushed to
  `origin/main`).
- First mode-verifier attempt was killed: it archives the *commit*, so it must
  run after the commit lands (it would otherwise verify the pre-change tree).
  Its container `codoxear-rest-verify-15a721f9a870-19683-*` was removed by name.

## 2026-12-14 16:06 CST — full rest-mode E2E (commit 85606426)

`scripts/docker_rest_mode_verify.sh 85606426` → **PASS**, exit 0 (320 s):
```
Step 1 OK: phase=wind_down, window=08:03-08:06
Step 2 OK: urgent banner verified, SW cached transcript, cross-boundary turn running
Step 3 OK: auto-locked without reload, 423 verified, digest empty, Pi log progressed (2246 bytes)
Step 4 OK: offline rest screen rendered on all contexts, zero cache/DOM leaks
Step 5 OK: countdown, short-reason rejection, unlock banner, one-tap rearm, reload durability all verified
Step 6 OK: auto-reopen, card-free sidebar, overnight session still selectable, no digest request
```
Step 6 detail (the new assertions): `.restNoticeLead` hidden with 0 children, no
`.restNotice`/`.restOffNotice`/`.restDigest*` node anywhere, the hidden host still
sits immediately before `#sessions`, session rows render, selecting a row renders
the overnight reply, and **no page requested `/api/rest/digest`** (per-page
`request` listener over desktop + phone + pre-offline contexts).
Screenshots: `/tmp/rest-e2e/06-reopened-sidebar-desktop.png` (session list starts
immediately at the `NOW` group — no card), `…-phone.png`.

Observed defect in the verifier itself: the phone check clicked
`#toggleSidebarBtn` unconditionally, and the drawer was already open after
reopen, so the click closed it — DOM assertions held but the screenshot showed a
clipped sidebar. Patched to the discovery verifier's pattern (click only when
`body.sidebar-open` is absent, then wait for the settled transform, and require
the drawer on-screen in the wait). Commit `d1b9cf21`, re-running the E2E.

## 2026-12-14 16:16 CST — E2E re-run with the drawer fix (commit d1b9cf21)

`scripts/docker_rest_mode_verify.sh d1b9cf21` → **PASS**, exit 0 (310 s), steps
1–6 OK. Phone step 6 now opens the drawer only when `body.sidebar-open` is
absent and waits for the settled transform, so
`/tmp/rest-e2e/06-reopened-sidebar-phone.png` shows the real drawer: `NOW`
group + the session card at the top, no card above it. Desktop screenshot
likewise. No `/api/rest/digest` request from any of the three contexts.

## 2026-12-14 16:20 CST — deploy

- First attempt ran in the foreground and was cut off by the 100 s tool bound
  after the worktree update and bundle rebuild but before the service restart.
  Checked immediately: `systemctl --user is-active codoxear-server.service` →
  `active`, `/` → `200`, deploy worktree at `d1b9cf21`. No half-installed state
  left behind.
- Re-ran detached in tmux (`/tmp/deploy.log`) → `EXIT:0`,
  `deployed d1b9cf210fda682abaedc3eec0353a6c4e484b23`,
  health boundary satisfied (session list rendered; attempt 1 showed the
  expected empty list right after restart, attempt 2 passed).
- Deploy snapshot check: `codoxear/static/dist/app.bundle.js` in
  `~/.local/share/codoxear/deploy` has 1 `restNoticeLead` and 0 `restDigest`
  occurrences; worktree clean; service active.
- Auto-update (`update_settings.json {"auto_update": true}` +
  `CODOXEAR_UPDATE_COMMAND=…/scripts/deploy.sh origin/main`) would have applied
  the same commit on the next page load; the manual deploy makes it immediate.
