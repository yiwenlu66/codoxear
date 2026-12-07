# OPS — prev-user-message crossing (append-only, timestamps UTC)

- 2026-12-07T03:10Z Repo state: HEAD `5d05e593`; deployed snapshot
  `~/.local/share/codoxear/deploy` at the same commit (only
  `dist/app.bundle.js` dirty, rebuilt by the deploy script). Live server active
  (systemd user unit), `/` → 200. So the code read here is the code the user ran.
- 2026-12-07T03:12Z Memory survey: prior records for this feature are
  `.memory/tasks/2026-08-15-nav-neighbor-unification`,
  `.memory/tasks/2026-10-16-user-nav-anchor-without-user-rows`,
  `.memory/tasks/2026-10-22-nav-assistant-top-and-search-bar`,
  `.memory/tasks/2026-11-23-transcript-window-pagination` (+ repo-root
  `TRANSCRIPT_WINDOW_PLAN.md`, commit `1faef946`, never implemented).
  `.memory/project/ISSUES_TRACKER.md` #52 records a known-open geometry defect in
  `loadedUserJumpTarget` for `next`, plus the auditor note that frontend VM tests
  stub that geometry.
- 2026-12-07T03:14Z Git history of `app_chat_navigation.js` (--follow) shows the
  design oscillation: `ceb48dd2` (add `forcePreserveViewport` after "jumps to
  top") → `f3c0319c` ("hops randomly" → replace the prepend loop with a direct
  `/messages/window` load) → `4a6fb031` (direct window load "breaking subsequent
  navigation (stuck at scrollTop=69)" → restore the loop with a 20-page bound) →
  `b5aec5e1` (unify on `/messages/neighbor`, one `materializeNeighbor` with three
  rules) → `18c2185d` (anchor on the rendered window boundary, not a user row) →
  `91ada31a`, `b70126c2` (next-button modes, enable state). Every one of these
  changes **resolution/fetching**; none changes who may write the scroll
  position.
- 2026-12-07T03:16Z Read `app_chat_navigation.js` (381 lines),
  `app_transcript_view.js` (281), `app_message_history.js` (506),
  `app_transcript.js` scroll/render/dom runtimes, `app_transcript_position.js`
  (274), `app_message_rows.js` jump/firstVisible helpers, `message_routes.py`
  `neighbor`/`window`/`tail`/`history` handlers, `app_ios_viewport.js` composer
  focus path, `app_session_lifecycle.js` openSession.
- 2026-12-07T03:20Z Measured (read-only, local log files, repo projection
  `codoxear.rollout_log._read_chat_tail_page_with_activity`):
  - `--home-yiwen-cosmos_ego--/2026-11-03T17-08-26-107Z_fad0235d….jsonl`,
    limit=80: 54 commentary / 22 final_response / 3 user / 1 system →
    **26 of 80 rows survive the default commentary filter**; in the last 24
    events (the tail window, `INIT_PAGE_LIMIT=24`): 11 commentary, 13 visible,
    **2 user rows**.
  - `--home-yiwen-dexgem_management--/2026-08-13T12-21-49-270Z_af93c4a4….jsonl`,
    limit=80: 9 commentary, 25 assistant, 14 user; tail-24 → 17 visible, 7 user.
  - Commentary rows are assistant-only (user rows never hidden).
- 2026-12-07T03:24Z Code-level census (grep, exact):
  - `renderedAtLiveTail` (the content fact) has **11 write sites** in 4 modules:
    `app_transcript.js:794,811,936,1074/1080,1121(reset)`,
    `app_transcript_view.js:161,180,217`,
    `app_transcript_position.js:166,213`,
    `app_transcript_render.js:146`.
  - Only three direct `#chat.scrollTop` assignments exist, all inside
    `createTranscriptScrollRuntime` (`setScrollTop:1108`, `scrollToBottom:1124`,
    `preserveScrollFrom:1160`) — the primitive is centralized; the **policy is
    not**. ~25 call sites of `setScrollTop`/`scrollToBottom`/
    `scheduleScrollToBottom`/`preserveScrollFrom`/`placeAtRow`, behind five
    different predicates: `snapshot().autoScroll` alone
    (`app_transcript.js:927,529,606,613,645`,
    `app_application_composition.js:1461` composer auto-grow),
    `shouldAutoScrollOrNearBottom()` (`app_ios_viewport.js:80,101,117`),
    `shouldStickToBottom()` (`app_transcript.js:762→775`), none
    (`app_transcript_view.js:162,218`), controller-owned
    (`app_transcript_position.js:160,167,214`).
  - Geometry→intent re-arming, six sites: `handleScroll`'s
    `else if (isNearBottom()) autoScroll = true` (`app_transcript.js:1193`);
    `handleComposerFocus`'s `if (wasNear) enableAutoScroll()`
    (`app_ios_viewport.js:113-116`); the iOS guard tick and
    `onViewportShift`'s `shouldAutoScrollOrNearBottom()` → bottom write
    (`app_ios_viewport.js:80,101`); `shouldStickToBottom()`'s `|| isNearBottom()`
    being the same predicate the ResizeObserver pin uses
    (`app_transcript.js:1014,1238-1241`).
- 2026-12-07T03:26Z Geometry readings from code (not browser-measured):
  - `app_transcript.js:850` `prependOlderEvents` calls the injected
    `firstVisibleMessageRow()` **with no argument**;
    `app_message_rows.js:425-430` compares `offsetTop+offsetHeight > undefined`
    (always false) → it returns the **last** row. `anchorOffset` is computed
    against that row, so the compensating `setScrollTop` is numerically
    `oldTop + prependedHeight` regardless of which row is chosen — but if the
    bottom trim (`trimRenderedRows({fromTop:false,…})`, `:851`) removes that
    last row, the `anchorRow.isConnected` guard fails and `:859` runs
    `setScrollTop(1)` → the reader is thrown to the top of the window.
  - `#chat` has `overflow:auto` with no `overflow-anchor: none`
    (`app.css:1326-1333`) → Chrome scroll anchoring is active on the same
    container, so an insert above the viewport is already compensated by the
    platform and the explicit `+height` write adds a second compensation.
  - `:root[data-commentary="hidden"] .msg-row[data-commentary-hidden="1"] {
    display: none }` (`app.css:1533`), default hidden → row counts are not a
    proxy for rendered height anywhere in the window sizing (24/60/30+30 rows).
  - `isNearBottom()` = `scrollHeight-(scrollTop+clientHeight) <= 80`, which is
    **true whenever the content is shorter than the viewport** and transiently
    true for the emptied container (`domRuntime.clear()` → `innerHTML=""`).
- 2026-12-07T03:29Z Dispatched executor `df9c08c1` — Docker + real Chromium
  attribution of the crossing press (instrumented `#chat.scrollTop` setter with
  stacks, per-press geometry, fetch log, plus a "content grows after the
  crossing" phase). Dispatched runner `7c358d26` — independent inventory of every
  scroll writer with its predicate and trigger.
- 2026-12-07T03:34Z Wrote this task dir. No source file touched.
- 2026-12-07T03:40Z VM probe on the real modules (`/tmp/clamp-probe/probe.mjs`,
  imports `app_transcript.mjs`, `app_message_rows.mjs`): a placement
  (`setScrollTop(900)` of a 2400 range) leaves `snapshot().autoScroll === true`
  and `shouldStickToBottom() === true`; one caller gated on `snapshot().autoScroll`
  writes 900 → 2400. The emptied-container clamp (`scrollHeight 0`, one scroll
  event) re-arms the intent even after `disableAutoScroll()`. So a placement
  never takes the viewport, and intent is re-armable from geometry alone.
- 2026-12-07T03:41Z CORRECTION: `firstVisibleMessageRow()` is not called
  argument-less in production — `app_transcript_render.js:228` injects a wrapper
  with `chat.scrollTop + 1`. The earlier note in this file read the view's own
  wrapper (`app_transcript_view.js:263`), which the render runtime does not use.
- 2026-12-07T03:41Z Host browser break diagnosed by the executor: every Chromium
  launch aborts with `FATAL:dbus/bus.cc:1245 D-Bus connection was disconnected`
  because of the **system** bus; `DBUS_SYSTEM_BUS_ADDRESS=unix:path=/tmp/ce-no-system-bus`
  makes every launch succeed (with or without `DBUS_SESSION_BUS_ADDRESS`, and
  under a fresh `dbus-run-session`). Affects every `scripts/docker_*_verify.sh`
  on this host.
- 2026-12-07T03:44Z Browser attribution (executor `df9c08c1`, commit `5d05e593`,
  Docker container `codoxear-navcross-5d05e593-19661`, real bundle rebuilt in the
  build context, probe injected into the build-context `index.html`, real Pi
  fixture with 161 projected events, 390x844, `chat.clientHeight` 688):
  - Press 2 reproduced the report. `scrollIntoView` placed `u10` at scrollTop 109
    (correct); 1.4 s later a `/api/sessions` poll ran
    `syncStagedAttachmentsFromSelectedSession → setStagedAttachments →
    resizeComposer → autoGrow → onAutoGrow → scheduleScrollToBottom → scrollToBottom`
    and wrote `scrollTop 109 → 813` (= `maxScrollTop`) with `scrollHeight`
    unchanged at 1501. Captured write stack in the report.
  - Press 5 (the crossing) behaved correctly: 3 `/messages/history` pages, `u09`
    at the top; each prepend's compensating write was a no-op
    (5009→5009, 9904→9904, 11233→11233) because Chrome's scroll anchoring had
    already compensated. So the prepend arithmetic and its `firstVisibleMessageRow`
    anchor are not the defect.
  - No `/messages/window` request and no `setScrollTop(1)` in the whole capture
    (detached fallback unused); no `/messages/tail`, no identity change (poll
    re-render unused).
  - Scenario B: appending a `final_response` record and then a `toolUse` record
    (typing row inserted) did **not** move the viewport (603→603).
  - Scenario C (wheel up, then press): correct placement, no bottom write.
  - Artifacts: `/tmp/codoxear-navcross-results.CsSgYx`,
    `/tmp/navcross-attribution/{report.json,report.md,verify_nav_crossing.sh,
    fixture_pi.py,navcross_probe.js,build_report.py}`; rerun recipe in the report.
    Container removed by the trap; port 8743 never touched; repo untouched.
- 2026-12-07T03:45Z Design consequence recorded: the firing writer lives outside
  the transcript, so a viewport hold must be enforced **inside the scroll
  primitive**, not by auditing callers.
- 2026-12-07T03:52Z Writer inventory (runner `7c358d26`, read-only code reading of
  `static/*.js`; no browser) — facts that change the fix:
  - `scheduleScrollToBottom` gates at **schedule** time; the rAF callback
    (`app_transcript.js:1140`) re-checks only `token !== scheduledBottomToken`,
    never a predicate, so a write lands 1–2 frames after the decision. The token
    is bumped only by `cancelScheduledBottomWrites()`, whose sole caller is
    `app_transcript_position.js:211`.
  - A1–A3 fire **every session-list poll while a subagent is running**:
    `updateTypingStats` → `applyRuntime` passes a fresh `subagentDetails.slice()`
    each poll, so `Object.is` sees a change and notifies subscribers
    (`app_session_state.js:67`), reaching
    `updateSubagentDetails` → `scheduleScrollToBottom` when
    `typingSubagents > 0 && shouldAutoScroll()`.
  - `preserveScrollFrom` (`app_transcript.js:1160`) writes `chat.scrollTop`
    directly, bypassing `writeSeq`/`lastScrollTop`, so the scroll event it
    produces counts as an unowned scroll and breaks the position controller's
    settle attribution. Reachable automatically from `appendEvent:753` via
    `consumePendingUserIfMatches:76`.
  - `trimRenderedRows` writes `setRenderedAtLiveTail(Boolean(fromTop))` only when
    rows are removed; a **pending** append on a detached window that trims from
    the top therefore sets the flag true although the window end is not the
    log's tail.
  - `app_composer.js:1161` (window `resize` → `onAutoGrow`) is a second entry to
    the same composer hook; the iOS guard tick repeats every 50 ms for up to
    1800 ms (`app_ios_viewport.js:80`).
  - Dead: `scrollToFirstUnread`, `markDetachedWindow`, and
    `app_message_history.js:452`'s `else` branch.
  - `autoScroll` setters classified: intent (`enableAutoScroll`,
    `replaceWith`, `replaceWithPlaceholder`, `view.scrollToBottom`, `writeTail`,
    `reset`, the three gesture handlers) vs **geometry**
    (`:1193` `isNearBottom()` in `handleScroll`; `app_ios_viewport.js:108`
    `if (wasNear) enableAutoScroll()`).
- 2026-12-07T09:1xZ REPO MOVED under the analysis: HEAD had advanced from
  `5d05e593` to `2609c90a` (five unread-reply commits touching
  `app_transcript_view.js` +148, `app_transcript_position.js` +45,
  `app_transcript.js` +16, `app_transcript_render.js`, `app_wiring.js`). The
  fix was re-planned against the new code before editing; the mechanism was
  unchanged (the new code added a committed-live-horizon projection and a
  `restoringAnchor` publication to the position controller, both of which use
  the same "cancel queued write, disable auto-scroll" pattern).
- 2026-12-07T09:3xZ Implemented on top of `2609c90a` (commit `5b514afb`,
  "Hold the viewport through a message placement"):
  - `app_transcript.js`: `viewportHeld` flag; `holdViewport`/`releaseViewport`/
    `isViewportHeld`; `enableAutoScroll`/`noteUserScroll`/`reset` release it;
    `scrollToBottom({reason})` and `scheduleScrollToBottom({reason})` refuse
    automatic writes while held, re-checked inside the rAF; tail installs,
    jump-to-latest and reset pass `reason:"attach"`; a pending send echo calls
    `enableAutoScroll()` (sending is the reader asking for the end) and
    `trimRenderedRows` gained `claimLiveTail` so a pending splice cannot claim a
    detached window reaches the log end; `preserveScrollFrom` now goes through
    `setScrollTop`.
  - `app_transcript_render.js`: one placement primitive `placeNavigatedRow`
    (cancel queued bottom writes + hold + scrollIntoView + pulse + syncJump),
    injected into the navigation controller via `app_wiring.js`.
  - `app_transcript_position.js`: `attachAnchor` holds the viewport;
    `writeTail` uses `reason:"attach"`.
  - `app_session_state.js`: `subagentDetails` compared by content (a repeated
    poll snapshot no longer notifies the activity projection).
  - `app_attachments.js`: `setStagedAttachments` is a no-op for an unchanged
    list. `app_composer.js`: `autoGrow` publishes only on a geometry change
    (draft digest + measured height). `app_ios_viewport.js`:
    `handleComposerFocus` never treats a held viewport as near-tail.
  - `app_message_history.js`: `loadTranscriptWindowAtCursor(cursor, {before,
    after})`; the neighbour path asks for `after: 60` so a target can sit at the
    top instead of clamping.
- 2026-12-07T09:4xZ Tests: 8 new behavioural cases (4 in
  `tests/test_transcript_scroll_intent.py` for hold/queued-write/attach/gesture
  and `preserveScrollFrom` accounting; 1 in `tests/test_chat_transcript_runtime.py`
  for the pending echo; 1 each in `tests/test_session_state.py`,
  `tests/test_frontend_attachments_module.py`, `tests/test_composer_height_mode.py`).
  Harness fixtures updated for the new required dependency
  (`tests/test_chat_navigation_source.py`,
  `tests/test_frontend_chat_navigation_module_source.py`,
  `tests/test_unread_ack.py`). Full suite: 3361 passed, 8 failed — the same 8
  fail at `2609c90a` in a clean worktree (`test_form_typography_roles.py` ×6,
  `test_hint_mode_coverage.py`, `test_pi_prompt_receipt.py`), so no new
  failures. `scripts/check_wiring.py` and `scripts/check_js_refs.py` pass.
- 2026-12-07T09:5xZ Browser re-verification (real Chromium, container, browser
  fixture, 390x844, commit `28c6dfd5` = the same tree minus the pending-echo
  branch): press 2 — the press that previously failed — now ends at
  `scrollTop 109` with `u10` at the viewport top (offset −1) and the
  `/api/sessions` poll 1.4 s later moves nothing (`bottomWrites: []` in the
  report, previously one write 109→813). All 11 presses place their target at
  the top in strict log order (u11, u10, u09…u01), including the crossing at
  press 3 (neighbor + 3 history pages, 163 rows) and polls at presses 2/5/8/11.
  Appending a final answer and a tool-use record afterwards left `scrollTop` at
  360 with `u01` still at the top. Wheel-up then prev still lands correctly.
  Artifacts: `/tmp/codoxear-navcross-results.GUYRCd`, report
  `/tmp/navcross-attribution/report.json` (the previous run's report is kept as
  `report-before.json`).
- 2026-12-07T10:00Z Deployed `5b514afb` via `scripts/deploy.sh`; service active
  (PID 899069), `/` 200, unauthenticated `/api/sessions` 401, served bundle
  byte-identical to the snapshot bundle (`sha256 1e58c5e693e77403…`) and
  contains `holdViewport`; all 22 broker sidecars still have live pids (no
  session disturbed). Pushed to `origin/main`.
- 2026-12-07T10:2xZ Browser confirmation at the deployed commit itself
  (image tag `codoxear-navcross:5b514afb22c0`, artifacts
  `/tmp/codoxear-navcross-results.hK4OCq`): identical to 28c6dfd5 —
  `bottomWrites: []`, press 2 rests at `scrollTop 109` with `u10` at the top and
  its `/api/sessions` poll moves nothing, presses 1–11 land u11…u01 in strict log
  order with the crossing at press 3 (neighbour + 3 history pages, 163 rows).
  Scenario B: appended final answer (163→164 rows) and tool-use record
  (164→166, typing row inserted) left `scrollTop` at 360 with u01 at the top.
  Scenario C: wheel-up then prev lands the first user message at the top.
  Reports: `/tmp/navcross-attribution/report.json` (deployed commit),
  `report-28c6dfd5.json` and `report-before.json` (pre-fix repro) kept alongside.
  Note: `build_report.py` prints a stale `commit` field; the image tag in
  `docker-build.log` is the authoritative commit marker.
- 2026-12-07T10:25Z Harness promotion still pending: the verifier that caught
  this lives only under `/tmp/navcross-attribution/`
  (`verify_nav_crossing.sh`, `fixture_pi.py`, `navcross_probe.js`,
  `build_report.py`). Moving it into `scripts/` requires rewiring its /tmp paths
  and fixture sources and a clean re-run; not done in this commit.
- 2026-12-07T10:4xZ Cleanup after the verifier exits (both runs exited 77 because the
  cleanup trap's `rm` hit the command-policy guard): removed the two throwaway
  build roots (`/tmp/codoxear-navcross.fAFJfj`, `/tmp/codoxear-navcross.r02hgG`,
  62 MB each) and the three verifier images
  (`codoxear-navcross:{5b514afb22c0,28c6dfd57475,5d05e59328f5}`, 2.87 GB each).
  No navcross containers remained (the trap removed them). The results dirs are
  kept as evidence: `/tmp/codoxear-navcross-results.{GUYRCd,hK4OCq}` (the two
  runs cited above) plus three earlier ones. Nothing else was touched; the live
  service and all 22 brokers were left running.
