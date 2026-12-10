# OPS — transcript window / paging (diagnosis only, no code changed)

- 2026-11-23T03:50Z: Code survey (read-only). Owners of paging/attachment:
  `app_transcript.js` (render runtime, dom runtime, scroll runtime, typing row
  runtime), `app_transcript_view.js` (view-state policy), `app_message_history.js`
  (older pages, cursor windows, `jumpToLatest`), `app_message_flow.js` (live
  deltas, send echo), `app_transcript_render.js` (composition + typing-row store
  projection), `message_routes.py` (`tail`/`history`/`window`/`neighbor`),
  `transcript_search.py::read_chat_window_around` (already returns `has_newer`).
- 2026-11-23T03:55Z: Built a Node VM harness driving the real
  `app_transcript.js`, `app_transcript_view.js`, `app_transcript_render.js` and
  `app_message_rows.js` (projected through `tests/frontend_module_loader.py`) with
  a stub DOM, mirroring the stub pattern of
  `tests/test_chat_transcript_runtime.py:597`. Harness:
  `/tmp/paginate-repro/repro.js` (disposable; the plan proposes the equivalent as
  a committed test).
- 2026-11-23T03:58Z: Predictions before running (recorded so the result is
  meaningful): after six older pages the tail rows should be gone and
  `renderedAtLiveTail` false; a live delta should be dropped; the typing row
  should be inserted after the last old row; `view.scrollToBottom({force:true})`
  should claim attachment without installing the tail.

  Observed (exactly as predicted, `repro.js` JSON):

  | step | observation |
  | --- | --- |
  | tail install (24 rows) | 24 rows, last `tail-23`, attached=true |
  | 6 × `prependEvents(60)` | 320 rows, last `old-119`, no `tail-*`, attached=false, jump shown |
  | live delta | `appendEvents` → false, no row (event marked seen at `app_transcript.js:764`) |
  | `sessionState.set("running", true)` | `<WORKING BUBBLE>` inserted directly after `old-119` |
  | scroll to bottom | viewport rests on `old-119`; jump shown; no fetch of the log end |
  | `view.scrollToBottom({force:true})` | returns true, attached=true, bottom row still `old-119`, jump **hidden** |
  | live delta after that | appended after `old-119` (live turn spliced onto the old page) |

  Trim arithmetic corroborated by the harness: 24 + 5×60 = 324 > 320
  (`CHAT_DOM_WINDOW` 260 + `OLDER_PAGE_LIMIT` 60), so page 5 starts deleting the
  newest rows and page 6 deletes the tail entirely.
- 2026-11-23T04:02Z: Cross-checked the second entry path: `loadTranscriptWindowAtCursor`
  (`app_message_history.js:180-200`) installs a `before=30&after=30` window and
  **discards** the server's `has_newer` (`message_routes.py:1064`), so cursor
  windows (chat search, cross-log neighbour) can never page forward.
- 2026-11-23T04:05Z: Confirmed the transport/`seen` interaction that a forward
  pager depends on: `applyLiveMessageData` advances the live cursor
  (`app_message_flow.js:479-482`) whether or not the rows are rendered, and the
  drop path marks dropped rows seen (`app_transcript.js:762-767`) while page
  inserts do not (`prependOlderEvents` passes `markSeen:false`). Recorded as a
  required change in the plan (§4.1).
- 2026-11-23T04:07Z: Recorded dead code found on the way: `app_message_flow.js`'s
  `renderedAtLiveTail` dependency has no call site; `renderTranscript`'s
  `firstUnreadEventId` has no caller; `maybeAutoLoadOlder` in
  `app_message_history.js:269-273` is exported but unused. None is fixed here
  (no implementation in this task).
- 2026-11-23T04:09Z: Wrote `TRANSCRIPT_WINDOW_PLAN.md`. No source file touched;
  `git status` other than this task dir + the plan is pre-existing WIP memory
  dirs (untouched).
- 2026-11-23T04:40Z: User rejected the first plan's framing. Verbatim: "you don't
  understand the issue at all and are proposing hacky patches. the requirement is
  simple as: user experiences smooth scrolling without any perception about
  'pagination', except for unavoidable 'loading' delay. even loading delay should
  be minimized via prefetching, etc." Root of the error: the first draft treated
  "the slice does not reach the conversation end" as a *UI mode to be surfaced*
  (jump affordance, hidden working bubble, three questions about how to present
  the boundary). That makes the boundary the user is not supposed to perceive into
  a feature. Rewrote TRANSCRIPT_WINDOW_PLAN.md around a continuous-document model:
  the rendered slice becomes an interval around the viewport with prefetch/keep
  margins in pixels, symmetric loaders, exact scroll compensation, and the two
  edge booleans (reachesLogStart/reachesLogEnd) used only for "may I append a live
  event" and "may I draw the in-flight turn". The three questions dissolve.
- 2026-11-23T04:42Z: Constants that make the current scheme inherently perceptible,
  recorded for the rewrite: OLDER_TOP_TRIGGER_PX=1, OLDER_CANCEL_PX=48,
  OLDER_AUTO_COOLDOWN_MS=450, OLDER_PAGE_LIMIT=60, CHAT_DOM_WINDOW=260,
  history slack 320, INIT_PAGE_LIMIT=24; endpoint maxima: history limit 200,
  window before/after 100 (right_limit = after+1).
- 2026-12-10T10:55Z: Branch `transcript-continuous-scroll` created from main
  `0c1f8730` in a separate worktree `/tmp/codoxear-paging-wt` (the shared checkout
  is being edited by other sessions). Implementation split into a server half and
  a client half.
- 2026-12-10T11:05Z: Server half (delegated, reviewed): `GET
  /api/sessions/<id>/messages/newer?cursor&limit` — forward read via
  `iter_positioned_chat_events_forward`, skips the anchor row, reports
  `has_newer`, mints `live_cursor` when the chunk reaches the bound log's end;
  `messages/window` now also returns `live_cursor` at that edge. Cursor decode is
  lenient like history/window; EOF of a *rotated* file reports `has_newer: true`
  and no live cursor (the bound log continues elsewhere) — added because the
  strict decode would have 409'd forward paging from a search hit in an older
  file. Tests: tests/test_messages_newer.py (13).
- 2026-12-10T11:20Z: Client half: `beginNewerLoad`/`appendNewerEvents` in the view
  (append below, dedupe by message id, trim above the viewport, tail fact from
  `has_newer`), `loadNewerMessages` + `attachTail` in message history, prefetch
  triggers at `2 × clientHeight` on both edges with a chain after every page,
  `trimRenderedRows` now removes only rows entirely outside the viewport, the
  in-flight turn and pending echo gated on the tail fact, dropped live events no
  longer marked seen, `sendText` installs the tail before the echo, `jumpToLatest`
  became `attachTail` (no claim-then-reload). Kept `renderedAtLiveTail` as the
  fact and `LIVE`/`BROWSING` as states to avoid colliding with the unread-ack /
  position-controller work that landed in the same files.
- 2026-12-10T11:45Z: Browser verification harness built against the pre-fix tree
  and then the fixed tree (delegated): `tests/fixtures/paging_broker.py` (700-message
  synthetic Pi log, turn left open by an unanswered final user row) +
  `scripts/docker_transcript_paging_verify.sh` (real browser, port 19681, rAF
  sampler with per-frame residual accounting). RED at `0c1f8730`: downward
  scrolling stuck at m576 after 21 812 px, working row present with the tail out
  of the DOM, `messages/newer` 404. GREEN at `4d7fc9a9`: 12/12 checks, last row
  m700 by scrolling and by the jump control, max unexplained viewport movement
  0.38 px each direction.
- 2026-12-10T11:50Z: Harness found a real stall the unit tests could not: in a
  burst/pause scroll the auto older loader requested and then immediately
  cancelled (50 px in flight vs a 48 px cancel rule), repeated for 2400 frames,
  while the manual Load-older button still worked. Fixed by cancelling only on
  movement *away* from the region (downward, past the prefetch margin) and
  removing the 48 px / 1 px constants that no longer had a reader.
  tests/test_chat_transcript_runtime.py pins both directions.
