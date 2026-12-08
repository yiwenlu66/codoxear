# Phenomenon
Sidebar unread badge for a session stayed > 0 after the reader selected that session, sometimes.
The trigger was the restored reading position: the ack required `renderedAtLiveTail && isNearBottom(<=80px)`.

# Product rule (user decision, 2026-12-09)
"as long as i switch to a session, clear unread count." Switching is sufficient. The old rule
("selecting while reading older history does not clear its count") is withdrawn.

# Implemented contract
`app_unread_ack.js` now has two acknowledgements:

1. **Switch ack.** `sessionState.subscribe("selected")` arms `selectionPermit` for the newly
   selected session. The first horizon committed after that (the tail the switch itself
   installed, `app_transcript_view.js::commitLiveHorizon` -> `noteCommittedHorizon`) is captured
   as `selectionHorizon` and spent by exactly one acknowledgment. It bypasses
   `isAtLiveTail()` and `restoringAnchor`, so a restored anchor or a detached history page
   acknowledges too. Still required: visible tab, online, no modal, drawer closed, bound slot,
   matching thread/log, catalog `unread_count > 0`, cursor not already acked.
2. **Foreground live-tail ack** (unchanged): the committed horizon while the viewport is at the
   live tail — this is what acknowledges output that arrives after the switch.

Why the horizon is fixed and retained: the catalog row can lag the switch by one poll, so the
capture is kept until the row reports the count; because it names one signed cursor it can
never acknowledge newer output. It is dropped when the transport cursor moves past it (the
transcript advanced), on the terminal outcome (200/400/409), and on the next selection.

# Ruled out
- Server count stuck: ack at the file tail zeroes every live session of the real instance.
- Listing/ETag staleness, sidebar render skipping: body-hashed ETag and a whole-row render
  signature, so a count change always reaches the card.
- Comment gates (modal/drawer/hidden/offline/identity): only transient in the instrumented log.

# Evidence
- Unit: `tests/test_unread_ack.py::test_unread_ack_switch_acknowledges_the_tail_it_installed`
  (switch acks at a scrolled-up viewport, later output waits, late catalog row keeps the
  switch's own cursor).
- Real Chromium: `scripts/docker_unread_badge_verify.py --working-tree` step "a switch
  acknowledges the restored reading position; later output waits for the bottom", plus the
  retained `detached Jump retains unread until a fresh tail renders` (a search detach is not a
  switch) and the occlusion/hidden-tab steps.
- Scratch probe `/tmp/unread_probe`: a restored mid-transcript anchor and a detached history
  page both clear on switch (1 POST each) while the restored viewport stays put.
