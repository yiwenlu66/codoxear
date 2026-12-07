# EPISTEMIC — prev-user-message crossing

## Phenomenon to explain
Pressing "previous user message" until the target lies outside the currently
rendered rows sometimes leaves the viewport at the **bottom of the loaded
window** instead of showing the target at the top. Reported repeatedly across
sessions; five commits have touched it; none closed it.

## Live mechanism — CONFIRMED BY BROWSER ATTRIBUTION

The failure reproduced in a real Chromium (Docker container, 390x844, real bundle
rebuilt from `5d05e593`). Reporter's exact symptom, with a captured stack
(executor `df9c08c1`; `/tmp/navcross-attribution/report.json`):

```
press #2: scrollIntoView({block:"start"}) on u10       628 -> 109   (correct)
  scrollToRow <- jumpToLoadedUserMessage <- prevUserBtn.onclick
1.4 s later, unchanged scrollHeight:
  set:scrollTop 109 -> 813 (max=813)                    (the window's BOTTOM)
  scrollToBottom  app_transcript.js:1114
  <- scheduleScrollToBottom rAF  app_transcript.js:1138
  <- onAutoGrow  app_application_composition.js:1460   (gated on snapshot().autoScroll)
  <- autoGrow  app_composer.js:786
  <- resizeComposer  app_application_composition.js:238
  <- setStagedAttachments  app_attachments.js:237
  <- syncStagedAttachmentsFromSelectedSession  (the /api/sessions poll)
```

So the two halves are: **enabler** — a navigation placement never takes the
viewport (`scrollToRow` only calls `scrollIntoView`; `autoScroll` is cleared
exclusively by a reader-owned scroll, `app_transcript.js:1192`); **firing
writer** — the composer's auto-grow, re-run by the session-list poll's staged
attachment sync, writes `maxScrollTop` unconditionally. "Sometimes" = it needs
one composer resize after the press while the intent flag is still armed.

### Consequence for the design (this is the load-bearing lesson)
The writer that actually fires is **outside the transcript**: no audit of the
transcript's own writers would have found it. A hold must therefore be enforced
**inside the single scroll primitive** (an automatic write is refused while a
placement holds the viewport), not by making every caller remember a predicate.

### Hazards that remain live but did not fire in this repro
- **Placement feasibility.** `scrollIntoView(block:"start")` cannot put a row at
  the top when less than one viewport of *visible* content sits below it (rows
  collapsed by the commentary filter make that common). The fixture's crossing
  landed correctly (3 prepend pages, `u09` at top, 163 rows in a 688px viewport),
  so this is a hazard with a cheap guard (verify `rect.top ≈ container top`;
  append one forward page if not), not the observed cause.
- **The 320-row ceiling.** Prepend pages past `CHAT_DOM_WINDOW + OLDER_PAGE_LIMIT`
  delete the newest rows, which is what strands a reader at the far end of a
  detached window (TRANSCRIPT_WINDOW_PLAN). Not reached in the fixture.

## Proven on real code (VM probe, 2026-12-07T03:40Z)
`/tmp/clamp-probe/probe.mjs` imports the real `app_transcript.mjs`
(`createTranscriptScrollRuntime`) and `app_message_rows.mjs`
(`firstVisibleMessageRow`) and drives them with a fake `#chat`. Output:

| step | observation |
| --- | --- |
| reader at the tail (`scrollTop 3000/3000`), `scrollToBottom()` | `autoScroll true`, `renderedAtLiveTail true` |
| `domRuntime.clear()` simulated (height 0, clamp to 0) + one scroll event | `autoScroll` still **true**, `isNearBottom() true` (`0 - 600 <= 80`) |
| rows remounted, `setScrollTop(1)` | `shouldStickToBottom()` **true** |
| a placement mid-document, `setScrollTop(900)` of a 2400 range | `shouldStickToBottom()` **true** |
| one caller gated on `snapshot().autoScroll` writes | `scrollTop 900 → 2400` (the window's bottom) |
| the same with `disableAutoScroll()` first (what a prepend does), then clear + scroll + `setScrollTop(1200)` | intent **re-armed to true** by the emptied-container scroll event; `shouldStickToBottom()` true again |
| `firstVisibleMessageRow(rows)` (no second argument) | returns the **last** row |

Conclusions that follow mechanically:
1. A **placement never clears the follow-the-tail intent**. `scrollToRow`
   (`app_chat_navigation.js`) is `row.scrollIntoView({block:"start"})` +
   `pulseNavigatedRow` — it does not call `disableAutoScroll()`, does not
   `cancelScheduledBottomWrites()`, and holds nothing. The position controller's
   `attachAnchor` (`app_transcript_position.js:209-216`) does all three, which is
   why session-restore placements hold and navigation placements do not.
2. `autoScroll` can be re-armed from geometry alone, because `isNearBottom()` is
   true for any container whose content is shorter than the viewport, including
   the emptied one.
3. Therefore two paths reach the same symptom: (i) an in-window placement leaves
   intent true, and the next content growth (a live row through `appendEvent`'s
   `stick`, a decoration rebuild, the composer's auto-grow) writes the bottom;
   (ii) a crossing placement that clamps (M-A) sits at the bottom, where the same
   writes keep it. Reader-initiated scrolling is protected (wheel/touch call
   `noteUserScroll`, which gates the intent clear); the nav button is the one
   reading gesture that is not.

## Claim currently justified (strength)
High: the two structural defects exist and are reachable on the reported path;
that the resting position is decided by placement feasibility and/or a later
bottom write rather than by the resolver. **Proven** (browser, captured stack): the enabler and the firing writer. The
mechanism, the symptom, and the 1.4 s gap are all measured, not inferred.
Open, low-stakes: how often a composer resize follows a press in the reporter's
real sessions (the trigger is poll-driven, so frequency is a usage property, not
a code property), and whether the feasibility clamp contributes on top of it.
Environment note for the next browser run: host Chromium aborts unless the
**system** bus is redirected —
`DBUS_SYSTEM_BUS_ADDRESS=unix:path=/tmp/ce-no-system-bus` makes every launch
succeed; this affects every `scripts/docker_*_verify.sh` on this host.

## Most valuable open question
Whether a seek should replace the rendered range (one clean install per crossing)
or continue to extend it (prepend/append). Replacement removes paging from the
seeking argument entirely and is what the redesign proposes; it costs a DOM
replace per crossing and requires a forward paging lane to avoid a dead-end
window. That is the one decision that changes the design's shape.

## Additional writers confirmed by the inventory (2026-12-07T03:52Z)
- **Poll-frequency**: with a subagent running, `applyRuntime` hands a fresh
  `subagentDetails` array to the store every poll, so `updateSubagentDetails` →
  `scheduleScrollToBottom` runs on every poll while `autoScroll` is armed. The
  composer path that fired in the repro is therefore not the only poll-driven
  writer; both are gated on the raw intent flag.
- **Gate timing**: the bottom write is deferred to rAF and re-checks only a
  cancel token, never a predicate, so any decision made at schedule time can be
  stale by write time. This is why the guard must sit in the primitive and be
  evaluated at write time.
- **Attribution leak**: `preserveScrollFrom` writes `chat.scrollTop` without
  bumping `writeSeq`/`lastScrollTop`, so its own scroll event is classified as
  foreign and tears down the position controller's settle.
- **False tail attachment**: a pending append that trims from the top in a
  detached window sets `renderedAtLiveTail = true` while the window end is not
  the log's end — the plan's "content fact written by placement state" defect,
  reachable today.

## Shipped (2026-12-07, commit `5b514afb`, deployed)
The hold is enforced inside the scroll primitive and is re-checked at write
time; every placement takes the viewport; and the two poll-driven layout side
effects that could fire a bottom write (staged-attachment sync → composer
resize; subagent-detail notifications) are gone. Browser evidence at the
deployed tree: the previously failing press now rests with its target at the
viewport top and a subsequent session-list poll moves nothing; eleven
consecutive presses walk the log monotonically across three window-growth
events.

What this fix does **not** do, and why that is deliberate: the rendered range
is still sized in events rather than in visible pixels, `has_newer` is still
unread, and a seek still materializes through prepend-or-detached-install
rather than one range request. Those are the three items that remove the class
(feasibility, forward paging, one `seekTo`); the shipped change removes the
mechanism that produced the report and makes an unaudited caller unable to move
a placed viewport. Residual hazard to watch: a target whose visible content
after it is shorter than one viewport still clamps to the bottom of a detached
range (mitigated by the wider `after: 60`, not eliminated).
