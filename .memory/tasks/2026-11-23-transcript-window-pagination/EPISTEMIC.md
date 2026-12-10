# EPISTEMIC — transcript window / paging

## The requirement (drives everything)
The transcript must behave as one continuous document: scrolling in either
direction always reveals the adjacent conversation, content appears without moving
what the reader is looking at, loads happen ahead of the reader, and no surface
describes the internals (no "you are behind" mode, no hidden indicator, no
counter). Pagination exists only as internal slicing and as an unavoidable,
minimized load pause. Stated by the user after rejecting the first plan.

## Mechanism of the bug (supported, reproduced)
The rendered slice is anchored to the conversation's end and is bounded by
deleting its **bottom** rows (`app_transcript.js:852`, ceiling 320 rows), so
ordinary upward paging removes the end from the page. There is no forward paging
at all: `/messages/window` replaces the slice and its `has_newer` is discarded.
The in-flight-turn row is inserted at the DOM bottom, so it renders after whatever
old row is last. "Reaches the end" is stored as a scroll/placement flag
(`renderedAtLiveTail`, six writers) which `scrollToBottom` sets true before any
content exists; when the following reload is aborted or fails, the assertion
sticks: jump button hidden, live events spliced onto the old page.
Evidence: Node VM harness over the real modules (OPS.md table); predicted before
running.

## Framing that was wrong (kept deliberately)
First draft: treat "end not loaded" as a mode; give the reader a jump affordance,
hide the working bubble, ask whether to page or jump, offer an "N new" counter.
Why it failed: it makes the boundary perceptible by design, i.e. it institutionalizes
pagination instead of deleting it. The jump affordance is a symptom of the slice
being tail-anchored, not a feature.

## Design now
- Slice = contiguous interval `[startByte, endByte)` around the viewport
  + `reachesLogStart` / `reachesLogEnd`. No holes, no segments.
- Symmetric loaders triggered by *pixel distance* (`scrollTop`,
  `scrollHeight - scrollTop - clientHeight`) against a prefetch margin (~2
  viewports) and a keep margin (~4), chained after each insert; no success
  cooldown; failures back off only.
- Position stability is arithmetic: prepend compensates by inserted height,
  append writes nothing, trims only outside the keep margin with compensation,
  late layout re-anchors on the first visible row.
- The two booleans gate exactly two things: live appends, and the in-flight turn.
  Everything else — including "is the reader at the end" — falls out of geometry.
- Live transport is re-based from any payload that establishes the end (server
  must add the right-edge `live_cursor`).

## Ruled out
- Surfacing the boundary (jump/X-new/hidden-bubble modes) — rejected by the user;
  it is the artefact, not the fix.
- Raising `CHAT_DOM_WINDOW` — delays the boundary, does not remove it.
- `overflow-anchor` as the stability mechanism — unreliable across engines; the
  explicit measure/compensate arithmetic is the mechanism.
- Placing the working bubble by row choice — no row in an end-less slice means
  "the agent is working here".

## What shipped
Forward paging + prefetch + off-screen-only trimming + an end-of-log gate for
every tail-owned row (`renderedAtLiveTail` kept as the fact), and one
`attachTail()` behind jump/G/send. The requirement's acceptance boundary is the
browser harness: no viewport jump across chunks (0.38 px measured), a working row
only where the conversation ends, and downward scrolling that reaches the last
message from 380 rows deep. Two deviations from the design are recorded in
TRANSCRIPT_WINDOW_PLAN.md §14 (one bool instead of two edge flags; states kept).

## Residual uncertainty (ranked)
1. Browser behaviour of trimming during momentum scrolling (iOS) and late image
   layout re-anchoring: desktop Chromium is now covered by the harness (0.38 px
   residual); mobile momentum scrolling is not.
2. Pixel margins/chunk sizes — tuning, measured in the acceptance script.
3. Scrollbar thumb motion when chunks are added (inherent to windowed rendering
   without height estimation); accepted, to be eyeballed in the browser.
4. The prefetch margin (2 viewports) and page size (60 rows) are tuned only
   against the 700-message fixture at 1280×800; a much taller viewport or a slow
   link changes where the margin sits, though not the correctness argument.
5. A rotated-log forward page stops paging (backoff) instead of continuing across
   files; the jump control still installs the bound tail. Multi-file paging has no
   server primitive yet.
