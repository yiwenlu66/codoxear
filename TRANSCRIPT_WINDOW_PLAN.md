# The transcript is one continuous conversation

Bug report: *"if i go back to a particular old message and then scroll to bottom, it
fails to scroll down to the actual 'last' message. The 'working' bubble follows
after an old message in the loaded page, not the latest message of this
session."*

Requirement (from the user, and the only thing this plan optimizes for):

> The user experiences smooth scrolling without any perception of "pagination",
> except for the unavoidable "loading" delay. Even that should be minimized by
> prefetching.

Status: **implemented** on branch `transcript-continuous-scroll` (see §14 for what
shipped and where it differs from this design). Supersedes an earlier draft that
framed "the tail is not loaded" as a UI mode with a jump affordance and a hidden
working bubble. That framing was wrong: it makes the boundary the user is not
supposed to perceive into a feature.

---

## 1. What the requirement means as a design constraint

The transcript must behave like **one document of unbounded length** that the
reader moves through in both directions. Consequences, stated as constraints:

1. Every scroll gesture in either direction always reveals the adjacent part of
   the conversation. There is no direction in which the content simply stops
   while the conversation continues.
2. Content appears without moving what the reader is looking at. A page load that
   shifts the paragraph under the reader's eyes is a pagination artifact, not a
   loading delay.
3. Loading happens *ahead* of the reader (prefetch), measured in viewport heights,
   not in "we hit the top edge, now wait". A load pause is acceptable only when it
   cannot be avoided, and it should be invisible in position, not just in time.
4. Nothing in the chrome may describe the internals: no "you are behind" state, no
   "jump to latest" as the *only* way back, no hidden working indicator, no
   counters. The conversation's end is simply where the conversation ends.
5. Bounds on cost are internal: the DOM holds a slice of the document, not the
   whole thing, and that slicing must not be observable.

## 2. Why the current code cannot do this

Two structural facts, plus one wrong invariant.

**It only pages backwards.** `loadOlderMessages` (`app_message_history.js:203-266`)
fetches older rows and prepends them. There is no forward counterpart. The only
forward operation is `/messages/window`, which *replaces* the rendered slice with
a `before=30&after=30` window around a cursor — and it is a jump, not a
continuation: the trigger is a search hit or a cross-log neighbour
(`app_chat_search.js:437`, `app_chat_navigation.js:247-270`).

**The rendered slice is anchored to the end of the conversation.** The initial
load installs the last 24 rows (`INIT_PAGE_LIMIT`), and paging up bounds the DOM by
deleting rows from the **bottom** (`app_transcript.js:852`, ceiling
`CHAT_DOM_WINDOW + OLDER_PAGE_LIMIT` = 320 rows, `app_application_composition.js:188-191`).
So the slice's bottom edge drifts away from the conversation's end under ordinary
use: the 5th–6th older page removes the newest rows, and one click of the
previous-user button pages up to 20×60 rows at once. From that moment the
"conversation end" does not exist anywhere in the page, and there is no gesture
that brings it back except a full reload behind the jump button.

**And "does the slice reach the end?" is stored as a scroll/placement flag.**
`renderedAtLiveTail` (`app_transcript.js:972`) has six writers of two different
kinds: content installs, trims, and scroll/placement code
(`markLiveTail` at `app_transcript.js:1090`, `app_transcript_view.js:161,180,217`).
It is written *true* by `view.scrollToBottom()` — the first thing `jumpToLatest`
does (`app_message_history.js:451`) — before any content exists. So the flag can
assert "we are at the end" over a slice whose last row is an old message; when the
reload that follows is aborted or fails, the assertion survives, the jump button
hides (`app_transcript.js:1037-1039`), and every later live event is spliced onto
the old page. That is the sticky version of the reported bug.

Everything the reporter sees follows from these three facts:

| what the reader sees | why |
| --- | --- |
| the working bubble under an old message | the in-flight-turn row is inserted at `bottomSentinel`, i.e. "after whatever the slice's last row is" (`app_transcript.js:520-560`, `632-651`) |
| scrolling down stops before the last message | the slice's bottom is a byte offset in the middle of the conversation; the scroll container has already reached its maximum |
| it does not recover by itself | live events are dropped while the flag is false (`app_transcript.js:762-767`), and the recovery path is a single button that can fail silently |
| sending while up there pastes your message onto the old page | `pending` bypasses the flag gate (`:756`) and the resulting top-trim flips the flag back to true |

The triggers are cheap, too: the older-page trigger fires at **1 px** from the top
(`OLDER_TOP_TRIGGER_PX = 1`), in **60-row** chunks (`OLDER_PAGE_LIMIT`), with a
**450 ms** auto-load cooldown (`OLDER_AUTO_COOLDOWN_MS`). Even with a perfect edge
model, that design cannot feel continuous — it is "hit the wall, then wait".

## 3. The design: one interval around the viewport

Replace "the slice is the tail, unless detached" with "the slice is a rectangle
around the reader":

```
document          = the whole conversation, addressed by byte offsets in the log
rendered slice    = one contiguous interval [startByte, endByte) of that document
                    plus two booleans: reachesLogStart, reachesLogEnd
viewport          = where the reader is inside the slice
```

- The slice is contiguous. There are never holes, so there is no fill-in logic and
  no "which segment am I in".
- The slice always contains the viewport plus a **keep margin** on both sides, so
  the reader never stands at an edge. When an edge comes within the **prefetch
  margin**, the adjacent chunk is fetched.
- The slice's distance from each end of the conversation is expressed only by the
  two booleans. That is bookkeeping, never a mode: no surface reads them except
  (a) "may I append a live event?" and (b) "may I draw the in-flight turn?".
- Measurement is in **pixels of scroll distance**, not in rows and not from the
  scroll-bar extreme: `distanceToTop = scrollTop`, `distanceToBottom =
  scrollHeight - scrollTop - clientHeight`.

Two consequences worth stating, because they are what make pagination invisible:

- Scrolling down from anywhere always continues the conversation. If the slice
  does not reach the end, the forward loader fetches until it does; the reader
  never sees a "you must jump" state, because there is no such state.
- The working bubble exists exactly when the slice reaches the conversation's end,
  i.e. when the end is in or near view. It is not "hidden as a signal" — it is
  simply at the end of the document, which is below the reader when they are
  reading history.

## 4. Loading

One loader per direction, symmetric, with these properties:

- **Trigger on distance, not on contact.** Fire when `distanceToTop < prefetch`
  (older) or `distanceToBottom < prefetch` (newer). `prefetch` ≈ 2 viewport
  heights; it is a margin, not a threshold, so a slow connection degrades into a
  shorter margin rather than a stall at the edge.
- **Chain after insertion.** After a chunk lands, re-evaluate the distance and
  fetch again if it is still within the margin. A single fetch of 60–100 rows may
  be less than a fast reader's screen; chaining is what removes the second stall.
- **One flight per direction, re-evaluated on completion.** No global cooldown on
  success (the current 450 ms is a stall generator). Backoff exists only for
  failures. Do not abort a useful prefetch because the reader moved 48 px
  (`OLDER_CANCEL_PX` currently does exactly that).
- **Request the endpoint's maximum**, not 60: `messages/history` accepts
  `limit` up to 200, the forward page up to 100 rows. Larger chunks = fewer seams.
  Keep the row cap in the DOM as the separate cost bound (§5).
- **Mutate inside a rAF, once per frame.** Measure (`scrollHeight`, distance)
  after the insert, write `scrollTop` immediately in the same frame.
- **Re-arm on viewport changes**: resize, orientation change, composer growth, iOS
  keyboard, and after any late layout (images/fonts) that changes row heights.
- **Reset on session change / transcript identity change**, aborting both flights
  (the existing `requestId`+`AbortController` currentness discipline, extended to
  the forward lane).

## 5. Keeping the page still

This is the whole trick, and it has to be exact:

| event | scroll handling |
| --- | --- |
| prepend a chunk above the viewport | `h0 = scrollHeight`; insert; `scrollTop += scrollHeight - h0`. Net visual displacement: 0 px. |
| append a chunk below the viewport | no scroll write. Nothing above moves. |
| trim rows entirely above the viewport | `scrollTop -= removedHeight` in the same frame. |
| trim rows entirely below the viewport | no scroll write. |
| late layout inside the slice (image, font, code block) | re-anchor: keep the first visible row at the same offset (`anchor.offsetTop - scrollTop` preserved). |
| reader is at the bottom and content is appended | `scrollTop = scrollHeight - clientHeight` (existing "stick to bottom" intent). |

Rules that keep those writes from fighting each other:

1. **Never trim inside the keep margin** (≈ 3–4 viewport heights each side). Trims
   happen where the reader is not looking, so their scroll compensation is
   invisible even when it is inexact.
2. **One scroll writer for this document.** Inserts, trims and stick-to-bottom all
   go through the same module; a second writer is how the existing
   `readerOwnsScroll` attribution got complicated (`app_transcript.js:966-1010`).
   Reader-driven scroll events stay attributed the same way they are today (wheel,
   touch, `j/k/d/u`, scrollbar grab); programmatic writes clear that attribution.
3. **Hard row cap** (safety net, ~400 rows) because rendering cost is per row, not
   per pixel. If the cap and the keep margin disagree (very tall rows), honour a
   minimum of ~1.5 viewports each side and let the cap win beyond that.
4. `overflow-anchor` is not usable as the mechanism (unreliable across engines);
   the arithmetic above is the mechanism.

## 6. The two ends of the conversation

The ends are not modes, they are the edges of the document where there is nothing
to fetch:

- `reachesLogEnd` — the slice's last row is the conversation's last event. Only
  here may a live event be appended, and only here is the in-flight turn (working
  bubble, subagent bubble, activity peek, optimistic prompt echo) rendered.
- `reachesLogStart` — nothing older to fetch; the older loader stops asking.

Handoff to the live transport must not lose rows. A fetch that establishes
`reachesLogEnd` must also hand over the byte position of that edge, because the
live stream's cursor may be ahead of what the fetch read (rows written during the
round trip would otherwise be dropped forever). Today `/messages/tail` returns
`live_cursor`; the forward-page response does not. Server change in §9.

While the slice does not reach the end, live events are not drawn (they are simply
not part of the rendered interval) — and, importantly, they are **not** marked as
rendered: the current code marks a dropped event as seen (`app_transcript.js:764`),
which is a lie that would make the forward fetch skip it. Recovery is by fetching
the log, which is authoritative.

## 7. What the user sees — and what disappears

- **The three questions from the previous draft dissolve**, because they were all
  questions about how to present the boundary:
  1. *the working bubble while reading history* — not a mode: it lives at the end of
     the conversation. When the end is in view it is there; when it is not, it is
     below. Nothing is hidden, hidden nothing is signalled, and the sidebar's busy
     badge already reports the agent while the reader is elsewhere.
  2. *page forward vs jump* — not a choice: scrolling down always pages forward,
     invisibly. The jump button/`G` stay as a convenience ("take me to the end"),
     never as the only way back.
  3. *"N new messages"* — not needed. New messages exist below; arriving at them is
     just scrolling.
- Nothing new is added to the chrome. No banner, no counter, no state chip.
- The one place a legitimate discontinuity remains is *deliberate* teleporting:
  opening a session (lands at the end), selecting a search hit, or a
  prev/next-neighbour jump to a distant message. Those are jumps by request, and
  both directions scroll continuously afterwards.
- **Send while reading history**: the reader's own message is the newest event, so
  the transcript follows it to the end (one fetch, then scroll). This is ordinary
  chat behaviour, not pagination. If silence is preferred, the only change is to
  not follow — say so and it flips.

## 8. What gets deleted

Not "what gets added" — the requirement is met mostly by removing the machinery
that exists to describe the boundary:

- the detached-window concept and `renderDetachedTranscriptWindow`;
- the `LIVE`/`BROWSING` view-state mode (`app_transcript_view.js:2-7,80,229-233`),
  which exists only to say "the reader is not at the tail";
- `renderedAtLiveTail` and its four setters — replaced by the two edge booleans,
  written only where the slice's content is set;
- `scrollToBottom({force,events})` and `markLiveTail()`: a scroll is a scroll;
- `jumpToLatest`'s claim-then-reload sequence (`app_message_history.js:446-470`);
- the 20-page cap and the "prepend, else detach" branch in
  `materializeNeighbor` (`app_chat_navigation.js:247-270`);
- the two trim helpers (`trimRenderedRowTargets`, `trimRowsBeforeViewportTargets`)
  in favour of one `trimOutside({keepAbove, keepBelow, rowCap})`;
- the 1 px / 48 px / 450 ms edge constants in favour of pixel margins;
- the dead options found on the way: `renderedAtLiveTail` in
  `app_message_flow.js:109` (no call site), `firstUnreadEventId`
  (`app_transcript.js:791`, no caller), `maybeAutoLoadOlder`
  (`app_message_history.js:269-273`, exported, unused).

## 9. Server work

1. **A forward page.** Symmetric with `messages/history`: `GET
   /api/sessions/<id>/messages/newer?cursor=&limit=` returning
   `{events, has_newer, live_cursor?}`. Implementation is the existing
   `iter_positioned_chat_events_forward` (`transcript_search.py:299`), which
   already reconstructs cross-window turn context so a forward chunk projects the
   same rows the tail projection would. (Interim alternative: reuse
   `messages/window?cursor&before=0&after=N`; it returns `has_newer` today but
   reads as a jump primitive, so a named forward verb is cleaner.)
2. **Right-edge cursor.** When the returned chunk reaches the log's end, include
   `live_cursor` = `encode_message_cursor(kind="live", pos=size)` so the live
   stream can be re-based without a second request. `read_chat_window_around`
   already stats the file (`transcript_search.py:453`).

No change to `tail`, `history`, `live`, `neighbor`.

## 10. Numbers and budgets

- Chunks: 200 rows older (endpoint max), 100 rows newer. Chained when the margin
  is still violated.
- Prefetch margin: ~2 viewport heights (≈ 2×800 px), adaptive downward if the
  observed fetch latency grows (lagging EWMA, same idea as the service worker's).
- Keep margin: ~4 viewport heights each side; hard cap ~400 rows.
- Budgets to hold in the acceptance test: **0 px displacement** across a prepend
  (measured, not argued); no visible pause at normal scroll speed (a 900 px/s
  gesture must never reach the edge with an empty margin); a 500-message history
  opens and scrolls both ways without a spinner.
- Cost: one HTTP GET per chunk; local server round trip is single-digit ms, so a
  two-viewport margin is many frames of slack.

## 11. Acceptance test

`scripts/docker_transcript_paging_verify.sh`, real browser, real session with
≥500 messages (Docker isolation per AGENTS.md; the live service is never probed):

1. Open the session (lands at the end). Scroll up continuously to ~400 messages:
   the paragraph under the cursor does not move at any point (assert scroll
   position of an anchor row before/after each chunk), and scrolling never stops
   before content is exhausted.
2. From 400 messages up, scroll down continuously: the transcript reaches the
   *actual* last message; the last rendered row equals the log's last event; no
   jump of the viewport at any point.
3. With the agent running and the reader 400 messages up, the working bubble is
   not present in the slice; on arrival at the end it is present, once, after the
   last message.
4. `G` / jump button land at the end from 400 messages up.
5. Send from 400 messages up: the prompt appears at the end with the answer
   below it, and nothing is inserted into the middle of the history.
6. Assert no `Loading` row is displayed in any of the above at normal scroll
   speed (throttle one profile to prove the degraded path still holds position).

## 12. Milestones

| # | scope | payoff |
| --- | --- | --- |
| M1 | slice descriptor (`startByte/endByte/reachesLogStart/reachesLogEnd`), delete `renderedAtLiveTail` + view-state mode, gate the in-flight turn and live appends on `reachesLogEnd`, delete the claim-then-reload | the reported bubble placement and the sticky stranded state are gone; scroll-down still stops at the slice edge |
| M2 | forward loader + server forward verb + right-edge live cursor; pixel triggers with prefetch/chain replacing the 1 px/450 ms scheme | scrolling down reaches the end; going down is no longer perceptibly different from going up |
| M3 | symmetric trimming (`trimOutside`) + exact scroll compensation + re-anchor on late layout; prefetch both directions | pagination becomes invisible; the acceptance test's displacement and stall assertions pass |
| M4 | Docker acceptance script, numbers tuned, AGENTS.md contract paragraph | evidence, and the invariant written where future work reads it |

M1 and M2 together remove the reported failure. M3 is what makes it *feel* like one
document rather than a load-on-demand list.

## 13. Risks and limits

- **Scrollbar thumb behaviour**: the slice's height, not the document's, is what
  `scrollHeight` reports, so the thumb is always near an extreme and moves when
  chunks are added. Inherent to windowed rendering without height estimation
  everywhere; it is the one artefact I do not plan to fix, and I will check in the
  browser that it reads as "chat" rather than as broken.
- **Very tall rows** (a huge code block, a video) make pixel margins correspond to
  few rows; the row cap and the 1.5-viewport floor are the guard, and the
  displacement rule (§5) is what keeps it correct.
- **Row-height instability** (late-loading images) is the main source of visible
  displacement; the existing image-dimension cache
  (`chatMarkdownHtmlCached` + localStorage) already stabilises most of it, the
  re-anchor-on-layout pass covers the rest.
- **Fetch latency spikes** degrade margin, not position. A stall at the edge
  remains possible on a bad link; it is the "unavoidable loading delay" the
  requirement allows, and it must never manifest as a jump.
- **Unverified in this pass**: the exact pixel thresholds and the browser
  behaviour of trimming during momentum scrolling; both are M3 work with the
  acceptance script as the arbiter. I have verified the mechanisms above by
  running the real modules in a Node VM with a stub DOM (no layout engine), which
  proves row identity/order, not geometry.

---

## 14. What shipped (deviations from the design above)

Implemented in this branch, with the requirement as the acceptance boundary.

**Server.** `GET /api/sessions/<id>/messages/newer?cursor&limit` (mirror of
`history`; skips the anchor row, reports `has_newer`, and mints `live_cursor` at
the bound log's end). `GET /messages/window` now also returns `live_cursor` when
its right edge is that end. Cursor decode is lenient like history/window, but
EOF of a *rotated* file never claims the tail: it reports `has_newer: true` and
no live cursor.

**Client.** The forward lane (`beginNewerLoad` / `appendNewerEvents`) appends
below the viewport, dedupes by message id, bounds the DOM from the side the
reader already passed, and sets the tail fact from `has_newer`.
`renderedAtLiveTail` remains the fact (renaming it would collide with
`committedHorizon`/`app_unread_ack` work that landed while this was being
written); it is now written only by content operations. `trimRenderedRows` only
ever removes rows entirely outside the viewport. Prefetch triggers are
`2 × clientHeight` from each edge, with a chain after every page. The in-flight
turn (working bubble, subagent bubble, peek) and the prompt echo are gated on the
fact. `attachTail()` is the one "go to the end" operation behind the jump
control, `G`, and send-from-history.

**Deviations from §§3–8, and why.**

1. *The two edge booleans* collapsed to the existing `renderedAtLiveTail`:
   `hasMore`/`historyCursor` already carried the older edge, and a second
   attachment flag would have duplicated a fact the unread-ack horizon also
   reads. Same semantics, less surface.
2. *The `LIVE`/`BROWSING` states were kept* and `LOADING_NEWER` was added beside
   `LOADING_OLDER`; deleting them would have churned the committed-horizon and
   unread-ack logic for no behavioural gain.
3. *Off-screen-only trimming replaced pixel keep-margins.* Stronger and simpler:
   a row that intersects the viewport is never removed, whatever the cap says.
4. *Forward paging stops at a rotated file's end* (empty page with
   `has_newer: true`) instead of continuing across files; the log projection has
   no multi-file paging primitive. The jump control still installs the bound
   tail. Recorded as a known limit rather than faked.

**Verification.** `tests/test_transcript_forward_paging.py` (prefetch margins,
append-below geometry, attach transition, in-flight-turn gating; plus the
integrated path: paging past the window cap detaches the tail and removes the
in-flight turn, and the page that ends the log brings it back),
`tests/test_messages_newer.py` (route contract incl. the rotated-file rule),
send-from-history ordering, and `scripts/docker_transcript_paging_verify.sh`:
a 700-message synthetic Pi session driven in a real browser, asserting
`A.start-at-live-tail`, `A.tail-out-of-dom`, `A.no-visual-jump` (≤3 px residual),
`A.no-working-row-at-depth`, `B.reaches-last-message`, `B.working-row-last`,
`B.no-visual-jump`, `api.messages-newer`, `jump.starts-detached`,
`jump.lands-on-live-tail`, and no page/console/HTTP errors. Measured on the
shipped tree: 0.38 px residual in both directions, downward scroll reaches `m700`
from a detached window, working row present only at the end.
