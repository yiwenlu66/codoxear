# Verified send verdict: return the prompt only when non-delivery is proven

## User report
"When I fail to send a message to the underlying broker, the message gets returned to the
composer: expected. But the error happens too frequently. Often, after the message gets
returned and a few seconds later, the message gets confirmed by the broker. Can we only
return when delivery is verified failed?" → then "go implement".

## Required outcome
The browser must never retract an optimistic prompt echo and rewrite the composer draft
on the strength of silence. A give-back is allowed only when the broker holds positive
evidence that the submission did not reach the backend's agent loop. Sends with no
evidence become a non-destructive "unconfirmed" state (echo kept, marked, recallable),
never a draft restore.

## Constraints
- No new polling loops; the broker's existing 0.25s idle sweep stays the only clock.
- Non-Pi backends have no positive detector: they publish `unconfirmed` only.
- Fail closed: a missing/old bridge, a failed probe, or an oversized editor read must
  produce "no evidence", never a verdict.
- Existing contracts preserved: busy projection, receipt/latch acceptance, journal,
  ↑ recall, listing-row mirroring, single-writer state rule.
- Behavioral verification only (no source-string tests). Docker for the end-to-end gate.

## Acceptance
1. `_mark_busy_state_idle` without positive evidence publishes `verdict: "unconfirmed"`
   and a draft restore cannot happen for it.
2. Pi: a send injected while a bridge-reported UI prompt span is open publishes
   `verdict: "undelivered", reason: "ui_prompt"`.
3. Pi: silence whose editor probe still holds the submitted text publishes
   `verdict: "undelivered", reason: "editor_holds_text"`.
4. Pi: silence with an empty editor publishes `unconfirmed` (consumed, not failed).
5. Browser: `unconfirmed` marks the pending echo, keeps it, and leaves the draft alone;
   `undelivered` keeps today's retract + restore.
6. `scripts/docker_undelivered_send_verify.sh HEAD` passes with the new semantics.
