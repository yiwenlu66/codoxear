# Epistemic model — verified send verdict

## Phenomenon
Idle-origin sends are frequently "returned" to the composer (toast *prompt did not reach
the backend*) and then the same prompt shows up as a delivered turn seconds later.

## What the evidence established
- The transport path never fails in this deployment: `~/.local/share/codoxear/send_journal`
  held 738 outcome rows, all `ack`, zero `commit_unknown`/`error`. So the give-back is the
  broker's `send_verdict`, not the browser's POST `catch`.
- Old rule: latch settles when no *turn* row appears within `BUSY_QUIET_SECONDS` (3s; 15s
  only while `backend_turn_activity_seen` is false, i.e. one send per broker process).
  Silence then published `undelivered`.
- Every evidence channel (log user row, Pi `message_start` receipt, TUI hints) fires at the
  same physical event: Pi's agent loop starting, i.e. after cold preflight. Measured
  receipt latency for the last send of each live session (digest-verified): 31 sends at
  0.05–0.5s, 10 at 1.9–2.8s, 4 at 3.1–4.5s, tail to tens of seconds. ~1 in 8 sends has
  positive evidence arriving after the 3s window. The threshold sat inside the mode.
- The message that opened this task got its receipt at +3.6s (saved only by the 15s
  first-send window). OPS.md has the measurement scripts.

## Mechanism (why no timeout can fix it)
"Swallowed" and "still in preflight" have the same observable: no evidence yet. A timeout
rule's false-positive rate is exactly P(preflight > window), which is unbounded and not
under our control. Therefore the give-back must key on *positive* evidence of failure.

## Positive evidence available
- Pi extension API `ui_prompt_start` / `ui_prompt_end` (blocking `ctx.ui.*` prompt) —
  a send injected inside an open span goes to the dialog, not the agent loop.
- Pi `ctx.ui.getEditorText()` — a submit clears Pi's editor; text still there after the
  quiet window proves the submission never happened.
- (Existing) `message_start` receipt is positive evidence of *accepted* — it holds the
  latch, unchanged.
- Non-Pi backends: none. Fail closed → `unconfirmed` only.

## Claim now justified (implemented and unit-verified)
Publishing `undelivered` requires positive evidence; silence may only publish
`unconfirmed`, which must be non-destructive because the echo is a *pending* row that
`takePendingUserMatch` already replaces with the truth when the row lands.

Second invariant, forced by deployment: server and brokers are separate processes, the
deploy restarts only the server, and rollback exists. So the verdict must be safe in both
skew directions — a schema-1 broker's reasonless `undelivered` is downgraded by the server
to `unconfirmed`, and a new broker withholds `unconfirmed` from a schema-1 peer (which
retracts on any `undelivered`). The value vocabulary is therefore *server-validated*, not
just broker-authored.

## Open question
Whether Pi's core (non-extension) TUI gates — e.g. the 0.82 deprecation warning the docker
repro uses — leave the text in the editor (then `editor_holds_text` catches them) or
discard it (then only `unconfirmed` is honest). The docker gate records which happens; the
expected answer is "discard", so that class stays unconfirmed and recovery is `↑` recall.

## Deliberately not done
- Broker-side re-submission after a verified swallow (would be strictly better than
  handing text back, but it can double-send if a detector is ever wrong; a later step).
- A positive detector for Codex/Claude Code (no in-process API; PTY screen parsing is not
  worth its fragility). They publish `unconfirmed` only.
