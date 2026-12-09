# OPS — verified send verdict (append-only, timestamps local)

## 2026-11-23 21:5x — evidence that the return is not a transport failure
- Counted `~/.local/share/codoxear/send_journal/*.jsonl`: 739 submit rows, 738 outcome
  rows, **all `ack`**, zero `commit_unknown`/`error` (Oct 14 → Nov 23). So the browser's
  POST `catch` never ran; the give-back is the broker's `send_verdict`.
- `commit_unknown_sends.json` = `{}`; all `session_drafts.json` entries empty.

## 2026-11-23 22:0x — why 3 s is the wrong threshold (measured)
Script: match each journal submit to the Pi transcript's user row (same text), then to the
bridge receipt (`pi-active-sessions/<sid>.json.receipt`) when its digest matched.
- Row latency, idle-origin-only heuristic (previous row = assistant final): 333/425 < 1 s,
  30/425 1–3 s, **62/425 (14.6%) >= 3 s**.
- Receipt latency, last send of each session, digest-verified: 31 sends 0.05–0.5 s,
  10 at 1.9–2.8 s, 4 at 3.1–4.5 s, tail ≥ 12.8 s (2 entries > 180 s are stale-receipt
  artifacts). ⇒ ~1 in 8 sends has evidence after the 3 s window.
- The prompt that opened this task: journal submit 21:48:12.135, receipt mtime
  21:48:15.733 (+3.60 s); it survived only because a cold process's first send gets the
  15 s window.
- Root mechanism: receipt, log user row and TUI working hint all fire when Pi's agent loop
  starts, i.e. after cold preflight (~2–4 s here, jev-auto routing), so silence cannot
  distinguish "swallowed" from "still preflighting".

## 2026-11-23 22:2x — implementation
- `broker_turn_state.py`: `latch_quiet_seconds()` factored out; `arm_send_latch(ui_prompt_open=)`
  records `send_latch_text` + `send_latch_ui_prompt_at_send`; `undelivered_evidence()` +
  `editor_still_holds_text()`; `_mark_busy_state_idle(editor_text=)` publishes
  `undelivered` (+ `reason` ∈ {ui_prompt, editor_holds_text}) only on proof, else
  `unconfirmed`/`silence`; `send_verdict_for_peer(peer_schema)`.
- `broker_control.py`: `probe_input_state` injected; probe runs before the state lock;
  all new latch fields restored on inject failure.
- `broker.py`: `_probe_pi_input_state`, `_probe_editor_before_judging` (probe only after
  the quiet window elapses, once per latch), audit lines
  `send-latch: editor probe …` / `send-verdict: …`.
- `pi_bridge_control.py`: `bridge_input_state()` + `PiInputState`; response-bounded editor
  cap 16384 chars.
- `pi_active_session_bridge.ts`: `ui_prompt_start`/`ui_prompt_end`, op `input_state`,
  BRIDGE_VERSION 6, feature `input-state`.
- `session_runtime.py`: parser accepts both verdicts + `reason`, downgrades a
  reasonless/`silence` `undelivered` (schema-1 broker) to `unconfirmed`, ignores unknown
  verdict words (protocol extension), raises on structural damage.
- `session_control.py` asks `{"cmd":"state","verdict_schema":2}`; broker/sessiond withhold
  an unverified verdict from schema-1 peers (a rollback keeps working, minus retractions).
- Frontend: `app_message_flow.js` branches on the verdict; `app_transcript*` add
  `markPendingUserUnconfirmed` (store flag + `data-unconfirmed` + `.pendingNote`);
  `app.css` styles the note.
- Tests: new `tests/test_pi_bridge_input_state.py` (bridge op end-to-end in node + broker
  probe policy + fail-closed cases); updated broker/server/sessiond/frontend tests.
- Full suite (`env -u CODEX_WEB_PI_BRIDGE_PID -u CODEX_WEB_PI_ACTIVE_SESSION_FILE`):
  3396 passed, 7 failed — all 7 reproduce on a clean HEAD worktree
  (`test_form_typography_roles` ×6 "(hover: none)" harness gap, `test_hint_mode_coverage`
  ×1 `draftUndoBtn`), so no new failures.

## 2026-11-23 22:4x — docker gate
`scripts/docker_undelivered_send_verify.{sh,py}` re-aimed (delegated to a subagent, then
reviewed): gate-swallow scenario must yield `unconfirmed` + marked row + untouched draft;
new scenario opens a real `ctx.ui.confirm` via a test extension and must yield
`undelivered reason=ui_prompt` + restored draft.

## Environment notes
- This agent shell leaks `CODEX_WEB_PI_BRIDGE_PID` / `CODEX_WEB_PI_ACTIVE_SESSION_FILE`
  from the parent broker, which routes bridge node harnesses to the *external* registry
  and makes `message_start` receipts land in `~/.local/share/codoxear/external`. Always
  run the suite with those two variables unset.

## 2026-11-23 23:0x — two corrections made during self-review
- Editor comparison tightened from `sent in editor` to normalized **equality**: a short prompt
  ("ok") would otherwise match the user's next, longer draft sitting in Pi's editor and turn a
  live send into a verdict. `tests/test_broker_send_verdict.py::test_editor_holding_different_text_is_not_proof`
  pins both directions.
- Wire skew handled explicitly, because a deploy restarts only the server while brokers keep the
  previous release (and rollback exists): the state request carries `verdict_schema: 2`;
  `send_verdict_for_peer` withholds an unverified verdict from a schema-1 peer, and
  `broker_send_verdict` downgrades a schema-1 broker's reasonless `undelivered` to
  `unconfirmed` and ignores an unknown verdict word instead of raising. Without this, a
  rollback (old server + new broker) would raise inside `get_state` and break Pi sends.
- Consuming a pending echo now retires its mark (`consumePendingUserIfMatches` removes
  `data-unconfirmed` and the `.pendingNote`), otherwise a *delivered* prompt would keep showing
  "not confirmed" forever. VM test: `test_chat_transcript_runtime.py::test_consuming_a_pending_echo_retires_its_unconfirmed_mark`.
- Docs updated with the split: `AGENTS.md` (two bullets: the recovery contract, and the bridge
  proof + wire versioning), `.memory/project/ARCHITECTURE.md`, `README.md`,
  `docs/attachment-upload-robustness.md`.
