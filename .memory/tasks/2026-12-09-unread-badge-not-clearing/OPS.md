# 2026-12-09T00:47Z — live data read (read-only)
Read `~/.local/share/codoxear/session_unread.json`, `socks/*.json`, Pi session logs. Live
deploy = HEAD 11a865b8 (worktree `~/.local/share/codoxear/deploy`), service restarted
2026-12-08 16:53 CST. Store epoch 1796630309 = 2026-12-07 07:57Z (feature introduction).
Unread > 0 at that moment: `cosmos_ar` 2 (later 8), `pi-acp-bridge` 1, `agent-cache` 1.
Most idle sessions sit at `read_off = size - <one session_info row>` (last ack predates the
2026-12-08 08:29 name-projection reconcile), i.e. no ack since they were last opened.

# 2026-12-09T00:52Z — server-side replay against the live data
Copied `session_unread.json` to /tmp, built `UnreadRegistry`, then for every live session:
`advance_session` -> `acknowledge(pos=file size)` -> `advance_session`.
Result: count 0 after ack for all 24 live sessions, `applied=True` (one `False` where the
count was already 0). Conclusion: an ack at the tail always clears; the count is not stuck
server-side.

# 2026-12-09T00:55Z — instrumented real-Chromium run
Scratch copy of `scripts/docker_unread_badge_verify.{py,cjs}` in `/tmp/unread_probe/`.
The staged `codoxear/static/app_unread_ack.js` is rewritten (diagnostic only) so every
`window.__ackLog` entry records the rejecting gate (source line), `isAtLiveTail()`,
`renderedAtLiveTail`, catalog count, slot state, horizon and `restoringAnchor`, plus every
POST and its `{ok, applied}` reply. Run: `python3 /tmp/unread_probe/docker_trace.py --working-tree`.
Artifacts `/tmp/codoxear-unread-badge-results.3z2_i1az/`.

Observations:
- T1 (switch in, saved position = tail): 1 POST, `applied:true`, count 1 -> 0, badge gone.
- T2 (saved position = anchor 900px above bottom): 0 POSTs for 4s; rejects at line 113
  (`atTail:false`, `rendered:true`, `count:1`, horizon present); newest row 1405px below the
  viewport top in a 642px viewport; count stayed 1 through 4s of polling; wheel to bottom ->
  POST -> `applied:true` -> 0.
- T3 (saved position older than the 24-event tail page): restore opened a detached window
  (`rendered:false`, 15 rows, showing historical answer 15); rejects at line 112 while
  materializing then line 113; 0 POSTs; jump-to-latest -> fresh tail -> POST -> 0.
- T4 (same stuck state, then Playwright `reload()`): page lands with gap 0, count 0, badge
  absent within 500ms — the in-memory position map does not survive a reload.
Note: an earlier T4 used `page.goto(base + '#session=alpha')` while already on that URL, which
is a same-document navigation and therefore not a reload; corrected with `page.reload()`.

# 2026-12-09T01:10Z — notification of other rejected candidates
Full logs also show transient rejects at line 145 (`!hasUnread && !hasUnackedFinal`) and 136
(cursor already acked) after successful posts; no durable rejection other than the geometry
gate appeared.

# 2026-12-09T02:05Z — implementation and verification (product rule changed by user)
Edited `codoxear/static/app_unread_ack.js` (selection permit + captured switch horizon),
`docs/unread-replies.md` (rule text), `tests/test_unread_ack.py` (new switch test),
`scripts/docker_unread_badge_verify.cjs` (old-rule step replaced; downstream labels updated),
rebuilt `codoxear/static/dist/app.bundle.js`.
- `python3 -m pytest tests/test_unread_ack.py -q` -> 9 passed.
- Full suite: 8 pre-existing failures (test_form_typography_roles x6, hint-mode coverage,
  pi receipt) reproduce with the same files stashed; 3377 passed.
- `python3 scripts/docker_unread_badge_verify.py --working-tree` -> PASS, all steps.
- Scratch probe (`/tmp/unread_probe`): T2/T3 clear on switch (1 POST), T4 reload timeline 0.
