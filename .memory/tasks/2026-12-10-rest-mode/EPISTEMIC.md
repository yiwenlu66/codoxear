# Rest mode (2026-12-10)

## Phenomenon
Codoxear is turn-based, so the compulsion is the check-in loop (send → wait → sidebar → send), not screen time. Harm concentrates in a nightly window.

## Design (settled)
Gate entry, not features; never touch brokers/queues; bypass = server-enforced delay (180 s default) + typed reason, logged; one-tap re-arm; wind-down notice (30 min floor, urgent at 5); digest derived from the listing (never a prompt), shown as a dismissible lead-host card only for windows enforced since enablement; ledger records server starts inside the window and backward clock jumps instead of pretending to prevent tampering.

## Mechanisms that were load-bearing
- Server-side gate + 423, never client-only: the SW serves cached API reads, so the cache is the bypass unless purged (page chokepoint + SW network-first path).
- Deleting `codoxear-api-v1` also deletes cached `/api/me` → offline boot needs the non-sensitive schedule in localStorage (`codoxear.restSchedule.v1`), else "can't contact server".
- `first_enabled_ts` prevents a fake "last night" digest on first deploy; predicate is `end_ts > first_enabled_ts` (a mid-window first night still earns its digest).
- Deploy gate must accept the rest screen (API-confirmed phase closed) — otherwise every nighttime auto-update reports failure.

## Unverified / open
- Whether a 3-minute delay actually suppresses the minority's impulse; measure bypass rate per night over two weeks.
- Quiet-hours TTS: suppressed at the push/narration gate, not by a separate schedule.
