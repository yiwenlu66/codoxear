# Rest mode contract (server <-> client)

The product: a nightly window during which Codoxear cannot be used. Agents/brokers/queues/unattended
keep running untouched; only the human's access is removed. Emergency bypass = request, wait a
server-enforced delay (default 180 s), type a reason, unlock. Unlocks are logged and shown in the
morning digest. Going back to rest after an emergency is one tap.

## Configuration (env only, no UI)

- `CODOXEAR_REST_WINDOW="HH:MM-HH:MM"` — server local time, may wrap midnight (`00:00-07:00`,
  `23:30-06:45`). Unset/empty → feature off (`enabled: false`, nothing gated). Malformed or
  start == end → raise at server startup (fail loudly, never silently disable).
- `CODOXEAR_REST_WARN_MINUTES` — wind-down lead time, default 30. Values < 30 → startup error
  (user rule: at least 30).
- `CODOXEAR_REST_UNLOCK_DELAY_SECONDS` — default 180, must be ≥ 1 (tests use small values).

Window instances are computed by combining the local date with HH:MM as naive local datetime →
epoch (`time.mktime` semantics). A window instance is identified by its `start_ts` (int epoch s).

## Phases (computed from wall clock `now`)

- `off` — no window configured.
- `closed` — now ∈ [start, end) of a window instance and no unlock recorded for that instance.
- `unlocked` — now ∈ [start, end) and an unlock is recorded for that instance.
- `wind_down` — now ∈ [start − warn, start) of the next instance.
- `open` — otherwise.

## Persistent state: `<app_dir>/rest_mode.json` (atomic writes, durable across restarts)

Holds: the unlock record keyed by window start (`unlocked_at`, `reason`), the pending unlock
request (`window_start`, `requested_at`), a ledger (cap 200 entries, newest last), `last_seen_ts`,
`first_enabled_ts` (set once on first run with a window configured; backfilled to now at load if
missing; never overwritten), and dismissed digest window starts. Shape is the implementer's choice.

Ledger entry: `{ts, kind, window_start, reason?}` with kinds:
`unlock_request`, `unlock`, `rearm`, `server_start` (server started while phase was `closed` —
evidence of a restart during rest), `clock_back` (wall clock observed > 120 s earlier than
`last_seen_ts`).

## HTTP API

All `/api/rest*` routes require auth (401 otherwise) and are never gated.

### Rest state object (`RestState`)
```json
{
  "enabled": true,
  "phase": "open|wind_down|closed|unlocked|off",
  "now": 1765400000.0,
  "window": "00:00-07:00",
  "warn_minutes": 30,
  "unlock_delay_seconds": 180,
  "current": {"start_ts": 0, "end_ts": 0} ,          // null unless phase closed/unlocked
  "next":    {"start_ts": 0, "end_ts": 0},           // first instance with start_ts > now
  "upcoming": [[start_ts, end_ts], ...],             // current (if any) + all instances starting within 8 days
  "unlock":  {"unlocked_at": 0, "reason": "..."},    // null unless phase unlocked
  "request": {"requested_at": 0, "ready_at": 0, "expires_at": 0}  // null unless a valid request for the current instance
}
```
When disabled: `{"enabled": false, "phase": "off"}`.

### Routes
- `GET /api/me` → `{"ok": true, "rest": RestState}` (existing route, extended).
- `GET /api/rest` → `RestState`.
- `POST /api/rest/unlock/request` (empty body allowed; must still consume the body) — only when
  phase `closed`, else 409 `{error, rest}`. If a non-expired request for the current instance
  exists, return it unchanged (idempotent across reloads/devices; does NOT restart the countdown).
  Otherwise create: `ready_at = now + delay`, `expires_at = ready_at + 600`. Ledger `unlock_request`.
  Returns `RestState`.
- `POST /api/rest/unlock` `{reason}` — requires phase `closed`, a request for the current instance
  with `ready_at <= now < expires_at`, and `reason.strip()` ≥ 3 chars. Failures → 409
  `{error: "not_ready"|"no_request"|"expired"|"reason_required"|"not_closed", rest}`. Success:
  records unlock for this instance, clears request, ledger `unlock` with reason. Returns `RestState`.
- `POST /api/rest/rearm` — only when phase `unlocked` (else 409). Removes the unlock, ledger
  `rearm`. Returns `RestState` (now `closed`). One tap; no confirmation.
- `GET /api/rest/digest` → 
  ```json
  {"show": bool, "window": {"start_ts","end_ts"}|null,
   "ledger": [entries with ts in [start - warn, end]],
   "sessions": [{"session_id","display_name","agent_backend","state":"running|waiting|idle",
                 "updated_ts","unread_count","queue_len"}]}
  ```
  The digest covers the most recent window instance that has ENDED. `show` is true iff enabled,
  phase ∈ {open, wind_down}, that window ended after `first_enabled_ts` (`window.end_ts >
  first_enabled_ts`), that window is not dismissed, and the next window has not started. Windows
  that ended before `first_enabled_ts` return `show: false` with empty `sessions` and `ledger`
  (without listing sessions).
  `sessions` = listing rows (`manager.list_sessions()`, broker sessions only) whose `updated_ts >=
  window.start_ts`, newest first; `running` = busy, `waiting` = not busy and unread_count > 0,
  else `idle`. Pure read: no prompt injection, no broker call beyond what listing already does.
- `POST /api/rest/digest/dismiss` `{window_start}` → records dismissal, returns `{ok: true}`.

### The gate
In `server_handler.py` `do_GET`/`do_POST`/`do_DELETE`, after the URL-prefix strip and before any
API routing: for paths starting with `/api/` other than `/api/me`, `/api/login`, `/api/logout`,
`/api/rest`, `/api/rest/...`, and `/api/hooks/notify` (machine hook from agents — must keep working),
when the request is authenticated and phase is `closed` → respond
`423 {"error": "rest", "rest": RestState}` (consume/discard the request body first or close the
connection; HTTP/1.1 keep-alive invariant). Unauthenticated requests fall through to normal 401
handling. Static assets and `/` are never gated (the client renders the rest screen).

The SSE `/api/sessions/<id>/live` stream that was opened before the window must end when the phase
becomes `closed` (check in the stream loop; close the stream).

### Notifications / voice
While phase is `closed`, `VoicePushCoordinator` must not send web push and must not narrate or
summarize final responses (mark ledger fields skipped with reason rest; no LLM call). Inject a
`rest_closed: Callable[[], bool]` dependency; do not import server globals inside voice code.

## Client

- `app.js` boot: `/api/me` live response with `rest.phase === "closed"` → render the rest screen
  instead of the app. If the `/api/me` response is stale (served from the SW cache, see
  `apiResponseStale`) and `rest.enabled` and `Date.now()/1000` lies inside any `upcoming` window →
  render the rest screen in its offline variant (no unlock control; "Reconnect to unlock").
- `app_api.js`: any response `423` with `obj.error === "rest"` invokes a registered handler exactly
  once per lock: tear down the app (`cleanupActiveApp`), delete the `codoxear-api-v1` cache from the
  page (`caches.delete`), render the rest screen.
- `service-worker.js`: a network response with status 423 for an API request → delete
  `codoxear-api-v1` (passes the 423 through; never caches it).
- Rest screen (new module, e.g. `app_rest.js`): calm, no session data, no counts. Text: resting
  until HH:MM; agents keep running, nothing is lost. "Emergency unlock" → POST request → button
  dead with visible countdown to `ready_at` → reason input + Unlock → success renders the app.
  Shows expiry ("request expired — start again"). At `current.end_ts` it re-checks `/api/me` and
  renders the app. Uses design tokens only (no color literals), theme-agnostic.
- In-app banner (same module): `wind_down` → quiet strip "Rest starts at 00:00 · 28 min"; ≤ 5 min
  → louder variant "Rest in 4 min — send your last instruction". `unlocked` → "Rest unlocked: <reason>
  · Back to rest" button → POST rearm → rest screen. Hidden when `open`. Driven by a local timer
  plus `/api/rest` refresh (≥ every 5 min and at boundaries). At `next.start_ts` the client fetches
  `/api/rest`: live `closed` → lock; live `unlocked`/`open` → continue; failed or stale → lock locally
  (offline variant).
- Digest card: dismissible card pinned above the session list in its own host (like the snapshot
  restore row — NOT inside `#sessions`, whose children the sessions controller owns). Collapsed:
  one line ("Overnight: 3 sessions active · 1 waiting on you · 1 unlock"). Expanded: per-session rows
  (name, state, last activity time; click selects the session) and ledger lines (unlock with reason,
  server restart during rest, clock moved back). × dismisses (POST). Never a modal, never blocks
  sends. Fetched at app render and when the banner observes phase leaving closed/unlocked.
