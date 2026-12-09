# Attachment uploads: consistency and recovery

Attachments stage files only. Sending a prompt remains an explicit, separate
operation; upload retries, status recovery and cancellation never send prompts.
These contracts address concrete consistency and interruption gaps. They do not
establish the cause of a previously reported cellular/Tailscale upload failure.

## HTTP API

`POST /api/sessions/<id>/inject_file` accepts either:

- `Content-Type: application/octet-stream`, a raw binary body with known
  `Content-Length`, `X-Codoxear-Upload-Id`, and `X-Codoxear-Filename` containing an
  `encodeURIComponent`-encoded filename; or
- the legacy JSON `{filename, data_b64, upload_id?}` representation.

The browser uses the raw Blob path, avoiding base64 expansion. The normal file
limit remains 16 MiB (subject to server configuration); oversized/HEIC images may
be converted client-side before transfer. Transfer framing must be fixed-length
and unambiguous. Invalid framing, oversized bodies, incomplete bodies and early
route/auth rejections close the HTTP/1 connection if bytes remain unread.

Identified operations return `ok`, `upload_id`, `state`, `active` when committed,
optional `attachment`, and the current attachment resource:

```json
{"attachments": [], "pending_attachment": false, "attachments_revision": 12}
```

`GET /api/sessions/<id>/attachments/upload-status?upload_id=<id>` returns state
`absent`, `pending`, `committed`, `failed` or `cancelled`. An unknown ID is
`200/absent`; an unknown session remains 404. This is a verification read: the
browser requests `cache: "no-store"`, the service worker passes it through, and
the server returns `Cache-Control: no-store`, including validation errors.

`POST /api/sessions/<id>/attachments/upload-cancel` takes `{upload_id}`. Cancelling
an already committed upload removes its active attachment without resurrecting
it on a later retry. List/delete/clear routes return the same current resource.
Public responses omit server filesystem paths.

### Sending staged attachments without text

Direct Send accepts an empty or whitespace-only `text` only when
`allow_pending_attachment` is set and the coordinator's staged-file snapshot
contains entries. The legacy pending flag alone is not a file. The broker
receives just the generated attachment references with no final newline; the
journal stores that committed text and the paths separately from the empty
display text. The pending transcript row shows the attachment count until the
backend log supplies the file references for normal image/link rendering.

If a send is *proven* undelivered after acknowledgement (a blocking dialog owned
the keyboard at injection, or Pi's editor still holds the submission), the browser
retracts the pending row and recovers typed text and review comments as usual.
Files are not automatically restaged; the retry notice asks the user to reattach
them. A send the broker could not confirm is a different state: the pending row
stays, marked "not confirmed", and nothing is retracted — silence is not proof of
failure. The queue continues to carry text only.

## Identity and commit boundary

One random upload ID names one logical selected file and is reused for every
retry. The server grants one active writer per ID. A committed identity points
to its durable result, including after removal or send consumption, so replay
cannot stage a duplicate. Incompatible reuse is rejected. Identity records are
retained with the session resource; there is currently no per-ID expiry or
bounded tombstone pruning. Explicit session deletion removes the resource.

File staging and durable resource publication precede the success response.
Persistence writes a temporary envelope, fsyncs it, atomically replaces the
resource file and fsyncs the parent directory. A directory-fsync failure after
replacement is an uncertain durability outcome, not permission to delete bytes
referenced by the published envelope. Send consumption targets the captured
attachment IDs: an upload that arrives during a send remains staged.

A lost upload response is therefore not a failed commit. The client first looks
up the same ID through the verification endpoint. Committed results reconcile
immediately; retired committed results stay removed. Absent/retryable failures
permit a same-ID retry, with at most two POST attempts per automatic run.
Pending replies permit three status polls with short backoff, never another
independent writer. Status reads have a 15-second complete-response budget;
upload POSTs have no arbitrary short total timeout.

A failed status lookup leaves a persistent **Upload outcome unknown** chip with
its reason, Retry and Cancel. The File is retained in memory for recovery;
Retry checks status before uploading again. Switching sessions aborts local
work without posting identified cancellation; switching or reloading discards
unfinished local File bytes and their recovery operation. An attachment already
committed on the server may appear through a fresh catalog when returning.
Explicit × cancellation uses the identified cancellation endpoint. These are
not resumable/chunked transfers: a pre-commit interruption retries the whole file.

## Revision authority and reload

`attachments_revision` is a nonnegative server-generated monotonic value for the
session's list and pending flag. It is a hybrid logical clock: wall-clock
milliseconds with a `previous + 1` floor, and a resource created on demand starts
at the store clock. Registration, removal, clear, pending changes and
consumption advance it; an empty list retains its revision. The catalog
reconciles these fields together, rejecting older revisions while allowing
unrelated session status fields to refresh normally. A later deletion wins; list
unions and monotonic counts are not used.

The clock is what makes the ordering survivable. A counter that only incremented
restarted at 0 whenever the envelope was lost — a replaced file, a restore, an
older server that only understands the legacy list format, or a host test run
that wrote the developer's live application directory. Browsers keep the last
revision they acknowledged (the catalog guard plus the localStorage checkpoint),
so a restarted counter wedges every open tab: uploads commit server-side while
the chip is dropped (`upload already removed or sent`), and every send answers
409 until the counter climbs back past the browser's copy. A lost envelope can no
longer produce a revision below one already issued.

Two consequences deserve their own rules:

- A **live response may supersede a stale local copy.** When the browser's copy
  is exactly the one a caller read before its request left (`supersedesRevision`),
  a lower revision proves the server's counter regressed, not that the answer is
  older, so the answer is applied. Listings and overlapping requests never
  qualify, which is what keeps an older cached payload from erasing an
  acknowledged attachment.
- A **pending-attachment 409 self-heals.** The browser re-reads
  `GET /api/sessions/<id>/attachments` with `cache: "no-store"`, installs it, and
  offers Send with the attachment / Discard the attachment / Cancel. Typed text
  stays in the composer in every branch; discard clears only the server list.

## Upload progress

`fetch()` reports no request-body progress, so `api()` accepts an opt-in
`onUploadProgress` (+ `onUploadSent`) for raw-body requests and implements it with
`XMLHttpRequest.upload.onprogress` behind the same response, error, abort,
`no-store` and transport-reporting contract. Only the upload POST uses it.

The pending chip is the only evidence a slow transfer is alive, so it renders
measured bytes: a `compressing` phase with no byte count, `uploading` with
`NN% of SIZE` and a progress fill, `confirming` once the response headers arrive
(the server's commit reply is not the upload), and `checking upload` while a lost
outcome is reconciled. Samples are coalesced to one chip write per animation
frame, so the tray is never rebuilt mid-upload. A Send refused because an upload
is in flight names the transfer and its progress instead of a bare phase word.

The browser stores a best-effort metadata-only checkpoint in localStorage under
`codoxear.attachment-resources.v1`, keyed to session ID and broker `start_ts`.
This prevents an older HTTP cache from erasing acknowledged attachments after
reload without leaking state across a reused broker ID. Limits are 100 session
resources, 32 KiB per resource and 256 KiB overall. Storage denial/eviction means
reload protection is best effort; normal live revision reconciliation remains.

Server `staged_attachments.json` now writes a version-2 envelope:

```json
{"version": 2, "sessions": {"session-id": {"revision": 12, "pending": false, "uploads": {}, "attachments": []}}}
```

Legacy session-to-list maps remain readable and acquire revision 0; subsequent
writes publish v2. The v2 aggregate becomes the list/pending/revision/identity
authority rather than combining stale detached snapshots. Persisted `pending`
upload records become retryable failures on restart because their writer no
longer exists. Committed identities and revisions survive restart and session
remap. Downgrading to a server that only understands the old list format is not
a supported in-place storage migration. Use the explicit downgrade procedure
below instead of simply deploying an older commit.

### Downgrade procedure (operator action, not automatic deployment)

1. Before rollback, require **no outstanding `remap_intents`** in
   `session_snapshot.json`. Finish or explicitly resolve any pending identity
   transfers using the new server, then stop **only** `codoxear-server.service`;
   leave brokers and agent processes running. Close browser tabs or otherwise
   prevent new staging mutations. Older readers discard these intents and can
   sweep a source queue before its transfer completes; exporting attachment
   lists alone does not make such a rollback valid.
2. Back up the complete application state directory, including
   `session_snapshot.json`, `staged_attachments.json`, `pending_attachments.json`, and `uploads/`, with
   restrictive permissions. Keep this original v2 backup unchanged.
3. From the new-code checkout, run
   `python3 scripts/export_legacy_attachments.py <backup>/staged_attachments.json <new-export-directory>`.
   The tool refuses an existing output directory and never edits its input.
   It checks the sibling `session_snapshot.json` when present and refuses
   non-empty or malformed `remap_intents`; supply the complete stopped-server
   backup, not an attachment-only copy that would bypass that check. The export
   never replays or migrates transfers. Inspect the exported lists and confirm
   every referenced upload file remains.
4. While the server is still stopped, install the exported
   `staged_attachments.json` and `pending_attachments.json` into the application
   state directory with the same owner and mode 0600. Keep the existing upload
   files; the export does not relocate them.
5. Deploy the chosen reviewed older snapshot through `scripts/deploy.sh` (which
   starts the server). Check the staged files before permitting sends/uploads.

Old code loses upload deduplication, committed-ID retirement and revision
ordering. Discard old browser upload retries and reload clients after downgrade.
Re-upgrading cannot recover identity outcomes lost during old-code writes. Do
not restore an earlier v2 envelope over later old-code mutations: that would
undo real attachment changes. Preserve both snapshots for manual recovery.

## Cache delivery and connectivity

A cached payload establishes data freshness, not server unreachability. Slow
cache fallback and locally chosen deadlines do not by themselves light an
unavailable indicator. Browser link loss and actual transport/body failures are
separate evidence. Caller cancellation does not count as outage evidence.

Equivalent finite network-first reads coalesce through full body consumption.
The worker bounds retained reads (8), background reads (3), cache reads (8) and
cache writes (4), and applies per-key refresh backoff. Late healthy responses
can refresh caches; cache write faults do not invalidate a valid live response.
Streaming/range/live routes retain their passthrough behavior. No-store status
reads never reconcile against an offline cache. File-path completion queries
are live, ephemeral reads: they bypass offline caching so cancellation controls
the native request rather than retaining obsolete queries in the read pool.

## Verification

For the unfiltered unit suite, run
`CODOXEAR_UNIT_VERIFY_IMAGE=<test-image> scripts/docker_unit_clone_verify.sh upload-robustness-integration`.
The image must provide git, Python, pytest, tinycss2, Node and esbuild. The runner
bundles a real branch ref, explicitly clones that branch, asserts its exact HEAD
and prints cloned Python/helper paths plus source/VM hashes before running
pytest. Optional arguments after the branch select focused pytest cases. This
avoids both raw-SHA empty bundles and accidentally testing an image's old code.

Run `scripts/docker_upload_robustness_verify.sh <commit>` with Docker and
agent-browser installed. It uses the standard `codoxear-iso3:latest` sandbox
image; set `CODOXEAR_UPLOAD_VERIFY_IMAGE` to a compatible Python application
image if that base is unavailable. `CODOXEAR_UPLOAD_VERIFY_PORT` chooses the
loopback browser port (default 19881; 8743 is forbidden). The harness serves a committed snapshot in an owned
container behind a test-only HTTP proxy; it requires no provider credentials.
It observes a trusted paperclip-button click and the resulting production
file-input click before agent-browser assigns the files. This verifies the
activation path; the harness does not observe an operating-system chooser
dialog. It uses the real input events, raw HTTP body, production catalog and worker,
truncated committed responses, failed status reads, partial request bodies and
slow catalog responses. JSON metadata, screenshots and server logs are retained
under `/tmp/codoxear-upload-results.*`; file contents and auth cookies are not
written to diagnostic logs. A read-only fake broker records every mutating
command and the driver requires zero commands. The fixture validates staging
and recovery mechanics, not real provider execution or an iPhone radio path.
