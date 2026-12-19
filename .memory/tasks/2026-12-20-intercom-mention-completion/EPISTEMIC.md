# Epistemic model

## Mechanism

`@` completion is an anchored text-replacement session. The composer strips the leading `@`, calls `/file/complete`, re-prefixes returned completions, and accepts an entry by replacing the whole anchored token. Pi and OAR peers already share the pi-intercom broker. The broker exposes no read-only list: a client must register before listing, and registration broadcasts join/leave presence. The implementation therefore uses a fresh, transient, unnamed observer with a fresh UUID, a 0.5-second deadline, and a short cache; it never spawns a broker and always unregisters/closes.

The broker publishes identity, optional name, cwd, model, pid and liveness, but no trustworthy Pi/OAR type field. The UI will label rows generically as **Intercom**, not infer a backend from model or name. Real Pi- and OAR-originated peers both appear because discovery is at their shared broker.

## Committed design

### Wire contract

Only composer `@` requests add `mention=1` to the existing `/file/complete` request. Other composer prefixes and path fields keep the existing file-only request and exact response shape.

A mention response retains the existing file `entries` and adds:

- `peers`: `{id, short_id, name, label, completion, completion_kind, cwd, same_cwd, model, status}`.
- `peers_status`: `ok | unavailable | timeout | error`.
- `peers_truncated`: boolean.

`completion` excludes `@`; the runtime adds it exactly as it does for files. Peers and files remain separate arrays in the payload and separate groups in one picker response, avoiding identity collisions and a second network/selection state machine.

### Identity and insertion

Selecting a peer inserts text only; it never calls intercom or sends the prompt. Use the peer's exact name when it is nonblank, contains no whitespace, is unique case-insensitively across the **whole** broker snapshot, and does not equal a different peer's full ID (broker resolution tries exact IDs before names). Otherwise insert the intended peer's full broker ID. Duplicate/collision determination includes self and peers filtered out by the current query because broker resolution sees all of them. Full IDs, not short prefixes, are the unambiguous fallback.

Exclude the selected session by exact thread ID. A Pi PID also excludes self only when exactly one real peer has that PID, so same-process SDK siblings remain targets; with several, rely on exact ID. Exclude an OAR self bridge by direct parent PID. Do not exclude descendants generally: Pi subagents are legitimate peers. Missing `/proc` leaves self listed rather than guessing. Filter every internal observer registration marker, not only the current observer ID, so overlapping listers never become unnamed targets.

### Ordering and failure

Files remain the first group and peers the second, so existing `@path` + Enter/Tab behavior (especially directory drilling and fuzzy path acceptance) cannot change. Empty-query peers prefer the selected session's cwd, then folded label and ID. Non-empty queries use deterministic fuzzy-name ranking. An exact full ID ranks first; ID-prefix-only discovery requires at least 8 characters and ranks below every real name match, preventing one-letter queries from surfacing random UUID peers. Cap peers separately at 20 and preserve the file cap and ordering.

Peer discovery runs concurrently with file completion. A missing broker yields `unavailable`; timeout/protocol failures yield explicit status and an empty peer list without removing or delaying file entries beyond the existing file budget. The picker exposes a small nonselectable availability/status row rather than conflating failure with no matching peer. Successful snapshots use a short TTL to avoid join/leave churn during typing.

### UI

Reuse the existing picker, option keyboard model, draft writer and `selectPath`. Files render first, then an Intercom group, with identical DOM/keyboard order. Use textual kind metadata, safe text-node rendering, full-query peer highlighting, and a mention-aware ARIA label. Name-kind rows show a short ID; ID-fallback rows visibly show the full inserted destination so duplicates and unnamed peers remain distinguishable without tooltips. Peer status rows are nonselectable and never consume acceptance keys. File highlighting and directory acceptance stay unchanged. No automatic send, no new catalog subscription, no new wiring dependency, and no Pi/OAR guessing.

## Evidence

- Focused baseline: 66 behavioral tests plus wiring guard passed before edits (OPS 2026-12-20 frontend/baseline entry).
- Broker probes measured sub-millisecond normal register/list round trips, registration-required listing, duplicate-name send ambiguity, eviction when reusing an existing ID, and the need for a client deadline under a stopped broker (backend investigation; probes under `/tmp/ic-probe`).
- The existing completion route is already no-store and service-worker bypassed, so peer rows cannot be served from an offline cached completion response.
- Docker verification can register real package-client Pi-shaped peers and real `OarIntercom` peers without model credentials. Phone verification must launch a separate browser session with Blink coarse-pointer settings; viewport width alone is not a touch test.

## Anomaly resolved

The broker's registration requirement initially made a read-only lister look impossible. Source and isolated probes showed a short-lived observer is cheap; its join/leave broadcasts stay on Pi's extension bus rather than user transcripts. A fresh UUID avoids evicting a real peer, and removing the observer's own ID prevents self-listing.

## Highest-value remaining test

Exercise the actual built composer against a real broker containing both a package-client Pi peer and a real OAR intercom peer. Verify exact draft insertion, file homonyms and directory precedence, visible full-ID destinations, absence of intercom delivery on selection, file-only behavior during broker outage, and a real coarse-pointer CDP tap. This tests the user-facing contract rather than only protocol helpers.

## Review findings absorbed

A fresh design review found that peer-first ordering could steal existing directory acceptance, ID fallbacks hid the inserted destination, and short/fuzzy ID matching could outrank relevant names. The implementation now keeps files first, shows full fallback IDs, requires true ID prefixes of at least eight characters below name matches, and exposes broker status through nonselectable rows. The phone verifier requires actual CDP touch success rather than accepting a mouse fallback. Focused frontend suites after these corrections: 40 path, 143 related, and 168 broader tests passed (OPS).
