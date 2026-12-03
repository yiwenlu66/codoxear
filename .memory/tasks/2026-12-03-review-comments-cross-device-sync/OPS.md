# OPS — immutable evidence trail (append-only, timestamps UTC)

## 2026-12-03

- 2026-12-03T (session start) Read `app_review_comments_store.js` (219 lines): items live
  only in `localStorage` key `codoxear.reviewComments.v1`; ids `c<seq>` per store
  instance; `order` renumbered per session; `prepareOutgoing` freezes submitted versions.
- Read `app_draft_sync.js` + `draft_store.py` + `draft_routes.py` + `session_draft.py`:
  established precedent for server-synced per-session UI state (LWW + timestamped
  tombstone, companion localStorage ts, listing row `draft_updated_ts`, pull-if-clean).
- Read `session_listing.py` (facts/row), `session_store.py` (paths, store objects,
  `clear_deleted_session_state`, `save_deleted_session_state_changes`),
  `session_manager_core_methods.py` (store path wiring),
  `server.py` (`SessionManager` store-backed attrs, coordinator graph),
  `server_handler.py`/`server_route_deps.py` (route dispatch + deps),
  `session_snapshot_runtime.py` ~537 (draft identity remap).
- Read `scripts/docker_draft_verify.sh` in full: the two-context Docker evidence pattern
  (working-tree build context, esbuild bundle rebuild inside the context only, API phase +
  UI phase + in-container server-only restart).
- Design decision: item-level ops (upsert/delete) with a per-session hybrid-logical-clock
  `rev`, not whole-list LWW — a stale second device pushing its whole list would erase
  another device's newly added comment (silent, unattributable data loss).
- Design decision: comment text is written on "Save draft" only (`app_review_selection.js`
  `submit()` → `store.add`/`store.update`), never live-typed into the store, so a remote
  pull cannot clobber an in-progress edit; LWW on save is acceptable and documented.
- Design decision: sync lives inside the store (single writer for comment items), not in a
  sibling controller, because a sibling would have to diff snapshots and could not
  distinguish a local mutation from a pulled one.
- 2026-12-03 Contract hardened after design review (3 corrections, all upstream of code):
  1. GET/POST return the **complete** item set including tombstones, because the client
     must distinguish "deleted elsewhere" from "never uploaded" when it merges a pull.
  2. `prepareOutgoing().confirm()` must compare versions by **value**
     (comment/location/quote/path/anchor JSON), not object identity: a pull replaces item
     objects mid-flight between prepare and ACK, and identity comparison would silently
     stop consuming sent comments (they would be sent twice).
  3. Legacy ids `c1..cN` are per store instance, so two devices collide on first contact.
     First-contact migration must re-issue fresh ids for local items whose server
     counterpart is absent or differs, so neither device's comments are lost.
- 2026-12-03 Dispatched 3 subagents: server implementation, client store implementation,
  Docker verifier authoring (independently, from the contract).
- 2026-12-03 Fixture fact for the verifier: `docker_draft_verify.sh` boots Pi against an
  unreachable provider, so its session has no assistant message. Review comments need
  selectable assistant prose, so the new fixture must run a local streaming provider
  (pattern: `SLOW_PROVIDER_SOURCE` in `scripts/docker_undelivered_send_verify.py`).
- 2026-12-03T06:05Z Operator review of the client store (before the child's report):
  - merge rule implemented as specified; step 4 builds its "known id" set from the
    complete payload (tombstones included), so a deleted-and-pushed id cannot be
    re-appended.
  - `prepareOutgoing().confirm()` now compares by value (`sameSubmittedVersion`), so a
    pull replacing item objects cannot defeat consumption.
  - first-contact `migrateLegacyLocal()` re-issues unknown/content-different legacy ids and
    drops tombstone matches; `flushSession()` refuses to POST before a successful first
    reconcile, so a legacy id can never reach the server.
  - `applyServerState()` rejects a payload whose rev is below the companion (a
    service-worker-cached stale GET cannot roll state back).
  - Test evidence (VM): 14 review-store tests pass, incl. concurrent adds, lost-upload
    recovery, failed-push retry, legacy collision (both devices' comments survive),
    tombstone drop, ack value matching. `check_wiring.py` passes.
- 2026-12-03T06:06Z Server modules inspected: `review_comment_store.py` (hybrid rev, caps,
  upsert/delete with tombstones, complete-set public_state), `session_review_comments.py`
  (lock + save outside the lock, like drafts), `review_comment_routes.py` (401/404/400/413
  mapping). One mis-mapping found for correction at integration: an id that fails the
  id pattern raises `ValueError` and is answered 413 ("payload too large") although it is a
  structural error → should be 400.
- 2026-12-03T06:06Z Working tree is shared with another live agent session
  (`codox-comment-ui`, pill geometry). Declared my file scope over intercom; it confirmed
  its pill work is committed and pushed (cce8129f, ccc4b662) and it needs nothing inside my
  files. Deployment facts confirmed: `CODOXEAR_UPDATE_COMMAND=scripts/deploy.sh origin/main`
  and `update_settings.json {"auto_update": true}`, so a pushed commit becomes live on the
  next page load; `deploy.sh` rebuilds the tracked bundle from source.
- 2026-12-03T06:3xZ First Docker attempt failed before the run: the base image
  `codoxear-iso3:latest` (referenced by `docker/verify.Dockerfile`) no longer exists in the
  local Docker store, and the repo has no target that builds it — every verifier in the repo
  depends on that implicit prebuilt base. Aliasing the surviving `codoxear-sandbox:latest`
  got the build past `FROM` but the container then had no `codoxear-broker` and no importable
  `codoxear` package (checked directly:
  `docker run --entrypoint sh codoxear-iso3:latest -c 'command -v codoxear-broker'` → MISSING).
  Fix in the shared build file: `docker/verify.Dockerfile` now runs
  `python3 -m pip install --no-cache-dir -e /workspace` after `COPY . /workspace`, so the
  image installs the application tree it actually tests instead of relying on the base image
  carrying it. The alias `codoxear-iso3:latest -> codoxear-sandbox:latest` is local-only
  (no push) and documented here.
- 2026-12-03T06:3xZ Runner discipline: the host tmux server's PATH predates the tool
  directories, so a tmux-run verifier must set PATH explicitly
  (`/home/yiwen/.pi/agent/bin`, `~/.npm-global/bin`, `~/.local/bin`); the first attempt
  exited 1 with an empty log for exactly that reason.
- 2026-12-03T06:5xZ Full suite with the feature in the working tree:
  `3109 passed, 8 failed` in 94 s. Baseline attribution (clean detached worktrees):
  the same 8 tests fail at HEAD ccc4b662 (`test_form_typography_roles.py` ×6,
  `test_hint_mode_coverage`, `test_pi_prompt_receipt`), and the typography six also fail at
  the parent 0c9c410b, so they are pre-existing and not caused by the pill commit or by this
  feature. No regression introduced.
- 2026-12-03T07:0xZ **Live failure found by the Docker run (the reason it exists)**: the first
  `POST /api/sessions/<sid>/review-comments` hung and then the WHOLE server was unreachable
  (`GET /api/sessions` timed out, `server.log` empty, container otherwise healthy).
  Mechanism: `SessionRegistry.lock` is a plain `threading.Lock`; the coordinator called
  `save_review_comments()` while still holding it, and the real saver
  (`session_manager_store_attrs.save_dict_store_attr`) re-acquires that same non-reentrant
  lock to snapshot the dict. Same thread + non-reentrant lock = permanent deadlock, so the
  only thread able to answer requests never returned. Drafts avoid this by saving after the
  `with` block. The server child had already fixed it in the tree (writer lock + save
  outside the session lock) before the run was rebuilt; the wedged run was built from the
  pre-fix snapshot.
- 2026-12-03T07:1xZ Regression pin added: `tests/test_review_comment_coordinator.py` runs
  `review_comments_apply` in a daemon worker with the saver taking the same lock, and asserts
  a bounded join plus post-conditions. Negative control executed against the pre-fix shape
  (`with lock: ... save()`): `old_shape_completed_within_2s = False`, so the test discriminates
  rather than merely passing.
