# OPS

## 2026-12-20T01:00:56+08:00 — task start

- User requested planning, implementation, and deployment of `@` completion for pi-intercom and OAR-intercom targets in addition to files.
- Branch `main` tracks `origin/main`. The worktree already contains numerous unrelated modified/untracked memory and review artifacts; none are owned by this task and none will be staged.
- Read the composer-at-file-picker design, path-completion model, OAR intercom verification model, architecture, validation policy, model-feedback skill, and pi-intercom skill.
- Initialized task memory. Predictions: one shared broker list can feed both target kinds; target selection should insert text only; mixed completion should preserve exact path-trigger semantics.

## 2026-12-20T01:06:56+08:00 — investigation dispatch

- Launched independent backend, frontend, and Docker-verification investigations; no source edits authorized yet.
- Launched a narrow pre-change behavioral test baseline. Prediction: existing path/file completion and wiring guard are green; any failure must be classified before attributing it to this feature.
- Product-rule decision: target selection inserts text only; duplicate display names require a unique broker target; file-only path prefixes remain unchanged.
- Critic run d416edc3 failed with an upstream HTTP 403 before producing work; recorded as unrateable in local feedback ledger.

## 2026-12-20T01:08:51+08:00 — frontend and baseline evidence

- Frontend investigation found one combined completion response is compatible with the existing runtime and avoids a second async/list writer. No wiring addition is needed. The existing route is already no-store and service-worker bypassed.
- Existing selectPath replaces the whole anchored token, saves/notifies the draft, restores focus, and closes terminal entries without sending. Peer entries can reuse it as non-directory rows.
- The broker SessionInfo does not expose a reliable Pi/OAR discriminator; do not infer one from names/models. A generic Intercom label is sufficient unless producer-backed identity mapping emerges.
- Baseline: 45 path/file tests + 15 path-field tests + 6 picker-geometry tests passed; wiring guard passed. No pre-existing failures.
- Design choice under evaluation: insert unique readable names, full broker IDs for duplicate/blank names; do not use short IDs for insertion.

## 2026-12-20T01:15:21+08:00 — implementation contract and dispatch

- Chose the existing /file/complete route with opt-in mention=1, preserving the exact default payload. Mention responses carry a separate peers array plus peers_status/peers_truncated; one request retains the current frontend sequencing.
- Peers use generic Intercom labeling because the broker drops/no longer exposes any trustworthy Pi/OAR discriminator. No inference from model or name is permitted.
- Insert unique whitespace-free names; otherwise full broker IDs. Duplicate counting includes all real peers before self/query filtering. Selection inserts text only.
- Peer discovery: transient fresh-UUID unnamed observer, 0.5s monotonic deadline, unregister/close in finally, connect-only, short cache; file and peer work run concurrently.
- Updated AGENTS.md with the completion identity/failure contract.
- Resumed backend investigation for implementation (new run 26c2b0ec-0240-4bf5-ba87-f3d87a3ef587, same child session). Frontend auto run 6600b583 failed before work with upstream 403; e3b239c1 failed before work due ambiguous provider. Dispatched e5ed38dc with fully qualified dexgem-completions/deepseek-flash.

## 2026-12-20T01:17:33+08:00 — protocol review corrections

- Internal completion observers must be excluded by model marker as well as requester ID so overlapping observers cannot become unnamed targets.
- Pi PID self-exclusion is valid only when one real peer has that PID. Same-PID SDK siblings otherwise rely on exact thread ID, preventing valid peers from disappearing.
- Updated AGENTS.md accordingly. Verification-script implementation dispatched independently.

## 2026-12-20T01:21:31+08:00 — frontend implementation

- app_path_completion adds mention=1 only for @ and atomically carries peers/status/truncation with file entries; close and non-mention transitions clear peer state.
- app_composer renders Intercom group first, generic short-ID metadata, safe text/mark nodes, mention-specific ARIA, full-query peer highlighting, and existing file highlighting. All rows use selectPath; peer rows are terminal and add no send path.
- Added token-only wrap-safe CSS and concise help copy. Reviewed source diff; no displayed-state writer or wiring expansion.
- Tests: 38 path completion, 129 directly related, 153 broader path/composer tests passed; wiring and JS reference guards passed. Expected old verifier ARIA assertion needs update by verifier owner.

## 2026-12-20T01:22:11+08:00 — integration state

- Fetched origin/main; upstream remains 256ca084, matching the base HEAD.
- Frontend implementation is complete and reviewed. Backend and Docker verifier work remain active. No live-service probe or restart has occurred.
- Deployment prediction: commit should pass the existing path verifier with updated mention ARIA plus real Pi/OAR rows; a failed phone hit/geometry check will be treated as a product defect, not relaxed.

## 2026-12-20T01:24:40+08:00 — backend source review and bundle

- Reviewed intercom_peers.py: fresh marked observer, strict framed protocol, 0.5s monotonic exchange plus bounded outer collection, success/failure TTL and single-flight, exact identity/ID-precedence rules, observer filtering, same-PID sibling protection, and OAR direct-parent self exclusion.
- Reviewed route diff: mention-only additive payload, peer future starts before file work, old payload remains exact, peer status is explicit with files intact.
- Reviewed behavioral fake-broker tests covering wire fragmentation, protocol violations, timeout/cache/single-flight, identity, self, ranking/cap and real route integration.
- Rebuilt codoxear/static/dist/app.bundle.js from source with the deploy-equivalent esbuild invocation. git diff --check over task paths is clean.

## 2026-12-20T01:28:20+08:00 — critical design review

- Fresh review verified broker precedence, self rules, generic Intercom labeling, and observer lifecycle, but found three actionable defects before release.
- Defect 1: peers-first made @tests + Enter potentially select a peer instead of drilling tests/. Correction: files remain first everywhere; peers are a second group, preserving prior keyboard behavior.
- Defect 2: ID fallback showed only name+short ID while inserting full ID. Correction: visible row contains exact full inserted destination; duplicate/unnamed/spaced peers are distinguishable without title tooltips.
- Defect 3: ID_PREFIX_SCORE=100 could outrank fuzzy name score 46 and one-letter query matched random UUIDs. Correction: exact ID highest, real name matches next, ID-prefix-only requires >=8 chars and ranks below names.
- Lower-severity status ambiguity addressed with a nonselectable Intercom unavailable/timed out/error row that never consumes acceptance keys.
- Corrections dispatched to backend, resumed frontend, and verifier. Updated EPISTEMIC.md and AGENTS.md. Prediction: existing @ directory/file acceptance now remains byte-for-byte and peer selection requires explicit navigation/pointer.

## 2026-12-20T01:29:50+08:00 — deployment precheck

- codoxear-server.service is active and its WorkingDirectory is the supported ~/.local/share/codoxear/deploy snapshot. No service or broker mutation performed. Deploy will use scripts/deploy.sh after the committed Docker gate is green.

## 2026-12-20T01:30:40+08:00 — frontend review corrections complete

- Files now precede peers in DOM and modelPickerOptions. Exact and fuzzy directory regressions prove Enter still drills the file entry; peers remain reachable by arrows/pointer/Tab.
- ID rows visibly include the exact @full-id insertion; metadata/labels wrap on narrow screens. Nonselectable peer-status rows cover unavailable/timeout/error without consuming keyboard acceptance.
- Tests: 40 path completion, 143 focused related, 168 broader path/composer passed; wiring and JS refs passed.
- Rebuilt dist/app.bundle.js after these corrections. Same child session as the earlier frontend rating; no duplicate feedback submitted.

## 2026-12-20T01:32:59+08:00 — verifier implementation review

- Extended docker_path_completion_verify.sh plus tests/intercom_mention_peers.mjs now cover real broker/Pi-shaped/OAR/external/self/duplicate/blank/spaced/homonym peers, API payloads, desktop insertion and no-send evidence, phone geometry/touch, and outage.
- Static checks passed (bash, Node, embedded Python and picker JS, diff check); full run intentionally awaits commit.
- Acceptance review rejected a mouse fallback for the phone gate: resumed verifier run 770b5243 to require successful CDP touch plus exact insertion. A mouse click is not evidence for the touch path.

## 2026-12-20T01:33:51+08:00 — final review fixes

- Verifier resume removed mouse fallback: phone_real_cdp_touch_dispatch now requires touch helper exit 0 and exact insertion. Static checks green.
- Backend source now uses true casefolded startswith for >=8-char ID-prefix discovery, with an 8-char non-prefix fuzzy-subsequence negative test. Exact-ID > name > ID-prefix ordering is explicit.
- Updated EPISTEMIC.md with absorbed review findings. Waiting only for backend final test report before full-suite execution.

## 2026-12-20T01:34:42+08:00 — release inventory

- Task-owned paths are AGENTS.md, the completion route/dependency wiring, new intercom_peers.py, frontend picker/composer/CSS/help, rebuilt dist, path verifier + peer fixture, and focused tests. Diff check is clean.
- All unrelated pre-existing worktree modifications remain untouched and will not be staged.

## 2026-12-20T01:35:45+08:00 — integrated focused suite

- python3 -m pytest tests/test_intercom_peers.py tests/test_file_complete.py tests/test_path_completion.py -q: 124 passed in 9.70s.
- Full pytest, OAR bridge Node tests, wiring/JS guards, and verifier syntax checks dispatched as run 6b9eda21.

## 2026-12-20T01:37:07+08:00 — waiting on release checks

- Full regression run and backend implementation report are the only pending items before commit. No further design changes are planned unless evidence exposes a defect.
