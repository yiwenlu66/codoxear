# OPS — `file://` transcript references

## 2026-12-04T19:26Z — Reproduce by reading the pipeline
- `codoxear/static/app_markdown.js:21-29` `safeUrl` allows http/https/mailto only.
- `app_markdown.js:150-165` `localFileRefFromRef`: direct `parseLocalFileRef`
  (rejects `://` at line ~102) then `new URL` origin comparison (a `file:` URL's
  origin is `"null"`). Both null → `rewriteMarkedLinks` replaces the anchor with
  `label (href)` text.
- Server accepts absolute paths: `path_runtime.resolve_session_path` (line 46),
  `client_file_paths.resolve_client_file_path` (line 190), `/file/read`,
  `/api/files/inspect`, `/api/files/inspect-batch`.

## 2026-12-04T19:35Z — measured marked behavior (node, vendored marked.min.js)
- `[config.json](file:///x/config.json)` → `<a href="file:///x/config.json">` ✓
- bare `see file:///x/connection.ts` → plain text (no autolink) — so prose needs
  `FILE_REF_TEXT_RE` coverage.
- `"a.ts#L1-L2".match(/^(.*)#L(\d+)(?:-\d+)\$/)` → null (GitHub range anchor not
  parsed); `#L12-34` → matches. Confirms the second defect.

## 2026-12-04T19:50Z — fix + unit evidence
- Edited `app_markdown.js` (`FILE_URL_RE`/`localPathFromFileUrl`,
  `parseLocalFileRef`, `FILE_REF_TEXT_RE`, `parseFileLocation`,
  `fileLocationDisplaySuffix`) and `app_file_helpers.js`
  (`stripPathLocationSuffix`).
- `python3 -m pytest tests/test_markdown_*.py tests/test_app_markdown_extended.py
  tests/test_frontend_file_helpers_source.py` → 69 passed.
- New `tests/test_markdown_file_url_refs.py` (3 tests) passes.
- `npx esbuild codoxear/static/app.js --bundle --minify --outfile=codoxear/static/dist/app.bundle.js --format=esm`
  → 790.1kb, 24 changed lines (no version churn).
- `node --check` on both edited modules; `scripts/check_js_refs.py` and
  `scripts/check_wiring.py` pass.
- Commit 94098e27 "Resolve file:// transcript links to the local file viewer",
  pushed to origin/main.

## 2026-12-04T20:05Z — browser verifier launched
- New `scripts/docker_file_url_link_verify.py` (port 19692, fixture broker,
  git-archive HEAD snapshot). Running in tmux `fileurl`; log
  `/tmp/fileurl-verify.log`, artifacts `/tmp/codoxear-file-url-link-results.*`.
- Note: HEAD at launch (94098e27) predates the query/fragment trimming added
  right after; re-run after that commit before trusting the browser claim.

## 2026-12-04T20:30Z — first browser run (HEAD 94098e27)
- Docker build cached; container `codoxear-file-url-link-<pid>` on 19692; fixture
  served one assistant message mirroring the report.
- `desktop-links.json` (passed before the script's own later step failed):
  3 upgraded `a[data-file-path]` anchors —
  `/proof/config.json` (label `config.json`, no line),
  `/proof/connection.ts` (label `AntigravityAcpConnection`, line 73),
  `/proof/config.json` (label `file:///proof/config.json`);
  `fileSchemeAnchors: []`, `remoteFallback: true` (markdown link to a remote
  authority keeps the `label (href)` text), `remoteProse: true` (inert),
  https anchor `target=_blank rel="noreferrer noopener"`, only the pre-existing
  bare `config.json` candidate left unupgraded.
- `desktop-viewer-MARKER_LINE_73.json`: viewer open, path `/proof/connection.ts`,
  status `/proof/connection.ts - 6.11 KB`, 33 painted Monaco lines starting at
  "line 57" with `MARKER_LINE_73_AntigravityAcpConnection` painted → the
  `#L73-L82` anchor jumped to line 73. Screenshot 211KB.
- Script defects found (not app defects): reusing one element id for the second
  click made the selector match two anchors; Monaco paints `\u00a0` so the JSON
  marker needed normalization; the session-name projection legitimately sends a
  `name` control command, so the "broker mutations" assertion was too strict.
  Also the container's `fileCloseBtn` close works, so Escape was replaced.
- Also found by inspection while the run was going: a `file:` URL fragment that
  is not a line anchor (`report.html#section`) would have become a bogus path →
  commit 56ee8b7e cuts query/fragment in the still-encoded form.

## 2026-12-04T20:45Z — full host test suite
- `python3 -m pytest -q` → 3228 passed, 8 failed. The 8 failures (form typography
  `(hover: none)` harness gaps, hint-mode `draftUndoBtn`, Pi bridge receipt) fail
  identically at parent commit c2a21d67 in a clean worktree → pre-existing.

## 2026-12-04T21:00Z — browser run 3 (HEAD 56ee8b7e): PASS
- `report.json` `{"pass": true, "desktop": true, "phone": true, "brokerMutations": 0}`;
  in-container unit run 16 passed.
- desktop: 3 inline file links (`config.json`, `AntigravityAcpConnection` line 73,
  prose `file:///proof/config.json`), `fileSchemeAnchors: []`, remote markdown
  link keeps `remote (file://fileserver/share/x.ts)`, remote prose inert, https
  anchor `target=_blank rel="noreferrer noopener"`.
- clicked the line-anchored link: viewer `/proof/connection.ts`, status
  `/proof/connection.ts - 6.11 KB`, Monaco painted from line 57 with
  `MARKER_LINE_73_AntigravityAcpConnection` visible; screenshot
  `desktop-viewer-line-73.png`. Clicking `config.json` opened that file
  (`"runtimeUpdates": "automatic"` painted). `location.href` unchanged,
  `#chatInner`/`#msg` intact, browser errors [].
- phone (coarse pointer, `(pointer: coarse)` asserted): same link surface and a
  tap opened the viewer at line 73; screenshot `phone-viewer-line-73.png`.
- Artifacts: `/tmp/codoxear-file-url-link-results._1217ef8`.
- Observation (pre-existing, not a defect): the bare `` `config.json` `` mention
  upgrades on the second pass because the first pass's reads recorded that
  basename in the session's file list (`resolve_tracked_file_by_basename`).

## 2026-12-04T21:10Z — browser run 4 with the committed script: PASS
- Same result as run 3 with sanitized artifact names; `/tmp/codoxear-file-url-link-results.j5_v8tt5`.
- Committed the verifier, the README/AGENTS wording, and this evidence trail.

## 2026-12-04T21:25Z — user feedback submitted
- User: "rate yourself 5/5: good work."
- `submit.py self --rating 5 --request-id 2aa1c033-c628-4529-ab67-7f3269488404`
  → accepted (model `deepseek-flash`, thinking `high`, role main, identity `pi-env`);
  reward 2.0 CNY for week 2026-11-30.
- Comment recorded the user's words only (no invented reason).
