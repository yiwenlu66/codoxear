# Epistemic model — `file://` transcript references

## Phenomenon
A transcript message written by an agent links a local file as
`[config.json](file:///home/yiwen/.pi/agent/antigravity-acp-provider/config.json)`.
Codoxear rendered the label followed by the URL in parentheses as plain text —
no link, no click.

## Mechanism (established)
`postProcessMarkedHtml` → `rewriteMarkedLinks` resolves each `a[href]` through
`localFileRefFromRef`. Two branches existed: `parseLocalFileRef(raw)` (rejects any
value containing `://`) and a `new URL(raw, location.href)` fallback that
requires `url.origin === location.origin`. A `file:` URL has origin `"null"`, so
both fail, and `safeUrl` (http/https/mailto only) then replaces the anchor with
the text `label (href)`. The server was never the blocker: `/file/read`,
`/api/files/inspect`, and `/api/files/inspect-batch` all accept absolute paths
(`path_runtime.resolve_session_path`, `client_file_paths.resolve_client_file_path`).

Reference resolution itself (`openReference` in `app_file_viewer.js`) already
handles absolute paths: an absolute ref opens `showFileViewer({path, line})`
directly, so only the markdown-side recognition was missing.

## Second, adjacent defect found while testing
`parseFileLocation`/`stripPathLocationSuffix` accepted `#L73-82` but not
GitHub/VS Code's `#L73-L82` (the second bound repeats the `L`) — the very form
the reported message used. The suffix was therefore left glued to the path (for
a `file:` URL it silently became part of the path; for a bare path the whole
reference failed to parse). Fixed by accepting `-L?\d+` in every place that
parses or displays the anchor.

## The fix (all client-side)
- `app_markdown.js`: `localPathFromFileUrl` maps a host-less/`localhost` `file:`
  URL onto its absolute path (query/fragment cut in raw form so `%23`/`%3F`
  survive; other authorities return "", so `file://server/share/x` stays a URL).
  `parseLocalFileRef` returns that path before the `://` rejection, so every
  consumer (markdown links, images, video, inline code, prose tokens,
  `openReference` re-parse) inherits it.
- `FILE_REF_TEXT_RE` gained a `file:` alternative, because marked does not
  autolink an arbitrary scheme (measured: bare `file:///x` text stays text).
- `#L73-L82` accepted in `parseFileLocation`, `FILE_REF_TEXT_RE`,
  `fileLocationDisplaySuffix`, `stripPathLocationSuffix`.

## Boundaries kept (not changed)
- `file://<remote host>/…`, `http`, `https`, `mailto` behave exactly as before.
- Absolute paths were already openable, so no new filesystem authority.
- Rendering pipeline order unchanged: refs start as
  `span[data-candidate-file-path]`, the transcript's `upgradeCandidateRefs`
  inspects them, and only then become `a[data-file-path]`. An unresolved ref
  stays inert text (pre-existing rule for missing relative paths).
- CJK prose glued directly to a `file://` URL still does not link — the text
  pattern's boundary class is unchanged (a `@` mention is the sanctioned
  boundary); same as bare paths today.

## Evidence
- VM tests: `tests/test_markdown_file_url_refs.py` (parse matrix incl. ranges,
  query/fragment, `%23`, remote authority; prose token rewriting; inline code),
  `tests/test_frontend_file_helpers_source.py` (`#L12-L20`).
- Browser: `scripts/docker_file_url_link_verify.py` — real Chromium against a
  Docker snapshot; asserts three upgraded inline file links, no `file:` anchor,
  the `remote (file://…)` fallback intact, http(s) anchor untouched, and that
  clicking the `#L73-L82` ref opens the viewer with the line-73 marker painted
  (desktop + coarse-pointer phone).
