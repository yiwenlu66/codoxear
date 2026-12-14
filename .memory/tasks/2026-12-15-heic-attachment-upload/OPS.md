# OPS — HEIC attachment upload

## 2026-12-15 00:10 — report intake
Screenshot `/home/yiwen/.local/share/codoxear/uploads/broker-2967003/1797265083851_image.png`:
chip `IMG_3389.HEIC`, `Retry`, `×`, broken thumbnail box,
`compressing: Invalid encoded image data.`
User rule: "upload the file as is (codoxear not responsible for converting format)."

## 2026-12-15 00:15 — source trace
`grep` located:
- `app_attachments.js:658` `entry.phase = "compressing";`
- `app_attachments.js:824` phase decision `... || isLikelyHeic(file)`
- `app_attachments.js:542` `toJpegBlob` (Image + canvas re-encode)
- `app_file_helpers.js:426` `attachmentIsLikelyHeic`
- `app_file_helpers.js:432` `attachmentLooksLikeImage`
`git log -S "isLikelyHeic"` -> introduced in `76985e3d` (2026-09-30) as part of
optimistic pending-upload chips; a naive "HEIC must be JPEG-ified" assumption.

## 2026-12-15 00:18 — server side has no format gate
`grep -rn "heic|heif" codoxear/*.py` -> no output.
`_handle_inject_attachment` (control_routes.py:463+) validates only
filename encoding/length and the size cap (`attach_upload_max_bytes`).
Cap default 16 MiB (`CODEX_WEB_ATTACH_MAX_BYTES`, server_config.py:248).

## 2026-12-15 00:20 — real HEIC fixture
```
mkdir -p /tmp/heictest && cd /tmp/heictest
magick -size 1200x900 gradient:blue-red ... -annotate ... src.png
heif-enc -q 80 src.png -o IMG_3389.HEIC
```
Result: `IMG_3389.HEIC`, 10529 bytes, `file:` "ISO Media, HEIF Image HEVC Main 10 Profile",
brand `ftypheix`.

## 2026-12-15 00:22 — browser decode probe (real Chromium, agent-browser)
`file:///tmp/heictest/decode_probe.html`, file input populated via
`agent-browser upload "#f" /tmp/heictest/IMG_3389.HEIC`, then `eval`:
```
{"type":"","name":"IMG_3389.HEIC","size":10529,
 "imgDecode":"FAIL:EncodingError:The source image cannot be decoded.",
 "bitmap":"FAIL:InvalidStateError:The source image could not be decoded."}
```
Second probe (UA `HeadlessChrome/151.0.7922.34`):
```
img.decode() -> EncodingError | The source image cannot be decoded.
img.onerror   -> onerror
createImageBitmap -> InvalidStateError | The source image could not be decoded.
ImageDecoder  -> construction ok (not decoded)
```
Prediction held: no HEIC decode path in the browser.

## 2026-12-15 00:35 — implementation finished (uncommitted -> commit)
- `app_attachments.js`: `isLikelyHeic` removed from the transcode trigger and
  from the phase label; the DI option and its wiring removed with it.
- Over-cap shrink keeps a real try/catch: an undecodable over-cap image now
  reports `file too large (max …)` (phase stays `compressing`) instead of a
  decode error. The `.jpg` rename happens only when a JPEG actually replaced
  the bytes.
- Thumbnail: `appendThumb()` renders the `<img>` and removes it on `onerror`,
  remembering the object URL in `unrenderableThumbs`. The browser is the
  authority (Chrome cannot decode HEIC, Safari can), so no format list exists.
- `app_file_helpers.js`: `attachmentIsLikelyHeic` and the earlier
  `attachmentBrowserCanRenderImage` attempt removed — the app is now
  format-agnostic end to end.
- Unit tests: 3 new behavioral cases in `tests/test_frontend_attachments_module.py`
  (HEIC stages raw with no `compressing` phase; over-cap undecodable reports the
  size cap; an `<img>` error drops the thumbnail for good and it stays gone).
- Pre-existing red: `tests/test_deploy_script.py` failed because `deploy.sh`
  runs `npm ci` for the OAR bridge and the test's fake bin had no `npm`. Added
  the fake (unrelated test fixture repair; deploy was blocked otherwise).
- Fixture: `tests/fixtures/heic/photo.HEIC`, 487 bytes, `ftypheix`,
  `heif-enc -q 50` of a 64x64 gradient.
- Acceptance script written: `scripts/docker_heic_upload_verify.sh` (+ `.py`):
  archives the commit, rebuilds `dist/app.bundle.js` from that snapshot,
  `CODEX_WEB_ATTACH_MAX_BYTES=131072`, fake upload broker, real Chromium.

## 2026-12-15 00:32 — unit tests
`tests/test_frontend_attachments_module.py` + `test_frontend_file_helpers_source.py`
+ `test_composer_sendability.py`: 25 passed. New cases: HEIC raw upload with
only uploading/confirming phases; over-cap undecodable → `file too large (max
1024 B)`; `<img>` error drops the thumbnail and it stays gone.
`tests/test_frontend_upload_recovery.py` also pinned the old decode-error
label for an over-cap image; updated to the size refusal.
`tests/test_deploy_script.py` was red at HEAD (6526e574): `deploy.sh` runs
`npm ci` for the OAR bridge and the test's fake bin had no `npm` — added the
fake. Verified the other 10 suite failures exist at 6526e574 unchanged.

## 2026-12-15 00:40 — Docker browser verification
`scripts/docker_heic_upload_verify.sh 42f12d16` PASS (artifacts
/tmp/codoxear-heic-results.iAn9NQ):
- `heic_upload`: attachment `photo.HEIC` size 487; chip states observed were
  `uploading` → `confirming` → staged (no `compressing`); no thumbnail img.
- `png_thumbnail_kept`: dot.png chip still has 1 thumb next to photo.HEIC's 0.
- `over_cap_size_refusal`: chip text `compressing: file too large (max 128 KB)`,
  no decode wording, no thumbnail, attachment list unchanged.
- `bytes_unchanged`: container-side sha256 of the staged HEIC equals the
  fixture's; no send/inject reached the fake broker.
Debug iterations: the container server must bind 0.0.0.0 for the mapped
port; attachment chips live in `#stagedFiles` (the outer `#stagedAttachments`
tray also holds the restate and review-comment chips).

## 2026-12-15 00:42 — deploy
`scripts/deploy.sh 108ab01d` → deployed from
`~/.local/share/codoxear/deploy`; smoke test passed; service active.
Snapshot bundle (`00:41`) is the rebuilt one; its only remaining `heic/heif`
strings are the `attachmentLooksLikeImage` extension list.
