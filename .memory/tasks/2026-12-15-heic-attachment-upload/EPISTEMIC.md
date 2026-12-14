# EPISTEMIC — HEIC attachment upload

## Phenomenon
`IMG_3389.HEIC` staged in the composer fails with
`compressing: Invalid encoded image data.` (chip: danger border, Retry, ×,
broken empty thumbnail box).

## Mechanism (confirmed)
1. `attachmentLooksLikeImage(file)` True (`.heic` in its extension list) and
   `attachmentIsLikelyHeic(file)` True (`.heic`), so `stageFiles` sets
   `phase: "compressing"` and `runUpload` -> `prepareUpload` enters the
   transcode branch (`blob.size > uploadMaxBytes || isLikelyHeic(blob)`).
2. `prepareUpload` calls `toJpegBlob(entry.file, …)`, which does
   `new Image()` + `img.decode()` on an object URL of the HEIC bytes.
3. The browser has no HEIC/HEVC decoder for the `<img>` / `createImageBitmap`
   paths. Measured in real Chromium 151:
   - `img.decode()` -> `EncodingError: The source image cannot be decoded.`
   - `createImageBitmap` -> `InvalidStateError: The source image could not be decoded.`
4. `toJpegBlob` propagates; `prepareUpload` has no fallback; `runUpload`
   catches via `failEntry`, so the chip shows the decode error as a
   `compressing:` failure.

The HEIC transcode trigger is therefore not merely useless — it is a hard
failure on a file that would have uploaded fine at native size.

## Live explanations considered
- "The server rejected the format" — RULED OUT. No HEIC/format gate exists in
  Python (`_handle_inject_attachment` validates only filename + length), and
  `inject_file` accepts arbitrary bytes.
- "The browser can decode HEIC and the encode failed" — RULED OUT empirically
  (both decode APIs fail; Chrome 151 stable).
- "Client-side HEIC decoding is possible via `ImageDecoder`" — RULED OUT for
  the shipped browser family. *(Note: only construction was probed, not a
  `decode()` call; the `<img>`/`createImageBitmap` failures already establish
  no usable path.)*

## Decision (implemented, verified, deployed)
Transcode only to satisfy a real constraint (the size cap), never to satisfy an
assumed format constraint. `isLikelyHeic` is gone from the trigger, the phase
label, the DI contract and the helpers; HEIC/HEIF (and any undecodable image)
rides the raw path. Over-cap and undecodable surface the size refusal. The
thumbnail is dropped on the `<img>`'s own error, so the browser decides.

## Supporting evidence
- Upload cap: 16 MiB (`CODEX_WEB_ATTACH_MAX_BYTES`), server enforces 413.
- Fixture: `/tmp/heictest/IMG_3389.HEIC`, 10529 bytes, `ftypheix`, HEVC Main 10.
- Broader class: the same failure hits any format `looksLikeImage` accepts but
  the browser cannot draw — notably `.avif` on older clients and `.heif`.

## Thumbnail rule (decided)
The browser is the only authority on what it can draw, so the chip renders the
`<img>` and drops it on `onerror` (URL remembered in `unrenderableThumbs`).
A static HEIC/AVIF deny-list was rejected: Safari does decode HEIC, and a
deny-list also cannot cover every codec a client lacks. No format
classification remains in the frontend.

## Open question
Does any real target browser (Safari on macOS/iOS) successfully decode HEIC in
`<img>`? Unverified here (no Safari available). The change does not depend on
the answer: "upload as-is" removes the transcode regardless, and Safari's own
`<img>` HEIC support is unstable across versions.
