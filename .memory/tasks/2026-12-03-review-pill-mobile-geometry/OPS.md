# OPS — immutable evidence trail (append-only, timestamps UTC)

## 2026-12-03

- Report: screenshot `IMG_3359.jpeg` (1179x2556 = 393x852 CSS @3x, iPhone-class
  coarse pointer). Composer shows a ~152x44 CSS px "2 comments ×" pill above the
  Message row; the user reports attachments are fine and desktop is fine.

- Read `codoxear/static/app.css` review-comment block. Found the only coarse rules
  that touch the pill:
  ```
  @media (pointer: coarse) {
    .pcReviewPill { height: var(--ctl); }                              /* 44px */
    .pcReviewPill .stagedAttachmentRemove { width: var(--ctl); height: var(--ctl); }
  }
  ```
  Introduced by `fff13314` ("Dock touch comments and stage drafts for Send or Queue")
  when the tray pill replaced the old `.composer .icon-btn.pcReviewBtn`. Everything
  else in the composer is 32px (`--composerCtl`, `--ctl-chrome`), and the staged
  attachment chip next to it keeps `--ctl-chrome` because its own 44px cancel target
  comes from `::after { inset: -17px -13px -9px }` (`6f941f02`). So the pill alone
  took the touch minimum as its visual size.

- Built the verification harness (no existing one covered the pill):
  `scripts/docker_review_pill_geometry_verify.sh` + `.py`. Docker `codoxear-sandbox:latest`,
  source = `git archive <commit>` at `/workspace:ro`, `tests/fixtures/upload_broker.py`
  for one live session, host agent-browser two passes (fine pointer, then
  `AGENT_BROWSER_ARGS=--blink-settings=primaryPointerType=2`), viewport 393x852,
  comments seeded into `localStorage['codoxear.reviewComments.v1']`, one real staged
  PNG so the pill is measured beside an attachment chip. Harness notes: the server
  needs `CODEX_WEB_HOST=0.0.0.0` (a 127.0.0.1 bind is unreachable through
  `docker -p`), the driver needs its own `/api/login` cookie for
  `attachments/clear`, and staged attachments are session state shared by both passes.

- Baseline (`--baseline`, HEAD without the stylesheet overlay):
  - fine 393: pill 32px, one row with the chip; trigger hit 30px tall, cancel lane
    32x32 (its `::after` inherits the chip's `-7px` lane).
  - coarse 393: **pill 44px tall (149.92x44)**, which pushed it onto a second row
    (tray 82px, composer 142px instead of 92px); cancel 44x44 visual with a 58x58
    lane; trigger hit 42px; the pill's label and × are separated by a 25px dead band.
  This reproduces the report exactly, including the user's screenshot geometry
  (label width 59.92px at `--font-xs` 11px matches the 178 physical px measured in
  the image, and the 44px pill height matches the image's 80 physical px).

- Fix (`codoxear/static/app.css`): drop both coarse box declarations; give the
  trigger `position: relative` plus `::after { inset: -11px 0 -3px }` (30px content
  box + 11 + 3 = 44) and the cancel `::after { inset: -17px -13px -9px }` (the in-flight
  attachment cancel's own lane shape), both inside `@media (pointer: coarse)`.

- Fixed run (`--fix`, artefacts `/tmp/codoxear-review-pill-results.aHBTDV`):
  - fine 393: pill 32px, same row and top edge as the chip; nothing changed vs baseline.
  - coarse 393: pill 32px `/` 123.92 wide, same row as the chip (y 772, tray 32px,
    composer 92px); trigger lane 93.92x44, measured hit 87x44; cancel visual 18x18,
    lane 44x44, measured hit 45x44 at the lane's left column.
  - The cancel's lane loses 5 rows (802-806) at its centre column to `#sendBtn`'s own
    lane (the Send button is 32px at y 808 and its `-6px` lane reaches 802). Recorded
    as `contested` in the report; the verifier requires the only claimant to be
    `sendBtn` — never an inert surface. The 44x44 target is intact at the lane's left
    column, which is what `hitAtLaneLeft` asserts.
  - Taps in the lane (6px above the pill's visual box) act: trigger opens `.pcPanel`,
    cancel discards (`toast` = "Draft comments discarded · Undo") and Undo restores
    "2 comments" (`taps` in the report).
  - Screenshots: `after-coarse-393.png`, `before-coarse-393.png`,
    `before-after-composer.png` (composer band, before on top / after below).

- Guard test `tests/test_review_pill_geometry_css.py` (parses `app.css` with tinycss2,
  reads only coarse media rules): fails 3/3 on the pre-fix stylesheet (`git stash`),
  passes 3/3 after.

- Regression sweep: `tests/test_staged_attachment_chip_css.py`,
  `tests/test_theme_token_coverage.py`, `tests/test_review_comments.py`,
  `tests/test_review_insert_at_caret.py` pass.
  `tests/test_form_typography_roles.py` fails 6/6 with and without this change —
  pre-existing, unrelated (typography planes, not chip geometry).
