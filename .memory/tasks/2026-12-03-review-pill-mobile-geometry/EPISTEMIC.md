# EPISTEMIC — current model

## Phenomenon being explained

On a coarse pointer the composer's draft-comment pill renders as a tall block that no
other composer control shares; the staged attachment chip beside it and the same pill on
a desktop pointer are both fine.

## Mechanism

The pill is a `.stagedAttachmentChip`, so it inherits the composer chrome's 32px. Two
`(pointer: coarse)` declarations overrode that for the pill only — `height: var(--ctl)`
(44px) on the pill and a 44x44 visual box on its cancel control — and they arrived with
`fff13314`, which replaced the old 32px `.icon-btn.pcReviewBtn` and reached for the touch
minimum as a *visual* size. A 44px box in a 32px row also wraps the flex tray onto a
second row, so the composer grew 50px on a phone: the defect is layout, not color,
typeface, or theme.

The same repo already encodes the correct mechanism twice (`.composer .icon-btn::after`,
`.stagedAttachmentChip[data-pending] .stagedAttachmentRemove::after`): visual size stays
32/18px, the 44px touch target is an invisible `::after` lane that prefers to grow
upward, because the composer's entry row below the tray owns every pixel its own hit
surface covers.

## Live claims

- The pill's geometry is pointer-independent: 32px visual height, one row with the
  attachment chips. Verified at 393x852 in both pointer modes (OPS 2026-12-03, `--fix`).
- Both controls keep a 44px target: trigger lane `-11px 0 -3px` on a 30px content box
  (30+11+3), cancel lane `-17px -13px -9px` on an 18px box (18+17+9, 18+13+13).
  Measured hits 87x44 and 45x44; taps in the lane above the visual box open the panel
  and discard drafts respectively.
- One geometric limit is inherent, not a bug: at the pill's right edge the Send button's
  own lane (32px at y 808, `-6px` outset) reaches y 802 and claims the cancel lane's
  bottom-right 5 rows. Bounded and asserted: the only claimant may be `sendBtn`, and a
  full 44x44 region exists at the lane's left column. The alternative — raising the
  pill's stacking above Send — would give a destructive control pixels over the primary
  action, so it was rejected.

## Ruled out

- Font, color, or theme involvement: the baseline reproduces in the clay theme with an
  unchanged 11px `--font-xs` label and `--wash` fill, and no theme file declares the
  pill.
- A tray/layout bug: the tray is `display:flex; flex-wrap:wrap` and correct; the wrap was
  caused by the pill's own 44px height.
- Removing the × on touch (pill body opens the panel, which carries Discard): loses an
  affordance the attachment chips keep, and the report asked about looks, not semantics.

## Open questions

- A folded (`/`-wrapped) tray can put the pill on a second row, where its upward lane
  covers ~4px of the row above. That is the same trade the attachment cancel lane
  already makes; nothing observed in this report depends on it.
