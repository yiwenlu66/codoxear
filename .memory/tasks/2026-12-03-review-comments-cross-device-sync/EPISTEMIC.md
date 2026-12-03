# EPISTEMIC — current model

## Phenomenon being explained

Selection review comments are device-local. The user wants the same comments visible on
another device/browser, as staged attachments already are.

## Mechanism

The store's only authority is `localStorage` (`codoxear.reviewComments.v1`). Browser
storage is per-profile, so any second client starts empty. Nothing in the request path or
the session listing carries comment state, so there is no channel through which another
client could learn that comments exist.

## Live design

- Server is the cross-device authority; `localStorage` is a write-through cache (the
  composer-draft model, which already solved ordering, tombstones and re-push loops).
- Collection ⇒ item-level ops with tombstones, not whole-list replace: whole-list LWW
  loses a concurrently added comment with no way to attribute the loss afterwards.
- Change detection rides the existing session-list poll (`review_comments_rev` on the
  row), so no new polling loop and a remote comment appears within one poll cycle.
- Conflict rule: last writer wins per item; comment text is only written on explicit
  Save, so pull-vs-typing races cannot occur.

## Ruled out

- Whole-list LWW (data loss on concurrent adds, see above).
- A separate `EventSource`/websocket channel for comments: the listing poll already runs
  and `rev` fits it; a second transport would add a lifecycle to maintain for a
  one-integer signal.
- Per-device merge by `order`: `order` is a derived display index; syncing it would make
  two devices disagree about identity.

## Open questions / risks

- Legacy migration: pre-sync local comments exist only on one device. Union on first
  contact (push ids the server lacks) preserves them; a pre-upgrade delete elsewhere can
  be resurrected by that union — accepted, no tombstone knowledge exists to avoid it.
- A device that stays on one session while another device edits gets the pull through the
  catalog row; verify in Docker that the tray/margin actually re-render.
