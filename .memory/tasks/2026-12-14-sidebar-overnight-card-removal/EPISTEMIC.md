# Epistemic state — sidebar overnight card removal

## Phenomenon to explain

A card the user calls "the overnight tip" appeared at the top of the sidebar
session list and, in their judgment, carried no information worth a card. They
asked for it to be removed while rest mode stays.

## Identification (settled)

Two client surfaces can render above `#sessions`, both from `app_rest.js`:
the digest card (requires `enabled === true` and `digest.show`) and the
disabled-instance setup notice (requires `enabled === false`). The deployment
is configured (`CODOXEAR_REST_WINDOW=00:00-07:00`), so only the digest card can
appear. Its last three dismissals are recorded in `rest_mode.json`
(`dismissed` holds the 12-12, 12-13 and 12-14 window starts). Identification is
closed; no alternative surface was live.

## What the fix is, mechanically

`renderNotice()` replaces `renderDigest()` and renders exactly one thing: the
setup notice, when `state.enabled === false` and the notice is not dismissed.
A configured instance sets `noticeHost.hidden` and leaves the host childless.
The digest fetch (`refreshDigest`), the expand/dismiss handlers, the session and
ledger rows, and the `selectSession` dependency all disappear. The 5-minute
refresh no longer triggers a digest reload on a phase transition.

The lead host remains because the setup notice lives there; it is now
`restNoticeLead` (card `.restNotice`, head `.restNoticeHead`, dismiss
`.restNoticeDismiss`), so the CSS no longer advertises a digest that does not
exist.

## Live claims

- The client makes no `/api/rest/digest` request. Basis: the only call sites
  were inside `refreshDigest`, which is deleted; both Docker verifiers now
  listen for that URL on every page and assert zero occurrences.
- The setup notice still renders, dismisses and survives reload. Basis: the
  renamed-class path re-runs unchanged in `tests/test_rest_client.py` and in
  `scripts/docker_rest_discovery_verify.sh` (all six themes, desktop + phone).
- Rest mode's lifecycle is untouched. Basis: no change to `rest_mode.py`, the
  routes, the gate, or the banner/rest-screen code paths; the Docker E2E
  re-exercises them.
- The server digest API is now consumerless but functional. Deliberate: it is
  the window's observability record, and removing it would churn rest_mode.py,
  routes and ~20 tests without a user-visible effect. `AGENTS.md` records that
  the UI must not reintroduce a card.

## Ruled out / rejected

- Rendering a smaller inline digest instead of removing it: the user's judgment
  is that the information has no value; the session list already shows which
  sessions are running and their state.
- Deleting the digest endpoints and ledger: no user-visible gain, measurable
  churn, and the ledger is the tamper record referenced by the README.
- Removing the disabled-instance setup notice as well: different surface (a
  configuration hint for an instance with no window), impossible to observe on
  this deployment, and not what was asked.
