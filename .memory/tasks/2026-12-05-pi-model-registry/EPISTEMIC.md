# Epistemic model — Pi model registry

## Phenomenon to explain

Codoxear's Pi model surfaces (new-session dropdown, composer `/model` picker,
context-window projection, per-model effort levels) disagree with Pi's own model
list, most visibly for extension-registered virtual providers.

## Mechanism (believed, with evidence)

- Pi composes its model list at runtime: builtin catalogs (auth-gated),
  models.json `providers`, extension `registerProvider`, extension
  `registerVirtualModel` -> `modelRuntime.getAvailableSnapshot()`.
- Extensions load inside `createAgentSessionServices`, before
  `buildSessionOptions` resolves `--provider/--model`, so a launch on a virtual
  model succeeds.
- RPC `get_available_models` returns `getAvailableSnapshot()`. A virtual-model
  provider needs no credentials (the runtime marks it configured), so it appears
  without an auth.json entry.
- Codoxear reads only models.json + auth.json, so extension-registered
  providers are invisible and providers whose catalog lives in Pi's builtin
  registry (openai-codex, kimi-coding, anthropic, openai, google, openrouter)
  appear empty or absent.

Measurements (host, 2026-12-05): static projection = 26 models / 5 providers;
extensions-loaded probe includes the virtual providers; `--no-extensions` probe
does not; probe cost ~1.0 s with extensions vs 0.26 s without.

Pi's supported-effort rule (from `getSupportedThinkingLevels`): non-reasoning ->
`["off"]`; reasoning -> all of off/minimal/low/medium/high/xhigh/max except
levels mapped to `null`, and `xhigh`/`max` only when mapped to a non-undefined
value.

## Ruled out

- Transport: launch and `/model <provider>/<id>` text switching already work.
- models.json-only fixes (reading provider-fallback.json directly): covers one
  extension's data file, cannot cover provider-model registration done in code
  (antigravity), and drifts from the extension's own semantics.

## Probe lifecycle (decided)

- The extensions-loaded probe is a full headless Pi startup, not a file read: it
  executes every extension factory installed in the agent dir. Measured side
  effects include self-update's git fetch/rebase of ~/.pi/agent and a detached
  `npm install -g`, intercom presence, tmux socket use, and lock acquisition.
- Therefore: one probe per process per config fingerprint, no success TTL. A
  timer would turn that side-effect surface into a recurring event inside broker
  log-watcher threads. Only failures are retried, after 15 s.
- Deliberate gap: registry changes that no fingerprinted file reflects (git/npm
  package contents, env-var credentials) are seen on process restart, matching
  today's dialog staleness.
- Isolation requirements: `PI_CODING_AGENT_DIR` = agent dir, isolated
  `CODOXEAR_EXTERNAL_DIR`, and no inherited `CODEX_WEB_PI_ACTIVE_SESSION_FILE` /
  `CODEX_WEB_PI_BRIDGE_PID`.

## Open anomalies / risks

- Live config churn while measuring (the user renamed `relay` ->
  `dexgem-autoswitch` and edited provider-fallback.json mid-session), so the
  registry contents are unstable by nature. Nothing may be hardcoded.
- Provider availability depends on process environment (API keys in env), so a
  server-side probe matches web-launched brokers (which inherit the server env)
  but can differ from a terminal-launched broker's view.
- Extensions that register models on `session_start` rather than at load would
  still be missed by a `--no-session` probe. Measured: both of the user's
  virtual providers register at load.
- Cache invalidation is stat-based: extension *code* edits are covered only via
  fingerprints of the extensions tree / npm packages; models-store.json churn is
  deliberately not a signing input and there is no success TTL.

## Currently justified claim

Attaching a Pi registry snapshot to the existing launch-defaults projection is
sufficient to fix all four surfaces without touching the frontend, and it
degrades to the current static projection when the probe fails.
