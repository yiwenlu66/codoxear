# OPS — Pi model registry

## 2026-12-05 — investigation (host, read-only probes)

- `pi --mode rpc --no-session --no-tools --no-skills --no-prompt-templates
  --no-themes --no-context-files --offline` + `{"type":"get_available_models"}`:
  - with `--no-extensions`: 0.26 s, 12 providers / 547 models, no virtual
    providers.
  - without `--no-extensions`: 0.99 s, 14 providers / 558 models, includes
    `relay` (8) and `antigravity-acp` (3).
- `--list-models` (extensions loaded): 1.03 s, fixed-width text table, includes
  virtual providers; rejected as the probe source (text parsing, no
  thinkingLevelMap).
- `pi --provider relay --model gpt-6.2-sol` and
  `--provider antigravity-acp --model gemini-4-carbon`: RPC `get_state` returns
  the requested virtual provider/model, no diagnostics on stderr.
- `read_pi_launch_defaults` on the real config: provider_choices = jev-auto,
  dexgem-responses, dexgem-messages, dexgem-completions, anthropic,
  openai-codex, kimi-coding, dexgem-ag, antigravity-acp; only 5 of those carry
  models (26 total).
- Registry rows carry `thinkingLevelMap`, e.g. `relay/gpt-6.2-sol` ->
  minimal/xhigh/max, `antigravity-acp/gemini-4-carbon` -> low..xhigh.
- Mid-session config churn observed: provider-fallback.json renamed `relay` to
  `dexgem-autoswitch` with per-model `capabilities`; models.json rewritten
  (mtime 03:31). Probes taken after that show `dexgem-autoswitch` (11) and no
  openai/google/openrouter catalog (the shell env carries provider API keys).

## 2026-12-05 — task opened

- PROMPT.md / EPISTEMIC.md written. Implementation delegated; frontend untouched.

## 2026-12-05 — fixture + probe-env probes (host)

- Agent dir resolution in Pi 1.5.2 is `PI_CODING_AGENT_DIR` then `~/.pi/agent`;
  `PI_HOME` is inert (`dist/config.js` `getAgentDir`/`ENV_AGENT_DIR`). The probe
  must set `PI_CODING_AGENT_DIR=<agent_dir>`, which also makes a temp-agent-dir
  probe return no extensions (hermetic tests).
- Synthetic fixture proven: `$AGENT_DIR/extensions/virtual-test.ts` exporting a
  function that calls `pi.registerVirtualModel({provider:"virtual-test",
  id, contextWindow:424242, maxTokens:12345, thinkingLevels:["minimal","xhigh","max"]})`
  yields two `get_available_models` rows with `api:"pi-virtual"` and
  `thinkingLevelMap {off:null, minimal:"minimal", low:null, medium:null,
  high:null, xhigh:"xhigh", max:"max"}`. Load-time registration works with
  `--no-session`.
- Isolated `CODOXEAR_EXTERNAL_DIR` stayed empty across probes: the bridge does
  not publish an external row without a live session ctx. Keep the isolation as
  insurance.
- Docker prerequisites present: `sudo -n docker` works, base image
  `codoxear-iso3:latest` exists, `agent-browser` installed, host `pi` is 1.5.2
  (matches `scripts/docker_external_pi_verify.sh`'s `PI_VERSION=1.5.2`).

## 2026-12-05 — planned Docker verification (not yet run)

Script: `scripts/docker_pi_virtual_provider_verify.sh`, modeled on
`scripts/docker_new_session_model_picker_verify.sh` (git archive of a commit,
rebuilt esbuild bundle, container HOME bind-mount, agent-browser drive,
`--build-arg PI_VERSION=1.5.2`).

Fixture: seed the container agent dir with
`extensions/virtual-test.ts` (default export calling `pi.registerVirtualModel`
for `virtual-test/demo-sol` and `virtual-test/demo-luna`, contextWindow 424242,
thinkingLevels minimal/xhigh/max, route that throws) alongside a minimal
models.json declaring one physical provider so the fallback path is exercised
too.

Assertions:
1. `/api/sessions` -> `new_session_defaults.backends.pi.provider_models["virtual-test"]`
   equals both ids; `reasoning_efforts_by_model["virtual-test/demo-sol"]` equals
   `["minimal","xhigh","max"]`.
2. Browser: new-session dialog model menu lists both `virtual-test/...` pairs.
3. Browser: composer `/model` picker lists them (`.modelPickerOption`).
4. Launch from the dialog on `virtual-test/demo-sol`: the launch record carries
   `--provider virtual-test --model demo-sol` (or the sidecar's
   model_provider/model), and the broker starts (Pi resolves the virtual model).
5. Degradation: with `extensions/` emptied and provider-fallback.json absent,
   the same API returns the models.json-only projection (no `virtual-test`).

Open item (documented, not implemented): the composer picker renders every
matching option as a flat button with no cap or provider grouping. A registry
with a giant catalog (openrouter 428) would render ~558 options. Current user
config is ~60, so this stays out of scope unless the verifier measures jank.

## 2026-12-05 — child finding: the probe is a full extension-load Pi startup

Measured by the implementer (strace of the exact probe argv): loading extensions
turns the probe into a headless Pi startup that also
(a) runs the user's `self-update` extension factory — takes
`~/.pi/agent/.memory/local/self-update.lock`, and once its 6 h throttle elapses
does git fetch+rebase of `~/.pi/agent` plus a detached `npm install -g` version
reconcile, (b) opens an intercom presence connection, (c) connects to the tmux
default socket, (d) runs `npm root --global`, (e) takes
settings/auth/models-store/trust lock dirs. No fingerprinted file changes; probe
time 0.75 s.

Ruling (mine, B): successful snapshots are reused until the fingerprint changes;
only the failure TTL (15 s) remains. Rationale: the TTL buys nothing on the
catalog path (the outer launch-defaults signature cache already gates on the
same fingerprint), and on the context-window path it would re-run that whole
extension startup once a minute inside every broker log-watcher thread, which
can mutate the user's Pi installation mid-session. One probe per process per
config state equals the old stripped probe's process-lifetime lru_cache cost.

Also required and approved: the probe does not inherit
`CODEX_WEB_PI_ACTIVE_SESSION_FILE`/`CODEX_WEB_PI_BRIDGE_PID` (a probe spawned
inside a broker must not be adoptable as the broker's Pi) and keeps the isolated
`CODOXEAR_EXTERNAL_DIR` and `PI_CODING_AGENT_DIR=<agent_dir>`.

Deliberate gap to document, not fix: registry changes no fingerprinted file
reflects (git/npm package contents, env-var credentials) are picked up on
process restart — the same staleness the new-session dialog has today.

## 2026-12-05 — implementation, review fixes, commit

- Child implementation (executor): new `codoxear/pi_registry.py`, `read_pi_launch_defaults`
  catalog from the registry with static fallback, `pi_context` duplicate probe deleted,
  `launch_defaults_runtime` signature carries the registry fingerprint, `tests/conftest.py`
  autouse guard so no test starts the developer's real Pi.
- Child finding: the probe is a full headless Pi startup and runs the user's extension
  factories (self-update git fetch/rebase, intercom presence, tmux socket, `npm root`,
  Pi locks). Ruling: no success TTL (recorded above).
- My review fixes (4):
  1. `pi_model_registry` no longer blocks on the probe: off-thread single-flight probe;
     a caller with a published snapshot is served immediately, a cold caller waits at
     most `PI_REGISTRY_COLD_WAIT_SECONDS = 1.5`; `pi_context_windows` passes `wait=False`.
     Measured on the host: the probe itself costs 3.1-4.2 s per process here (not the
     0.75 s measured earlier), and the old synchronous path put that inside the server's
     first `/api/sessions` plus every broker log-watcher row.
  2. A cached projection built during a pending or failed probe would have been pinned by
     the launch-defaults cache: `pi_registry_signature` now appends the publication
     generation and a degraded retry bucket. Measured after the fix: cold poll 1.52 s
     static, next poll 3 ms with the registry, stable afterwards.
  3. Bare-id effort keys only when exactly one provider serves the id (a virtual provider
     shares ids with the physical providers it routes to).
  4. Fingerprint also signs the launcher's resolved target and `self-update.json`
     (`~/.local/bin/pi` is a 202-byte wrapper that `unset`s billed API keys).
- Test suite: 30 tests in `tests/test_pi_model_registry.py`; full suite 3257 passed,
  8 failed — the same 8 fail on a clean `git archive HEAD` worktree (verified here).
- Commit `491da013` pushed to origin/main.
- Docker verification dispatched (synthetic `virtual-test` provider; see plan above).

## 2026-12-05 — Docker behavioral verification (PASS)

`scripts/docker_pi_virtual_provider_verify.sh` (commit `38a8086d`) against
`491da013`, synthetic agent dir with `extensions/virtual-test.ts` +
inline `fixture-provider` in models.json, real Pi 1.5.2, real broker, real
Chromium. 22/22 checks pass; artifacts `/tmp/codoxear-pi-virtual-verify.4DdQHO`.

Measured:
- Cold server, tiny fixture: registry present on the **first** poll, 341 ms
  (probe fits inside the 1.5 s cold budget).
- Probe slower than the budget (an extension that awaits 2.6 s at load): first
  poll returns the static projection at 1541 ms, registry arrives on poll 3 at
  2124 ms — the documented degrade-then-hand-off path.
- Removing `virtual-test.ts` from a **running** server drops the provider in
  1120 ms (extensions tree is in the fingerprint), no restart needed.
- New-session dialog browse-open (empty field) lists `fixture-model ·
  fixture-provider`, `demo-sol · virtual-test`, `demo-luna · virtual-test` in
  two `.modelMenuGroup`s, and the effort plane switches `off` → `minimal` when
  `demo-sol` is chosen (only possible from registry data).
- Composer `/model ` lists `fixture-provider/fixture-model`,
  `virtual-test/demo-sol`, `virtual-test/demo-luna`; `/model demo` narrows to
  the two virtual models.
- A web launch on `virtual-test/demo-sol` binds session `broker-195` with
  `model_provider=virtual-test`, and the launched broker's sidecar
  `live_run_settings` (from Pi's own bridge in-process reply) reports
  `{model_provider: virtual-test, model: demo-sol, reasoning_effort: minimal}`.
- Degradation (restart without the extension): catalog =
  `{"fixture-provider": ["fixture-model"]}`.

Not covered by Docker (unit-tested instead): the context-window projection onto
a token update — the fixture model cannot answer, so no assistant row exists.
