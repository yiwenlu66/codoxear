# OAR Intercom verification model

- An HTTP rename is not equivalent to broker presence. The end-to-end gate checks the very next actual broker list by stable broker ID, without waiting for eventual convergence. Default projections are checked separately against two fresh OAR hosts in the same cwd (`oar-intercom`, `oar-intercom-2`).
- Real intercom effects require the real provider-independent chain: server → host → bridge → MCP stdio → broker. The mock runtime only emits native events and invokes the supplied MCP descriptor; its trace correlates deliveries and tool results by the bridge process PID reported by the broker. The separate Antigravity gate covers real executable startup/auth-failure behavior, not authenticated model turns.
- `turn_started` and acknowledged `user_message` can project two IDs for the same input. Compare the newest transcript user input by text plus internal-delivery flag; compare `/messages/last-user` before and after the delivery by the returned message object. Both checks are necessary to distinguish skipped input from nonexistent input.
- Use existing routes: `GET /messages/tail` exposes normalized transcript events; `POST /delete` operates on live sessions. A registry absence alone is not cleanup: verify disappearance from the real broker plus removal of both private RPC socket paths and directories before container teardown.

Evidence and failed hypotheses: `OPS.md`.
