"""A tmux launch answers before the broker boots; the client binds the row itself.

The server returns ``pending`` with a launch id as soon as the pane exists. The
provisional launch row carries that same launch id, so the binding rule is
"a row with a broker and no launch_state" -- matching the provisional row would
open a transcript that does not exist yet.
"""
import json
import subprocess
import textwrap

from frontend_module_loader import module_path

CATALOG = module_path("app_session_catalog.js")
LIFECYCLE = module_path("app_session_lifecycle.js")
SESSION_STATE = module_path("app_session_state.js")


def run_spawn(*, refresh_sequence, alias="", post_response=None):
    sources = [path.read_text(encoding="utf-8") for path in (CATALOG, LIFECYCLE, SESSION_STATE)]
    script = textwrap.dedent(
        f"""
        const vm = require("vm");
        const ctx = {{ window: {{}}, console }};
        vm.createContext(ctx);
        for (const source of {json.dumps(sources)}) vm.runInContext(source, ctx);
        const noop = () => {{}};
        const toasts = [];
        const selects = [];
        const renames = [];
        let refreshIndex = 0;
        const sequence = {json.dumps(refresh_sequence)};
        const sessionCatalog = ctx.window.CodoxearSessionCatalog.createSessionCatalog({{ consoleError: noop }});
        const sessionState = ctx.window.CodoxearSessionState.createSessionState({{ consoleError: noop }});
        const required = () => noop;
        const options = new Proxy({{
          sessionCatalog,
          sessionState,
          asyncEpoch: {{ currentGeneration: () => 0, nextGeneration: () => 0, incrementGeneration: noop }},
          normalizeAgentBackendName: (value) => value,
          providerChoiceToSettings: () => ({{}}),
          backendSupportsFast: () => false,
          api: async (path, request = {{}}) => {{
            if (path === "/api/sessions") return {json.dumps(post_response)};
            if (String(path).endsWith("/rename")) {{ renames.push(request.body); return {{ ok: true, alias: request.body.name, name_propagation: {{ ok: true }} }}; }}
            return {{}};
          }},
          refreshSessions: async () => {{
            const rows = sequence[Math.min(refreshIndex, sequence.length - 1)];
            refreshIndex += 1;
            return rows;
          }},
          sleep: async () => {{}},
          setToast: (text) => toasts.push(String(text)),
          selectSession: async (id) => {{ selects.push(id); }},
          consoleError: noop,
        }}, {{ get: (target, field) => field in target ? target[field] : required(field) }});
        const lifecycle = ctx.window.CodoxearSessionLifecycle.createSessionLifecycleController(options);
        (async () => {{
          const identity = await lifecycle.spawnSessionWithCwd(
            "/tmp/project", null, null, {json.dumps(alias)}, "chatgpt", "gpt", "high", false, true, null, "pi",
            async (id) => {{ selects.push(id); }});
          process.stdout.write(JSON.stringify({{ identity, toasts, selects, renames }}));
        }})().catch((error) => {{ console.error(error); process.exit(1); }});
        """
    )
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


PROVISIONAL = {"session_id": "launch-1", "launch_id": "launch-1", "launch_state": "tmux_pane_created", "display_name": "project", "cwd": "/tmp/project"}
BOUND = {"session_id": "broker-9", "broker_pid": 9, "launch_id": "launch-1", "alias": "", "cwd": "/tmp/project"}


def test_a_pending_launch_binds_the_first_bound_session_row_and_selects_it() -> None:
    out = run_spawn(
        post_response={"ok": True, "pending": True, "launch_id": "launch-1", "tmux_session": "codoxear", "tmux_window": "w"},
        refresh_sequence=[[PROVISIONAL], [PROVISIONAL, BOUND]],
    )

    assert out["identity"] == "launch-1"
    assert out["selects"] == ["broker-9"], out
    assert out["toasts"][-1] != "start failed"


def test_a_pending_launch_with_a_name_renames_the_bound_session_once() -> None:
    out = run_spawn(
        post_response={"ok": True, "pending": True, "launch_id": "launch-1"},
        refresh_sequence=[[PROVISIONAL, BOUND]],
        alias="codox-renaming-timeout",
    )

    assert out["renames"] == [{"name": "codox-renaming-timeout"}], out
    assert out["selects"] == ["broker-9"]


def test_a_failed_provisional_row_reports_its_error_and_selects_nothing() -> None:
    failed = dict(PROVISIONAL, launch_state="failed", launch_error="broker never published its sidecar")
    out = run_spawn(
        post_response={"ok": True, "pending": True, "launch_id": "launch-1"},
        refresh_sequence=[[failed]],
    )

    assert out["identity"] is None
    assert out["selects"] == []
    assert "broker never published its sidecar" in out["toasts"]
