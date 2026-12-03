"""A pending (tmux) launch must still apply the requested session name.

spawnSessionWithCwd returns as soon as the server answers
``{pending, launch_id}``; the session row only appears later. The rename used
to live only in the synchronous path, so a name typed into the New session
dialog was silently dropped whenever the launch went through tmux.
"""

from frontend_module_loader import module_path
import json
import subprocess
import textwrap


LIFECYCLE = module_path("app_session_lifecycle.js")


def _run(script_body: str) -> dict:
    source = LIFECYCLE.read_text(encoding="utf-8")
    script = textwrap.dedent(
        f"""
        const vm = require("vm");
        const ctx = {{ window: {{}}, console }};
        vm.createContext(ctx);
        vm.runInContext({json.dumps(source)}, ctx);
        const noop = () => {{}};
        const renames = [];
        let refreshes = 0;
        const options = new Proxy({{
          asyncEpoch: {{ currentGeneration: () => 0, nextGeneration: () => 0, incrementGeneration: noop }},
          sessionState: {{ get: () => null, set: noop, applyRuntime: noop }},
          sessionCatalog: {{ get: () => null, set: noop }},
          normalizeAgentBackendName: (value) => value,
          providerChoiceToSettings: () => ({{}}),
          backendSupportsFast: () => false,
          namePropagationNotice: () => "",
          selectSession: noop,
          handleAuthLoss: noop,
          api: async (path, options = {{}}) => {{
            if (path === "/api/sessions") return {{ pending: true, launch_id: "launch-1" }};
            if (path.endsWith("/rename")) {{ renames.push([path, options.body]); return {{}}; }}
            return {{}};
          }},
          refreshSessions: async () => {{
            refreshes += 1;
            // The session row appears on the second poll, carrying launch_id.
            return refreshes < 2 ? [] : [{{ launch_id: "launch-1", session_id: "s1", alias: "" }}];
          }},
          sleep: async () => {{}},
          setToast: noop,
          consoleError: noop,
        }}, {{ get: (target, field) => field in target ? target[field] : noop }});
        const lifecycle = ctx.window.CodoxearSessionLifecycle.createSessionLifecycleController(options);
        (async () => {{
          {script_body}
          // Let the fire-and-forget rename loop drain its microtasks.
          for (let i = 0; i < 20; i++) await new Promise((resolve) => setTimeout(resolve, 0));
          process.stdout.write(JSON.stringify({{ renames }}));
        }})().catch((error) => {{ console.error(error); process.exit(1); }});
        """
    )
    completed = subprocess.run(["node", "-e", script], check=True, capture_output=True, text=True)
    return json.loads(completed.stdout)


def test_pending_tmux_launch_applies_requested_name_once_session_appears() -> None:
    result = _run(
        'await lifecycle.spawnSessionWithCwd("/tmp/project", null, null, "my-name", "chatgpt", "gpt", "high", false, true, null, "pi");'
    )
    assert result["renames"] == [["/api/sessions/s1/rename", {"name": "my-name"}]]


def test_pending_tmux_launch_without_name_never_renames() -> None:
    result = _run(
        'await lifecycle.spawnSessionWithCwd("/tmp/project", null, null, "", "chatgpt", "gpt", "high", false, true, null, "pi");'
    )
    assert result["renames"] == []
