from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SMOKE_TEST = ROOT / "scripts" / "smoke_test.sh"


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content)
    path.chmod(0o755)


def _run_smoke_test(tmp_path: Path, eval_responses: list[str]) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    operations = tmp_path / "operations.log"
    responses = tmp_path / "eval-responses"
    responses.write_text(
        "\n".join(response for result in eval_responses for response in ['"cache cleared"', result]) + "\n"
    )
    _write_executable(
        fake_bin / "agent-browser",
        f"""#!/usr/bin/env bash
set -eu
printf '%s\\n' "$*" >> {operations!s}
case "$1" in
  eval)
    response="$(head -n 1 {responses!s})"
    tail -n +2 {responses!s} > {responses!s}.next
    mv {responses!s}.next {responses!s}
    printf '%s\\n' "$response"
    ;;
esac
""",
    )
    environment = os.environ | {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "CODOXEAR_SMOKE_ATTEMPTS": "1",
        "CODOXEAR_SMOKE_SETTLE_MS": "0",
    }
    completed = subprocess.run(
        [str(SMOKE_TEST), "http://127.0.0.1:9876", "test-password"],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
    )
    return completed, operations.read_text().splitlines()


def test_smoke_test_requires_clean_initial_load_and_reload(tmp_path: Path) -> None:
    completed, operations = _run_smoke_test(tmp_path, ['"OK"', '"OK"'])

    assert completed.returncode == 0, completed.stderr
    assert "smoke test passed: initial load and reload rendered a session card" in completed.stdout
    assert sum(operation.startswith("eval ") for operation in operations) == 4
    assert any(operation.startswith("reload") for operation in operations)
    assert any(operation.startswith("close") for operation in operations)


def test_smoke_test_rejects_a_reload_failure_after_clean_initial_load(tmp_path: Path) -> None:
    completed, operations = _run_smoke_test(tmp_path, ['"OK"', '"FAIL: sessionCardsRendered; cards=0"'])

    assert completed.returncode != 0
    assert "smoke test failed during reload" in completed.stderr
    assert "smoke test failed: app did not render cleanly after 1 attempt(s)" in completed.stderr
    assert sum(operation.startswith("eval ") for operation in operations) == 4
    assert any(operation.startswith("reload") for operation in operations)


def _run_smoke_dom(tmp_path: Path, scenario: dict) -> tuple[subprocess.CompletedProcess[str], list[dict]]:
    """Execute the smoke command's actual eval expressions, not canned verdicts."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    events = tmp_path / "events.jsonl"
    events.touch()
    runner = tmp_path / "browser.cjs"
    runner.write_text(r'''
const fs = require("fs");
const state = JSON.parse(process.env.SMOKE_DOM);
const note = (event) => fs.appendFileSync(process.env.SMOKE_EVENTS, JSON.stringify(event) + "\n");
globalThis.window = {__codoxearAppBootstrapped: state.bootstrapped !== false};
if (state.loadError) window.__codoxearLoadError = "module failed";
globalThis.location = new URL("http://127.0.0.1:9876/prefix/");
const sessions = state.cards ? {
  dataset: {codoxearSessionsRendered: "true"},
  querySelectorAll: () => Array(state.cards).fill({}),
} : null;
globalThis.document = {
  body: {innerText: state.caption || ""},
  querySelector: (selector) => selector === "#sessions" ? sessions
    : selector === ".restScreen" ? (state.restScreen ? {} : null)
    : state.bundle === false ? null : {},
};
globalThis.caches = {
  keys: async () => { if (state.cleanupError) throw new Error("cache unavailable"); return ["old-cache"]; },
  delete: async (name) => { note({deleted: name}); return true; },
};
Object.defineProperty(globalThis, "navigator", {value: {serviceWorker: {getRegistrations: async () => [{
  unregister: async () => { note({unregistered: true}); return true; },
}]}}});
globalThis.fetch = async (url, options) => {
  note({url: String(url), ...options});
  if (state.fetchError) throw new Error("network unavailable");
  return {ok: state.authenticated !== false, json: async () => ({rest: {phase: state.phase}})};
};
Promise.resolve(eval(process.argv[2])).then(
  result => console.log(JSON.stringify({success: true, data: {result}})),
  error => { console.error(error.message); process.exitCode = 1; },
);
''')
    _write_executable(
        fake_bin / "agent-browser",
        f'''#!/usr/bin/env bash
if [[ "$1" == eval ]]; then
  exec node {str(runner)!r} "$2"
fi
''',
    )
    completed = subprocess.run(
        [str(SMOKE_TEST), "http://127.0.0.1:9876/prefix", "test-password"],
        cwd=ROOT,
        env=os.environ | {
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "CODOXEAR_SMOKE_ATTEMPTS": "1",
            "CODOXEAR_SMOKE_SETTLE_MS": "0",
            "SMOKE_DOM": json.dumps(scenario),
            "SMOKE_EVENTS": str(events),
        },
        text=True,
        capture_output=True,
    )
    return completed, [json.loads(line) for line in events.read_text().splitlines()]


def test_rest_screen_requires_authenticated_api_corroboration(tmp_path: Path) -> None:
    completed, events = _run_smoke_dom(tmp_path, {"restScreen": True, "phase": "closed"})
    assert completed.returncode == 0, completed.stderr
    assert "smoke test passed: rest mode is locked; app renders the rest screen" in completed.stdout
    requests = [event for event in events if "url" in event]
    assert requests == [
        {"url": "http://127.0.0.1:9876/prefix/api/me", "cache": "no-store", "credentials": "same-origin"},
    ] * 2
    assert sum(event.get("unregistered") is True for event in events) == 2
    assert sum(event.get("deleted") == "old-cache" for event in events) == 2


@pytest.mark.parametrize("override", [
    {"phase": "off"},
    {"phase": "unlocked"},
    {"authenticated": False},
    {"fetchError": True},
    {"bootstrapped": False},
    {"loadError": True},
    {"caption": "Codoxear failed to load"},
    {"bundle": False},
    {"restScreen": False},
])
def test_rest_does_not_bypass_clean_boot_or_api_checks(tmp_path: Path, override: dict) -> None:
    completed, _ = _run_smoke_dom(tmp_path, {"restScreen": True, "phase": "closed"} | override)
    assert completed.returncode != 0
    assert "smoke test failed during initial load" in completed.stderr


def test_cache_cleanup_failure_is_best_effort(tmp_path: Path) -> None:
    completed, _ = _run_smoke_dom(tmp_path, {"cards": 1, "cleanupError": True})
    assert completed.returncode == 0, completed.stderr
    assert "smoke test passed: initial load and reload rendered a session card" in completed.stdout
