"""Drive real Chrome; record the page's actual HTTP traffic without replacing it."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from pi_model_store_fixture import A, ANCHOR, B, PROVIDER, WORKSPACE

CID, SESSION, URL, EXPECTED, ARTIFACTS = sys.argv[1:]
ARTIFACTS = Path(ARTIFACTS)
EFFORTS = {
    A: ["off", "minimal", "low", "medium", "xhigh"],
    B: ["off", "minimal", "medium", "high", "max"],
}
WIRE = """(() => {
  const wire = window.__modelStoreWire = { polls: [], posts: [], page: performance.timeOrigin };
  const fetch = window.fetch.bind(window);
  window.fetch = async (url, options) => {
    const path = new URL(url instanceof Request ? url.url : url, location.href).pathname;
    const method = options?.method || 'GET';
    const response = await fetch(url, options);
    if (path === '/api/sessions' && method === 'GET') {
      if (response.status === 304) wire.polls.push({status: 304});
      else if (response.ok && !response.headers.has('X-Codoxear-Stale')) {
        const data = await response.clone().json();
        const pi = data.new_session_defaults?.backends?.pi;
        wire.polls.push({status: response.status, models: pi?.provider_models,
                         efforts: pi?.reasoning_efforts_by_model, sessions: data.sessions});
      }
    } else if (method === 'POST' && path === '/api/login') {
      wire.loginStatus = response.status;
    } else if (method === 'POST' && (path === '/api/sessions' || path.endsWith('/send'))) {
      wire.posts.push({path, status: response.status, body: JSON.parse(options.body),
                       reply: await response.clone().json()});
    }
    return response;
  };
  return wire.page;
})()"""


def execute(*args):
    proc = subprocess.run(args, text=True, capture_output=True, timeout=30)
    if proc.returncode:
        raise RuntimeError(f"{args[:4]}: {proc.stdout} {proc.stderr}")
    return proc.stdout


def browser(*args):
    return execute("agent-browser", "--session", SESSION, *args)


def js(expression):
    data = json.loads(browser("eval", expression, "--json"))
    return data["data"]["result"]


def status(action="status"):
    return json.loads(execute("docker", "exec", CID, "python3",
                              "/home/tester/fixture/pi_model_store_fixture.py", action))


def save(name, obj):
    (ARTIFACTS / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n")


def until(f, label, seconds=35):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = f()
        if value:
            return value
        time.sleep(0.4)
    raise AssertionError(f"Timed out: {label}")


def ready():
    try:
        with urlopen(URL + "/api/sessions", timeout=1):
            raise AssertionError("unauthenticated session listing unexpectedly succeeded")
    except HTTPError as e:
        return e.code == 401
    except (URLError, TimeoutError, ConnectionError):
        return False


def poll_count():
    return js("window.__modelStoreWire.polls.length")


def reads_since(offset, count):
    return until(lambda: (p if len(p := js(f"window.__modelStoreWire.polls.slice({offset})")) >= count else None),
                 f"{count} ordinary browser session-list polls")


def matches(poll, model):
    return set((poll.get("models") or {}).get(PROVIDER, [])) == {model, ANCHOR}


def assert_catalog(polls, model):
    latest = next(poll for poll in reversed(polls) if poll.get("models"))
    assert matches(latest, model), latest
    assert latest["efforts"][f"{PROVIDER}/{model}"] == EFFORTS[model], latest
    return {"models": latest["models"][PROVIDER], "efforts": EFFORTS[model],
            "statuses": [item["status"] for item in polls]}


def new_picker():
    browser("click", "#newBtn")
    browser("click", "#newSessionModelInput")
    return js("Array.from(document.querySelectorAll('#newSessionModelMenu [role=option]'), e => ({id:e.id, "
              "model:e.querySelector('.fileMenuPath').textContent, "
              "provider:e.querySelector('.fileMenuHint')?.textContent, visible:!!e.getClientRects().length}))")


def model_picker(command="model"):
    browser("fill", "#msg", f"/{command} ")
    return js("Array.from(document.querySelectorAll('#modelPicker [role=option]'), e => ({id:e.id, "
              "value:e.textContent.split(' — ')[0], visible:!!e.getClientRects().length}))")


def record_picker(label, rows):
    save(label, rows)
    browser("screenshot", str(ARTIFACTS / f"{label}.png"))


def new_row(rows, model):
    return next(row for row in rows if row["model"] == model and row["provider"] == PROVIDER and row["visible"])


def model_row(rows, choice):
    return next(row for row in rows if row["value"] == choice and row["visible"])


def assert_pickers(rows, live, expected):
    assert {r["model"] for r in rows if r["provider"] == PROVIDER and r["visible"]} == {expected, ANCHOR}, rows
    assert {r["value"] for r in live if r["value"].startswith(PROVIDER + "/") and r["visible"]} == {
        f"{PROVIDER}/{expected}", f"{PROVIDER}/{ANCHOR}"}, live


def posts():
    return js("window.__modelStoreWire.posts")


def launch(name, row, model, effort, label=None):
    browser("click", "#" + row["id"])
    browser("click", "#newSessionReasoningBtn")
    levels = js("Array.from(document.querySelectorAll('#newSessionReasoningMenu button'), e => e.textContent)")
    if model in EFFORTS:
        assert levels == EFFORTS[model], levels
    if label:
        record_picker(label, levels)
    browser("click", f'#newSessionReasoningMenu button[title="{effort}"]')
    browser("fill", "#newSessionCwdInput", WORKSPACE)
    browser("press", "Escape")
    browser("fill", "#newSessionNameInput", name)
    count = len(posts())
    browser("click", "#newSessionStartBtn")
    post = until(lambda: p[count] if len(p := posts()) > count else None, "launch POST")
    assert post["path"] == "/api/sessions" and post["status"] == 200, post
    assert post["body"]["model"] == model and post["body"]["reasoning_effort"] == effort, post
    assert post["body"]["model_provider"] == PROVIDER, post
    broker_pid = post["reply"]["broker_pid"]
    session_id = f"broker-{broker_pid}"
    browser("wait", f'[data-session-id="{session_id}"]')
    return session_id, post


def traces(check):
    return next((row for row in reversed(status()["trace"]) if check(row)), None)


def server_probes(snapshot):
    return [row for row in snapshot["trace"] if row["event"] == "cli"
            and "rpc" in row["args"] and "codoxear.server" in row["parent"]]


def select_command(picker, choice, command, session_id):
    count = len(posts())
    browser("click", "#" + model_row(picker, choice)["id"])
    post = until(lambda: p[count] if len(p := posts()) > count else None, f"/{command} POST")
    assert post["path"] == f"/api/sessions/{session_id}/send" and post["status"] == 200, post
    assert post["body"]["text"] == f"/{command} {choice}", post
    return post


def run():
    start = time.monotonic()
    until(ready, "Docker server's unauthenticated HTTP 401")
    browser("--executable-path", os.environ["CHROME_BIN"], "open", URL)
    daemon_pid = Path(os.environ["AGENT_BROWSER_SOCKET_DIR"]) / f"{SESSION}.pid"
    (ARTIFACTS / "browser-daemon-pid.txt").write_text(daemon_pid.read_text())
    browser("set", "viewport", "1280", "900")
    browser("wait", "#pw")
    browser("fill", "#pw", "model-store-fixture")
    page = js(WIRE)
    # Submit the real form without depending on startup-time mouse hit testing.
    js("document.querySelector('#loginForm').requestSubmit()")
    login_status = until(lambda: js("window.__modelStoreWire.loginStatus ?? null"), "login HTTP response")
    assert login_status == 200, login_status
    browser("wait", "#newBtn")
    until(lambda: js("window.__modelStoreWire.polls.some(p => p.models?.['store-fixture']?.includes('discovered-a'))"),
          "healthy browser catalog A")
    new_a = new_picker()
    record_picker("before-new", new_a)
    session_id, launch_a = launch("Before store edit", new_row(new_a, ANCHOR), ANCHOR, "medium")
    browser("click", f'[data-session-id="{session_id}"]')
    until(lambda: traces(lambda r: r["event"] == "session_start" and r.get("model") == ANCHOR
                         and r["pid"] not in {p["pid"] for p in server_probes(status())}), "real Pi startup")
    until(lambda: model_picker(), "live /model picker readiness")
    live_a = model_picker()
    record_picker("before-live", live_a)
    assert_pickers(new_a, live_a, A)
    browser("fill", "#msg", "")
    before = status()
    reads_since(poll_count(), 2)
    warm = status()
    # First interactive startup may write Pi's changelog marker to settings.
    # The warm boundary is after that legitimate invalidation has settled.
    assert server_probes(before) == server_probes(warm) and server_probes(warm), warm
    assert before["store"] == warm["store"], warm
    save("before-store", warm)
    api_a = assert_catalog(js("window.__modelStoreWire.polls"), A)

    offset = poll_count()
    change = status("publish-b")
    changed_at = time.monotonic()
    save("store-edit", change)
    assert warm["config"] == change["config"], (warm["config"], change["config"])
    assert warm["store"]["sha256"] != change["store"]["sha256"]
    assert warm["store"]["size"] == change["store"]["size"]
    assert warm["store"]["mtime_ns"] < change["store"]["mtime_ns"]
    want = A if EXPECTED == "baseline" else B
    if EXPECTED == "fixed":
        until(lambda: any(matches(p, B) for p in js(f"window.__modelStoreWire.polls.slice({offset})")),
              "ordinary frontend poll publishes B")
    after_polls = reads_since(offset, 4)
    api_after = assert_catalog(js("window.__modelStoreWire.polls"), want)
    api_after["statuses"] = [p["status"] for p in after_polls]
    new_after = new_picker()
    record_picker("after-new", new_after)
    browser("click", "#newSessionCloseBtn")
    live_after = model_picker()
    record_picker("after-live", live_after)
    assert_pickers(new_after, live_after, want)
    browser("fill", "#msg", "")
    converged = status()
    delta = len(server_probes(converged)) - len(server_probes(warm))
    assert delta == (0 if EXPECTED == "baseline" else 1), converged
    assert {r["ppid"] for r in server_probes(converged)} == {server_probes(warm)[0]["ppid"]}, converged
    assert converged["store"] == change["store"] and converged["config"] == warm["config"], converged
    save("after-store", converged)
    actions = {"launch_anchor": launch_a}
    if EXPECTED == "fixed":
        # The original TUI has its own catalog lifecycle. Verify the refreshed
        # browser menu on that session above, then launch B and switch away/back
        # inside this B-epoch Pi runtime (neither server nor page is reloaded).
        rows = new_picker()
        sid_b, post = launch("After store edit", new_row(rows, B), B, "max", "after-launch-efforts")
        actions["launch_b"] = post
        native_b = until(lambda: traces(lambda r: r["event"] == "session_start" and r.get("model") == B), "Pi starts B")
        assert (native_b["provider"], native_b["effort"], native_b["contextWindow"]) == (PROVIDER, "max", 96000), native_b
        browser("click", f'[data-session-id="{sid_b}"]')
        actions["switch_anchor"] = select_command(model_picker(), f"{PROVIDER}/{ANCHOR}", "model", sid_b)
        until(lambda: traces(lambda r: r["event"] == "model_select" and r["pid"] == native_b["pid"]
                            and r.get("model") == ANCHOR), "TUI selects anchor")
        actions["switch_b"] = select_command(model_picker(), f"{PROVIDER}/{B}", "model", sid_b)
        native_switch = until(lambda: traces(lambda r: r["event"] == "model_select" and r["pid"] == native_b["pid"]
                                              and r.get("model") == B), "TUI switches to B")
        assert (native_switch["provider"], native_switch["contextWindow"]) == (PROVIDER, 96000), native_switch
        assert native_switch["effort"] in EFFORTS[B], native_switch
        actions.update(native_launch=native_b, native_switch=native_switch)
    reads_since(poll_count(), 3)
    final = status()
    assert final["store"] == change["store"] and final["config"] == warm["config"], final
    assert server_probes(final) == server_probes(converged), final
    assert js("window.__modelStoreWire.page === performance.timeOrigin") and js("performance.timeOrigin") == page
    rpc = [r for r in final["trace"] if r["event"] == "cli" and "rpc" in r["args"]]
    assert all("--offline" in r["args"] and r["offline"] == "1" for r in rpc), rpc
    restored = [r for r in final["trace"] if r["event"] == "restore"]
    assert restored and all(r["allowNetwork"] is False for r in restored), restored
    assert not any(r["event"] == "unexpected-stream" for r in final["trace"]), final
    save("final-store", final)
    save("report", {"result": "expected-stale-baseline" if EXPECTED == "baseline" else "refresh-observed",
                    "api_before": api_a, "api_after": api_after, "actions": actions,
                    "server_registry_probes_warm": len(server_probes(warm)),
                    "server_registry_probes_after_edit": delta,
                    "server_registry_probes_final": len(server_probes(final)),
                    "non_server_registry_probes": len(rpc) - len(server_probes(final)),
                    "seconds_after_edit": round(time.monotonic() - changed_at, 2),
                    "scenario_seconds": round(time.monotonic() - start, 2)})


try:
    run()
except Exception:
    try:
        save("failed-store", status())
        save("failed-wire", js("window.__modelStoreWire"))
        (ARTIFACTS / "failed-snapshot.txt").write_text(browser("snapshot", "-i"))
        browser("screenshot", str(ARTIFACTS / "failed.png"))
    except Exception as diagnostic:
        print(f"Could not capture all failure diagnostics: {diagnostic}", file=sys.stderr)
    raise
finally:
    browser("close")
