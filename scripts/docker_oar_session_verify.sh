#!/usr/bin/env bash
# Real Docker server + OAR host + Node bridge + Antigravity, with no auth or
# model turn. Requires Linux Docker, sudo, agent-browser, and a real agy
# executable (CODOXEAR_OAR_AGY_BIN overrides PATH lookup).
set -Eeuo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
port="${CODOXEAR_OAR_VERIFY_PORT:-19694}"
password="oar-verify-password"
readonly -a docker=(sudo docker)
# Only accept canonical ports so alternate spellings cannot address 8743.
if [[ ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port == 8743 || port > 65535 )); then
  echo "invalid verifier port or live port 8743: $port" >&2
  exit 2
fi
if [[ -n "${CODEXEAR_APP_DIR:-}${CODEX_WEB_APP_DIR:-}" ]]; then
  echo "refusing host app-dir override" >&2
  exit 2
fi

root="$(mktemp -d /tmp/codoxear-oar-build.XXXXXX)"
artifacts="$(mktemp -d /tmp/codoxear-oar-results.XXXXXX)"
container="codoxear-oar-verify-${port}-$$"
image="codoxear-oar-verify:working-tree"
browser_session="$container"
url="http://127.0.0.1:${port}"
browser_started=0
browser() { agent-browser --session "$browser_session" "$@"; }
cleanup() {
  if (( browser_started )); then browser close >/dev/null 2>&1 || true; fi
  "${docker[@]}" rm -f "$container" >/dev/null 2>&1 || true
  /bin/rm -rf -- "$root" || sudo /bin/rm -rf -- "$root"
}
fail() {
  echo "FAIL: $*" >&2
  "${docker[@]}" logs "$container" > "$artifacts/server.log" 2>&1 || true
  "${docker[@]}" exec "$container" ps -eo pid,ppid,stat,args > "$artifacts/processes.txt" 2>&1 || true
  if (( browser_started )); then
    browser snapshot > "$artifacts/browser-fail.txt" 2>&1 || true
    browser screenshot "$artifacts/fail.png" >/dev/null 2>&1 || true
  fi
  echo "artifacts=$artifacts" >&2
  exit 1
}
trap cleanup EXIT
trap 'fail "line $LINENO (exit $?)"' ERR
printf 'artifacts=%s\n' "$artifacts"

command -v agent-browser >/dev/null || fail "agent-browser is required"
agy="${CODOXEAR_OAR_AGY_BIN:-$(command -v agy || true)}"
[[ -n "$agy" && -x "$agy" ]] || fail "real agy executable required (set CODOXEAR_OAR_AGY_BIN)"
agy="$(realpath -- "$agy")"

# As in docker_activity_peek_verify.sh, build from the working tree and
# rebuild the browser bundle only in the context. Never copy runtime HOME.
build_context="$root/build-context"
mkdir -p "$build_context/docker"
git -C "$repo_root" ls-files -z --cached --others --exclude-standard | python3 -c '
import sys
skip = (b".memory/", b"review/", b"codoxear/oar_bridge/node_modules/")
paths = sys.stdin.buffer.read().split(b"\0")
for path in paths:
    if path and path not in (b".env", b"env") and not path.startswith(skip):
        sys.stdout.buffer.write(path + b"\0")
' > "$root/context-files.nul"
tar --null --no-recursion -C "$repo_root" -T "$root/context-files.nul" -cf "$root/context.tar"
tar -C "$build_context" -xf "$root/context.tar"
npx --yes esbuild "$build_context/codoxear/static/app.js" --bundle --minify \
  --outfile="$build_context/codoxear/static/dist/app.bundle.js" --format=esm \
  > "$artifacts/esbuild.log" 2>&1 || fail "esbuild bundle rebuild failed"

# The sandbox's Debian nodejs may be <24. Use the official Node stage, as
# docker/verify.Dockerfile does for Pi. Install the locked bridge dependencies
# before COPY so app/UI edits do not invalidate npm ci.
{
  printf 'FROM node:25-slim AS node_runtime\n'
  cat "$build_context/docker/sandbox.Dockerfile"
  cat <<'DOCKERFILE'

USER root
COPY --from=node_runtime /usr/local/bin/node /usr/local/bin/node
COPY --from=node_runtime /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -sf ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && node -e 'if (+process.versions.node.split(".")[0] < 24) process.exit(1)'
COPY codoxear/oar_bridge/package*.json /workspace/codoxear/oar_bridge/
RUN cd /workspace/codoxear/oar_bridge && npm ci
COPY . /workspace
USER tester
DOCKERFILE
} > "$build_context/docker/oar-verify.Dockerfile"
printf '\n!codoxear/static/dist/\n!codoxear/static/dist/app.bundle.js\n' >> "$build_context/.dockerignore"
"${docker[@]}" build -f "$build_context/docker/oar-verify.Dockerfile" -t "$image" "$build_context" \
  > "$artifacts/docker-build.log" 2>&1 || fail "Docker image build failed"

home_dir="$root/home"
mkdir -p "$home_dir/.local/share"
sudo chown -R 1000:1000 "$home_dir"
"${docker[@]}" run --detach --name "$container" \
  --publish "127.0.0.1:${port}:${port}" \
  --env HOME=/home/tester --env CODEX_WEB_PASSWORD="$password" \
  --env CODEX_WEB_HOST=0.0.0.0 --env CODEX_WEB_PORT="$port" \
  --env CODEX_WEB_DISCOVER_MIN_INTERVAL_SECONDS=0.1 \
  --env OAR_ANTIGRAVITY_BIN=/usr/local/bin/agy \
  --mount "type=bind,src=$home_dir,dst=/home/tester" \
  --mount "type=bind,src=$agy,dst=/usr/local/bin/agy,readonly" \
  "$image" bash -ec 'mkdir -p /tmp/ws/oar-verify; exec python3 -m codoxear.server' \
  > "$artifacts/container-id.txt" || fail "container start failed"
"${docker[@]}" exec "$container" bash -ec 'node --version; agy --version' \
  > "$artifacts/runtime-versions.txt" 2>&1 || fail "Node or agy cannot run in the container"

# Real HTTP with the same readiness/password/cookie flow as the browser gates.
wait_ready() {
  local code
  for _ in $(seq 1 120); do
    code="$(curl --noproxy '*' --max-time 2 -s -o /dev/null -w '%{http_code}' "$url/api/me" || true)"
    [[ "$code" != 401 ]] || return 0
    sleep 0.25
  done
  return 1
}
wait_ready || fail "server readiness failed"

# A failure in A must not suppress the deletion/restart evidence in B/C.
# The driver records each failed assertion and returns nonzero at the end.
api_status=0
python3 -u - "$url" "$password" "$container" "$artifacts" <<'PY' 2>&1 | tee "$artifacts/scenarios.log" || api_status=$?
import http.cookiejar
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPCookieProcessor, ProxyHandler, Request, build_opener

url, password, container, artifacts_arg = sys.argv[1:]
artifacts = Path(artifacts_arg)
docker = ["sudo", "docker"]
cwd = "/tmp/ws/oar-verify"
failures = []


def check(condition, scenario, message):
    if not condition:
        failures.append(scenario)
        print(f"FAIL {scenario}: {message}")


def request(path, artifact=None, data=None):
    req = Request(url + path, data=None if data is None else json.dumps(data).encode(),
                  headers={"Content-Type": "application/json"})
    try:
        response = client.open(req, timeout=8)
    except HTTPError as err:
        response = err
    with response:
        raw = response.read()
        if artifact:
            (artifacts / artifact).write_bytes(raw)
            (artifacts / (artifact + ".status")).write_text(f"{response.code}\n")
        return response.code, json.loads(raw)


def login(suffix=""):
    global client
    client = build_opener(ProxyHandler({}), HTTPCookieProcessor(http.cookiejar.CookieJar()))
    code, body = request("/api/login", f"api-login{suffix}.json", {"password": password})
    assert code == 200 and body.get("ok") is True, (code, body)


def poll(read, predicate, timeout=12):
    deadline = time.monotonic() + timeout
    while True:
        value = read()
        if predicate(value) or time.monotonic() >= deadline:
            return value
        time.sleep(0.2)


# Inspect only the test container's state. Use the sidecar's exact PID, not
# process-name matching for cleanup. The socket read is the actual wire reply.
probe_code = r'''
import json, socket, sys
from pathlib import Path
root = Path.home() / ".local/share/codoxear"
pid, sid = sys.argv[1:]
result = {}
sides = list((root / "socks").glob("*.json")) if not sid else [root / "socks" / f"{sid}.json"]
for path in sides:
    if not path.is_file():
        continue
    meta = json.loads(path.read_text())
    if meta.get("agent_backend") == "oar" and (not pid or str(meta.get("broker_pid")) == pid):
        sid = path.stem
        result["sidecar"] = meta
        break
if sid:
    result["session_id"] = sid
    sock = root / "socks" / f"{sid}.sock"
    log = root / "sessions/oar" / f"{sid}.jsonl"
    result["paths"] = {"socket": sock.exists(), "sidecar": sock.with_suffix(".json").exists(), "transcript": log.exists()}
    if log.is_file():
        result["transcript"] = log.read_text()
    try:
        with socket.socket(socket.AF_UNIX) as conn:
            conn.settimeout(1)
            conn.connect(str(sock))
            conn.sendall(b'{"cmd":"state","verdict_schema":2}\n')
            with conn.makefile("rb") as stream:
                result["socket_state"] = json.loads(stream.readline())
    except (OSError, ValueError) as exc:
        result["socket_error"] = str(exc)
    hidden = root / "hidden_sessions.json"
    if hidden.is_file():
        result["hidden"] = json.loads(hidden.read_text())
if pid:
    try:
        raw = (Path("/proc") / pid / "cmdline").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        raw = b""
    result["pid_cmdline"] = raw.decode(errors="replace").strip("\x00").split("\x00") if raw else []
print(json.dumps(result))
'''


def probe(pid="", sid="", artifact="host.json"):
    raw = subprocess.check_output([*docker, "exec", "-i", container, "python3", "-", pid, sid],
                                  input=probe_code, text=True, timeout=5)
    value = json.loads(raw)
    (artifacts / artifact).write_text(json.dumps(value, indent=2) + "\n")
    return value


def sessions(artifact):
    code, body = request("/api/sessions", artifact)
    assert code == 200 and isinstance(body.get("sessions"), list), (code, body)
    return body


def matches(body):
    return [row for row in body["sessions"] if row.get("agent_backend") == "oar"]


def rows(proof):
    return [json.loads(line) for line in proof.get("transcript", "").splitlines()]


login()
initial = sessions("sessions-initial.json")
assert not matches(initial), "expected a fresh test container"

# A: direct launch can return only broker_pid; match the sidecar by that PID.
code, launch = request("/api/sessions", "launch.json", {"agent_backend": "oar", "cwd": cwd})
check(code == 200 and launch.get("ok") is True, "A", f"create returned HTTP {code}: {launch}")
attempt = launch.get("launch_attempt") or {}
pid = launch.get("broker_pid") or attempt.get("broker_pid")
pid = str(pid) if type(pid) is int and pid > 1 else ""
check(bool(pid), "A", f"launch did not identify a spawned host: HTTP {code}, {launch}")
proof = poll(lambda: probe(pid), lambda p: any(row["type"] == "oar_session_end" for row in rows(p)))
meta = proof.get("sidecar", {})
sid = proof.get("session_id", "")
launch_id = meta.get("launch_id") or launch.get("launch_id")
check(bool(re.fullmatch(r"[A-Za-z0-9_-]{1,80}", sid)) and meta.get("session_id") == sid
      and meta.get("cwd") == cwd and meta.get("agent_backend") == "oar" and meta.get("oar_runtime") == "antigravity",
      "A", f"no matching OAR sidecar and session id: {meta}")
check("codoxear.oar_host" in proof.get("pid_cmdline", []), "A", "allocated broker PID no longer owns an OAR host")
log_rows = rows(proof)
errors = [row for row in log_rows if row["type"] == "oar_error" and row.get("code") == "auth_error" and row.get("fatal") is True]
ends = [row for row in log_rows if row["type"] == "oar_session_end"]
check(len(errors) == 1 and len(ends) == 1 and log_rows[-1] == ends[0]
      and ends[0].get("reason") in {"bridge_crash", "auth_error"}, "A", f"unexpected transcript: {log_rows}")
if meta:
    (artifacts / "sidecar.json").write_text(json.dumps(meta, indent=2) + "\n")
if proof.get("transcript") is not None:
    (artifacts / "transcript.jsonl").write_text(proof["transcript"])
error = errors[0].get("message") if errors else None
check(bool(error) and meta.get("error") == error and meta.get("state") == "ERROR",
      "A", "sidecar did not publish the fatal auth error")
state = proof.get("socket_state", {})
check(bool(error) and state.get("state") == "ERROR" and state.get("error") == error
      and state.get("ready") is False and state.get("busy") is False,
      "A", f"settled socket did not answer with non-busy ERROR: {state or proof.get('socket_error')}")
if state:
    check("send_verdict" not in state, "A", f"OAR socket exposed send_verdict: {state}")


def auth_failure(row):
    detail = row.get("error") or row.get("launch_error")
    return isinstance(detail, str) and bool(error) and error in detail and row.get("busy") is False


listing = poll(lambda: sessions("sessions-before-delete.json"),
               lambda body: any(row.get("session_id") == sid and auth_failure(row) for row in matches(body)),
               timeout=5)
check(any(row.get("session_id") == sid and auth_failure(row) for row in matches(listing)),
      "A", "no settled OAR listing row with the runtime error (see sessions-before-delete.json)")
if "A" not in failures:
    print(f"PASS A: {sid} published a non-busy auth_error via socket, sidecar, transcript and HTTP")

# B: use the public deletion route. If A never registered, try the failed
# launch row's route ID to also measure what dismissing that row actually does.
route_id = next((row["session_id"] for row in matches(listing) if row.get("session_id") == sid),
                next((row["session_id"] for row in matches(listing) if launch_id and row.get("launch_id") == launch_id), sid))
code, snapshot = request("/api/sessions/snapshot", "snapshot-before-delete.json", {})
check(code == 200 and isinstance(snapshot.get("entries"), list), "B", f"cannot save snapshot before delete: {code}, {snapshot}")
if route_id:
    code, body = request(f"/api/sessions/{quote(route_id, safe='')}/delete", "delete.json", {})
    check(code == 200 and body.get("ok") is True, "B", f"delete returned HTTP {code}: {body}")
else:
    check(False, "B", "there was no allocated session or failed launch to delete")


def pruned(value):
    paths = value.get("paths", {})
    return bool(sid) and paths.get("socket") is False and paths.get("sidecar") is False and not value.get("pid_cmdline")


post = poll(lambda: probe(pid, sid, "host-after-delete.json"), pruned, timeout=4)
check(pruned(post), "B", f"host/socket/sidecar not removed: {post.get('paths')}, pid={post.get('pid_cmdline')}")
# Existing web deletion retains transcript history when the launch is
# tombstoned. A loose JSONL file with no removal or tombstone is not enough.
check(post.get("paths", {}).get("transcript") is False
      or bool({sid, launch_id, route_id} & set(post.get("hidden", []))),
      "B", "transcript remained without a deletion tombstone")
check(not matches(sessions("sessions-after-delete.json")), "B", "an OAR row remained after delete")
if "B" not in failures:
    print("PASS B: OAR deleted; host and endpoints gone, transcript removed or tombstoned")

# C: restart the same container against the same HOME, then authenticate
# afresh. You cannot prove a non-stale restart by throwing away the state.
with (artifacts / "server-before-restart.log").open("w") as log:
    subprocess.run([*docker, "logs", container], stdout=log, stderr=subprocess.STDOUT, timeout=10, check=True)
subprocess.run([*docker, "restart", "--timeout", "3", container], timeout=20, check=True)
client = build_opener(ProxyHandler({}))  # existing cookies may survive restart


def ready():
    try:
        return request("/api/me")[0] == 401
    except (URLError, OSError):
        return False


assert poll(ready, bool, timeout=30), "C: server did not restart"
login("-after-restart")
restart_listing = sessions("sessions-after-restart.json")
code, snapshot = request("/api/sessions/snapshot", "snapshot-after-restart.json")
check(code == 200 and isinstance(snapshot.get("entries"), list), "C", f"invalid snapshot: HTTP {code}, {snapshot}")
identifiers = {key for key in (sid, launch_id, route_id) if key}
restart_rows = restart_listing["sessions"] + (snapshot.get("entries") or [])
check(not any(row.get("agent_backend") == "oar"
              or identifiers.intersection(row.get(key) for key in ("session_id", "thread_id", "launch_id"))
              for row in restart_rows), "C", "stale OAR entry in post-restart sessions or snapshot")
if "C" not in failures:
    print("PASS C: sessions and snapshot have no stale OAR entry after restart")
sys.exit(bool(failures))
PY

# Phase 4 exposes OAR; a missing tab is a regression, not a skipped check.
browser_started=1
{
  browser open "$url/" && browser set viewport 1280 800 && browser fill '#pw' "$password" &&
    browser click '#loginBtn' && browser wait '#newBtn' && browser click '#newBtn' &&
    browser wait '#newSessionBackendTabs button[aria-label="OAR"]' &&
    browser click '#newSessionBackendTabs button[aria-label="OAR"]' &&
    browser wait '#newSessionBackendTabs button.active[aria-label="OAR"]' &&
    browser eval '({tabs:[...document.querySelectorAll("#newSessionBackendTabs button")].map(n=>n.getAttribute("aria-label")), runtimes:[...document.querySelectorAll("#newSessionOarRuntimeSelect option")].map(n=>n.value)})' --json > "$artifacts/ui-choices.json" &&
    python3 - "$artifacts/ui-choices.json" <<'PYUI' || fail "wrong backend tabs or runtime choices"
import json, sys
result = json.load(open(sys.argv[1]))["data"]["result"]
assert result["tabs"] == ["Pi", "OAR"], result
assert set(result["runtimes"]) == {"antigravity", "claude", "codex", "codebuddy", "dsh", "grok", "kimi", "opencode", "qoder", "qwen"}, result
PYUI
    browser snapshot && browser screenshot "$artifacts/oar-tab.png"
} > "$artifacts/browser-oar-tab.txt" 2>&1 || fail "OAR tab missing or not selectable in the New Session dialog"
echo 'PASS UI: New Session shows a selectable OAR tab'
(( api_status == 0 )) || fail "OAR API scenarios failed; see scenarios.log"
"${docker[@]}" logs "$container" > "$artifacts/server.log" 2>&1
echo 'PASS: Docker OAR session verification'
